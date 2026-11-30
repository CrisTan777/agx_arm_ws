"""TD-MPC2 的潜空间动力学、分布式价值、策略先验与序列更新。"""

from copy import deepcopy
import math

import torch
from torch import nn
from torch.nn import functional as F

from sim.mujoco.tasks.pick_place.placement import ACTION_SIZE, RELEASE_PHASE_INDEX, RELEASE_THRESHOLD


LATENT = 48
SIM_GROUP = 8
HIDDEN = 96
CRITICS = 5
BINS = 51
VALUE_LIMIT = 2.0
GAMMA = 0.98
TARGET_RATE = 0.01
ROLLOUT_DECAY = 0.5
ENTROPY_WEIGHT = 0.002
LEARNING_RATE = 3e-4


def mlp(inputs, outputs):
    return nn.Sequential(nn.Linear(inputs, HIDDEN), nn.LayerNorm(HIDDEN), nn.Mish(),
                         nn.Linear(HIDDEN, HIDDEN), nn.LayerNorm(HIDDEN), nn.Mish(), nn.Linear(HIDDEN, outputs))


def simnorm(values):
    return values.unflatten(-1, (-1, SIM_GROUP)).softmax(dim=-1).flatten(-2)


def symexp(value):
    return value.sign() * value.abs().expm1()


def decode(logits, bins):
    return symexp((logits.softmax(dim=-1) * bins).sum(dim=-1))


def two_hot_loss(logits, values):
    """用 symlog 刻度上相邻两档的插值训练分类头。"""
    position = (values.sign() * values.abs().log1p() + VALUE_LIMIT) * ((BINS - 1) / (2 * VALUE_LIMIT))
    position = position.clamp(0, BINS - 1)
    lower = position.floor().long()
    upper = (lower + 1).clamp(max=BINS - 1)
    fraction = position - lower
    logprob = logits.log_softmax(dim=-1)
    left = logprob.gather(-1, lower.unsqueeze(-1)).squeeze(-1)
    right = logprob.gather(-1, upper.unsqueeze(-1)).squeeze(-1)
    return -left * (1 - fraction) - right * fraction


def action_for_phase(action, released):
    """触发开爪时 XY 不执行，原语接管后的控制输入为零。"""
    starts_release = (action[..., -1] > RELEASE_THRESHOLD) & ~released
    xy = action[..., :2].masked_fill((released | starts_release).unsqueeze(-1), 0.)
    aperture = action[..., -1:].masked_fill(released.unsqueeze(-1), 0.)
    return torch.cat((xy, aperture), dim=-1), released | starts_release


class WorldModel(nn.Module):
    def __init__(self, obs_size):
        super().__init__()
        self.encoder = mlp(obs_size, LATENT)
        self.dynamics = mlp(LATENT + ACTION_SIZE, LATENT)
        self.reward = mlp(LATENT + ACTION_SIZE, BINS)
        self.actor = mlp(LATENT, ACTION_SIZE * 2)
        self.critics = nn.ModuleList(mlp(LATENT + ACTION_SIZE, BINS) for _ in range(CRITICS))
        self.register_buffer("bins", torch.linspace(-VALUE_LIMIT, VALUE_LIMIT, BINS))
        for head in (self.reward, *self.critics):
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)

    def encode(self, obs):
        return simnorm(self.encoder(obs))

    def next(self, latent, action):
        return simnorm(self.dynamics(torch.cat((latent, action), dim=-1)))

    def reward_logits(self, latent, action):
        return self.reward(torch.cat((latent, action), dim=-1))

    def policy(self, latent, noise=None):
        """tanh 高斯先验为规划提供候选，也用于自举动作。"""
        mean, log_std = self.actor(latent).chunk(2, dim=-1)
        log_std = log_std.clamp(-5, 1)
        noise = torch.randn_like(mean) if noise is None else noise
        sample = mean + noise * log_std.exp()
        normal_logprob = -0.5 * (noise.square() + math.log(2 * math.pi)) - log_std
        log_jacobian = 2 * (math.log(2) - sample - F.softplus(-2 * sample))
        return sample.tanh(), (normal_logprob - log_jacobian).sum(dim=-1)

    def q_logits(self, latent, action, heads=None):
        inputs = torch.cat((latent, action), dim=-1)
        selected = self.critics if heads is None else heads
        return torch.stack([head(inputs) for head in selected])

    def value(self, latent, action, heads=None):
        return decode(self.q_logits(latent, action, heads), self.bins)


def masked_mean(values, weights):
    return (values * weights).sum() / weights.sum().clamp(min=1)


class Learner:
    def __init__(self, obs_size):
        self.model = WorldModel(obs_size)
        self.target = deepcopy(self.model.critics).requires_grad_(False)
        self.model_optimizer = torch.optim.Adam([parameter for name, parameter in self.model.named_parameters()
                                                 if not name.startswith("actor.")], lr=LEARNING_RATE)
        self.actor_optimizer = torch.optim.Adam(self.model.actor.parameters(), lr=LEARNING_RATE)

    def update(self, window):
        obs, actions, rewards, next_obs, terminal, valid = window
        horizon = actions.shape[1]
        weights = valid * (ROLLOUT_DECAY ** torch.arange(horizon))
        model = self.model
        phase = torch.cat((obs[:, None, RELEASE_PHASE_INDEX], next_obs[:, :, RELEASE_PHASE_INDEX]), dim=1) >= .5
        actions, _ = action_for_phase(actions, phase[:, :-1])
        with torch.no_grad():
            next_latents = model.encode(next_obs)
            next_action, _ = model.policy(next_latents)
            next_action, _ = action_for_phase(next_action, phase[:, 1:])
            target_indices = torch.randperm(CRITICS)[:2].tolist()
            bootstrap = model.value(next_latents, next_action, [self.target[index] for index in target_indices]).amin(dim=0)
            q_target = rewards + GAMMA * (~terminal) * bootstrap

        latent = model.encode(obs)
        rollout = [latent]
        for action in actions.unbind(dim=1):
            latent = model.next(latent, action)
            rollout.append(latent)
        predicted = torch.stack(rollout[1:], dim=1)
        current = torch.stack(rollout[:-1], dim=1)
        consistency = masked_mean((predicted - next_latents).square().mean(dim=-1), weights)
        reward_loss = masked_mean(two_hot_loss(model.reward_logits(current, actions), rewards), weights)
        q_logits = model.q_logits(current, actions)
        q_loss = masked_mean(two_hot_loss(q_logits, q_target.expand(CRITICS, -1, -1)).mean(dim=0), weights)
        loss = 20 * consistency + 0.1 * reward_loss + 0.1 * q_loss
        self.model_optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.model.parameters(), 20.)
        self.model_optimizer.step()

        model.critics.requires_grad_(False)
        actor_latents = current.detach()
        policy_action, logprob = model.policy(actor_latents)
        policy_action, _ = action_for_phase(policy_action, phase[:, :-1])
        policy_value = model.value(actor_latents, policy_action).mean(dim=0)
        actor_loss = masked_mean(ENTROPY_WEIGHT * logprob - policy_value, weights * (~phase[:, :-1]))
        self.actor_optimizer.zero_grad(set_to_none=True)
        actor_loss.backward()
        self.actor_optimizer.step()
        model.critics.requires_grad_(True)
        with torch.no_grad():
            for target, source in zip(self.target.parameters(), model.critics.parameters(), strict=True):
                target.lerp_(source, TARGET_RATE)
        return {"consistency_loss": float(consistency.detach()), "reward_loss": float(reward_loss.detach()),
                "q_loss": float(q_loss.detach()), "actor_loss": float(actor_loss.detach())}
