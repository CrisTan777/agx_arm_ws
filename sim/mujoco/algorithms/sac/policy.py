"""连续动作 SAC。tanh 高斯策略、双 Q 网络、慢速目标网络和自动温度。"""

from copy import deepcopy
import math

import torch
from torch import nn
from torch.nn import functional as F

from sim.mujoco.tasks.pick_place.placement import ACTION_SIZE, RELEASE_PHASE_INDEX


HIDDEN_SIZE = 128
GAMMA = 0.98
TAU = 0.005
LEARNING_RATE = 3e-4


def mlp(inputs, outputs):
    return nn.Sequential(nn.Linear(inputs, HIDDEN_SIZE), nn.ReLU(),
                         nn.Linear(HIDDEN_SIZE, HIDDEN_SIZE), nn.ReLU(), nn.Linear(HIDDEN_SIZE, outputs))


class Actor(nn.Module):
    def __init__(self, observation_size):
        super().__init__()
        self.net = mlp(observation_size, ACTION_SIZE * 2)

    def sample(self, obs):
        """重参数化抽样，并校正 tanh 改变动作概率密度的影响。"""
        mean, log_std = self.net(obs).chunk(2, dim=-1)
        distribution = torch.distributions.Normal(mean, log_std.clamp(-5.0, 1.0).exp(), validate_args=False)
        latent = distribution.rsample()
        log_jacobian = 2 * (math.log(2) - latent - F.softplus(-2 * latent))
        log_probability = (distribution.log_prob(latent) - log_jacobian).sum(dim=-1)
        active = obs[..., RELEASE_PHASE_INDEX] < 0.5
        return latent.tanh() * active.unsqueeze(-1), log_probability * active

    def command(self, obs):
        """评估用均值经 tanh 映射；自动放置阶段忽略策略动作。"""
        return self.net(obs)[..., :ACTION_SIZE].tanh() * (obs[..., RELEASE_PHASE_INDEX] < 0.5).unsqueeze(-1)


class TwinCritic(nn.Module):
    def __init__(self, observation_size):
        super().__init__()
        self.first = mlp(observation_size + ACTION_SIZE, 1)
        self.second = mlp(observation_size + ACTION_SIZE, 1)

    def forward(self, obs, action):
        inputs = torch.cat((obs, action), dim=-1)
        return self.first(inputs).squeeze(-1), self.second(inputs).squeeze(-1)


class SAC:
    def __init__(self, observation_size):
        self.actor = Actor(observation_size)
        self.critic = TwinCritic(observation_size)
        self.target = deepcopy(self.critic).requires_grad_(False)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=LEARNING_RATE)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=LEARNING_RATE)
        self.log_alpha = torch.tensor(math.log(0.05), requires_grad=True)
        self.alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=LEARNING_RATE)

    def update(self, batch):
        """先拟合双 Q 的单步目标，再更新策略、温度和目标网络。"""
        obs, actions, rewards, next_obs, terminal = map(torch.from_numpy, batch)
        alpha = self.log_alpha.detach().exp()
        with torch.no_grad():
            next_actions, next_log_prob = self.actor.sample(next_obs)
            next_values = torch.minimum(*self.target(next_obs, next_actions)) - alpha * next_log_prob
            target = rewards + GAMMA * (~terminal) * next_values

        current_first, current_second = self.critic(obs, actions)
        critic_loss = F.mse_loss(current_first, target) + F.mse_loss(current_second, target)
        self.critic_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        self.critic_optimizer.step()

        self.critic.requires_grad_(False)
        new_actions, log_prob = self.actor.sample(obs)
        values = torch.minimum(*self.critic(obs, new_actions))
        active = obs[:, RELEASE_PHASE_INDEX] < 0.5
        active_count = active.sum().clamp(min=1)
        actor_loss = ((alpha * log_prob - values) * active).sum() / active_count
        self.actor_optimizer.zero_grad(set_to_none=True)
        actor_loss.backward()
        self.actor_optimizer.step()
        self.critic.requires_grad_(True)

        alpha_loss = -(self.log_alpha * (log_prob.detach() - ACTION_SIZE) * active).sum() / active_count
        self.alpha_optimizer.zero_grad(set_to_none=True)
        alpha_loss.backward()
        self.alpha_optimizer.step()
        with torch.no_grad():
            for target_weight, weight in zip(self.target.parameters(), self.critic.parameters(), strict=True):
                target_weight.lerp_(weight, TAU)
        return float(critic_loss.detach()), float(actor_loss.detach()), float(self.log_alpha.detach().exp())
