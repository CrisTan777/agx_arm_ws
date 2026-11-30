"""带 LayerNorm 的 Q 集成、随机双目标估计和熵正则策略。"""

from copy import deepcopy
import math

import torch
from torch import nn
from torch.nn import functional as F

from sim.mujoco.algorithms.sac.policy import Actor, GAMMA, LEARNING_RATE, TAU
from sim.mujoco.tasks.pick_place.placement import ACTION_SIZE, RELEASE_PHASE_INDEX


CRITIC_COUNT = 5
CRITIC_WIDTH = 96
TARGET_HEADS = 2
INITIAL_ALPHA = 0.05


class EnsembleCritic(nn.Module):
    def __init__(self, observation_size):
        super().__init__()
        self.heads = nn.ModuleList(
            nn.Sequential(nn.Linear(observation_size + ACTION_SIZE, CRITIC_WIDTH), nn.LayerNorm(CRITIC_WIDTH),
                          nn.ReLU(), nn.Linear(CRITIC_WIDTH, CRITIC_WIDTH), nn.LayerNorm(CRITIC_WIDTH),
                          nn.ReLU(), nn.Linear(CRITIC_WIDTH, 1))
            for _ in range(CRITIC_COUNT)
        )

    def forward(self, obs, actions, indices=None):
        inputs = torch.cat((obs, actions), dim=-1)
        heads = self.heads if indices is None else (self.heads[index] for index in indices)
        return torch.stack([head(inputs).squeeze(-1) for head in heads])


def bellman_target(reward, terminal, next_q):
    return reward + GAMMA * (~terminal) * next_q.min(dim=0).values


class RLPD:
    def __init__(self, observation_size):
        self.actor = Actor(observation_size)
        self.critic = EnsembleCritic(observation_size)
        self.target = deepcopy(self.critic).requires_grad_(False)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=LEARNING_RATE)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=LEARNING_RATE)
        self.log_alpha = torch.tensor(math.log(INITIAL_ALPHA), requires_grad=True)
        self.alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=LEARNING_RATE)

    def update_critic(self, batch, target_rng):
        """随机抽取两个目标 Q 取小值，所有当前 Q 都拟合同一个目标。"""
        obs, actions, reward, next_obs, terminal = batch
        subset = target_rng.choice(CRITIC_COUNT, size=TARGET_HEADS, replace=False)
        with torch.no_grad():
            next_actions, _ = self.actor.sample(next_obs)
            target = bellman_target(reward, terminal, self.target(next_obs, next_actions, subset))
        values = self.critic(obs, actions)
        loss = F.mse_loss(values, target.expand_as(values))
        self.critic_optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self.critic_optimizer.step()
        with torch.no_grad():
            for slow, current in zip(self.target.parameters(), self.critic.parameters(), strict=True):
                slow.lerp_(current, TAU)
        return float(loss.detach()), float(target.abs().mean())

    def update_actor(self, obs):
        """策略使用集成平均值，放置原语接管期间的样本由掩码排除。"""
        self.critic.requires_grad_(False)
        actions, log_prob = self.actor.sample(obs)
        values = self.critic(obs, actions).mean(dim=0)
        active = obs[:, RELEASE_PHASE_INDEX] < 0.5
        count = active.sum().clamp(min=1)
        alpha = self.log_alpha.detach().exp()
        loss = ((alpha * log_prob - values) * active).sum() / count
        self.actor_optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self.actor_optimizer.step()
        self.critic.requires_grad_(True)

        temperature_loss = -(self.log_alpha * (log_prob.detach() - ACTION_SIZE) * active).sum() / count
        self.alpha_optimizer.zero_grad(set_to_none=True)
        temperature_loss.backward()
        self.alpha_optimizer.step()
        return float(loss.detach()), float(self.log_alpha.detach().exp())
