"""离线 IQL 的 expectile V、Bellman Q 和优势加权回归。"""

from copy import deepcopy
import math

import torch
from torch import nn
from torch.nn import functional as F

from sim.mujoco.algorithms.sac.policy import GAMMA, LEARNING_RATE, TAU, TwinCritic, mlp
from sim.mujoco.tasks.pick_place.placement import ACTION_SIZE, RELEASE_PHASE_INDEX


class Actor(nn.Module):
    def __init__(self, observation_size):
        super().__init__()
        self.net = mlp(observation_size, ACTION_SIZE)

    def forward(self, obs):
        return self.net(obs).tanh()

    def command(self, obs):
        """搬运时输出的位置增量和松爪请求，放置原语接管后输出零。"""
        active = obs[..., RELEASE_PHASE_INDEX] < 0.5
        return self(obs) * active.unsqueeze(-1)


def expectile_loss(residual, expectile):
    """上调 Q 大于 V 的样本权重，从当前数据里估计偏高的动作价值。"""
    return (torch.where(residual > 0, expectile, 1 - expectile) * residual.square()).mean()


def imitation_loss(predicted, recorded, active, weights):
    """固定方差高斯的均值回归，省略公共比例和常数项。"""
    squared_error = (predicted - recorded).square().mean(dim=-1)
    return (squared_error * active * weights).sum() / active.sum().clamp(min=1)


class IQL:
    def __init__(self, observation_size, expectile, inverse_temperature, max_weight):
        self.critic = TwinCritic(observation_size)
        self.target = deepcopy(self.critic).requires_grad_(False)
        self.value = mlp(observation_size, 1)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=LEARNING_RATE)
        self.value_optimizer = torch.optim.Adam(self.value.parameters(), lr=LEARNING_RATE)
        self.expectile = expectile
        self.inverse_temperature = inverse_temperature
        self.max_log_weight = math.log(max_weight)

    def update(self, obs, action, reward, next_obs, terminal):
        """Q 只看数据里的观测动作对。V 为下一状态提供自举目标。"""
        with torch.no_grad():
            old_q = torch.minimum(*self.target(obs, action))
        loss_v = expectile_loss(old_q - self.value(obs).squeeze(-1), self.expectile)
        self.value_optimizer.zero_grad(set_to_none=True)
        loss_v.backward()
        self.value_optimizer.step()

        with torch.no_grad():
            next_v = self.value(next_obs).squeeze(-1)
            target_q = reward + GAMMA * (~terminal) * next_v
            advantage = old_q - self.value(obs).squeeze(-1)
            weights = (self.inverse_temperature * advantage).clamp(max=self.max_log_weight).exp()
        first_q, second_q = self.critic(obs, action)
        loss_q = F.mse_loss(first_q, target_q) + F.mse_loss(second_q, target_q)
        self.critic_optimizer.zero_grad(set_to_none=True)
        loss_q.backward()
        self.critic_optimizer.step()
        with torch.no_grad():
            for target_weight, weight in zip(self.target.parameters(), self.critic.parameters(), strict=True):
                target_weight.lerp_(weight, TAU)

        return weights, {"value_loss": float(loss_v.detach()), "critic_loss": float(loss_q.detach())}
