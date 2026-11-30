import math

import torch
from torch import nn
from torch.distributions import Normal
from torch.nn import functional as F

from sim.mujoco.tasks.pick_place.lift import OBS_SIZE


def network(observation_size, outputs, final_gain):
    layers = nn.Sequential(nn.Linear(observation_size, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, outputs))
    for layer in (layers[0], layers[2], layers[4]):
        nn.init.orthogonal_(layer.weight, math.sqrt(2) if layer is not layers[4] else final_gain)
        nn.init.zeros_(layer.bias)
    return layers


class ActorCritic(nn.Module):
    """Actor 预测四维高斯分布的均值。Critic 预测从当前状态起的折扣回报。"""

    def __init__(self, mode, observation_size=OBS_SIZE):
        super().__init__()
        self.actor = network(observation_size, 4, 0.01)
        self.critic = network(observation_size, 1, 1.0)
        self.log_std = nn.Parameter(torch.full((4,), -0.55 if mode == "ppo" else -1.15))

    def distribution(self, observation):
        return Normal(self.actor(observation), self.log_std.clamp(-3, 0.3).exp())

    def value(self, observation):
        return self.critic(observation).squeeze(-1)

    def command(self, observation):
        return self.actor(observation).tanh()


def log_probability(distribution, latent):
    """动作是 tanh(latent)。用稳定公式扣除 tanh 的变量变换项。"""
    log_jacobian = 2 * (math.log(2) - latent - F.softplus(-2 * latent))
    return (distribution.log_prob(latent) - log_jacobian).sum(dim=-1)


def advantages(rewards, values, dones, bootstrap, gamma=0.98, gae_lambda=0.95):
    """按时间倒推。终局后的重置状态与本试次的回报无关。"""
    estimates = torch.empty_like(rewards)
    tail = torch.zeros_like(bootstrap)
    for index in range(len(rewards) - 1, -1, -1):
        alive = (~dones[index]).to(rewards.dtype)
        next_value = bootstrap if index == len(rewards) - 1 else values[index + 1]
        delta = rewards[index] + gamma * next_value * alive - values[index]
        tail = delta + gamma * gae_lambda * alive * tail
        estimates[index] = tail
    return estimates, estimates + values


def clipped_policy_loss(new_log_prob, old_log_prob, advantage, clip=0.2):
    ratio = (new_log_prob - old_log_prob).exp()
    objective = torch.minimum(ratio * advantage, ratio.clamp(1 - clip, 1 + clip) * advantage)
    return -objective.mean(), ((ratio - 1).abs() > clip).float().mean()
