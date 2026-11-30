import math

import torch
from torch import nn


class ConditionalBlock(nn.Module):
    """卷积交换相邻动作帧的信息，FiLM 给每个通道加上条件缩放和平移。"""

    def __init__(self, width, dilation):
        super().__init__()
        self.norm = nn.GroupNorm(8, width)
        self.affine = nn.Linear(width, width * 2)
        self.convolution = nn.Conv1d(width, width, 3, padding=dilation, dilation=dilation)
        self.output = nn.Conv1d(width, width, 1)
        self.activation = nn.SiLU()

    def forward(self, features, condition):
        scale, bias = self.affine(condition).unsqueeze(-1).chunk(2, dim=1)
        conditioned = self.norm(features) * (1 + scale) + bias
        update = self.output(self.activation(self.convolution(self.activation(conditioned))))
        return features + update


class DiffusionPolicy(nn.Module):
    """输入观测、带噪动作块和扩散步，输出同形状的 v 参数化去噪目标。"""

    def __init__(self, observation_dim, chunk_size, action_dim):
        super().__init__()
        self.chunk_size = chunk_size
        self.action_dim = action_dim
        width = 96
        frequencies = torch.exp(torch.linspace(0, -math.log(10_000), 16))
        self.register_buffer("frequencies", frequencies)
        self.register_buffer("positions", torch.linspace(-1, 1, chunk_size).reshape(1, 1, chunk_size))
        self.condition = nn.Sequential(nn.Linear(observation_dim + 32, width), nn.SiLU(),
                                       nn.Linear(width, width), nn.SiLU())
        self.input = nn.Conv1d(action_dim + 1, width, 1)
        self.blocks = nn.ModuleList(ConditionalBlock(width, dilation) for dilation in (1, 2, 4))
        self.output = nn.Sequential(nn.GroupNorm(8, width), nn.SiLU(), nn.Conv1d(width, action_dim, 1))

    def forward(self, observation, noisy_actions, timestep):
        angles = timestep[:, None] * self.frequencies[None]
        condition = self.condition(torch.cat((observation, angles.sin(), angles.cos()), dim=-1))
        position = self.positions.expand(len(observation), -1, -1)
        features = self.input(torch.cat((noisy_actions.transpose(1, 2), position), dim=1))
        for block in self.blocks:
            features = block(features, condition)
        return self.output(features).transpose(1, 2)
