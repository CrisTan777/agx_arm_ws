"""用同一个语言条件评分函数比较两个候选。"""

import torch
from torch import nn

from sim.mujoco.tasks.pick_place.attribute_grasp import DESCRIPTORS

from .perception import FEATURES


class AttributeRanker(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.zeros(len(FEATURES)))
        self.register_buffer("scale", torch.ones(len(FEATURES)))
        self.descriptor_weights = nn.Embedding(len(DESCRIPTORS), len(FEATURES))
        nn.init.zeros_(self.descriptor_weights.weight)

    def forward(self, features, descriptions):
        """[batch, 2, 3] 特征和 [batch] 词索引产生 [batch, 2] 分数。"""
        normalized = (features - self.mean) / self.scale
        weights = self.descriptor_weights(descriptions).unsqueeze(1)
        return (normalized * weights).sum(dim=-1)
