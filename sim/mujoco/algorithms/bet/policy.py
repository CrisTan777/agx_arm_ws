import torch
from torch import nn
from torch.nn import functional as F

from .data import ACTION_DIM, CHUNK, DECISIONS, OBSERVATION_DIM


def nearest(chunks, centers):
    """按动作块的欧氏距离分配类别。标准化发生在聚类之前。"""
    flat = chunks.flatten(-2)
    prototypes = centers.flatten(-2)
    return (prototypes.square().sum(-1) - 2 * (flat @ prototypes.T)).argmin(dim=-1)


@torch.no_grad()
def fit_centers(chunks, count, generator):
    if not 1 <= count <= len(chunks):
        raise ValueError(f"Need at least {count} training chunks for clustering")
    first_indices = torch.randperm(len(chunks), device=chunks.device, generator=generator)[:count]
    centers = chunks[first_indices]
    for _ in range(50):
        labels = nearest(chunks, centers)
        assignments = F.one_hot(labels, count).to(chunks.dtype)
        mass = assignments.sum(0)
        means = (assignments.T @ chunks.flatten(1)) / mass.clamp_min(1)[:, None]
        centers = torch.where(mass[:, None, None] > 0, means.reshape_as(centers), centers)
    return centers


class BehaviorTransformer(nn.Module):
    """每个观测 token 为各动作类别预测一个分数及一整块连续偏移。"""

    def __init__(self, count):
        super().__init__()
        width = 96
        self.embedding = nn.Linear(OBSERVATION_DIM, width)
        self.position = nn.Parameter(torch.zeros(len(DECISIONS), width))
        block = nn.TransformerEncoderLayer(width, 4, 256, dropout=0.05, activation="gelu", batch_first=True,
                                           norm_first=True)
        self.history = nn.TransformerEncoder(block, 2, norm=nn.LayerNorm(width), enable_nested_tensor=False)
        self.classifier = nn.Linear(width, count)
        self.offset = nn.Linear(width, count * CHUNK * ACTION_DIM)
        self.register_buffer("causal", torch.ones(len(DECISIONS), len(DECISIONS), dtype=torch.bool).triu(1),
                             persistent=False)

    def forward(self, observation):
        length = observation.shape[1]
        tokens = self.embedding(observation) + self.position[:length]
        features = self.history(tokens, mask=self.causal[:length, :length], is_causal=True)
        scores = self.classifier(features)
        offsets = self.offset(features).unflatten(-1, (scores.shape[-1], CHUNK, ACTION_DIM))
        return scores, offsets


def chosen_offset(offsets, label):
    indices = label[..., None, None, None].expand(*label.shape, 1, CHUNK, ACTION_DIM)
    return offsets.gather(-3, indices).squeeze(-3)


def masked_mse(prediction, target, mask):
    errors = (prediction - target).square().masked_fill(~mask[..., None], 0)
    valid = mask.expand(*target.shape[:-1]).sum()
    return errors.sum() / (valid * target.shape[-1])


def training_loss(model, observation, target, labels, centers, mask):
    scores, offsets = model(observation)
    cross_entropy = F.cross_entropy(scores.flatten(0, 1), labels.flatten(), reduction="none")
    focal = ((1 - (-cross_entropy).exp()).square() * cross_entropy).mean()
    regression = masked_mse(chosen_offset(offsets, labels), target - centers[labels], mask)
    return focal + 5 * regression, focal, regression
