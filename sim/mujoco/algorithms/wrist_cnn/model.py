"""共享左右镜头的小型编码器与热图、可见性、面积预测头。"""

import torch
from torch import nn
from torch.nn import functional as F


HEATMAP_STRIDE = 2


def conv(inputs, outputs, stride=1):
    return nn.Sequential(nn.Conv2d(inputs, outputs, 3, stride=stride, padding=1),
                         nn.GroupNorm(4, outputs), nn.SiLU())


class KeypointCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = conv(3, 16, stride=2)
        self.middle = conv(16, 24, stride=2)
        self.encoder = nn.Sequential(conv(24, 40, stride=2), conv(40, 40))
        self.decoder_middle = conv(40 + 24, 24)
        self.decoder_stem = conv(24 + 16, 16)
        self.heatmap = nn.Conv2d(16, 1, 1)
        self.attributes = nn.Sequential(nn.Linear(80, 32), nn.SiLU(), nn.Linear(32, 2))

    def forward(self, image):
        stem = self.stem(image)
        middle = self.middle(stem)
        features = self.encoder(middle)
        decoded = self.decoder_middle(torch.cat((F.interpolate(features, size=middle.shape[-2:], mode="nearest"),
                                                  middle), dim=1))
        decoded = self.decoder_stem(torch.cat((F.interpolate(decoded, size=stem.shape[-2:], mode="nearest"),
                                                stem), dim=1))
        attributes = self.attributes(torch.cat((features.mean(dim=(2, 3)), features.amax(dim=(2, 3))), dim=1))
        return self.heatmap(decoded).squeeze(1), attributes[:, 0], F.softplus(attributes[:, 1])


def grid(heatmap):
    height, width = heatmap.shape[-2:]
    return (torch.arange(width, device=heatmap.device)[None, None, :],
            torch.arange(height, device=heatmap.device)[None, :, None])


def heatmap_target(heatmap, uv):
    """把像素标签投到半分辨率网格，再铺成标准差一格的高斯概率图。"""
    columns, rows = grid(heatmap)
    center = ((uv + 0.5) / HEATMAP_STRIDE - 0.5)[:, :, None, None]
    distances = (columns - center[:, 0]).square() + (rows - center[:, 1]).square()
    return (-0.5 * distances).flatten(1).softmax(dim=1)


def loss_for(prediction, uv, visible, area):
    heatmap, visibility, scale = prediction
    target = heatmap_target(heatmap, uv)
    position = -(target * heatmap.flatten(1).log_softmax(dim=1)).sum(dim=1)
    position_loss = (position * visible).sum() / visible.sum().clamp_min(1)
    visibility_loss = F.binary_cross_entropy_with_logits(visibility, visible)
    area_loss = F.smooth_l1_loss(scale, area.sqrt() / 30)
    return position_loss + 0.8 * visibility_loss + 0.5 * area_loss


def decode(prediction):
    """在热图峰值的 3×3 邻域做加权平均，返回原图像素坐标。"""
    heatmap, visibility, scale = prediction
    columns, rows = grid(heatmap)
    width = heatmap.shape[-1]
    peak = heatmap.flatten(1).argmax(dim=1)[:, None, None]
    near = ((columns - peak % width).abs() <= 1) & ((rows - peak // width).abs() <= 1)
    weights = heatmap.masked_fill(~near, -torch.inf).flatten(1).softmax(dim=1).reshape_as(heatmap)
    uv = torch.stack(((weights * columns).sum(dim=(1, 2)), (weights * rows).sum(dim=(1, 2))), dim=1)
    return (uv + 0.5) * HEATMAP_STRIDE - 0.5, visibility.sigmoid(), (30 * scale).square()


def rgb_tensor(rgb, device):
    return torch.as_tensor(rgb, device=device).permute(0, 3, 1, 2).float().div_(255)
