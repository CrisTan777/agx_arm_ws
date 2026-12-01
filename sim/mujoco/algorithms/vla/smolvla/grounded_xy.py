"""用已有的视觉定位头生成按任务时序排列的 XY 参考。"""

import torch

from sim.mujoco.tasks.pick_place.instruction import COMMANDS, DESTINATIONS, HORIZON

from ..evaluate import load_models


def load_grounder(source, device):
    models, provenance = load_models(source.parent, (source / "manifest.json").read_bytes(), ("language",), device)
    return models["language"], provenance["language"]["sha256"]


@torch.no_grad()
def reference_xy(grounder, images):
    """对每张开局 RGB 生成四条参考，形状为 [布局, 指令, HORIZON, 2]，单位为米。"""
    _, spatial = grounder.encode_image(images)
    commands = torch.arange(len(COMMANDS), device=images.device)
    text = torch.stack((commands // len(DESTINATIONS), commands % len(DESTINATIONS)), dim=-1)
    language = grounder.encode_language(text).repeat(len(images), 1, 1)
    anchors = grounder.grounding(spatial.repeat_interleave(len(COMMANDS), dim=0), language)
    points = torch.cat((grounder.home_xy.expand(len(anchors), 1, -1), anchors), dim=1)
    normalized = grounder.xy_weights[:HORIZON] @ points
    meters = normalized * grounder.action_scale[:2] + grounder.action_center[:2]
    return meters.reshape(len(images), len(COMMANDS), HORIZON, 2)


def residual_targets(data, grounder):
    """高度和夹爪监督保持绝对量，只有水平坐标减去参考。"""
    actions = data["actions"].clone()
    actions[..., :2] -= reference_xy(grounder, data["images"])
    return {**data, "actions": actions}
