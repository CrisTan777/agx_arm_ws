"""为桌面放置增加可解释的释放条件与预测距离代价。"""

import torch

from sim.mujoco.tasks.pick_place.placement import ACTION_SIZE, GOAL_RADIUS

from .diagnostics import BLOCK_POSITION, POSITION_SCALE_MM
from .planner import Planner


RELEASE_RADIUS = GOAL_RADIUS / 2
VALUE_WEIGHT = 0.25
METRES_PER_UNIT = POSITION_SCALE_MM / 1000
TCP_FROM_BLOCK = slice(10, 12)
REQUEST_FROM_TCP = slice(13, 15)


class PlacementPlanner(Planner):
    def __init__(self, model, *, predictor=None, value_weight=VALUE_WEIGHT, **settings):
        super().__init__(model, **settings)
        self.predictor = predictor
        self.value_weight = value_weight

    def release_ready(self, obs):
        """为放置留出余量，同时检查当前方块位置和 IK 请求位置。"""
        block_error = obs[-2:] * METRES_PER_UNIT
        request_offset = 0.12 * obs[TCP_FROM_BLOCK] + 0.03 * obs[REQUEST_FROM_TCP]
        request_error = block_error - request_offset
        return bool((block_error.norm() <= RELEASE_RADIUS) & (request_error.norm() <= RELEASE_RADIUS))

    def prepare_candidates(self, samples, policy):
        samples[:len(policy)] = policy
        samples[..., -1] = -1.

    def prior_candidates(self, initial, count):
        """按同一搬运约束推进策略先验的潜空间轨迹。"""
        latent = initial.expand(count, -1)
        proposals = []
        for _ in range(self.horizon):
            action, _ = self.model.policy(latent, self.noise(count, ACTION_SIZE))
            action[..., -1] = -1.
            proposals.append(action)
            latent = self.model.next(latent, action)
        return torch.stack(proposals, dim=1)

    def rank(self, obs, latent, samples):
        """用初始观测固定目标，按预测方块位置给整段搬运打分。"""
        if self.predictor is None:
            return self.score(latent, samples)
        block_xy = obs[BLOCK_POSITION][:2]
        goal_xy = block_xy + obs[-2:]
        rollout = self.predictor.rollout(obs.expand(len(samples), -1), samples)
        distances = (rollout[..., BLOCK_POSITION][..., :2] - goal_xy).norm(dim=-1) * METRES_PER_UNIT
        distance_cost = (distances[:, -1] + 0.5 * distances.mean(dim=-1)) / GOAL_RADIUS
        if self.value_weight == 0:
            return -distance_cost
        return self.value_weight * self.score(latent, samples) - distance_cost
