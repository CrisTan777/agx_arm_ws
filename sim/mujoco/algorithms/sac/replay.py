"""轨迹完整结束后写入环形缓冲，抽样时按需要重标目标。"""

from dataclasses import dataclass

import numpy as np

from sim.mujoco.tasks.pick_place.placement import ACTION_SIZE, can_relabel, condition_observation, reward_for


@dataclass
class Transition:
    state: np.ndarray
    next_state: np.ndarray
    xy: np.ndarray
    next_xy: np.ndarray
    action: np.ndarray
    settled: bool


class Replay:
    def __init__(self, capacity, state_size):
        self.capacity = capacity
        self.size = self.cursor = 0
        self.state = np.empty((capacity, state_size), dtype=np.float32)
        self.next_state = np.empty_like(self.state)
        self.xy = np.empty((capacity, 2), dtype=np.float32)
        self.next_xy = np.empty_like(self.xy)
        self.goal = np.empty_like(self.xy)
        self.future_goal = np.empty_like(self.xy)
        self.action = np.empty((capacity, ACTION_SIZE), dtype=np.float32)
        self.terminal, self.settled, self.relabelable = (np.empty(capacity, dtype=bool) for _ in range(3))

    def add_episode(self, trajectory, goal):
        """每行保存本回合的终点副本，环形覆盖时无需引用其他行。"""
        final = trajectory[-1]
        eligible = final.settled and can_relabel(final.next_xy)
        for index, entry in enumerate(trajectory):
            row = self.cursor
            self.state[row], self.next_state[row] = entry.state, entry.next_state
            self.xy[row], self.next_xy[row] = entry.xy, entry.next_xy
            self.action[row] = entry.action
            self.settled[row], self.terminal[row] = entry.settled, index == len(trajectory) - 1
            self.goal[row], self.future_goal[row], self.relabelable[row] = goal, final.next_xy, eligible
            self.cursor = (row + 1) % self.capacity
            self.size = min(self.size + 1, self.capacity)

    def sample(self, rng, count, *, dense, her_probability):
        """重算当前和下一观测的目标误差以及奖励，保留物理动作和终止标记。"""
        rows = rng.integers(self.size, size=count)
        relabeled = self.relabelable[rows] & (rng.random(count) < her_probability)
        goals = np.where(relabeled[:, None], self.future_goal[rows], self.goal[rows])
        before, after = self.xy[rows], self.next_xy[rows]
        obs = condition_observation(self.state[rows], before, goals)
        next_obs = condition_observation(self.next_state[rows], after, goals)
        rewards = reward_for(before, after, goals, self.settled[rows], dense)
        return (obs, self.action[rows], rewards, next_obs, self.terminal[rows]), int(relabeled.sum())
