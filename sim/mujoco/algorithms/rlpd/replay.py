"""保留两个数据来源，并在训练更新时按固定比例抽样。"""

import torch

from sim.mujoco.tasks.pick_place.placement import ACTION_SIZE


class OnlineReplay:
    def __init__(self, capacity, observation_size):
        self.size = self.cursor = 0
        self.obs = torch.empty((capacity, observation_size), dtype=torch.float32)
        self.actions = torch.empty((capacity, ACTION_SIZE), dtype=torch.float32)
        self.rewards = torch.empty(capacity, dtype=torch.float32)
        self.next_obs = torch.empty_like(self.obs)
        self.terminal = torch.empty(capacity, dtype=torch.bool)
        self.fields = (self.obs, self.actions, self.rewards, self.next_obs, self.terminal)

    def add(self, obs, action, reward, next_obs, terminal):
        row = self.cursor
        self.obs[row].copy_(torch.from_numpy(obs))
        self.actions[row].copy_(torch.from_numpy(action))
        self.rewards[row] = reward
        self.next_obs[row].copy_(torch.from_numpy(next_obs))
        self.terminal[row] = bool(terminal)
        self.cursor = (row + 1) % len(self.obs)
        self.size = min(self.size + 1, len(self.obs))

    def sample(self, count, generator):
        rows = torch.randint(self.size, (count,), generator=generator)
        return tuple(values[rows] for values in self.fields)


def sample_batch(replay, prior, count, online_rng, prior_rng):
    """RLPD 的每个批次各取一半。对照组的整个批次来自在线回放。"""
    if prior is None:
        return replay.sample(count, online_rng), 0
    prior_count = count // 2
    online = replay.sample(count - prior_count, online_rng)
    rows = torch.randint(len(prior[0]), (prior_count,), generator=prior_rng)
    return tuple(torch.cat((recent, saved[rows])) for recent, saved in zip(online, prior, strict=True)), prior_count
