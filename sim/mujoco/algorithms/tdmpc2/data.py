"""按回合拼接序列，回合末尾补齐并用掩码排除补齐步。"""

import torch

from sim.mujoco.tasks.pick_place.placement import ACTION_SIZE


def episode_ends(lengths):
    lengths = torch.as_tensor(lengths, dtype=torch.long)
    return (lengths.cumsum(dim=0) - 1).repeat_interleave(lengths)


def take_windows(fields, ends, starts, horizon):
    offsets = starts[:, None] + torch.arange(horizon)
    last = ends[starts, None]
    indices = torch.minimum(offsets, last)
    obs, actions, rewards, next_obs, terminal = (field[indices] for field in fields)
    return (obs[:, 0], actions, rewards, next_obs, terminal, offsets <= last)


class OnlineSequences:
    def __init__(self, capacity, observation_size):
        self.size = 0
        self.fields = (torch.empty((capacity, observation_size)), torch.empty((capacity, ACTION_SIZE)),
                       torch.empty(capacity), torch.empty((capacity, observation_size)),
                       torch.empty(capacity, dtype=torch.bool))
        self.ends = torch.empty(capacity, dtype=torch.long)

    def add_episode(self, fields):
        end = self.size + len(fields[0])
        for stored, incoming in zip(self.fields, fields, strict=True):
            stored[self.size:end].copy_(incoming)
        self.ends[self.size:end] = end - 1
        self.size = end


def mixed_windows(online, prior, prior_ends, batch, horizon, generator):
    """新旧各一半，窗口内的每一行都来自同一个回合。"""
    recent = take_windows(online.fields, online.ends, torch.randint(online.size, (batch // 2,), generator=generator), horizon)
    saved = take_windows(prior, prior_ends, torch.randint(len(prior_ends), (batch // 2,), generator=generator), horizon)
    return tuple(torch.cat((fresh, old)) for fresh, old in zip(recent, saved, strict=True))
