"""余弦噪声日程和 DDIM（eta=0），公式可与教学文档逐行对照。"""

import math

import torch


class CosineSchedule:
    training_steps = 100

    def __init__(self, device):
        fraction = torch.linspace(0, 1, self.training_steps + 1, device=device)
        cumulative = torch.cos((fraction + 0.008) / 1.008 * math.pi / 2).square()
        betas = (1 - cumulative[1:] / cumulative[:-1]).clamp_max(0.999)
        self.alpha_bar = (1 - betas).cumprod(dim=0)

    def training_pair(self, clean, timestep, noise):
        """一步构造带噪动作和 v 标签，系数沿动作块的时间轴与通道轴广播。"""
        alpha = self.alpha_bar[timestep, None, None]
        signal, noise_scale = alpha.sqrt(), (1 - alpha).sqrt()
        return signal * clean + noise_scale * noise, signal * noise - noise_scale * clean

    def ddim(self, sampling_steps):
        if not 2 <= sampling_steps <= self.training_steps:
            raise ValueError("DDIM sampling_steps must be between 2 and 100")
        steps = torch.linspace(self.training_steps - 1, 0, sampling_steps).round().long().to(self.alpha_bar.device)
        alpha = self.alpha_bar[steps]
        next_alpha = torch.cat((alpha[1:], alpha.new_ones(1)))
        return tuple(zip(steps.unbind(), alpha.sqrt().unbind(), (1 - alpha).sqrt().unbind(),
                         next_alpha.sqrt().unbind(), (1 - next_alpha).sqrt().unbind(), strict=True))


def sample_actions(policy, observation, noise, ddim_steps):
    """固定初始噪声后，eta=0 的逆过程没有额外随机抽样。"""
    estimate = noise
    for timestep, signal, noise_scale, next_signal, next_noise_scale in ddim_steps:
        velocity = policy(observation, estimate, timestep.expand(len(observation)))
        clean = signal * estimate - noise_scale * velocity
        predicted_noise = noise_scale * estimate + signal * velocity
        estimate = next_signal * clean + next_noise_scale * predicted_noise
    return estimate
