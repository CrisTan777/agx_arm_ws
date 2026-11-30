"""用潜空间模型按 MPPI 方式迭代搜索，执行候选序列的首个动作。"""

import time

import torch

from sim.mujoco.tasks.pick_place.placement import ACTION_SIZE, RELEASE_PHASE_INDEX, RELEASE_THRESHOLD

from .model import GAMMA, action_for_phase, decode


class Planner:
    def __init__(self, model, *, horizon=5, samples=64, iterations=3, seed=0, explore=False):
        self.model = model
        self.horizon = horizon
        self.samples = samples
        self.iterations = iterations
        self.explore = explore
        self.seed = seed
        self.generator = torch.Generator().manual_seed(seed)
        self.previous = torch.zeros(horizon, ACTION_SIZE)
        self.latency_ms = []

    def noise(self, *shape):
        return torch.randn(shape, generator=self.generator)

    def prior_candidates(self, initial, count):
        latent = initial.expand(count, -1)
        released = torch.zeros(count, dtype=torch.bool)
        proposals = []
        for _ in range(self.horizon):
            action, _ = self.model.policy(latent, self.noise(count, ACTION_SIZE))
            action, released = action_for_phase(action, released)
            proposals.append(action)
            latent = self.model.next(latent, action)
        return torch.stack(proposals, dim=1)

    def score_terms(self, initial, sequences):
        """分别返回五步奖励和折扣后的末端价值。"""
        latent = initial.expand(len(sequences), -1)
        released = torch.zeros(len(sequences), dtype=torch.bool)
        returns = torch.zeros(len(sequences))
        for step, proposed in enumerate(sequences.unbind(dim=1)):
            action, released = action_for_phase(proposed, released)
            returns += GAMMA ** step * decode(self.model.reward_logits(latent, action), self.model.bins)
            latent = self.model.next(latent, action)
        next_action, _ = self.model.policy(latent, torch.zeros(len(sequences), ACTION_SIZE))
        next_action, _ = action_for_phase(next_action, released)
        terminal = GAMMA ** self.horizon * self.model.value(latent, next_action).mean(dim=0)
        return returns, terminal

    def score(self, initial, sequences):
        reward, terminal = self.score_terms(initial, sequences)
        return reward + terminal

    def prepare_candidates(self, samples, policy):
        policy_count = len(policy)
        samples[:policy_count] = policy
        release_count = max(1, self.samples // 8)
        samples[policy_count:policy_count + release_count, 0, -1] = 1.

    def rank(self, obs, latent, samples):
        return self.score(latent, samples)

    def release_ready(self, obs):
        return False

    @torch.inference_mode()
    def __call__(self, obs, *, inspect=None):
        if obs[RELEASE_PHASE_INDEX] >= .5:
            return torch.zeros(ACTION_SIZE)
        started = time.perf_counter_ns()
        if self.release_ready(obs):
            self.latency_ms.append((time.perf_counter_ns() - started) / 1e6)
            return obs.new_tensor((0., 0., 1.))
        if obs[RELEASE_PHASE_INDEX + 2] == 0:
            self.previous.zero_()
            if not self.explore:
                self.generator.manual_seed(self.seed)
        latent = self.model.encode(obs)
        policy_count = max(1, self.samples // 8)
        policy = self.prior_candidates(latent, policy_count)
        mean = torch.cat((self.previous[1:], torch.zeros(1, ACTION_SIZE)))
        deviation = torch.full_like(mean, 0.8)
        for iteration in range(self.iterations):
            samples = (mean + deviation * self.noise(self.samples, self.horizon, ACTION_SIZE)).clamp(-1, 1)
            self.prepare_candidates(samples, policy)
            scores = self.rank(obs, latent, samples)
            values, indices = scores.topk(max(2, self.samples // 8))
            if inspect is not None:
                inspect(iteration, samples, scores)
            elite = samples[indices]
            weights = (3. * (values - values.max())).softmax(dim=0)
            mean = (weights[:, None, None] * elite).sum(dim=0)
            variance = (weights[:, None, None] * (elite - mean).square()).sum(dim=0)
            deviation = variance.sqrt().clamp(min=0.10, max=1.0)
        index = torch.multinomial(weights, 1, generator=self.generator).item() if self.explore else 0
        chosen = elite[index]
        self.previous.copy_(chosen)
        action, _ = action_for_phase(chosen[0], torch.tensor(False))
        self.latency_ms.append((time.perf_counter_ns() - started) / 1e6)
        return action
