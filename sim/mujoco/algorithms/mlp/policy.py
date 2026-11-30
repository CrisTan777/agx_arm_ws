import torch.nn as nn


class MLPPolicy(nn.Module):
    """输入当前观测 [B, 16]，一次回归未来动作 [B, 20, 7]。"""

    def __init__(self, observation_dim, chunk_size, action_dim):
        super().__init__()
        self.chunk_size = chunk_size
        self.action_dim = action_dim
        self.network = nn.Sequential(
            nn.Linear(observation_dim, 256), nn.SiLU(),
            nn.Linear(256, 256), nn.SiLU(),
            nn.Linear(256, 256), nn.SiLU(),
            nn.Linear(256, chunk_size * action_dim),
        )

    def forward(self, observation):
        return self.network(observation).unflatten(-1, (self.chunk_size, self.action_dim))
