"""小型语言条件 ACT。Transformer 解码连续动作块，CVAE 编码示范差异。"""

import math

import torch
from torch import nn

from sim.mujoco.tasks.pick_place.environment import smooth
from sim.mujoco.tasks.pick_place.instruction import COMMAND_HIGH, COMMAND_LOW, HOME, HORIZON, PHASES


CHUNK = 8
ARCHITECTURE = "grounded_act_v1"
STATE_SIZE = 8
ACTION_SIZE = 4
LATENT_SIZE = 8
HIDDEN = 96
ACTION_CENTER = tuple((COMMAND_HIGH + COMMAND_LOW) / 2)
ACTION_SCALE = tuple((COMMAND_HIGH - COMMAND_LOW) / 2)
APPROACH_END = PHASES[0][1]
CARRY_START = sum(length for _, length in PHASES[:4])
CARRY_END = CARRY_START + PHASES[4][1]
ANCHOR_FRAMES = (APPROACH_END - 1, CARRY_END - 1)
XY_RESIDUAL_METERS = .010


class LanguageACT(nn.Module):
    def __init__(self, *, use_language=True):
        super().__init__()
        self.use_language = use_language
        self.vision = nn.Sequential(nn.Conv2d(3, 24, 5, stride=2, padding=2), nn.GELU(),
                                    nn.Conv2d(24, 48, 3, stride=2, padding=1), nn.GELU(),
                                    nn.Conv2d(48, HIDDEN, 3, stride=2, padding=1), nn.GELU())
        self.pool = nn.AvgPool2d(2)
        self.spatial_map = nn.Sequential(nn.Conv2d(HIDDEN, 16, 1), nn.GELU(), nn.Flatten(), nn.Linear(1600, HIDDEN))
        self.grasp_head = nn.Sequential(nn.Linear(2 * HIDDEN, HIDDEN), nn.GELU(), nn.Linear(HIDDEN, 2))
        self.place_head = nn.Linear(HIDDEN, 2)
        self.image_positions = nn.Parameter(torch.randn(25, HIDDEN) * 0.02)
        self.color_token = nn.Embedding(2, HIDDEN)
        self.zone_token = nn.Embedding(2, HIDDEN)
        self.language_types = nn.Parameter(torch.randn(2, HIDDEN) * 0.02)
        self.state_token = nn.Linear(STATE_SIZE + 8, HIDDEN)
        self.latent_token = nn.Linear(LATENT_SIZE, HIDDEN)
        self.action_token = nn.Linear(ACTION_SIZE, HIDDEN)
        self.posterior_query = nn.Parameter(torch.randn(1, HIDDEN) * 0.02)
        self.posterior_positions = nn.Parameter(torch.randn(CHUNK + 2, HIDDEN) * 0.02)
        self.posterior_encoder = nn.TransformerEncoderLayer(HIDDEN, 4, 2 * HIDDEN, dropout=0, batch_first=True)
        self.posterior_stats = nn.Linear(HIDDEN, 2 * LATENT_SIZE)
        self.memory_encoder = nn.TransformerEncoderLayer(HIDDEN, 4, 2 * HIDDEN, dropout=0, batch_first=True)
        decoder_layer = nn.TransformerDecoderLayer(HIDDEN, 4, 2 * HIDDEN, dropout=0, batch_first=True)
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=2)
        self.queries = nn.Parameter(torch.randn(CHUNK, HIDDEN) * 0.02)
        self.head = nn.Linear(HIDDEN, ACTION_SIZE)
        self.register_buffer("action_center", torch.tensor(ACTION_CENTER, dtype=torch.float32))
        self.register_buffer("action_scale", torch.tensor(ACTION_SCALE, dtype=torch.float32))
        self.register_buffer("frequencies", torch.tensor((1., 2., 4., 8.)) * (2 * math.pi))
        frames = torch.arange(1, HORIZON + CHUNK)
        approach = smooth((frames / APPROACH_END).clamp(0, 1))
        carry = smooth(((frames - CARRY_START) / (CARRY_END - CARRY_START)).clamp(0, 1))
        self.register_buffer("xy_weights", torch.stack((1 - approach, approach - carry, carry), dim=-1))
        self.register_buffer("home_xy", (torch.tensor(HOME[:2], dtype=torch.float32) - self.action_center[:2])
                             / self.action_scale[:2])
        self.register_buffer("chunk_frames", torch.arange(CHUNK))

    def encode_image(self, images):
        """把 RGB 分成 5×5 个空间 token，保留画面位置。"""
        pixels = images.permute(0, 3, 1, 2).float() / 255.
        spatial = self.vision(pixels)
        return self.pool(spatial).flatten(2).transpose(1, 2) + self.image_positions, self.spatial_map(spatial)

    def encode_language(self, text):
        """两条分支都使用同一语言开关。消融组收不到颜色或区域索引。"""
        if not self.use_language:
            return self.language_types.new_zeros((len(text), 2, HIDDEN))
        return torch.stack((self.color_token(text[:, 0]), self.zone_token(text[:, 1])), dim=1)

    def grounding(self, spatial, language):
        """用空间特征和颜色定位物体，用区域词预测固定区域中心。"""
        grasp_xy = self.grasp_head(torch.cat((spatial, language[:, 0]), dim=-1))
        place_xy = self.place_head(language[:, 1])
        return torch.stack((grasp_xy, place_xy), dim=1)

    def anchor_path(self, anchors, progress):
        """按每个未来步的阶段，在起点、抓点、放点之间构造 XY 参考。"""
        frame = (progress * HORIZON).round().long().clamp(0, HORIZON - 1)
        weights = self.xy_weights[frame[:, None] + self.chunk_frames]
        points = torch.cat((self.home_xy.expand(len(anchors), 1, -1), anchors), dim=1)
        return weights @ points

    def encode_state(self, state):
        phase = state[:, -1:] * self.frequencies
        return self.state_token(torch.cat((state, phase.sin(), phase.cos()), dim=-1)).unsqueeze(1)

    def posterior(self, state, actions, valid):
        """读示范动作块，输出对角高斯的均值和对数方差。"""
        summary = self.posterior_query.expand(len(state), -1, -1)
        tokens = torch.cat((summary, state, self.action_token(actions)), dim=1) + self.posterior_positions
        mask = torch.cat((torch.zeros_like(valid[:, :2]), ~valid), dim=1)
        features = self.posterior_encoder(tokens, src_key_padding_mask=mask)[:, 0]
        mean, logvar = self.posterior_stats(features).chunk(2, dim=-1)
        return mean, logvar.clamp(-10, 6)

    def decode(self, vision, state, language, latent, xy_reference):
        """融合图像、语言、关节状态和潜变量，用有顺序的查询输出动作。"""
        memory = self.memory_encoder(torch.cat((vision, language + self.language_types,
                                                state, self.latent_token(latent).unsqueeze(1)), dim=1))
        queries = self.queries.expand(len(state), -1, -1)
        values = self.head(self.decoder(queries, memory))
        residual_xy = values[..., :2].tanh() * (XY_RESIDUAL_METERS / self.action_scale[:2])
        return torch.cat((xy_reference + residual_xy, values[..., 2:]), dim=-1)

    def forward(self, images, state, text, actions, valid, anchor_labels):
        state_token = self.encode_state(state)
        normalized = (actions - self.action_center) / self.action_scale
        mean, logvar = self.posterior(state_token, normalized, valid)
        sample = mean + (0.5 * logvar).exp() * torch.randn_like(mean)
        prior_mask = torch.rand((len(state), 1), device=state.device) < .3
        latent = sample.masked_fill(prior_mask, 0.)
        vision, spatial = self.encode_image(images)
        language = self.encode_language(text)
        anchors = self.grounding(spatial, language)
        labels = (anchor_labels - self.action_center[:2]) / self.action_scale[:2]
        xy_reference = self.anchor_path(anchors.detach(), state[:, -1])
        predicted = self.decode(vision, state_token, language, latent, xy_reference)
        reconstruction = ((predicted - normalized).abs().mean(dim=-1) * valid).sum() / valid.sum()
        kl = (-0.5 * (1 + logvar - mean.square() - logvar.exp())).mean()
        grounding = (anchors - labels).abs().mean()
        return reconstruction, kl, grounding

    def plan(self, vision, state, text):
        """推理用标准正态的均值 z=0，将归一化动作还原到米。"""
        tokens, spatial = vision
        language = self.encode_language(text)
        anchors = self.grounding(spatial, language)
        latent = state.new_zeros((len(state), LATENT_SIZE))
        normalized = self.decode(tokens, self.encode_state(state), language, latent,
                                 self.anchor_path(anchors, state[:, -1]))
        return normalized.clamp(-1, 1) * self.action_scale + self.action_center
