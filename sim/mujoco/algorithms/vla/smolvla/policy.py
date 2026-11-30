"""将四维 TCP 指令、开局 RGB 和自然语言接入 LeRobot 的动作专家。"""

from pathlib import Path

from huggingface_hub import snapshot_download
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from transformers import AutoTokenizer
import torch

from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.utils.constants import ACTION, OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS, OBS_STATE

from sim.mujoco.tasks.pick_place.instruction import IMAGE_SIDE

from .data import ACTION_FIELDS, CAMERA_KEY, PROMPTS, STATE_FIELDS


BASE_REPO = "lerobot/smolvla_base"
BASE_REVISION = "5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6"
VLM_REPO = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
VLM_REVISION = "4cde9d208e19519c36917aa170fffc7e381aa0ad"


def model_files():
    base = snapshot_download(BASE_REPO, revision=BASE_REVISION, allow_patterns=["config.json", "model.safetensors"])
    vlm = snapshot_download(VLM_REPO, revision=VLM_REVISION, allow_patterns=["*.json", "*.jinja", "*.txt"])
    return Path(base), Path(vlm)


def load_policy(device, chunk, image_size, flow_steps):
    base, vlm = model_files()
    config = PreTrainedConfig.from_pretrained(base)
    if not isinstance(config, SmolVLAConfig):
        raise ValueError(f"Expected a SmolVLA config in {base}")
    config.device = str(device)
    # 完整的预训练策略已包含 VLM 权重，VLM 仓库仅用于结构和分词器。
    config.load_vlm_weights = False
    config.vlm_model_name = str(vlm)
    config.input_features = {CAMERA_KEY: PolicyFeature(FeatureType.VISUAL, (3, IMAGE_SIDE, IMAGE_SIDE)),
                             OBS_STATE: PolicyFeature(FeatureType.STATE, (len(STATE_FIELDS),))}
    config.output_features = {ACTION: PolicyFeature(FeatureType.ACTION, (len(ACTION_FIELDS),))}
    config.chunk_size = config.n_action_steps = chunk
    config.resize_imgs_with_padding = (image_size, image_size)
    config.num_steps = flow_steps
    policy = SmolVLAPolicy.from_pretrained(base, config=config, strict=True)
    tokenizer = AutoTokenizer.from_pretrained(vlm)
    prompts = tokenizer([prompt + "\n" for prompt in PROMPTS], padding="max_length", max_length=config.tokenizer_max_length,
                        truncation=True, return_tensors="pt").to(device)
    return policy, prompts


def make_batch(images, states, commands, prompts, stats, progress_only=False):
    normalized = (states - stats["state_mean"]) / stats["state_scale"]
    if progress_only:
        # 把关节和开口置为训练均值，保留计时维度以定位轨迹阶段。
        normalized[..., :-1] = 0
    return {CAMERA_KEY: images.permute(0, 3, 1, 2).float() / 255,
            OBS_STATE: normalized,
            OBS_LANGUAGE_TOKENS: prompts["input_ids"][commands],
            OBS_LANGUAGE_ATTENTION_MASK: prompts["attention_mask"][commands].bool()}


def autocast(device):
    return torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda" and torch.cuda.is_bf16_supported())
