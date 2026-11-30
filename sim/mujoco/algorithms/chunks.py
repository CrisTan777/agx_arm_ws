"""两种教学策略共用的观测维度、动作形状和模型工厂。"""

from sim.mujoco.tasks.pick_place.environment import ARM_NAMES, STAGES
from sim.mujoco.tasks.pick_place.vision import VISUAL_DIM

from .diffusion.policy import DiffusionPolicy
from .mlp.policy import MLPPolicy


ACTION_DIM = len(ARM_NAMES)
OBSERVATION_DIM = ACTION_DIM + VISUAL_DIM
CHUNK = 20
REPLAN = 5
START_FRAME = STAGES[0][1]
DDIM_STEPS = 12
POLICIES = {"mlp": MLPPolicy, "diffusion": DiffusionPolicy}


def make_policy(method):
    return POLICIES[method](OBSERVATION_DIM, CHUNK, ACTION_DIM)
