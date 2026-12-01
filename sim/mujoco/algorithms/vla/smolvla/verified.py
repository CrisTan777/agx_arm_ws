"""从文本和 RGB-D 执行可检查的 MuJoCo 抓放动作。"""

import re

import numpy as np

from sim.mujoco.robots.piper_x import OPEN_WIDTH
from sim.mujoco.tasks.pick_place.environment import smooth
from sim.mujoco.tasks.pick_place.instruction import CAMERA, COLORS, DESTINATIONS, GOALS, HOME, HORIZON, PHASES
from sim.mujoco.tasks.pick_place.lift import GRASP_HEIGHT

from ..grasp.perception import estimate, sense


CLAUSE = re.compile(r"(?:请)?(?:把|将)?(?:抓起|夹起|抓取)?([红蓝])(?:色)?(?:方块|积木|块)(?:并)?(?:放到|放入|放在|移到|移动到)([左右])(?:边|侧)?(?:放置)?区(?:域)?")
HIGH = .150
CLOSED = .016
GRASP_DEPTH_OFFSET = .0055
GRASP_X_OFFSET = .006
RELEASE_CLEARANCE = .016
BLOCK_HEIGHT = .040
POSE_TOLERANCE = .023
MAX_ATTEMPTS = 3
JAW_CLEARANCE = .068
PLACEMENT_OFFSET = .016


def parse_task(text):
    """将支持的中文抓放句转换成有序的颜色和放置区索引。"""
    compact = "".join(text.split()).rstrip("。.!！")
    clauses = re.split(r"[,，;；]?(?:然后|接着|再)|[,，;；]", compact.removeprefix("先"))
    matches = [CLAUSE.fullmatch(clause) for clause in clauses]
    if not 1 <= len(matches) <= 2 or not all(matches):
        raise ValueError(f"需要一条或两条红蓝方块的左／右区抓放指令，收到 {text!r}")
    steps = tuple((COLORS.index(match[1]), DESTINATIONS.index(match[2])) for match in matches)
    if len(steps) == 2 and steps[0][0] != steps[1][0] and steps[0][1] == steps[1][1]:
        raise ValueError("两件物体须放入不同放置区")
    return steps


def bilateral_contact(env):
    """检查两边指垫是否接触同一个可动刚体。"""
    model = env.model
    groups = []
    for jaw in env.jaws:
        touches = set()
        for contact in env.data.contact:
            if contact.geom1 in jaw:
                fingertip, other = contact.geom1, contact.geom2
            elif contact.geom2 in jaw:
                fingertip, other = contact.geom2, contact.geom1
            else:
                continue
            root = model.body_rootid[model.geom_bodyid[other]]
            fingertip_root = model.body_rootid[model.geom_bodyid[fingertip]]
            if root and root != fingertip_root:
                touches.add(int(root))
        groups.append(touches)
    return bool(set.intersection(*groups))


def move(env, target, min_frames, capture):
    """平滑下发目标，并按平移距离增加长行程的时间预算。"""
    start = env.request.copy()
    target = np.asarray(target)
    frames = max(min_frames, int(np.ceil(np.linalg.norm(target[:3] - start[:3]) / .012)))
    for blend in smooth(np.arange(1, frames + 1) / frames):
        env.act(start + blend * (target - start))
        if capture is not None:
            capture(env)


def locate(env, renderer, color):
    """返回由当前画面估算的物块中心、顶面和宽度。"""
    _, features = estimate(sense(env, renderer, CAMERA), color)
    return features[:2], float(features[2]), float(features[3])


def home(env, capture):
    move(env, (*env.request[:2], HIGH, env.request[3]), 9, capture)
    move(env, (*HOME[:3], OPEN_WIDTH), 9, capture)


def placement_point(goal, other):
    """邻近物体挡住夹爪张开空间时，沿夹爪开合方向偏移区内落点。"""
    if other is None or abs(goal[0] - other[0]) >= .055 or abs(goal[1] - other[1]) >= JAW_CLEARANCE:
        return goal
    direction = 1. if goal[1] >= other[1] else -1.
    return goal + (0., direction * PLACEMENT_OFFSET)


def transfer(env, renderer, color, goal, propose, capture):
    """完成一段有接触与放置检查的抓放，失败时重新观测。"""
    attempts = []
    for attempt in range(MAX_ATTEMPTS):
        home(env, capture)
        observation = sense(env, renderer, CAMERA)
        try:
            _, features = estimate(observation, color)
        except ValueError:
            attempts.append({"result": "target_not_visible", "retry": attempt > 0})
            continue
        source, height, span = features[:2], float(features[2]), float(features[3])
        try:
            _, neighbor = estimate(observation, 1 - color)
        except ValueError:
            neighbor = None
        placement = placement_point(goal, neighbor)
        grasp = GRASP_HEIGHT - GRASP_DEPTH_OFFSET + (height - BLOCK_HEIGHT) / 2 + (0., .002, -.002)[attempt]
        grasp_xy = source + (GRASP_X_OFFSET, 0.)
        gap = min(CLOSED, span * .4)
        proposal = None
        if attempt == 0 and propose is not None:
            proposal = propose(env)
        use_proposal = proposal is not None and abs(proposal[0] - grasp) <= .0015 and gap <= proposal[1] <= gap + .001
        if use_proposal:
            grasp, gap = proposal
        release = grasp + RELEASE_CLEARANCE
        record = {"rgbd_xy_m": source.tolist(), "top_m": height, "grasp_xy_m": grasp_xy.tolist(), "grasp_z_m": grasp,
                  "gripper_m": gap, "proposal_z_and_gripper_m": proposal, "used_proposal": use_proposal,
                  "goal_xy_m": goal.tolist(), "release_xy_m": placement.tolist(), "retry": attempt > 0}
        attempts.append(record)
        move(env, (*grasp_xy, HIGH, OPEN_WIDTH), 9, capture)
        move(env, (*grasp_xy, grasp, OPEN_WIDTH), 12, capture)
        move(env, (*grasp_xy, grasp, gap), 12, capture)
        move(env, (*grasp_xy, grasp, gap), 3, capture)
        if not bilateral_contact(env) or env.state()[-1] < span * .75:
            record["result"] = "no_bilateral_contact"
            move(env, (*grasp_xy, grasp, OPEN_WIDTH), 9, capture)
            continue
        move(env, (*grasp_xy, HIGH, gap), 20, capture)
        if not bilateral_contact(env) or env.data.site_xpos[env.tcp, 2] < HIGH - .010:
            record["result"] = "lost_during_lift"
            continue
        move(env, (*placement, HIGH, gap), 26, capture)
        if not bilateral_contact(env):
            record["result"] = "lost_during_carry"
            continue
        move(env, (*placement, release, gap), 24, capture)
        move(env, (*placement, release, gap), 4, capture)
        if not bilateral_contact(env):
            record["result"] = "lost_during_lower"
            continue
        move(env, (*placement, release, OPEN_WIDTH), 8, capture)
        home(env, capture)
        try:
            observed, top, _ = locate(env, renderer, color)
            placed = (np.linalg.norm(observed - goal) <= POSE_TOLERANCE and abs(top - height) < .008
                      and not bilateral_contact(env))
        except ValueError:
            placed = False
        record["result"] = "placed" if placed else "placement_unconfirmed"
        if placed:
            return attempts
    return attempts


def execute_step(env, renderer, color, side, propose, capture):
    """将指令给出的颜色和放置区转换为一段抓放。"""
    proposal = None if propose is None else lambda current: propose(current, color, side)
    return transfer(env, renderer, color, GOALS[side], proposal, capture)


class SmolGraspProposal:
    """用已训练的动作块给出首轮闭爪候选高度与开口。"""

    def __init__(self, path, device, seed):
        import torch

        from .policy import BASE_REVISION, VLM_REVISION, load_policy

        self.torch = torch
        self.device = torch.device(device)
        self.generator = torch.Generator(device=self.device).manual_seed(seed)
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        settings = checkpoint["settings"]
        if (settings["base_revision"], settings["vlm_revision"]) != (BASE_REVISION, VLM_REVISION):
            raise ValueError("动作候选权重与固定的 SmolVLA 版本不匹配")
        self.stats = {name: value.to(self.device) for name, value in checkpoint["stats"].items()}
        self.policy, self.prompts = load_policy(self.device, settings["chunk"], settings["image_size"], settings["flow_steps"])
        trained = {name for name, value in self.policy.named_parameters() if value.requires_grad}
        if trained != set(checkpoint["weights"]):
            raise ValueError("动作候选权重与 SmolVLA 的可训练参数不匹配")
        self.policy.load_state_dict(checkpoint["weights"], strict=False)
        self.policy.eval()
        self.close_frame = sum(length for _, length in PHASES[:3]) - 1

    def __call__(self, image, state, color, side):
        from .policy import autocast, make_batch

        torch = self.torch
        state = state.copy()
        state[-1] = self.close_frame / HORIZON
        command = torch.tensor([color * len(DESTINATIONS) + side], device=self.device)
        config = self.policy.config
        with torch.inference_mode(), autocast(self.device):
            batch = make_batch(torch.as_tensor(image[None], device=self.device),
                               torch.as_tensor(state[None], device=self.device), command, self.prompts, self.stats, True)
            noise = torch.randn((1, config.chunk_size, config.max_action_dim), device=self.device, generator=self.generator)
            actions = self.policy.predict_action_chunk(batch, noise=noise).float()
            result = actions[0, 0, 2:] * self.stats["action_scale"][2:] + self.stats["action_mean"][2:]
        return result.tolist() if torch.isfinite(result).all() else None


def proposal_from_camera(model, renderer):
    if model is None:
        return None

    def propose(env, color, side):
        renderer.update_scene(env.data, camera=CAMERA)
        return model(renderer.render().copy(), env.observation(), color, side)

    return propose
