# 让脚本专家、固定回放和 ACT 在相同方块起点完成抓放，输出试次记录与回放。
import argparse
import json
import os
from collections import deque

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
import torch

from sim.mujoco.datasets.schema import IMAGE_KEY, STATE_KEY, VISUAL_KEY
from sim.mujoco.paths import DEFAULT_PICK_PLACE_RUN as RUN
from sim.mujoco.robots.piper_x import build_scene
from sim.mujoco.tasks.pick_place.environment import HORIZON, IMAGE_SIZE, PickPlace, expert_plan, frames_for
from sim.mujoco.tasks.pick_place.rollout import rollout
from sim.mujoco.tasks.pick_place.sampling import TEST_BOX, TRAIN_BOX
from sim.mujoco.tasks.pick_place.vision import block_features, visual_observation

from .train import REPLAN, make_policy, normalize_image


EVAL_SEED = 4591


class ClosedLoop:
    def __init__(self, checkpoint, device, replan):
        saved = torch.load(checkpoint, map_location=device, weights_only=True)
        self.keypoints = saved.get("variant") in {"keypoints", "residual"}
        self.policy = make_policy(device, self.keypoints)
        self.policy.load_state_dict(saved["model"])
        self.policy.eval()
        self.stats = saved["stats"]
        self.device = device
        self.step = saved["step"]
        self.start_frame = saved.get("start_frame", 0)
        self.replan = replan
        self.queue = deque()
        self.initial_features = None

    def reset(self):
        self.queue.clear()
        self.initial_features = None

    @torch.inference_mode()
    def __call__(self, frame, env, renderer):
        # 按检查点定义完成复位静置，然后进入策略控制阶段。
        if frame < self.start_frame:
            return env.ready
        if not self.queue:
            # 队列空时才重新观测。训练和评估共用图像预处理及检查点中的标准化参数。
            state = torch.as_tensor(env.state()[None], device=self.device)
            rgb = frames_for(env, renderer, "wrist_rgb")
            batch = {STATE_KEY: (state - self.stats["state_mean"]) / self.stats["state_std"]}
            if self.keypoints:
                current = block_features(rgb)
                if self.initial_features is None:
                    self.initial_features = current
                features = visual_observation(self.initial_features, current, frame)
                batch[VISUAL_KEY] = torch.as_tensor(features[None], device=self.device)
            else:
                batch[IMAGE_KEY] = normalize_image(torch.as_tensor(rgb[None], device=self.device))
            # 预测完整动作块，取前 replan 帧反标准化后逐帧执行。余下的预测舍弃。
            chunk = self.policy.predict_action_chunk(batch)[0, :self.replan]
            action_mean, action_std = self.stats["action_mean"], self.stats["action_std"]
            if action_mean.ndim == 2:
                action_frames = torch.arange(frame, frame + len(chunk), device=self.device).clamp_max(HORIZON - 1)
                action_mean, action_std = action_mean[action_frames], action_std[action_frames]
            commands = (chunk * action_std + action_mean).cpu().numpy()
            self.queue.extend(commands)
        return self.queue.popleft()


def main():
    parser = argparse.ArgumentParser(description="Evaluate ACT and fixed replay on matched simulated starts.")
    parser.add_argument("--count", type=int, default=10, help="Episode count per spatial split")
    parser.add_argument("--checkpoint", default="act_best.pt")
    parser.add_argument("--output", default="evaluation")
    parser.add_argument("--replan", type=int, default=REPLAN, choices=range(1, 21), metavar="[1-20]")
    parser.add_argument("--seed", type=int, default=EVAL_SEED)
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    agent = ClosedLoop(RUN / args.checkpoint, device, args.replan)
    output = RUN / args.output
    output.mkdir(parents=True, exist_ok=True)
    env = PickPlace(build_scene())
    env.reset((0.44, 0))
    replay, _ = expert_plan(env)
    rng = np.random.default_rng(args.seed)
    # 每组先抽一份测试起点。同一试次把同一个 xy 传给三种方法。
    starts = {"in_distribution": rng.uniform(*TRAIN_BOX, size=(args.count, 2)),
              "held_out_x": rng.uniform(*TEST_BOX, size=(args.count, 2))}
    trials, examples = [], {}
    with mujoco.Renderer(env.model, height=IMAGE_SIZE[0], width=IMAGE_SIZE[1]) as renderer:
        for split, positions in starts.items():
            for index, xy in enumerate(positions):
                for method in ("expert", "replay", "act"):
                    result = rollout(env, renderer, replay if method == "replay" else agent, method, xy)
                    trials.append({"split": split, "trial": index, "method": method, "start_xy_m": xy.tolist(), **result})
                print(f"{split} {index + 1}/{args.count}: "
                      + ", ".join(f"{trial['method']}={trial['success']}" for trial in trials[-3:]), flush=True)
        if not args.no_video:
            # 优先选 ACT 成功的一个留出试次作为三方法同场对照，另存可用的失败样例。
            held_out = [trial for trial in trials if trial["split"] == "held_out_x" and trial["method"] == "act"]
            act_choice = next((trial for trial in held_out if trial["success"]), held_out[0])
            examples = {"expert": ("expert", act_choice), "replay": ("replay", act_choice), "act": ("act", act_choice)}
            failure = next((trial for trial in held_out if not trial["success"] and trial is not act_choice), None)
            if failure:
                examples["act_failure"] = ("act", failure)
            success = next((trial for trial in trials if trial["method"] == "act" and trial["success"]), None)
            if not act_choice["success"] and success:
                examples["act_success"] = ("act", success)
            for label, (method, trial) in examples.items():
                result = rollout(env, renderer, replay if method == "replay" else agent, method,
                                 trial["start_xy_m"], output / f"{label}.mp4")
                examples[label] = {"file": f"{label}.mp4", "start_xy_m": trial["start_xy_m"], **result}
    summary = {}
    for split in starts:
        summary[split] = {}
        for method in ("expert", "replay", "act"):
            group = [trial for trial in trials if trial["method"] == method and trial["split"] == split]
            summary[split][method] = {"trials": len(group), "lifted": sum(item["lifted"] for item in group),
                                      "success": sum(item["success"] for item in group)}
    result = {"checkpoint": args.checkpoint, "step": agent.step, "seed": args.seed,
              "replan_steps": args.replan, "reset_settle_frames": agent.start_frame, "summary": summary,
              "videos": examples, "trials": trials}
    (output / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
