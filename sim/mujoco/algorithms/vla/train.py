"""对四条指令做行为克隆，按验证集 z=0 的动作误差选择权重。"""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from sim.mujoco.tasks.pick_place.instruction import COMMANDS, HORIZON, IMAGE_SIDE, encode_instruction

from .collect import DEFAULT_RUN
from .model import ACTION_SIZE, ANCHOR_FRAMES, ARCHITECTURE, CHUNK, STATE_SIZE, XY_RESIDUAL_METERS, LanguageACT


class Demonstrations:
    def __init__(self, path, device):
        with np.load(path, allow_pickle=False) as archive:
            images, states, actions = (archive[key] for key in ("images", "states", "actions"))
        self.layouts = len(images)
        leading = (self.layouts, len(COMMANDS), HORIZON)
        if (images.shape != (self.layouts, IMAGE_SIDE, IMAGE_SIDE, 3) or states.shape != (*leading, STATE_SIZE)
                or actions.shape != (*leading, ACTION_SIZE)):
            raise ValueError(f"Incompatible demonstrations in {path}")
        self.images = torch.as_tensor(images, device=device)
        self.states = torch.as_tensor(states, device=device)
        self.actions = torch.as_tensor(actions, device=device)
        self.anchors = self.actions[:, :, ANCHOR_FRAMES, :2]
        self.instructions = torch.tensor([encode_instruction(text) for text in COMMANDS], device=device)
        self.window = torch.arange(CHUNK, device=device)

    def batch(self, layout, command, frame):
        """采样从当前帧开始的专家动作，屏蔽超过回合末尾的标签。"""
        future = frame[:, None] + self.window
        actions = self.actions[layout[:, None], command[:, None], future.clamp(max=HORIZON - 1)]
        return (self.images[layout], self.states[layout, command, frame], self.instructions[command],
                actions, future < HORIZON, self.anchors[layout, command])

    def random_batch(self, size, generator):
        device = self.states.device
        indices = [torch.randint(limit, (size,), device=device, generator=generator)
                   for limit in (self.layouts, len(COMMANDS), HORIZON)]
        return self.batch(*indices)


@torch.inference_mode()
def validate(model, data, batch_size):
    layout, command, frame = torch.cartesian_prod(torch.arange(data.layouts, device=data.states.device),
                                                torch.arange(len(COMMANDS), device=data.states.device),
                                                torch.arange(0, HORIZON, 3, device=data.states.device)).T
    error = count = 0.
    model.eval()
    for indices in zip(*(column.split(batch_size) for column in (layout, command, frame)), strict=True):
        images, state, text, actions, valid, _ = data.batch(*indices)
        prediction = model.plan(model.encode_image(images), state, text)
        distance = ((prediction - actions) / model.action_scale).abs().mean(dim=-1)
        error += float((distance * valid).sum())
        count += int(valid.sum())
    errors = []
    for images, labels in zip(data.images.split(batch_size), data.anchors.split(batch_size), strict=True):
        _, spatial = model.encode_image(images)
        features = spatial.repeat_interleave(len(COMMANDS), dim=0)
        text = data.instructions.repeat(len(images), 1)
        anchors = model.grounding(features, model.encode_language(text))
        meters = anchors * model.action_scale[:2] + model.action_center[:2]
        errors.append((meters - labels.flatten(0, 1)).norm(dim=-1))
    grasp_mm, place_mm = (1000 * torch.cat(errors).mean(dim=0)).tolist()
    model.train()
    return {"validation_l1": error / count, "grasp_xy_mean_mm": grasp_mm, "place_xy_mean_mm": place_mm}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--seed", type=int, default=35411)
    parser.add_argument("--updates", type=int, default=5000)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--evaluate-every", type=int, default=500)
    parser.add_argument("--state-dropout", type=float, default=0.75)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--no-language", action="store_true")
    args = parser.parse_args()
    if args.seed < 0 or min(args.updates, args.batch, args.evaluate_every) < 1 or not 0 <= args.state_dropout <= 1:
        parser.error("use positive training settings, a nonnegative seed, and state dropout in [0, 1]")

    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    generator = torch.Generator(device=device).manual_seed(args.seed + 1)
    data_root = args.run / "dataset"
    manifest_bytes = (data_root / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    if manifest["commands"] != list(COMMANDS) or manifest["horizon"] != HORIZON:
        raise ValueError("Dataset command mapping or horizon does not match the task")
    train_data = Demonstrations(data_root / "train.npz", device)
    validation = Demonstrations(data_root / "validation.npz", device)
    model = LanguageACT(use_language=not args.no_language).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.updates, eta_min=4e-5)
    name = "no_language" if args.no_language else "language"
    destination = args.run / name
    if destination.exists():
        parser.error(f"output already exists: {destination}")
    config = {"seed": args.seed, "updates": args.updates, "batch": args.batch, "chunk": CHUNK,
              "architecture": ARCHITECTURE, "kl_weight": .12, "grounding_weight": 1.,
              "xy_residual_meters": XY_RESIDUAL_METERS, "state_dropout": args.state_dropout,
              "use_language": not args.no_language, "device": str(device),
              "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(), "torch": str(torch.__version__)}
    best = float("inf")
    with TemporaryDirectory(dir=args.run, prefix=f".{name}-") as stage:
        output = Path(stage)
        with (output / "metrics.jsonl").open("w", encoding="utf-8", buffering=1) as log:
            for update in range(1, args.updates + 1):
                images, state, text, actions, valid, anchors = train_data.random_batch(args.batch, generator)
                missing = torch.rand((len(state), 1), device=device, generator=generator) < args.state_dropout
                state = torch.cat((state[:, :-1].masked_fill(missing, 0.), state[:, -1:]), dim=-1)
                reconstruction, kl, grounding = model(images, state, text, actions, valid, anchors)
                loss = reconstruction + config["kl_weight"] * kl + config["grounding_weight"] * grounding
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                optimizer.step()
                schedule.step()
                if update % args.evaluate_every == 0 or update == args.updates:
                    validation_metrics = validate(model, validation, args.batch)
                    score = validation_metrics["validation_l1"]
                    if score < best:
                        best = score
                        torch.save({"config": config, "state": model.state_dict(), "update": update,
                                    **validation_metrics}, output / "best.pt")
                    metrics = {"update": update, "reconstruction": float(reconstruction.detach()),
                               "kl": float(kl.detach()), "grounding": float(grounding.detach()),
                               **validation_metrics, "best_validation_l1": best}
                    log.write(json.dumps(metrics) + "\n")
                    print(f"{name} update={update} validation_l1={score:.5f} "
                          f"grasp={validation_metrics['grasp_xy_mean_mm']:.2f} mm "
                          f"place={validation_metrics['place_xy_mean_mm']:.2f} mm", flush=True)
        (output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
        output.rename(destination)


if __name__ == "__main__":
    main()
