"""训练腕部关键点 CNN，按验证试次选取模型和可见性阈值。"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .collect import DEFAULT_RUN
from .model import KeypointCNN, decode, loss_for, rgb_tensor


PIXEL_TOLERANCE = 6.0


def read_split(path):
    with np.load(path, allow_pickle=False) as data:
        images = data["rgb"]
        cases = images.reshape(-1, *images.shape[2:])
        return cases, data["uv"].reshape(-1, 2), data["visible"].ravel(), data["area"].ravel()


@torch.inference_mode()
def predict(model, rgb, device, batch_size):
    model.eval()
    predictions = [decode(model(rgb_tensor(rgb[first:first + batch_size], device)))
                   for first in range(0, len(rgb), batch_size)]
    return [torch.cat(values).cpu().numpy() for values in zip(*predictions, strict=True)]


def metrics(prediction, split, threshold):
    uv, confidence, area = prediction
    _, target, visible, target_area = split
    error = np.linalg.norm(uv - target, axis=1)
    accepted = confidence >= threshold
    positive = int(visible.sum())
    negative = int((~visible).sum())
    hits = int(np.count_nonzero(accepted & visible & (error <= PIXEL_TOLERANCE)))
    false_visible = int(np.count_nonzero(accepted & ~visible))
    return {"images": len(uv), "visible": positive, "not_visible": negative, "located_within_6px": hits,
            "false_visible": false_visible,
            "score": 0.5 * (hits / max(positive, 1) + 1 - false_visible / max(negative, 1)),
            "p50_px": float(np.median(error[visible])) if positive else None,
            "p90_px": float(np.quantile(error[visible], 0.9)) if positive else None,
            "area_mae": float(np.mean(np.abs(area[visible] - target_area[visible]))) if positive else None}


def choose_threshold(prediction, split):
    options = [(round(float(threshold), 2), metrics(prediction, split, threshold))
               for threshold in np.linspace(0.25, 0.95, 15)]
    return max(options, key=lambda item: (item[1]["score"], item[0]))


def train(args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    generator = np.random.default_rng(args.seed)
    device = torch.device(args.device)
    dataset = args.run / "dataset"
    training, validation = (read_split(dataset / f"{split}.npz") for split in ("train", "validation"))
    output = args.run / "model"
    output.mkdir(parents=True, exist_ok=False)
    model = KeypointCNN().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=0.0002)
    rgb, uv, visible, area = training
    config = {"epochs": args.epochs, "seed": args.seed, "batch": args.batch_size, "device": str(device),
              "manifest": json.loads((dataset / "manifest.json").read_text()),
              "parameters": sum(value.numel() for value in model.parameters())}
    (output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    best_score = (-1.0, -float("inf"))
    with (output / "train.jsonl").open("w", encoding="utf-8", buffering=1) as log:
        for epoch in range(1, args.epochs + 1):
            model.train()
            losses = []
            order = generator.permutation(len(rgb))
            for first in range(0, len(order), args.batch_size):
                indices = order[first:first + args.batch_size]
                images = rgb_tensor(rgb[indices], device)
                channel_gain = torch.empty((len(images), 3, 1, 1), device=device).uniform_(0.90, 1.10)
                images = (images * channel_gain).clamp_(0, 1)
                targets = [torch.as_tensor(values[indices], dtype=torch.float32, device=device)
                           for values in (uv, visible, area)]
                loss = loss_for(model(images), *targets)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                losses.append(loss.detach())
            scheduler.step()
            prediction = predict(model, validation[0], device, args.batch_size)
            threshold, validation_metrics = choose_threshold(prediction, validation)
            row = {"epoch": epoch, "loss": torch.stack(losses).mean().item(), "threshold": threshold,
                   "validation": validation_metrics}
            score = (validation_metrics["score"], -(validation_metrics["p90_px"] or 0.0))
            if score > best_score:
                best_score = score
                torch.save({"state": model.state_dict(), "threshold": threshold, "epoch": epoch,
                            "config": config}, output / "best.pt")
            log.write(json.dumps(row) + "\n")
            print(json.dumps(row), flush=True)
    saved = torch.load(output / "best.pt", weights_only=True, map_location=device)
    model.load_state_dict(saved["state"])
    test = read_split(dataset / "test.npz")
    offline = {"epoch": saved["epoch"], "threshold": saved["threshold"],
               "test": metrics(predict(model, test[0], device, args.batch_size), test, saved["threshold"])}
    (output / "offline.json").write_text(json.dumps(offline, indent=2), encoding="utf-8")
    print(json.dumps(offline), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=96)
    parser.add_argument("--seed", type=int, default=1064)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("epochs and batch size must be positive")
    train(args)


if __name__ == "__main__":
    main()
