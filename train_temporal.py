"""Fine-tune a YOLO11 detector on matching three-frame windows or controls."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter

import cv2
import torch
from torch.utils.data import DataLoader, Subset

from temporal_data import MOTClips, collate_clips
from temporal_model import TemporalYOLO
from motion_metrics import MotionMetrics, decode_motion
from transform_data import DEFAULT_OUTPUT
from ultralytics.models.yolo.detect.val import DetectionValidator


def freeze_for_motion(model, checkpoint=None):
    """Keep the newly constructed motion head and restore only the fixed feature path."""
    if checkpoint is not None:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        fixed = {k: v for k, v in state.items() if not k.startswith("motion.")}
        # Strict loading catches missing fusion weights and incompatible detectors.
        fresh = {k: v for k, v in model.state_dict().items() if k.startswith("motion.")}
        model.load_state_dict({**fixed, **fresh}, strict=True)
    model.detector.requires_grad_(False)
    model.fusion.requires_grad_(False)
    model.eval()


class MotionStopper:
    """Select the lowest validation center error and count consecutive misses."""

    def __init__(self, patience):
        self.patience = patience
        self.best = math.inf
        self.best_epoch = 0
        self.misses = 0

    def update(self, epoch, error):
        if error is None or not math.isfinite(error):
            if self.patience:
                raise ValueError("Motion early stopping requires a finite error on matched validation targets")
            return False
        if error < self.best:
            self.best, self.best_epoch, self.misses = error, epoch, 0
            return True
        self.misses += 1
        return False

    @property
    def stopped(self):
        return self.patience > 0 and self.misses >= self.patience


def loader(args, split):
    clips = MOTClips(args.root, split, args.imgsz, args.horizon, args.interval, args.match_interval)
    if args.limit and args.limit < len(clips):
        # Even spacing keeps all scenes represented in short smoke tests.
        clips = Subset(clips, [i * len(clips) // args.limit for i in range(args.limit)])
    return DataLoader(clips, batch_size=args.batch, shuffle=split == "train", num_workers=args.workers,
                      collate_fn=collate_clips, persistent_workers=args.workers > 0,
                      generator=torch.Generator().manual_seed(args.seed))


def prepare(batch, device):
    for key in ("bboxes", "cls", "batch_idx", "future_bboxes", "future_mask"):
        batch[key] = batch[key].to(device)
    frames = batch["img"].to(device).float() / 255
    batch["img"] = frames[:, -1]  # Validator and labels refer to current frame only.
    return frames


@torch.inference_mode()
def validate(model, batches, args, mode):
    model.eval()
    validator = DetectionValidator(save_dir=args.output, args={"plots": False, "imgsz": args.imgsz})
    validator.data = {}
    validator.device = torch.device(args.device)
    validator.init_metrics(model.detector)
    export = args.output / f"{mode}_matches.csv" if args.evaluate else None
    motion = MotionMetrics(flow=args.flow_reference, export=export) if model.motion is not None else None
    for batch in batches:
        clips = batch["img"] if args.flow_reference else None
        frames = prepare(batch, args.device)
        predictions = model(frames, mode)
        if motion is not None:
            detections = decode_motion(predictions, args.imgsz, validator.args.conf,
                                       validator.args.iou, validator.args.max_det)
            motion.update(detections, batch, clips)
        else:
            detections = validator.postprocess(predictions)
        validator.update_metrics(detections, batch)
    stats = validator.get_stats()
    if motion is not None:
        stats.update(motion.results())
    return stats


def evaluate_order(model, batches, args):
    """Compare input order while keeping all learned weights fixed."""
    state = torch.load(args.evaluate, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    with (args.output / "comparison.csv").open("w", newline="", encoding="utf-8") as f:
        writer = None
        for mode in args.eval_modes:
            row = {"mode": mode, **validate(model, batches, args, mode)}
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=row.keys())
                writer.writeheader()
            writer.writerow(row)
            print(row, flush=True)


def restore_eval_settings(args):
    """Use the training time grid when loading a motion model for order tests."""
    if args.evaluate is None:
        return
    path = args.evaluate.with_name("args.json")
    if not path.exists():
        return
    saved = json.loads(path.read_text(encoding="utf-8"))
    args.motion = saved.get("motion", False)
    for key in ("horizon", "interval", "match_interval"):
        if getattr(args, key) is None:
            setattr(args, key, saved.get(key))
    if args.motion and args.horizon != saved["horizon"]:
        raise ValueError("The trained motion head has a fixed forecast horizon")


def preflight(model, train_batches, val_batches, args):
    """Read-only timing sample and validation. Never construct an optimizer or update BatchNorm."""
    model.eval()
    params = tuple(model.motion.parameters())
    if {id(p) for p in model.parameters() if p.requires_grad} != {id(p) for p in params}:
        raise RuntimeError("Unexpected trainable parameters outside the motion head")
    initial = {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}
    count = min(100, len(train_batches))
    if not count:
        raise ValueError("No training windows")
    warmup = min(5, count - 1)
    has_gradient = False
    for i, batch in enumerate(train_batches):
        if i == warmup:
            start = perf_counter()
        frames = prepare(batch, args.device)
        predictions = model(frames, args.mode)
        if torch.count_nonzero(predictions[1]).item():
            raise RuntimeError("Fresh motion predictions should be zero")
        _, loss = model.loss(predictions, batch)
        gradients = torch.autograd.grad(loss, params)
        norm = torch.stack([g.norm() for g in gradients]).norm().item()
        if not math.isfinite(norm):
            raise RuntimeError("Motion gradients are not finite")
        has_gradient |= norm > 0
        if i + 1 == count:
            break
    per_step = (perf_counter() - start) / (count - warmup)
    if not has_gradient:
        raise RuntimeError("No motion gradient reached the new head")
    start = perf_counter()
    metrics = validate(model, val_batches, args, args.mode)
    val_seconds = perf_counter() - start
    if not metrics["motion/all/matches"] or metrics["motion/all/forecast_px"] != metrics["motion/all/static_px"]:
        raise RuntimeError("Initial forecast and stationary reference must agree")
    for name, tensor in model.state_dict().items():
        if not torch.equal(initial[name], tensor.cpu()):
            raise RuntimeError(f"Preflight changed {name}")
    result = dict(optimizer_steps=0, unchanged_state=True, nonzero_motion_gradient=has_gradient,
                  trainable_parameters=sum(p.numel() for p in params),
                  train_windows=len(train_batches.dataset), validation_windows=len(val_batches.dataset),
                  sampled_batches=count, warmup_batches=warmup, seconds_per_sampled_batch=per_step,
                  validation_seconds=val_seconds, estimated_seconds_without_optimizer=per_step * len(train_batches) + val_seconds,
                  validation=metrics)
    report = json.dumps(result, indent=2, allow_nan=False)
    (args.output / "preflight.json").write_text(report, encoding="utf-8")
    print(report)


def run(args):
    torch.manual_seed(args.seed)
    cv2.setNumThreads(0)
    model = TemporalYOLO(args.weights, motion=args.motion)
    if args.motion_only:
        if args.frozen_checkpoint:
            args.frozen_sha256 = hashlib.sha256(args.frozen_checkpoint.read_bytes()).hexdigest()
        freeze_for_motion(model, args.frozen_checkpoint)
    model.to(args.device)
    val_batches = loader(args, "val")
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "args.json").write_text(json.dumps(vars(args), default=str, indent=2), encoding="utf-8")
    if args.evaluate:
        return evaluate_order(model, val_batches, args)
    train_batches = loader(args, "train")
    if args.preflight:
        return preflight(model, train_batches, val_batches, args)
    groups = []
    if not args.motion_only:
        groups.append({"params": [p for m in (model.detector, model.fusion)
                                  for p in m.parameters() if p.requires_grad]})
    if args.motion:
        groups.append({"params": model.motion.parameters(), "lr": args.motion_lr or args.lr})
    optimizer = torch.optim.AdamW(groups, lr=args.lr, weight_decay=0.0005)
    best = -1
    stopper = MotionStopper(args.motion_patience)
    for epoch in range(1, args.epochs + 1):
        started = perf_counter()
        if args.motion_only:
            # validate() puts the entire model in eval mode after each epoch.
            model.eval()
            model.motion.train()
        else:
            model.train()
        total = motion_total = 0.0
        for step, batch in enumerate(train_batches, start=1):
            frames = prepare(batch, args.device)
            optimizer.zero_grad(set_to_none=True)
            predictions = model(frames, args.mode)
            detection_loss, displacement_loss = model.loss(predictions, batch)
            loss = detection_loss
            if displacement_loss is not None:
                loss = args.motion_weight * displacement_loss
                if not args.motion_only:
                    loss = loss + detection_loss
                motion_total += displacement_loss.item() * len(frames)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10, error_if_nonfinite=True)
            optimizer.step()
            total += loss.item() * len(frames)
            if step == 1 or step % 50 == 0:
                print(f"epoch {epoch}, step {step}/{len(train_batches)}, loss {loss.item():.4f}", flush=True)
        metrics = validate(model, val_batches, args, args.mode)
        row = dict(epoch=epoch, seconds=round(perf_counter() - started, 2),
                   train_loss=total / len(train_batches.dataset), **metrics)
        if args.motion:
            row["train_motion_loss"] = motion_total / len(train_batches.dataset)
            error = metrics["motion/all/forecast_px"]
            if stopper.update(epoch, error):
                torch.save(model.state_dict(), args.output / "best_motion.pth")
            if args.motion_patience:
                row.update(best_motion_epoch=stopper.best_epoch, epochs_without_improvement=stopper.misses)
        print(row, flush=True)
        with (args.output / "results.csv").open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=row.keys())
            if epoch == 1:
                writer.writeheader()
            writer.writerow(row)
        torch.save(model.state_dict(), args.output / "last.pth")
        if metrics["metrics/mAP50-95(B)"] > best:
            best = metrics["metrics/mAP50-95(B)"]
            torch.save(model.state_dict(), args.output / "best.pth")
        if stopper.stopped:
            print(f"Motion early stopping after epoch {epoch}. Best epoch {stopper.best_epoch}, "
                  f"validation center error {stopper.best:.3f} px.", flush=True)
            break


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", type=Path, default=Path("runs/detect/mot17_v2_epoch1/weights/best.pt"))
    p.add_argument("--root", type=Path, default=DEFAULT_OUTPUT)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--evaluate", type=Path, help="Compare input orders using a frozen .pth checkpoint")
    p.add_argument("--eval-modes", nargs="+", choices=["ordered", "reverse", "repeat", "single"],
                   default=["ordered", "reverse", "repeat"])
    p.add_argument("--mode", choices=["single", "repeat", "ordered", "reverse"], default="ordered")
    p.add_argument("--interval", type=float, help="Seconds between history frames. Default: one frame.")
    p.add_argument("--match-interval", type=float, help="Only use targets also available at this other interval")
    p.add_argument("--horizon", type=float, help="Forecast horizon in seconds (default: 0.5)")
    p.add_argument("--motion", action="store_true", help="Predict future center offsets alongside detections")
    p.add_argument("--motion-only", action="store_true", help="Freeze detection and train only the motion head")
    p.add_argument("--frozen-checkpoint", type=Path,
                   help="Restore a temporal detector and fusion from a .pth file, keeping a fresh motion head")
    p.add_argument("--motion-patience", type=int, default=0,
                   help="Stop after N consecutive validation epochs without lower forecast error (0 disables)")
    p.add_argument("--preflight", action="store_true",
                   help="Check frozen weights, gradients and validation without performing any optimizer steps")
    p.add_argument("--motion-weight", type=float, default=1.0)
    p.add_argument("--flow-reference", action="store_true",
                   help="Evaluate real chronological optical flow on the same current detections")
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--lr", type=float, default=0.0001)
    p.add_argument("--motion-lr", type=float, help="Learning rate for the new motion head. Defaults to --lr.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--limit", type=int, default=0, help="Use at most N clips per split for a quick test.")
    args = p.parse_args()
    if (args.frozen_checkpoint or args.preflight) and (not args.motion_only or args.evaluate):
        p.error("--frozen-checkpoint and --preflight require --motion-only without --evaluate")
    if args.motion_patience < 0 or (args.motion_patience and (not args.motion_only or args.evaluate)):
        p.error("Use nonnegative --motion-patience for motion-only training with a fixed detector")
    restore_eval_settings(args)
    if args.horizon is None:
        args.horizon = 0.5
    args.motion = args.motion or args.motion_only
    if args.flow_reference and not args.motion:
        p.error("--flow-reference requires a motion model")
    if args.motion_weight <= 0:
        p.error("--motion-weight must be positive")
    if args.motion_lr is not None and (not args.motion or args.motion_lr <= 0):
        p.error("--motion-lr requires a motion model and a positive value")
    if args.epochs < 1 or args.limit < 0:
        p.error("epochs must be positive and limit must be nonnegative")
    run(args)
