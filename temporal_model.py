"""YOLO11 temporal prototype. Keep the original backbone, neck and Detect weights."""
import torch
from torch import nn
from torch.nn import functional as F

from ultralytics import YOLO
from ultralytics.cfg import get_cfg


# One unit of regression output corresponds to 5% of the padded image side.
MOTION_SCALE = 20.0


def motion_loss(delta, batch, foreground, local_gt):
    """Match per-anchor displacements [B, 2, N] to YOLO's assigned GT rows."""
    image_idx, anchors = foreground.bool().nonzero(as_tuple=True)
    # The collator groups all targets by image. Assignment IDs start at 0 in each image.
    counts = torch.bincount(batch["batch_idx"], minlength=delta.shape[0])
    offsets = counts.cumsum(0) - counts
    rows = offsets[image_idx] + local_gt[image_idx, anchors].long()
    valid = batch["future_mask"][rows]
    rows = rows[valid]
    predicted = delta[image_idx[valid], :, anchors[valid]]
    target = batch["future_bboxes"][rows, :2] - batch["bboxes"][rows, :2]
    # Sum and divide explicitly so even an empty batch has a finite, differentiable loss.
    error = F.smooth_l1_loss(predicted * MOTION_SCALE, target * MOTION_SCALE,
                             beta=0.2, reduction="sum")
    return error / max(target.numel(), 1)


class MotionHead(nn.Module):
    """Predict normalized dx,dy at the same P3/P4/P5 locations as Detect."""

    def __init__(self, channels):
        super().__init__()
        self.heads = nn.ModuleList()
        for c in channels:
            head = nn.Sequential(
                nn.Conv2d(3 * c, 64, 1, bias=False), nn.BatchNorm2d(64), nn.SiLU(),
                nn.Conv2d(64, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64), nn.SiLU(),
                nn.Conv2d(64, 2, 1),
            )
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)
            self.heads.append(head)

    def forward(self, pyramid):
        outputs = []
        for head, features in zip(self.heads, pyramid):
            old, prev, now = features.unbind(1)
            inputs = torch.cat((now, prev - now, old - now), 1)
            outputs.append(head(inputs).flatten(2))
        return torch.cat(outputs, 2) / MOTION_SCALE


class TemporalYOLO(nn.Module):
    """Fuse each backbone skip feature before it is consumed by the neck."""

    levels = (4, 6, 10)  # P3, P4 and P5 in ultralytics/cfg/models/11/yolo11.yaml

    def __init__(self, weights, motion=False):
        super().__init__()
        self.detector = YOLO(str(weights)).model.float()
        model = self.detector
        if len(model.names) != 1 or len(model.model) != 24 or tuple(model.save[:3]) != self.levels:
            raise ValueError("Expected a single-class YOLO11 detection checkpoint")
        # Reloaded YOLO checkpoints only expose inference settings in model.args.
        model.args = get_cfg()
        for name, param in model.named_parameters():
            param.requires_grad_(".dfl." not in name)
        self.fusion = nn.ModuleDict()
        for level in self.levels:
            channels = model.model[level].cv2.conv.out_channels
            projection = nn.Conv2d(3 * channels, channels, 1, bias=False)
            # Start from the exact current-frame features of the trained detector.
            nn.init.zeros_(projection.weight)
            self.fusion[str(level)] = projection
        self.motion = MotionHead([m.out_channels for m in self.fusion.values()]) if motion else None

    def loss(self, predictions, batch):
        """Share the detector's positive assignment between detection and motion."""
        if self.motion is None:
            losses, _ = self.detector.loss(batch, preds=predictions)
            return losses.sum() / len(batch["img"]), None
        detection, delta = predictions
        if getattr(self.detector, "criterion", None) is None:
            self.detector.criterion = self.detector.init_criterion()
        criterion = self.detector.criterion
        raw = criterion.parse_output(detection)
        assigned, losses, _ = criterion.get_assigned_targets_and_loss(raw, batch)
        return losses.sum(), motion_loss(delta, batch, *assigned[:2])

    def forward(self, frames, mode="ordered"):
        if frames.ndim != 5 or frames.shape[1:3] != (3, 3):
            raise ValueError("Expected [batch, 3 frames, RGB, height, width]")
        if mode == "single" and self.motion is None:
            return self.detector(frames[:, -1])
        if mode in ("single", "repeat"):
            frames = frames[:, [2, 2, 2]]
        elif mode == "reverse":
            frames = frames[:, [1, 0, 2]]
        elif mode != "ordered":
            raise ValueError(f"Unknown input mode: {mode}")

        # YOLO11's backbone is sequential. Run it once on B*T images. Only
        # the neck receives fused features, so later backbone stages stay causal.
        x = frames.flatten(0, 1)
        saved = {}
        pyramid = []
        for block in self.detector.model:
            if block.i <= self.levels[-1]:
                x = block(x)
                if block.i in self.levels:
                    features = x.unflatten(0, (len(frames), 3))
                    if self.motion is not None:
                        pyramid.append(features)
                    saved[block.i] = features[:, -1]
                    if mode != "single":
                        residual = self.fusion[str(block.i)](features.flatten(1, 2))
                        saved[block.i] = saved[block.i] + residual
                if block.i == self.levels[-1]:
                    x = saved[block.i]
            else:
                if isinstance(block.f, list):
                    x = [x if i == -1 else saved[i] for i in block.f]
                elif block.f != -1:
                    x = saved[block.f]
                x = block(x)
                if block.i in self.detector.save:
                    saved[block.i] = x
        return x if self.motion is None else (x, self.motion(pyramid))
