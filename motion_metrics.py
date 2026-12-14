"""Pair detected pedestrians to current GT, then score their future locations."""
import csv
from collections import defaultdict

import cv2
import numpy as np
import torch

from evaluate_motion import scores
from ultralytics.utils import nms, ops
from ultralytics.utils.metrics import box_iou


def decode_motion(predictions, size, confidence=0.25, iou=0.7, max_det=300):
    """Carry dx,dy through NMS as extra channels. All outputs are padded image pixels."""
    (detections, _), delta = predictions
    raw = torch.cat((detections, delta * size), dim=1)
    kept = nms.non_max_suppression(raw, confidence, iou, nc=1, max_det=max_det)
    return [dict(bboxes=p[:, :4], conf=p[:, 4], cls=p[:, 5], extra=p[:, 6:]) for p in kept]


def match_current(pred, truth):
    """Greedy, descending confidence. Never consult future labels when matching."""
    if not len(truth) or not len(pred["conf"]):
        return
    overlap = box_iou(pred["bboxes"], truth).cpu().numpy()
    confidence = pred["conf"].cpu().numpy()
    for i in np.argsort(-confidence, kind="stable"):
        if confidence[i] < 0.25:
            break
        j = overlap[i].argmax()
        if overlap[i, j] >= 0.5:
            overlap[:, j] = -1
            yield i, j


def flow_displacement(previous, current, boxes, ratio):
    """Track a 3x3 grid inside each detection backwards, in padded image pixels.

    Estimate speed without identities, using the two latest images. Reject unreliable
    tracks by round-trip error. Fall back to zero motion if fewer than 3 survive.
    """
    displacement = np.zeros((len(boxes), 2), dtype=np.float32)
    if not len(boxes):
        return displacement
    before, now = (cv2.cvtColor(im, cv2.COLOR_RGB2GRAY) for im in (previous, current))
    grid = np.array([(x, y) for x in (-.25, 0, .25) for y in (-.25, 0, .25)])
    points = boxes[:, None, :2] + boxes[:, None, 2:] * grid
    points = points.reshape(-1, 2).astype(np.float32)
    past, good, _ = cv2.calcOpticalFlowPyrLK(now, before, points, None)
    back, valid, _ = cv2.calcOpticalFlowPyrLK(before, now, past, None)
    keep = (good & valid).ravel().astype(bool) & (np.linalg.norm(points - back, axis=1) <= 1.5)
    for i, mask in enumerate(keep.reshape(-1, 9)):
        if mask.sum() >= 3:
            delta = (points[i * 9:i * 9 + 9] - past[i * 9:i * 9 + 9])[mask]
            displacement[i] = np.median(delta, axis=0) * ratio
    return displacement


class MotionMetrics:
    """Report paired comparisons and coverage separately, including by video."""

    def __init__(self, flow=False, export=None):
        self.rows = defaultdict(list)
        self.eligible = defaultdict(int)
        self.flow = flow
        self.export = export
        self.ids = defaultdict(list)
        self.keys = ["static_px", "static_iou", "forecast_px", "forecast_iou"]
        if flow:
            self.keys.extend(["flow_px", "flow_iou"])

    def update(self, predictions, batch, clips=None):
        size = batch["img"].shape[-1]
        for i, pred in enumerate(predictions):
            seq = batch["sequence"][i]
            idx = batch["batch_idx"] == i
            if self.export:
                tracks = batch["track_id"][idx.cpu()].tolist()
            valid = batch["future_mask"][idx].cpu().numpy()
            self.eligible[seq] += int(valid.sum())
            current = ops.xywh2xyxy(batch["bboxes"][idx]) * size
            future = (batch["future_bboxes"][idx] * size).cpu().numpy()
            boxes = ops.xyxy2xywh(pred["bboxes"]).cpu().numpy()
            shifts = pred["extra"].cpu().numpy()
            if self.flow:
                accepted = pred["conf"].cpu().numpy() >= 0.25
                velocity = np.zeros_like(shifts)
                images = clips[i, 1:].permute(0, 2, 3, 1).numpy()
                ratio = 2 * batch["dt"][i] / batch["history_dt"][i]
                velocity[accepted] = flow_displacement(*images, boxes[accepted], ratio)
            gain, _ = batch["ratio_pad"][i]
            # The common padding offset cancels in distance and IoU.
            scale = np.asarray(gain * 2)
            for k, j in match_current(pred, current):
                if not valid[j]:
                    continue
                moved = boxes[k].copy()
                moved[:2] += shifts[k]
                target = future[j] / scale
                row = (*scores(boxes[k] / scale, target), *scores(moved / scale, target))
                if self.flow:
                    extrapolated = boxes[k].copy()
                    extrapolated[:2] += velocity[k]
                    row += scores(extrapolated / scale, target)
                self.rows[seq].append(row)
                if self.export:
                    self.ids[seq].append((batch["frame"][i], tracks[j]))

    def results(self):
        if self.export:
            with self.export.open("w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(["sequence", "frame", "track_id", *self.keys])
                for seq in sorted(self.rows):
                    for identity, row in zip(self.ids[seq], self.rows[seq], strict=True):
                        writer.writerow([seq, *identity, *row])
        metrics = {}
        for seq in ["all", *sorted(self.eligible)]:
            if seq == "all":
                rows = [r for group in self.rows.values() for r in group]
                eligible = sum(self.eligible.values())
            else:
                rows = self.rows[seq]
                eligible = self.eligible[seq]
            prefix = f"motion/{seq}/"
            metrics[prefix + "eligible"] = eligible
            metrics[prefix + "matches"] = len(rows)
            values = np.mean(rows, axis=0) if rows else [None] * len(self.keys)
            for key, value in zip(self.keys, values):
                metrics[prefix + key] = None if value is None else float(value)
        return metrics
