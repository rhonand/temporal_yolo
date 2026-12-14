"""Causal MOT17 clips with current detection and masked future supervision."""
from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from transform_data import DEFAULT_OUTPUT


def load_rgb_clip(paths, size):
    """Letterbox three images identically. This function does not read any labels."""
    if len(paths) != 3:
        raise ValueError("Expected exactly three image paths in chronological order")
    images = np.full((3, size, size, 3), 114, dtype=np.uint8)
    for i, path in enumerate(paths):
        im = cv2.imread(str(path))
        if im is None:
            raise ValueError(f"Cannot read image: {path}")
        if i == 0:
            h, w = im.shape[:2]
            scale = size / max(w, h)
            rw, rh = round(scale * w), round(scale * h)
            left, top = (size - rw) // 2, (size - rh) // 2
        elif im.shape[:2] != (h, w):
            raise ValueError(f"Inconsistent frame size: {path}")
        resized = cv2.resize(im, (rw, rh))
        images[i, top:top + rh, left:left + rw] = resized[:, :, ::-1]
    return torch.from_numpy(images).permute(0, 3, 1, 2), (h, w), (rw, rh, left, top)


class MOTClips(Dataset):
    """Three RGB frames, oldest first. Boxes use normalized xywh."""

    def __init__(self, root=DEFAULT_OUTPUT, split="train", imgsz=640, horizon=0.5, interval=None,
                 match_interval=None):
        if not math.isfinite(horizon) or horizon <= 0 or imgsz <= 0 or imgsz % 32:
            raise ValueError("Use a positive horizon and an image size divisible by 32")
        for value in (interval, match_interval):
            if value is not None and (not math.isfinite(value) or value <= 0):
                raise ValueError("History interval must be positive, in seconds")
        self.root, self.imgsz, self.horizon = Path(root), imgsz, horizon
        self.frames = {}
        with (self.root / f"{split}.jsonl").open(encoding="utf-8") as f:
            for line in f:
                record = json.loads(line)
                key = record["sequence"], record["frame"]
                if key in self.frames:
                    raise ValueError(f"Duplicate frame {key}")
                self.frames[key] = record
        self.strides = {}
        self.keys = []
        for seq, t in sorted(self.frames):
            fps = self.frames[seq, t]["fps"]
            if fps <= 0:
                raise ValueError(f"Invalid frame rate for {seq}")
            stride = 1 if interval is None else max(1, math.floor(interval * fps + 0.5))
            self.strides[seq] = stride
            # Hold target frames fixed when comparing two different history spans.
            other = stride if match_interval is None else max(1, math.floor(match_interval * fps + 0.5))
            if all((seq, t - d) in self.frames for d in {stride, 2 * stride, other, 2 * other}):
                self.keys.append((seq, t))

    def __len__(self):
        return len(self.keys)

    def window(self, index):
        seq, t = self.keys[index]
        stride = self.strides[seq]
        clip = [self.frames[seq, i] for i in (t - 2 * stride, t - stride, t)]
        fps = clip[-1]["fps"]
        steps = max(1, math.floor(fps * self.horizon + 0.5))
        future = self.frames.get((seq, t + steps))
        return clip, future, steps

    def __getitem__(self, index):
        clip, future, steps = self.window(index)
        current = clip[-1]
        w, h = current["width"], current["height"]
        size = self.imgsz
        images, shape, (rw, rh, left, top) = load_rgb_clip([self.root / f["image"] for f in clip], size)
        if shape != (h, w):
            raise ValueError(f"Frame dimensions differ from metadata: {current['image']}")

        def transform(box):
            x, y, bw, bh = box
            return [(x * rw + left) / size, (y * rh + top) / size, bw * rw / size, bh * rh / size]

        objects = current["objects"]
        tracks = [obj["track_id"] for obj in objects]
        boxes = [transform(obj["bbox"]) for obj in objects]
        targets = {obj["track_id"]: transform(obj["bbox"]) for obj in future["objects"]} if future else {}
        return {
            "img": images,
            "sequence": current["sequence"],
            "frame": current["frame"],
            "im_file": str(self.root / current["image"]),
            "ori_shape": (h, w),
            "ratio_pad": ((rw / w, rh / h), (left, top)),
            "dt": steps / current["fps"],
            "history_dt": (current["frame"] - clip[0]["frame"]) / current["fps"],
            "track_id": torch.tensor(tracks, dtype=torch.long),
            "bboxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
            "future_bboxes": torch.tensor([targets.get(k, [0.] * 4) for k in tracks],
                                          dtype=torch.float32).reshape(-1, 4),
            "future_mask": torch.tensor([k in targets for k in tracks], dtype=torch.bool),
        }


def collate_clips(samples):
    """Flatten targets with YOLO batch indices. Images stay [B, T, C, H, W]."""
    result = {k: torch.cat([s[k] for s in samples])
              for k in ("bboxes", "track_id", "future_bboxes", "future_mask")}
    result["img"] = torch.stack([s["img"] for s in samples])
    result["batch_idx"] = torch.cat([torch.full_like(s["track_id"], i) for i, s in enumerate(samples)])
    result["cls"] = torch.zeros(len(result["bboxes"]), 1)
    for key in ("sequence", "frame", "dt", "history_dt", "im_file", "ori_shape", "ratio_pad"):
        result[key] = [s[key] for s in samples]
    return result
