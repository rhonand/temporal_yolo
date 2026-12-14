"""Build a sequence-disjoint MOT17 detection dataset and frame index."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
from collections import defaultdict
from configparser import ConfigParser
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

SPLITS = {"train": ("02", "04", "05", "10", "13"), "val": ("09", "11")}
DEFAULT_OUTPUT = Path("datasets/MOT17_v2")


def mot_to_yolo_bbox(x, y, w, h, img_w, img_h):
    """Convert one-based MOT boxes to clipped, normalized xywh."""
    left, top = max(0, x - 1), max(0, y - 1)
    right, bottom = min(img_w, x - 1 + w), min(img_h, y - 1 + h)
    if right <= left or bottom <= top:
        return None
    return [(left + right) / (2 * img_w), (top + bottom) / (2 * img_h),
            (right - left) / img_w, (bottom - top) / img_h]


def load_gt(path, width, height, length):
    frames = defaultdict(dict)
    with path.open(encoding="utf-8") as f:
        for row in csv.reader(f):
            if not row:
                continue
            frame, track = map(int, row[:2])
            x, y, w, h, conf, cls, visibility = map(float, row[2:9])
            if conf != 1 or cls != 1:
                continue
            if not 1 <= frame <= length or track in frames[frame]:
                raise ValueError(f"Invalid frame or duplicate ID in {path}: {frame}, {track}")
            box = mot_to_yolo_bbox(x, y, w, h, width, height)
            if box is not None:
                frames[frame][track] = dict(track_id=track, visibility=visibility,
                                            bbox=[round(v, 8) for v in box])
    return frames


def convert_mot17_to_yolo(mot_train_dir, output_dir=DEFAULT_OUTPUT, *, hardlink=False):
    source, output = Path(mot_train_dir), Path(output_dir).resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to mix outputs in {output}. Choose a fresh --output.")
    output.parent.mkdir(parents=True, exist_ok=True)
    seen = {}
    stats = {}
    # Publish only after the complete dataset passes the duplicate check.
    with TemporaryDirectory(dir=output.parent, prefix="mot17-") as tmp:
        root = Path(tmp) / "dataset"
        for split, sequences in SPLITS.items():
            images, labels = root / "images" / split, root / "labels" / split
            images.mkdir(parents=True)
            labels.mkdir(parents=True)
            counts = stats[split] = dict(sequences=sequences, frames=0, boxes=0)
            with (root / f"{split}.jsonl").open("w", encoding="utf-8") as index:
                for seq in sequences:
                    folder = source / f"MOT17-{seq}-FRCNN"
                    parser = ConfigParser()
                    with (folder / "seqinfo.ini").open(encoding="utf-8") as f:
                        parser.read_file(f)
                    info = parser["Sequence"]
                    width, height, fps, length = (info.getint(k) for k in
                                                  ("imWidth", "imHeight", "frameRate", "seqLength"))
                    annotations = load_gt(folder / "gt" / "gt.txt", width, height, length)
                    for frame in range(1, length + 1):
                        src = folder / "img1" / f"{frame:06d}.jpg"
                        dst = images / f"{folder.name}_{src.name}"
                        if hardlink:
                            os.link(src, dst)
                        else:
                            shutil.copyfile(src, dst)
                        digest = hashlib.sha256(dst.read_bytes()).hexdigest()
                        if digest in seen:
                            raise ValueError(f"Duplicate image: {seen[digest]} and {dst.name}")
                        seen[digest] = dst.name
                        objects = list(annotations[frame].values())
                        lines = ["0 " + " ".join(f"{v:.8f}" for v in obj["bbox"]) for obj in objects]
                        (labels / f"{dst.stem}.txt").write_text("\n".join(lines), encoding="utf-8")
                        record = dict(sequence=seq, frame=frame, fps=fps, width=width, height=height,
                                      image=dst.relative_to(root).as_posix(), sha256=digest, objects=objects)
                        index.write(json.dumps(record, allow_nan=False) + "\n")
                        counts["frames"] += 1
                        counts["boxes"] += len(objects)
                    print(f"{folder.name} -> {split}: {length} frames", flush=True)
        config = dict(path=output.as_posix(), train="images/train", val="images/val", names={0: "pedestrian"})
        (root / "mot17.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        (root / "summary.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
        root.rename(output)
    print(f"{len(seen)} unique frames -> {output}")
    print(stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("datasets/MOT17/train"))
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--hardlink", action="store_true", help="Share image files with source on the same volume.")
    args = parser.parse_args()
    convert_mot17_to_yolo(args.source, args.output, hardlink=args.hardlink)
