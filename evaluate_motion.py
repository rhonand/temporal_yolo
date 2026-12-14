"""Ground-truth track references, independent of detector quality."""
import argparse
from collections import defaultdict

import numpy as np

from temporal_data import MOTClips
from transform_data import DEFAULT_OUTPUT


def scores(pred, target):
    """Endpoint distance in original pixels and IoU for center/size boxes."""
    distance = np.linalg.norm(pred[:2] - target[:2])
    lo = np.maximum(pred[:2] - pred[2:] / 2, target[:2] - target[2:] / 2)
    hi = np.minimum(pred[:2] + pred[2:] / 2, target[:2] + target[2:] / 2)
    intersection = np.maximum(hi - lo, 0).prod()
    union = pred[2:].prod() + target[2:].prod() - intersection
    return distance, intersection / union


def evaluate(clips):
    rows = defaultdict(list)
    for i in range(len(clips)):
        clip, future, steps = clips.window(i)
        if future is None:
            continue
        first, _, current = clip
        scale = np.array([current["width"], current["height"]] * 2)

        def by_track(frame):
            return {obj["track_id"]: obj["bbox"] * scale for obj in frame["objects"]}

        start, end = by_track(first), by_track(future)
        for track, now in by_track(current).items():
            if track not in start or track not in end:
                continue
            # Estimate velocity across the two historical intervals. Hold box size fixed.
            extrapolated = now.copy()
            elapsed = current["frame"] - first["frame"]
            extrapolated[:2] += (now[:2] - start[track][:2]) * steps / elapsed
            result = (*scores(now, end[track]), *scores(extrapolated, end[track]))
            rows[current["sequence"]].append(result)
            rows["all"].append(result)
    return {seq: (len(values), *np.mean(values, axis=0)) for seq, values in rows.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=DEFAULT_OUTPUT)
    parser.add_argument("--split", choices=["train", "val"], default="val")
    parser.add_argument("--horizon", type=float, default=0.5)
    parser.add_argument("--interval", type=float, help="Seconds between input frames (default: one frame)")
    args = parser.parse_args()
    dataset = MOTClips(args.root, args.split, horizon=args.horizon, interval=args.interval)
    print("sequence pairs static_px static_IoU velocity_px velocity_IoU")
    for seq, (n, *metrics) in sorted(evaluate(dataset).items()):
        print(seq, n, *(f"{v:.4f}" for v in metrics))
