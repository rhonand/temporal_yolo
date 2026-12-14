"""Measure model-only inference on a fixed validation clip, batch size one."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from temporal_data import MOTClips
from temporal_model import TemporalYOLO


@torch.inference_mode()
def benchmark(model, frames, mode, iterations):
    device = frames.device

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    for _ in range(10):
        model(frames, mode)
    sync()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    timings = []
    for _ in range(iterations):
        start = perf_counter()
        model(frames, mode)
        sync()
        timings.append((perf_counter() - start) * 1000)
    return dict(median_ms=float(np.median(timings)), p95_ms=float(np.percentile(timings, 95)),
                peak_allocated_mib=torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else None)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--iterations", type=int, default=50)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if args.iterations <= 0:
        p.error("--iterations must be positive")
    config = json.loads(args.checkpoint.with_name("args.json").read_text(encoding="utf-8"))
    data = MOTClips(config["root"], "val", config["imgsz"], interval=config.get("interval"))
    clip = data[0]["img"][None].float().to(args.device) / 255
    model = TemporalYOLO(config["weights"], motion=True)
    model.load_state_dict(torch.load(args.checkpoint, weights_only=True, map_location="cpu"))
    model.to(args.device).eval()
    results = dict(iterations=args.iterations, device=args.device, imgsz=config["imgsz"],
                   checkpoint=str(args.checkpoint), sequence=data.keys[0][0], frame=data.keys[0][1])
    results["three_frame_motion"] = benchmark(model, clip, "ordered", args.iterations)
    model.motion = None
    results["three_frame_detection"] = benchmark(model, clip, "ordered", args.iterations)
    model.fusion = torch.nn.ModuleDict()
    results["single"] = benchmark(model, clip, "single", args.iterations)
    text = json.dumps(results, indent=2)
    print(text)
    if args.output:
        args.output.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
