"""Predict a future location from three images, without ground truth or track IDs."""
import argparse
import base64
import json
import mimetypes
from pathlib import Path

import torch

from motion_metrics import decode_motion
from temporal_data import load_rgb_clip
from temporal_model import TemporalYOLO


@torch.inference_mode()
def predict(model, paths, size, device, conf):
    clip, (h, w), (rw, rh, left, top) = load_rgb_clip(paths, size)
    frames = clip.unsqueeze(0).float().to(device) / 255
    detections = decode_motion(model(frames), size, conf)[0]
    scale = torch.tensor([w / rw, h / rh] * 2, device=device)
    pad = torch.tensor([left, top] * 2, device=device)
    boxes = (detections["bboxes"] - pad) * scale
    future = boxes + detections["extra"].repeat(1, 2) * scale
    rows = [
        dict(confidence=score, current_xyxy=now, future_xyxy=then)
        for score, now, then in zip(detections["conf"].tolist(), boxes.tolist(), future.tolist())
    ]
    return dict(width=w, height=h, detections=rows)


def image_uri(path):
    mime = mimetypes.guess_type(path)[0] or "image/jpeg"
    if mime not in {"image/jpeg", "image/png", "image/webp"}:
        raise ValueError("The preview supports JPEG, PNG and WebP")
    return f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True, help="Motion .pth next to the run's args.json")
    p.add_argument("--frames", nargs=3, type=Path, required=True, metavar=("OLDEST", "PREVIOUS", "CURRENT"))
    p.add_argument("--reference", type=Path, help="Optional later image used only for visual inspection")
    p.add_argument("--weights", type=Path, help="Override the path to the YOLO11 architecture checkpoint")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--conf", type=float, default=0.25)
    args = p.parse_args()
    if not 0 <= args.conf <= 1:
        p.error("Expected confidence between 0 and 1")
    config = json.loads(args.checkpoint.with_name("args.json").read_text(encoding="utf-8"))
    if not config.get("motion"):
        p.error("This checkpoint has no motion head")
    model = TemporalYOLO(args.weights or config["weights"], motion=True)
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True))
    model.to(args.device).eval()
    result = predict(model, args.frames, config["imgsz"], args.device, args.conf)
    result.update(interval=config["interval"], horizon=config["horizon"])
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "predictions.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    # The optional reference is read only after inference and serialization.
    page = Path(__file__).with_name("motion_preview.html").read_text(encoding="utf-8")
    page = page.replace("__RESULT__", json.dumps(result, allow_nan=False))
    page = page.replace("__CURRENT__", image_uri(args.frames[-1]))
    page = page.replace("__REFERENCE__", image_uri(args.reference) if args.reference else "")
    (args.output / "index.html").write_text(page, encoding="utf-8")
    print(f"{len(result['detections'])} predictions in {args.output}")


if __name__ == "__main__":
    main()
