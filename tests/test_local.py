"""Integration checks run when the local dataset and weights are present."""
import hashlib
import unittest
from pathlib import Path

import torch

from temporal_data import MOTClips
from transform_data import DEFAULT_OUTPUT, SPLITS

WEIGHTS = Path("runs/detect/mot17_v2_epoch1/weights")


@unittest.skipUnless(DEFAULT_OUTPUT.exists(), "Build MOT17_v2 first")
class LocalTests(unittest.TestCase):
    def test_all_images_labels_and_tracks(self):
        seen = set()
        for split, expected in [("train", 3891), ("val", 1425)]:
            dataset = MOTClips(split=split)
            self.assertEqual(len(dataset.frames), expected)
            self.assertEqual(len(dataset), expected - 2 * len(SPLITS[split]))
            for kind, suffix in [("images", "*.jpg"), ("labels", "*.txt")]:
                self.assertEqual(len(list((DEFAULT_OUTPUT / kind / split).glob(suffix))), expected)
            for (seq, _), frame in dataset.frames.items():
                self.assertIn(seq, SPLITS[split])
                path = DEFAULT_OUTPUT / frame["image"]
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                self.assertEqual(digest, frame["sha256"])
                self.assertNotIn(digest, seen)
                seen.add(digest)
                label = DEFAULT_OUTPUT / "labels" / split / (path.stem + ".txt")
                lines = label.read_text().splitlines()
                self.assertEqual(len(lines), len(frame["objects"]))
                for line, obj in zip(lines, frame["objects"]):
                    self.assertEqual(list(map(float, line.split())), [0, *obj["bbox"]])
                    self.assertTrue(all(0 < x <= 1 for x in obj["bbox"]))

    @unittest.skipUnless((WEIGHTS / "best.pt").exists(), "Train mot17_v2_epoch1 first")
    def test_temporal_checkpoint(self):
        from temporal_model import TemporalYOLO
        from ultralytics import YOLO

        self.assertEqual(YOLO(str(WEIGHTS / "last.pt")).names, {0: "pedestrian"})
        model = TemporalYOLO(WEIGHTS / "best.pt").eval()
        self.assertEqual(model.detector.names, {0: "pedestrian"})
        clip = MOTClips(split="val", imgsz=320)[0]["img"][None].float() / 255
        with torch.no_grad():
            torch.testing.assert_close(model(clip)[0], model(clip, "single")[0], rtol=1e-3, atol=1e-3)
            pilot = Path("runs/temporal/pilot_ordered/best.pth")
            if pilot.exists():
                model.load_state_dict(torch.load(pilot, map_location="cpu", weights_only=True))
                self.assertTrue(all(block.weight.abs().sum() > 0 for block in model.fusion.values()))
                ordered = model(clip)[0]
                self.assertTrue(ordered.isfinite().all())
                self.assertFalse(torch.allclose(ordered, model(clip, "reverse")[0]))
