import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch

from evaluate_motion import evaluate
from temporal_data import MOTClips, collate_clips
from transform_data import convert_mot17_to_yolo, mot_to_yolo_bbox


class ClipTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        # Two short videos. ID 7 is deliberately reused across the boundary.
        records = []
        for seq, fps in (("a", 4), ("b", 5)):
            for t in range(1, 6):
                name = f"{seq}-{t}.png"
                cv2.imwrite(str(self.root / name), np.full((16, 32, 3), t, np.uint8))
                objects = [{"track_id": 7, "bbox": [t / 10, 0.5, 0.1, 0.4]}]
                if t == 3:
                    objects.insert(0, {"track_id": 8, "bbox": [0.8, 0.3, 0.1, 0.1]})
                records.append(dict(sequence=seq, frame=t, image=name, width=32, height=16,
                                    fps=fps, objects=objects))
        (self.root / "train.jsonl").write_text("\n".join(map(json.dumps, records)))
        self.clips = MOTClips(self.root, imgsz=32)

    def test_causal_input_and_masked_future(self):
        self.assertEqual(len(self.clips), 6)
        sample = self.clips[0]
        self.assertEqual(sample["img"][:, 0, 12, 0].tolist(), [1, 2, 3])
        self.assertEqual(sample["track_id"].tolist(), [8, 7])
        self.assertEqual(sample["future_mask"].tolist(), [False, True])
        torch.testing.assert_close(sample["bboxes"][1], torch.tensor([.3, .5, .1, .2]))
        torch.testing.assert_close(sample["future_bboxes"][1], torch.tensor([.5, .5, .1, .2]))
        self.assertFalse(self.clips[2]["future_mask"].any())
        self.assertEqual(self.clips[3]["dt"], 3 / 5)
        self.assertFalse(self.clips[3]["future_mask"].any())

    def test_missing_history_is_never_bridged(self):
        path = self.root / "train.jsonl"
        lines = path.read_text().splitlines()
        path.write_text("\n".join(lines[:2] + lines[3:]))
        self.assertEqual(MOTClips(self.root).keys, [("b", 3), ("b", 4), ("b", 5)])

    def test_seconds_are_rounded_using_each_camera_fps(self):
        clips = MOTClips(self.root, imgsz=32, interval=0.31)
        self.assertEqual(clips.strides, {"a": 1, "b": 2})
        self.assertEqual(clips.keys[-1], ("b", 5))
        self.assertEqual(clips[-1]["history_dt"], 0.8)
        self.assertEqual(clips[-1]["img"][:, 0, 12, 0].tolist(), [1, 3, 5])
        control = MOTClips(self.root, imgsz=32, match_interval=0.31)
        self.assertEqual(clips.keys, control.keys)
        self.assertEqual(control[-1]["img"][:, 0, 12, 0].tolist(), [3, 4, 5])
        with self.assertRaises(ValueError):
            MOTClips(self.root, interval=-1)

    def test_empty_targets_and_batch(self):
        self.clips.frames["b", 3]["objects"] = []
        batch = collate_clips([self.clips[0], self.clips[3], self.clips[4]])
        self.assertEqual(batch["batch_idx"].tolist(), [0, 0, 2])
        self.assertEqual(batch["img"].shape, (3, 3, 3, 32, 32))
        self.assertEqual(batch["bboxes"].shape, (3, 4))

    def test_constant_velocity(self):
        n, stationary, _, moving, iou = evaluate(self.clips)["all"]
        self.assertEqual(n, 1)
        self.assertAlmostEqual(stationary, 6.4)
        self.assertAlmostEqual(moving, 0)
        self.assertAlmostEqual(iou, 1)


class ConversionTests(unittest.TestCase):
    def test_box_clipping(self):
        self.assertEqual(mot_to_yolo_bbox(1, 1, 10, 10, 10, 10), [.5, .5, 1, 1])
        self.assertEqual(mot_to_yolo_bbox(-1, 1, 4, 10, 10, 10), [.1, .5, .2, 1])
        self.assertIsNone(mot_to_yolo_bbox(11, 1, 4, 10, 10, 10))

    @patch("transform_data.SPLITS", {"train": ("01",), "val": ("02",)})
    def test_leak_does_not_publish_partial_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for s in ["01", "02"]:
                d = root / f"MOT17-{s}-FRCNN"
                (d / "gt").mkdir(parents=True)
                (d / "img1").mkdir()
                (d / "seqinfo.ini").write_text("[Sequence]\nimWidth=32\nimHeight=16\nframeRate=30\nseqLength=1")
                (d / "gt/gt.txt").write_text("1,1,1,1,4,4,1,1,0.5")
                cv2.imwrite(str(d / "img1/000001.jpg"), np.zeros((16, 32, 3), np.uint8))
            with self.assertRaisesRegex(ValueError, "Duplicate image"):
                convert_mot17_to_yolo(root, root / "out")
            self.assertFalse((root / "out").exists())


if __name__ == "__main__":
    unittest.main()
