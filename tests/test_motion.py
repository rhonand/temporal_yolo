import unittest
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch

from motion_metrics import MotionMetrics, decode_motion, flow_displacement
from temporal_model import TemporalYOLO, motion_loss
from compare_motion import compare


class MotionTests(unittest.TestCase):
    def test_paired_errors_require_same_frame_track_and_sequence(self):
        row = dict(static_px=8., forecast_px=3., forecast_iou=.5)
        a = {("09", 1, 7): row, ("09", 3, 7): row}
        b = {("11", 1, 7): row, ("09", 3, 7): dict(row, forecast_px=2.)}
        results = compare(a, b)
        self.assertEqual(results[-1]["common"], 1)
        self.assertEqual(results[-1]["b_minus_a_px"], -1.)
        with self.assertRaises(ValueError):
            compare(a, {("09", 1, 8): row})

    def test_evaluation_recovers_time_grid(self):
        from train_temporal import restore_eval_settings
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = dict(motion=True, horizon=0.75, interval=0.1, match_interval=0.2)
            (root / "args.json").write_text(json.dumps(settings))
            args = SimpleNamespace(evaluate=root / "best_motion.pth", horizon=None, interval=None,
                                   match_interval=None, motion=False)
            restore_eval_settings(args)
            self.assertTrue(args.motion)
            self.assertEqual((args.horizon, args.interval, args.match_interval), (0.75, 0.1, 0.2))
            args.horizon = 1.0
            with self.assertRaises(ValueError):
                restore_eval_settings(args)

    def test_flow_direction_and_horizon(self):
        previous = np.random.default_rng(42).integers(0, 256, (128, 128, 3), dtype=np.uint8)
        current = cv2.warpAffine(previous, np.float32([[1, 0, 3], [0, 1, -2]]), (128, 128))
        boxes = np.array([[64., 64., 48., 48.]])
        displacement = flow_displacement(previous, current, boxes, 2)
        np.testing.assert_allclose(displacement, [[6., -4.]], atol=0.2)
        blank = np.zeros_like(previous)
        np.testing.assert_array_equal(flow_displacement(blank, blank, boxes, 2), [[0., 0.]])

    def test_local_indices_missing_future_and_empty_image(self):
        # Images contain 2, 0 and 1 targets. Local ID 0 has a different meaning in image 2.
        batch = dict(batch_idx=torch.tensor([0, 0, 2]), bboxes=torch.zeros(3, 4),
                     future_bboxes=torch.tensor([[.3, 0, 0, 0], [.2, .1, 0, 0], [-.2, 0, 0, 0]]),
                     future_mask=torch.tensor([False, True, True]))
        positive = torch.tensor([[1, 1], [0, 0], [1, 0]], dtype=torch.bool)
        gt = torch.tensor([[0, 1], [0, 0], [0, 0]])
        delta = torch.zeros(3, 2, 2, requires_grad=True)
        loss = motion_loss(delta, batch, positive, gt)
        loss.backward()
        self.assertEqual(delta.grad[0, :, 0].abs().sum().item(), 0)
        self.assertEqual(delta.grad[1].abs().sum().item(), 0)
        self.assertLess(delta.grad[0, 0, 1].item(), 0)
        self.assertGreater(delta.grad[2, 0, 0].item(), 0)
        batch["future_mask"].zero_()
        self.assertEqual(motion_loss(delta, batch, positive, gt).item(), 0)
        empty = {k: v[:0] for k, v in batch.items()}
        blank = motion_loss(delta, empty, torch.zeros_like(positive), gt)
        blank.backward()
        self.assertEqual(blank.item(), 0)

    def test_nms_preserves_shift_and_metrics_undo_padding(self):
        # Two overlapping detections. Only the more confident box should survive.
        boxes = torch.tensor([[[50., 50.], [50., 50.], [20., 20.], [20., 20.], [.7, .9]]])
        shifts = torch.tensor([[[-.1, .1], [0., 0.]]])
        pred = decode_motion(((boxes, {}), shifts), 100)
        torch.testing.assert_close(pred[0]["extra"], torch.tensor([[10., 0.]]))
        batch = dict(img=torch.zeros(1, 3, 100, 100), sequence=["09"], batch_idx=torch.tensor([0]),
                     bboxes=torch.tensor([[.5, .5, .2, .2]]), future_bboxes=torch.tensor([[.6, .5, .2, .2]]),
                     future_mask=torch.tensor([True]), ratio_pad=[((.5, .5), (0, 25))])
        metrics = MotionMetrics()
        metrics.update(pred, batch)
        result = metrics.results()
        self.assertEqual(result["motion/09/matches"], 1)
        self.assertAlmostEqual(result["motion/all/static_px"], 20, places=4)
        self.assertAlmostEqual(result["motion/all/forecast_px"], 0, places=4)
        self.assertAlmostEqual(result["motion/all/forecast_iou"], 1, places=4)
        batch["future_mask"].zero_()
        masked = MotionMetrics()
        masked.update(pred, batch)
        self.assertIsNone(masked.results()["motion/all/forecast_px"])

    @unittest.skipUnless(Path("runs/detect/mot17_v2_epoch1/weights/best.pt").exists(), "Train baseline first")
    def test_head_anchor_count_and_joint_gradient(self):
        from temporal_data import MOTClips, collate_clips

        model = TemporalYOLO("runs/detect/mot17_v2_epoch1/weights/best.pt", motion=True).train()
        clips = MOTClips(imgsz=320, interval=0.2)
        batch = collate_clips([clips[0], clips[1]])
        output = model(batch["img"].float() / 255)
        self.assertEqual(output[0]["scores"].shape[2], output[1].shape[2])
        self.assertEqual(output[1].abs().sum().item(), 0)
        detection, motion = model.loss(output, batch)
        self.assertGreater(motion.item(), 0)
        (detection + motion).backward()
        self.assertTrue(any(h[-1].weight.grad.abs().sum() > 0 for h in model.motion.heads))
        self.assertTrue(any(layer.weight.grad.abs().sum() > 0 for layer in model.fusion.values()))
