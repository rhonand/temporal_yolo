"""Stage-two checks use synthetic weights and never take an optimizer step."""
import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn

from train_temporal import MotionStopper, freeze_for_motion


def tiny_model():
    model = nn.Module()
    model.detector = nn.Sequential(nn.Linear(3, 4), nn.BatchNorm1d(4))
    model.fusion = nn.Linear(4, 4)
    model.motion = nn.Linear(4, 2)
    return model


class StageTwoTests(unittest.TestCase):
    def test_restore_frozen_path_but_keep_new_head(self):
        model = tiny_model()
        source = tiny_model().state_dict()
        source["detector.1.running_mean"].fill_(2.)
        source["motion.weight"].fill_(99.)
        fresh = {k: v.clone() for k, v in model.state_dict().items() if k.startswith("motion.")}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "source.pth"
            torch.save(source, path)
            freeze_for_motion(model, path)
        model.motion.train()
        self.assertFalse(model.detector.training)
        self.assertFalse(model.fusion.training)
        for name, p in model.named_parameters():
            self.assertEqual(p.requires_grad, name.startswith("motion."))
        y = model.motion(model.fusion(model.detector(torch.ones(4, 3))))
        y.sum().backward()
        for name, tensor in model.state_dict().items():
            self.assertTrue(torch.equal(tensor, fresh.get(name, source[name])))
        self.assertIsNotNone(model.motion.weight.grad)
        self.assertIsNone(model.fusion.weight.grad)

    def test_incomplete_fusion_checkpoint_is_rejected(self):
        source = tiny_model().state_dict()
        del source["fusion.weight"]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "incomplete.pth"
            torch.save(source, path)
            with self.assertRaisesRegex(RuntimeError, "fusion.weight"):
                freeze_for_motion(tiny_model(), path)

    def test_motion_patience_resets_only_on_lower_error(self):
        stopper = MotionStopper(5)
        for epoch, error in enumerate([80, 79, 79, 81, 77, 78, 77, 78, 80, 81], 1):
            self.assertEqual(stopper.update(epoch, error), epoch in (1, 2, 5))
            self.assertEqual(stopper.stopped, epoch == 10)
        self.assertEqual((stopper.best_epoch, stopper.best), (5, 77))

    def test_invalid_metrics_and_disabled_patience(self):
        for error in [None, float("inf"), float("nan")]:
            with self.assertRaises(ValueError):
                MotionStopper(5).update(1, error)
        disabled = MotionStopper(0)
        self.assertTrue(disabled.update(1, 80))
        self.assertFalse(disabled.update(2, None))
        self.assertFalse(disabled.update(3, 80))
        self.assertFalse(disabled.stopped)
