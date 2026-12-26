import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import evaluate
import train
from ultralytics.models.yolo.detect import DetectionValidator


class TestProtocol(unittest.TestCase):
    @patch("evaluate.YOLO")
    def test_reject_reordered_classes(self, yolo):
        with tempfile.TemporaryDirectory() as td:
            weights = Path(td) / "last.pt"
            weights.touch()
            data = Path(td) / "data.yaml"
            data.write_text("test: images/test\nnames: [car, person]\n", encoding="utf-8")
            yolo.return_value.names = {0: "person", 1: "car"}
            with self.assertRaisesRegex(ValueError, "class mappings"):
                evaluate.evaluate(weights, data)
            yolo.return_value.val.assert_not_called()

    @patch("train.YOLO")
    def test_identical_training_options(self, yolo):
        with tempfile.TemporaryDirectory() as td:
            data = Path(td) / "example.yaml"
            data.write_text("train: images/train\nval: null\ntest: images/test\n", encoding="utf-8")
            runs = []
            for config in ("VIII", "CBAM"):
                train.train_one(config, 42, data=data)
                opts = yolo.return_value.train.call_args.kwargs.copy()
                self.assertIn("seed42", opts.pop("name"))
                self.assertEqual((opts["val"], opts["split"]), (False, "test"))
                runs.append(opts)
            self.assertEqual(runs[0], runs[1])
            data.write_text("train: images/train\nval: images/val\ntest: images/test\n", encoding="utf-8")
            train.train_one("VIII", 42, data=data)
            opts = yolo.return_value.train.call_args.kwargs
            self.assertEqual((opts["val"], opts["split"]), (True, "val"))

    def test_fixed_confidence_is_rematched_and_macro_averaged(self):
        with tempfile.TemporaryDirectory() as td:
            val = DetectionValidator(save_dir=Path(td), args={"task": "detect", "conf": 0.001, "plots": False})
            val.device = torch.device("cpu")
            val.training = False
            val.data = {}
            val.init_metrics(type("Model", (), {"names": {0: "a", 1: "b"}})())
            labels = {
                "cls": torch.tensor([0, 1, 1]),
                "bbox": torch.tensor([[0, 0, 10, 10], [20, 20, 30, 30], [40, 40, 50, 50]]).float(),
                "imgsz": (64, 64), "ori_shape": (64, 64), "ratio_pad": ((1.0, 1.0), (0, 0)),
            }
            pred = torch.tensor([[0, 0, 10, 10, 0.20, 0], [0, 0, 9, 9, 0.25, 0],
                                 [20, 20, 30, 30, 0.90, 1], [51, 51, 60, 60, 0.80, 1],
                                 [11, 11, 15, 15, 0.85, 1]])
            with patch.object(val, "_prepare_batch", return_value=labels):
                val.update_metrics([pred], {})
            val.get_stats()
            result = json.loads((Path(td) / "f1_025.json").read_text(encoding="utf-8"))
            self.assertAlmostEqual(result["P@0.25"], 2 / 3)
            self.assertAlmostEqual(result["R@0.25"], 3 / 4)
            self.assertAlmostEqual(result["F1@0.25"], 12 / 17)
            self.assertTrue(np.isfinite(result["best_conf"]))
