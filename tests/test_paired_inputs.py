import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
import torch

import train
from ultralytics.data.augment import Albumentations, Format, RandomHSV, RandomPerspective
from ultralytics.data.base import BaseDataset
from ultralytics.data.build import build_dataloader, load_inference_source
from ultralytics.engine.predictor import BasePredictor
from ultralytics.nn.AddModules.multimodal import Multiin


class TestPairedInputs(unittest.TestCase):
    def test_file_cache_and_inference_agree(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "my_images"
            vis = root / "images" / "test" / "images_01.png"
            ir = root / "image" / "test" / vis.name
            vis.parent.mkdir(parents=True)
            ir.parent.mkdir(parents=True)
            bgr = np.full((64, 64, 3), (12, 34, 213), np.uint8)
            self.assertTrue(cv2.imwrite(str(vis), bgr))
            self.assertTrue(cv2.imwrite(str(ir), np.full((64, 64), 47, np.uint8)))
            ds = SimpleNamespace(ims=[None], im_files=[str(vis)], npy_files=[vis.with_suffix(".npy")],
                                 hyp=SimpleNamespace(ch=6), imgsz=64, augment=False)
            pair = BaseDataset.load_image(ds, 0)[0]
            BaseDataset.cache_images_to_disk(ds, 0)
            np.testing.assert_array_equal(BaseDataset.load_image(ds, 0)[0], pair)
            raw = next(iter(load_inference_source(str(vis), channels=6)))[1]
            np.testing.assert_array_equal(raw[0], pair)
            single = next(iter(load_inference_source(str(vis), channels=3)))[1]
            np.testing.assert_array_equal(single[0], bgr)
            tensor = Format(bgr=0)._format_img(pair).unsqueeze(0)
            self.assertEqual(Multiin(1)(tensor)[0, :, 0, 0].tolist(), [47, 47, 47])
            self.assertEqual(Multiin(2)(tensor)[0, :, 0, 0].tolist(), [213, 34, 12])
            predictor = BasePredictor.__new__(BasePredictor)
            predictor.args = SimpleNamespace(rect=False)
            predictor.device, predictor.imgsz = "cpu", (64, 64)
            predictor.model = SimpleNamespace(fp16=False, pt=True, stride=32)
            torch.testing.assert_close(predictor.preprocess(raw), tensor.float() / 255)
            torch.testing.assert_close(predictor.preprocess(tensor.float() / 255), tensor.float() / 255)
            self.assertTrue(cv2.imwrite(str(ir), np.zeros((32, 64), np.uint8)))
            with self.assertRaisesRegex(ValueError, "equal shapes"):
                BaseDataset.load_image(ds, 0)
            self.assertTrue(cv2.imwrite(str(ir), bgr))
            with self.assertRaisesRegex(ValueError, "grayscale infrared"):
                BaseDataset.load_image(ds, 0)

    def test_rect_controls_prediction_padding(self):
        predictor = BasePredictor.__new__(BasePredictor)
        predictor.model = SimpleNamespace(pt=True, stride=32)
        predictor.imgsz = (640, 640)
        pair = np.zeros((280, 380, 6), dtype=np.uint8)
        for rect, height in ((False, 640), (True, 480)):
            predictor.args = SimpleNamespace(rect=rect)
            self.assertEqual(predictor.pre_transform([pair])[0].shape, (height, 640, 6))

    def test_color_transforms_keep_ir_unchanged(self):
        pair = np.full((8, 8, 6), [47, 47, 47, 30, 60, 120], np.uint8)
        vis = pair[..., 3:].copy()
        hsv = RandomHSV(hgain=0, sgain=0, vgain=0.4)
        with patch("numpy.random.uniform", return_value=np.array([0.0, 0.0, 1.0])):
            result = hsv({"img": pair.copy()})["img"]
            reference = hsv({"img": vis.copy()})["img"]
        np.testing.assert_array_equal(result[..., :3], pair[..., :3])
        np.testing.assert_array_equal(result[..., 3:], reference)
        self.assertFalse(np.array_equal(vis, reference))
        optional = Albumentations.__new__(Albumentations)
        optional.p, optional.contains_spatial = 1.0, False
        optional.transform = lambda image: {"image": 255 - image}
        result = optional({"img": pair.copy()})["img"]
        np.testing.assert_array_equal(result[..., :3], pair[..., :3])
        np.testing.assert_array_equal(result[..., 3:], 255 - vis)

    def test_joint_geometry_and_padding(self):
        image = np.arange(32 * 32 * 3, dtype=np.uint8).reshape(32, 32, 3)
        for perspective in (0, 0.0001):
            op = RandomPerspective(degrees=0, translate=0, scale=0, shear=0, perspective=perspective)
            op.size = (48, 48)
            result, _, _ = op.affine_transform(np.concatenate([image, image], -1), (8, 8))
            np.testing.assert_array_equal(result[..., :3], result[..., 3:])
            self.assertEqual(result[0, 0].tolist(), [114] * 6)

    def test_seed_controls_shuffle(self):
        def order(seed):
            ds = torch.utils.data.TensorDataset(torch.arange(32))
            ds.hyp = SimpleNamespace(seed=seed)
            return torch.cat([batch[0] for batch in build_dataloader(ds, 8, 0)]).tolist()

        self.assertEqual(order(42), order(42))
        self.assertNotEqual(order(42), order(123))

    @patch("train.YOLO")
    def test_entry_point_seeds(self, yolo):
        train.main([])
        self.assertEqual(yolo.return_value.train.call_args.kwargs["seed"], 42)
        yolo.reset_mock()
        train.main(["--config", "V", "--all-seeds"])
        calls = [c.kwargs for c in yolo.return_value.train.call_args_list]
        self.assertEqual(yolo.call_count, 3)
        self.assertEqual([c["seed"] for c in calls], [42, 123, 2026])
        self.assertTrue(all(c["deterministic"] for c in calls))
        for c in calls:
            self.assertFalse(c["pretrained"] or c["resume"] or c["rect"])
            self.assertEqual((c["epochs"], c["patience"], c["batch"], c["imgsz"]), (200, 0, 16, 640))
            self.assertEqual((c["lr0"], c["cos_lr"], c["optimizer"]), (0.01, True, "SGD"))
        self.assertEqual(len({c["name"] for c in calls}), 3)
        self.assertTrue(all(c.args[0].endswith("yolo11n-CHSF-Net-V.yaml") for c in yolo.call_args_list))
