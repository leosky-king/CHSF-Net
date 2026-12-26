import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from train import CHSFTrainer, PAPER_SEEDS, init_seeds, model_yaml
from ultralytics.nn.AddModules.CHSFNet import DTKPHH, PYHBZQ, DTSQZQ
from ultralytics.nn.tasks import DetectionModel


CONFIG = Path(__file__).resolve().parents[1] / "improve_multimodal" / "yolo11"


class TestCHSFNet(unittest.TestCase):
    def test_sxjcmkrh_without_dtkphh(self):
        for tag, fd_count in (("II", 0), ("V", 3)):
            with self.subTest(config=tag):
                torch.manual_seed(42)
                net = DetectionModel(str(CONFIG / f"yolo11n-CHSF-Net-{tag}.yaml"), nc=1, verbose=False)
                self.assertEqual(sum(isinstance(m, PYHBZQ) for m in net.model), fd_count)
                self.assertFalse(any(isinstance(m, DTKPHH) for m in net.model))
                self.assertEqual(net.model[37].f, [36, 25])
                self.assertEqual(net.model[40].f, 37)
                self.assertEqual(net.model[46].f, [37, 42, 45])
                self.assertFalse(list(net.model[37].parameters()))
                features = {}

                def capture(m, args, y):
                    features[m.i] = y

                hooks = [net.model[i].register_forward_hook(capture) for i in (25, 36, 37)]
                try:
                    outputs = net.train()(torch.rand(2, 6, 128, 128))
                finally:
                    for hook in hooks:
                        hook.remove()
                torch.testing.assert_close(features[37], features[36] + F.avg_pool2d(features[25], 2, 2))
                loss = sum(y.square().mean() for y in outputs)
                grad = torch.autograd.grad(loss, net.model[25].spatial_gate.weight)[0]
                self.assertTrue(torch.isfinite(grad).all())
                self.assertGreater(grad.abs().sum().item(), 0)

    def test_dtkphh_fig5_paths(self):
        torch.manual_seed(42)
        mixer = DTKPHH(12, 20, 4, 8, groups=4)
        inputs = [
            torch.randn(2, 12, 8, 12, requires_grad=True),
            torch.randn(2, 20, 4, 6, requires_grad=True),
            torch.randn(2, 4, 16, 24, requires_grad=True),
        ]
        gconv, ms_dyt, relu = mixer.context
        residual_conv, res_dyt = mixer.shortcut
        self.assertIsInstance(relu, nn.ReLU)
        self.assertEqual(sum(isinstance(m, DTSQZQ) for m in mixer.modules()), 5)
        self.assertEqual((gconv.conv3.groups, gconv.conv5.groups), (2, 2))
        self.assertEqual((gconv.conv3.in_channels, gconv.conv5.in_channels), (4, 4))
        self.assertEqual((gconv.conv3.kernel_size, gconv.conv5.kernel_size), ((3, 3), (5, 5)))

        def pointwise(conv, x):
            self.assertIsInstance(conv, nn.Conv2d)
            self.assertEqual(conv.kernel_size, (1, 1))
            return F.conv2d(x, conv.weight, conv.bias)

        def dyt(layer, x):
            return torch.tanh(layer.alpha * x) + layer.beta

        with torch.no_grad():
            aligned = [
                F.interpolate(pointwise(branch.project, x), (8, 12), mode="bilinear", align_corners=False)
                for branch, x in zip((mixer.freq_align, mixer.skip_align, mixer.shallow_align), inputs)
            ]
            cat = torch.cat(aligned, dim=1)
            enhanced = F.relu(dyt(mixer.dyt1, pointwise(mixer.mix1, cat)))
            fused = F.relu(dyt(mixer.dyt2, pointwise(mixer.mix2, enhanced)))
            attention = torch.sigmoid(pointwise(mixer.att_freq, aligned[0]) + pointwise(mixer.att_skip, aligned[1]))
            x3, x5 = (attention * fused).chunk(2, dim=1)
            c3 = F.conv2d(x3, gconv.conv3.weight, padding=1, groups=2)
            c5 = F.conv2d(x5, gconv.conv5.weight, padding=2, groups=2)
            ms = F.relu(dyt(ms_dyt, torch.cat((c3, c5), dim=1)))
            residual = dyt(res_dyt, pointwise(residual_conv, cat))
            expected = dyt(mixer.output_dyt, ms + residual)
        output = mixer(inputs)
        torch.testing.assert_close(output, expected)
        output.square().mean().backward()
        for x in [*inputs, *mixer.parameters()]:
            self.assertIsNotNone(x.grad)
            self.assertTrue(torch.isfinite(x.grad).all())
            self.assertGreater(x.grad.abs().sum().item(), 0)

    def test_dtkphh_group_configuration(self):
        for groups in (0, 1, 5):
            with self.subTest(groups=groups), self.assertRaisesRegex(ValueError, "groups"):
                DTKPHH(12, 12, 4, 12, groups=groups)
        gconv = DTKPHH(12, 12, 4, 12, groups=3).context[0]
        self.assertEqual((gconv.conv3.groups, gconv.conv5.groups), (1, 2))
        self.assertEqual((gconv.conv3.in_channels, gconv.conv5.in_channels), (4, 8))
        self.assertEqual(gconv(torch.randn(1, 12, 7, 9)).shape, (1, 12, 7, 9))

    def test_gate_preserves_complex_pairs(self):
        gate = PYHBZQ(8).high_enhance
        coeffs = torch.randn(2, 8, 6, 7, 5, 2, requires_grad=True)
        enhanced = gate(coeffs)
        self.assertEqual(enhanced.shape, coeffs.shape)
        rotated = torch.stack((-coeffs[..., 1], coeffs[..., 0]), dim=-1)
        expected = torch.stack((-enhanced[..., 1], enhanced[..., 0]), dim=-1)
        torch.testing.assert_close(gate(rotated), expected)
        enhanced.square().mean().backward()
        self.assertTrue(torch.isfinite(coeffs.grad).all())
        self.assertGreater(gate.spatial_project.weight.grad.abs().sum().item(), 0)

    def test_zero_variance_backward(self):
        module = PYHBZQ(8)
        inputs = [torch.zeros(2, 8, 16, 20, requires_grad=True) for _ in range(2)]
        output = module(inputs)
        self.assertEqual(output.shape, inputs[0].shape)
        output.mean().backward()
        for x in [*inputs, *module.parameters()]:
            self.assertIsNotNone(x.grad)
            self.assertTrue(torch.isfinite(x.grad).all())

    def test_independent_backbones_for_paper_runs(self):
        trainer = object.__new__(CHSFTrainer)
        trainer.data = {"nc": 1}
        trainer.args = SimpleNamespace(pretrained=False, resume=False)
        for config in ("VIII", "CBAM"):
            cfg = model_yaml(config)
            starts = {}
            for seed in (*PAPER_SEEDS, PAPER_SEEDS[0]):
                init_seeds(seed, deterministic=True)
                model = trainer.get_model(cfg=cfg, verbose=False)
                ir, vis = (model.model[k].conv.weight for k in (3, 14))
                self.assertNotEqual(ir.data_ptr(), vis.data_ptr())
                self.assertFalse(torch.equal(ir, vis))
                for index, weight in enumerate((ir, vis)):
                    self.assertTrue(weight.requires_grad)
                    if (seed, index) in starts:
                        torch.testing.assert_close(weight, starts[seed, index], rtol=0, atol=0)
                    else:
                        for (old_seed, branch), first in starts.items():
                            if branch == index and seed != old_seed:
                                self.assertFalse(torch.equal(weight, first))
                        starts[seed, index] = weight.detach().clone()

    def test_full_model_forward(self):
        net = DetectionModel(model_yaml("VIII"), nc=1, verbose=False).eval()
        outputs = {}

        def record(module, inputs, output):
            outputs[module.i] = tuple(output.shape)

        expected = {
            26: (1, 128, 80, 80),
            27: (1, 128, 40, 40),
            28: (1, 256, 20, 20),
            37: (1, 64, 80, 80),
            38: (1, 128, 40, 40),
            39: (1, 256, 20, 20),
            42: (1, 128, 40, 40),
            45: (1, 256, 20, 20),
        }
        for i, sources in enumerate(([26, 36, 25], [27, 33, 25], [28, 30, 25]), start=37):
            mixer = net.model[i]
            self.assertIsInstance(mixer, DTKPHH)
            self.assertEqual(mixer.f, sources)
            gconv = mixer.context[0]
            self.assertEqual((gconv.conv3.groups, gconv.conv5.groups), (4, 4))
        for i in expected:
            net.model[i].register_forward_hook(record)
        with torch.no_grad():
            prediction = net(torch.rand(1, 6, 640, 640))[0]
        self.assertEqual(net.model[46].f, [37, 42, 45])
        self.assertEqual(outputs, expected)
        self.assertEqual(tuple(prediction.shape), (1, 5, 8400))
        self.assertTrue(torch.isfinite(prediction).all())
