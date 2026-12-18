"""Verify the priors, spatial derivative, independent frame resets and graph replay."""

import math
import unittest
from pathlib import Path

import numpy as np
import torch

from eitplus import METHODS, QuantEIT, RSIP, Settings, Solver, tv_gradient


class PriorTests(unittest.TestCase):
    def test_circuit_feature_order_and_voltage_independence(self):
        model = QuantEIT(3, 4)
        with torch.no_grad():
            model.angles.copy_(torch.tensor([[0.0, math.pi], [math.pi / 3, 0.0]]))
            model.readout.weight.copy_(torch.eye(4))
        expected = torch.tensor([1.0, -1.0, 0.5, 0.5])
        self.assertFalse(model.voltage_dependent)
        for voltage in (torch.zeros(3), torch.ones(3)):
            torch.testing.assert_close(model.offset(voltage), expected)

    def test_rsip_conditions_on_each_voltage(self):
        model = RSIP(2, 2, hidden=2)
        with torch.no_grad():
            model.encoder.weight.copy_(torch.eye(2))
            model.encoder.bias.zero_()
            model.readout.weight.copy_(torch.eye(2))
        self.assertTrue(model.voltage_dependent)
        torch.testing.assert_close(model.offset(torch.zeros(2)), torch.zeros(2))
        y = torch.tensor([-2.0, 3.0])
        torch.testing.assert_close(model.offset(y), torch.tensor([-0.02, 3.0]))

    def test_bias_only_matches_full_output_and_bias_gradient(self):
        y = torch.tensor([0.1, -0.2, 0.4])
        for prior in (QuantEIT, RSIP):
            with self.subTest(prior=prior.__name__):
                model = prior(3, 8, scale=1.5)
                full = model(y)
                self.assertEqual(full.shape, (8,))
                full.sum().backward()
                for parameter in model.parameters():
                    self.assertIsNotNone(parameter.grad)
                    self.assertTrue(torch.isfinite(parameter.grad).all())
                offset = model.offset(y).detach()
                bias = model.bias.detach().clone().requires_grad_()
                reduced = model.activate(offset + bias)
                torch.testing.assert_close(reduced, full)
                torch.testing.assert_close(full, 1.5 * (torch.sigmoid(offset + bias) - 0.5))
                reduced.sum().backward()
                torch.testing.assert_close(bias.grad, model.bias.grad)

    def test_rejects_batched_or_truncated_input(self):
        for model in (QuantEIT(3, 4), RSIP(3, 4)):
            for voltage in (torch.zeros(1, 3), torch.zeros(2)):
                with self.assertRaises(ValueError):
                    model(voltage)


class ReconstructionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        with np.load(Path(__file__).with_name("figure4.npz"), allow_pickle=False) as data:
            cls.A, cls.cal, cls.frames, cls.weights = (
                torch.from_numpy(data[k]) for k in ("A", "y_cal", "y", "weights")
            )
        cls.cfg = Settings(tv_steps=17, calibration_steps=30, full_steps=20, bias_steps=13)

    def test_tv_gradient(self):
        for x in [torch.randn(8, 8, dtype=torch.float64), torch.zeros(8, 8)]:
            x.requires_grad_()
            dx = torch.diff(x, dim=1, append=x[:, -1:])
            dy = torch.diff(x, dim=0, append=x[-1:, :])
            penalty = (dx.square() + dy.square() + 1e-10).sqrt().mean()
            torch.testing.assert_close(torch.autograd.grad(penalty, x)[0], tv_gradient(x))

    def test_tv_equivalence(self):
        baseline = Solver("TV", self.A, settings=self.cfg)
        reduced = Solver("TV+", self.A, settings=self.cfg)
        for y in self.frames:
            torch.testing.assert_close(baseline(y), reduced(y), atol=4e-5, rtol=1e-4)

    def test_independent_frames(self):
        for method in METHODS:
            with self.subTest(method=method):
                solve = Solver(method, self.A, self.cal, weights=self.weights, settings=self.cfg)
                original = solve(self.frames[0])
                first = original.clone()
                other = solve(self.frames[1])
                self.assertEqual(first.shape, (32, 32))
                self.assertTrue(torch.isfinite(first).all())
                self.assertFalse(torch.allclose(first, other))
                torch.testing.assert_close(original, first)
                torch.testing.assert_close(solve(self.frames[0]), first)

    def test_calibration_and_shape_checks(self):
        for method in ("QuantEIT+", "R-SIP+"):
            with self.assertRaises(ValueError):
                Solver(method, self.A)
        with self.assertRaises(ValueError):
            Solver("TV+", self.A, graph=True)
        with self.assertRaises(ValueError):
            Solver("TV", self.A)(self.frames[0, :-1])

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is optional")
    def test_graph_and_eager_match_with_partial_final_block(self):
        A, cal, weights = self.A.cuda(), self.cal.cuda(), self.weights.cuda()
        for method in ("TV+", "R-SIP+", "QuantEIT+"):
            with self.subTest(method=method):
                opts = dict(weights=weights, settings=self.cfg)
                eager = Solver(method, A, cal, **opts)
                graph = Solver(method, A, cal, graph=True, **opts)
                for frame in self.frames[[0, 2, 0]].cuda():
                    torch.testing.assert_close(graph(frame), eager(frame), rtol=1e-4, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
