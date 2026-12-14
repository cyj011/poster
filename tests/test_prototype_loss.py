"""Tests for leave-one-out class prototype compactness loss."""

import unittest

import torch

from utils import leave_one_out_prototype_loss


class PrototypeLossTests(unittest.TestCase):
    def test_loss_is_finite_and_backpropagates_with_singleton_class(self):
        features = torch.tensor(
            [[1.0, 0.0], [0.8, 0.2], [-1.0, 0.0], [-0.8, -0.2], [0.0, 1.0]],
            requires_grad=True,
        )
        labels = torch.tensor([0, 0, 1, 1, 2])

        loss = leave_one_out_prototype_loss(features, labels)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertIsNotNone(features.grad)
        self.assertGreater(features.grad.abs().sum().item(), 0)

    def test_batch_with_only_singletons_returns_differentiable_zero(self):
        features = torch.randn(3, 4, requires_grad=True)
        loss = leave_one_out_prototype_loss(features, torch.tensor([0, 1, 2]))
        self.assertEqual(loss.item(), 0.0)
        loss.backward()
        self.assertIsNotNone(features.grad)


if __name__ == "__main__":
    unittest.main()
