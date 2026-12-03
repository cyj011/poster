"""Residual head contracts without datasets or pretrained weights."""

import io
import unittest
from unittest.mock import patch

import torch
from torch import nn

from data_preprocessing.sam import SAM
from models.emotion_hyp import ClassificationHead, LowRankBilinearHead, pyramid_trans_expr
from test_spatial_adaptor import FakeBackbone, FakeLandmarks


class LowRankBilinearTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(123)
        torch.set_num_threads(1)

    def test_initial_logits_equal_seeded_linear(self):
        baseline = ClassificationHead(32, 7)
        torch.manual_seed(123)
        head = LowRankBilinearHead(32, 7, rank=8)
        features = torch.randn(4, 32)
        torch.testing.assert_close(head(features), baseline(features), rtol=0, atol=0)

    def test_gradients_reach_factors_after_first_update(self):
        head = LowRankBilinearHead(32, 8, rank=8)
        optimizer = torch.optim.SGD(head.parameters(), lr=0.1)
        features = torch.randn(6, 32, requires_grad=True)
        labels = torch.arange(6)
        nn.functional.cross_entropy(head(features), labels).backward()
        self.assertGreater(head.residual.weight.grad.abs().sum().item(), 0)
        optimizer.step()
        optimizer.zero_grad()
        nn.functional.cross_entropy(head(features), labels).backward()
        for name, parameter in head.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            self.assertTrue(torch.isfinite(parameter.grad).all(), name)
            self.assertGreater(parameter.grad.abs().sum().item(), 0, name)
        self.assertTrue(torch.isfinite(features.grad).all())
        self.assertFalse(torch.equal(head(features), head.linear(features)))

    def test_bfloat16_autocast_and_sam(self):
        head = LowRankBilinearHead(32, 7, rank=8)
        optimizer = SAM(head.parameters(), torch.optim.Adam, lr=1e-3)
        features, labels = torch.randn(4, 32), torch.tensor([0, 1, 2, 3])
        for step in (optimizer.first_step, optimizer.second_step):
            with torch.autocast('cpu', dtype=torch.bfloat16):
                loss = nn.functional.cross_entropy(head(features), labels)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            step(zero_grad=True)
        self.assertGreater(head.residual.weight.abs().sum().item(), 0)
        self.assertTrue(all(torch.isfinite(p).all() for p in head.parameters()))

    def test_checkpoint_roundtrip_nonzero_residual(self):
        head = LowRankBilinearHead(32, 8, rank=8).eval()
        nn.init.normal_(head.residual.weight, std=0.01)
        buffer = io.BytesIO()
        torch.save(head.state_dict(), buffer)
        buffer.seek(0)
        restored = LowRankBilinearHead(32, 8, rank=8).eval()
        restored.load_state_dict(torch.load(buffer, weights_only=True), strict=True)
        features = torch.randn(3, 32)
        torch.testing.assert_close(head(features), restored(features))

    def test_invalid_dimensions(self):
        with self.assertRaises(ValueError):
            LowRankBilinearHead(32, 7, rank=0)

    def test_poster_seven_and_eight_classes(self):
        for classes in (7, 8):
            with self.subTest(classes=classes), \
                 patch('models.emotion_hyp.MobileFaceNet', return_value=FakeLandmarks()), \
                 patch('models.emotion_hyp.Backbone', return_value=FakeBackbone()), \
                 patch('models.emotion_hyp.torch.load', return_value={'state_dict': {}}):
                model = pyramid_trans_expr(
                    type='small', num_classes=classes, head_type='lowrank-bilinear',
                    readout_type='local', spatial_enhancement='none',
                ).eval()
            with torch.no_grad():
                logits, features = model(torch.randn(2, 3, 224, 224))
            self.assertEqual(logits.shape, (2, classes))
            self.assertEqual(features.shape, (2, 512))
            self.assertTrue(torch.isfinite(logits).all())
            torch.testing.assert_close(logits, model.head.linear(features))


if __name__ == '__main__':
    unittest.main()
