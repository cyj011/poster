"""Tests for auxiliary supervision on POSTER pyramid branches."""

import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

from models.emotion_hyp import pyramid_trans_expr
from models.hyp_crossvit import HyVisionTransformer
from test_spatial_adaptor import FakeBackbone, FakeLandmarks


class PyramidSupervisionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(23)
        torch.set_num_threads(1)

    def test_fusion_returns_medium_and_coarse_cls_features(self):
        model = HyVisionTransformer(
            embed_dim=32, depth=1, num_heads=2, local_token_readout=True
        ).eval()
        image = torch.randn(2, 49, 32)
        landmarks = torch.randn(2, 49, 32)
        with torch.no_grad():
            main, medium, coarse = model(
                image, landmarks, return_pyramid_features=True
            )
        self.assertEqual(main.shape, (2, 32))
        self.assertEqual(medium.shape, (2, 16))
        self.assertEqual(coarse.shape, (2, 8))

    def test_auxiliary_losses_train_both_pyramid_scales(self):
        with patch('models.emotion_hyp.MobileFaceNet', return_value=FakeLandmarks()) as _, \
             patch('models.emotion_hyp.Backbone', return_value=FakeBackbone()) as _, \
             patch('models.emotion_hyp.torch.load', return_value={'state_dict': {}}):
            model = pyramid_trans_expr(
                type='small', num_classes=7, head_type='linear',
                readout_type='local', spatial_enhancement='none',
                pyramid_supervision=True,
            )

        images = torch.randn(2, 3, 224, 224)
        targets = torch.tensor([1, 5])
        main, features, auxiliary = model(images, targets, return_aux=True)
        self.assertEqual(main.shape, (2, 7))
        self.assertEqual(features.shape, (2, 512))
        self.assertEqual([logits.shape for logits in auxiliary], [(2, 7), (2, 7)])
        loss = F.cross_entropy(main, targets) + 0.2 * sum(
            F.cross_entropy(logits, targets) for logits in auxiliary
        )
        loss.backward()
        for name in ('pyramid_head_m', 'pyramid_head_s'):
            head = getattr(model, name)
            self.assertIsNotNone(head.linear.weight.grad)
            self.assertGreater(head.linear.weight.grad.abs().sum().item(), 0)
        self.assertGreater(
            model.pyramid_fuse.blocks[0].block_m.mlp1.fc1.weight.grad.abs().sum().item(),
            0,
        )
        self.assertGreater(
            model.pyramid_fuse.blocks[0].block_s.mlp1.fc1.weight.grad.abs().sum().item(),
            0,
        )

        model.eval()
        with torch.no_grad():
            eval_outputs = model(images)
        self.assertEqual(len(eval_outputs), 2)
        self.assertTrue(torch.isfinite(eval_outputs[0]).all())

    def test_rejects_mixed_spatial_enhancement(self):
        with patch('models.emotion_hyp.MobileFaceNet', return_value=FakeLandmarks()) as _, \
             patch('models.emotion_hyp.Backbone', return_value=FakeBackbone()) as _, \
             patch('models.emotion_hyp.torch.load', return_value={'state_dict': {}}):
            with self.assertRaisesRegex(ValueError, 'spatial-enhancement none'):
                pyramid_trans_expr(
                    type='small', num_classes=7, readout_type='local',
                    spatial_enhancement='hco', pyramid_supervision=True,
                )


if __name__ == '__main__':
    unittest.main()
