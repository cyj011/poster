"""Training-only local readout masking contracts."""

import unittest
from unittest.mock import patch

import torch

from models.hyp_crossvit import HyVisionTransformer
from models.emotion_hyp import pyramid_trans_expr
from data_preprocessing.sam import SAM
from test_spatial_adaptor import FakeBackbone, FakeLandmarks


class LocalDropTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(123)
        torch.set_num_threads(1)

    def make_fusion(self, drop):
        return HyVisionTransformer(embed_dim=32, depth=1, num_heads=2,
                                   local_token_readout=True, local_token_drop=drop)

    def test_mask_count_normalization_and_gradient(self):
        fusion = self.make_fusion(0.2).train()
        tokens = torch.randn(3, 99, 32, requires_grad=True)
        weights = fusion.local_attention_weights(tokens)
        self.assertTrue(((weights == 0).sum(dim=1) == 20).all())
        torch.testing.assert_close(weights.sum(dim=1), torch.ones(3, 1))
        (tokens * weights).sum(dim=1).square().mean().backward()
        self.assertTrue(torch.isfinite(tokens.grad).all())
        self.assertGreater(fusion.local_score.weight.grad.abs().sum().item(), 0)
        self.assertTrue((tokens.grad[weights.squeeze(-1) == 0] == 0).all())

    def test_eval_matches_local_and_preserves_rng(self):
        base, masked = self.make_fusion(0), self.make_fusion(0.2)
        with torch.no_grad():
            base.local_scale.fill_(0.5)
        masked.load_state_dict(base.state_dict(), strict=True)
        base.eval()
        masked.eval()
        image, landmark = torch.randn(2, 49, 32), torch.randn(2, 49, 32)
        with torch.no_grad():
            expected = base(image, landmark)
            rng = torch.get_rng_state()
            actual = masked(image, landmark)
        torch.testing.assert_close(expected, actual, rtol=0, atol=0)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))

    def test_seeded_masks_and_single_token(self):
        fusion = self.make_fusion(0.99).train()
        tokens = torch.randn(2, 99, 32)
        torch.manual_seed(5)
        first = fusion.local_attention_weights(tokens)
        torch.manual_seed(5)
        torch.testing.assert_close(first, fusion.local_attention_weights(tokens))
        self.assertTrue(((first > 0).sum(dim=1) == 1).all())
        torch.testing.assert_close(fusion.local_attention_weights(tokens[:, :1]), torch.ones(2, 1, 1))

    def test_invalid_probability(self):
        for drop in (-0.1, 1.0):
            with self.assertRaises(ValueError):
                self.make_fusion(drop)

    def test_sam_bfloat16(self):
        fusion = self.make_fusion(0.2).train()
        with torch.no_grad():
            fusion.local_scale.fill_(0.5)
        optimizer = SAM(fusion.parameters(), torch.optim.Adam, lr=1e-3)
        image, landmark = torch.randn(2, 49, 32), torch.randn(2, 49, 32)
        for step in (optimizer.first_step, optimizer.second_step):
            with torch.autocast('cpu', dtype=torch.bfloat16):
                loss = fusion(image, landmark).square().mean()
            loss.backward()
            self.assertTrue(torch.isfinite(loss))
            self.assertTrue(torch.isfinite(fusion.local_score.weight.grad).all())
            step(zero_grad=True)

    def test_poster_interfaces(self):
        for classes in (7, 8):
            with patch('models.emotion_hyp.MobileFaceNet', return_value=FakeLandmarks()), patch('models.emotion_hyp.Backbone', return_value=FakeBackbone()), patch('models.emotion_hyp.torch.load', return_value={'state_dict': {}}):
                model = pyramid_trans_expr(type='small', num_classes=classes,
                                           readout_type='local-drop').eval()
            with torch.no_grad():
                logits, features = model(torch.randn(2, 3, 224, 224))
            self.assertEqual(logits.shape, (2, classes))
            self.assertEqual(features.shape, (2, 512))
            self.assertEqual(model.pyramid_fuse.local_token_drop, 0.2)


if __name__ == '__main__':
    unittest.main()
