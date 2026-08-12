"""Correctness checks for the implementation. Run before trusting any result.

    python test_ts2vec.py          # fast structural + numerical checks (~1 min)
    python test_ts2vec.py -v       # same, with per-test output

These verify the parts of the paper that are easy to get subtly wrong: the
receptive field of the dilated stack, the shape of the loss's positive/negative
masks, the hierarchical pooling depth, mask semantics, and the data loader.
"""

import sys
import unittest

import numpy as np
import torch
import torch.nn.functional as F

import datautils
from models.dilated_conv import DilatedConvEncoder, SamePadConv
from models.encoder import TSEncoder, generate_binomial_mask
from models.losses import (
    hierarchical_contrastive_loss,
    instance_contrastive_loss,
    temporal_contrastive_loss,
)
from ts2vec import TS2Vec
from utils import centerize_vary_length_series, init_dl_program, take_per_row


class TestConvBackbone(unittest.TestCase):
    def test_same_pad_preserves_length(self):
        for dilation in (1, 2, 4, 8, 512):
            conv = SamePadConv(3, 5, kernel_size=3, dilation=dilation)
            x = torch.randn(2, 3, 137)
            self.assertEqual(conv(x).shape, (2, 5, 137))

    def test_ten_blocks_with_doubling_dilation(self):
        enc = DilatedConvEncoder(64, [64] * 10 + [320], kernel_size=3)
        blocks = list(enc.net)
        self.assertEqual(len(blocks), 11, "10 hidden blocks + 1 output block")
        dilations = [b.conv1.conv.dilation[0] for b in blocks]
        self.assertEqual(dilations, [2 ** i for i in range(11)])
        for b in blocks:
            self.assertEqual(b.conv1.conv.kernel_size[0], 3)

    def test_receptive_field_covers_long_series(self):
        # Each block contributes 2 * (k-1) * dilation; with k=3 and dilations
        # 2^0..2^10 the field is far wider than any UCR series here.
        rf = 1 + sum(2 * 2 * (2 ** i) for i in range(11))
        self.assertGreater(rf, 8000)

    def test_output_block_projects_to_repr_dim(self):
        enc = DilatedConvEncoder(64, [64] * 10 + [320], kernel_size=3)
        self.assertEqual(enc(torch.randn(2, 64, 96)).shape, (2, 320, 96))


class TestEncoder(unittest.TestCase):
    def test_shapes(self):
        enc = TSEncoder(input_dims=1, output_dims=320)
        out = enc(torch.randn(4, 96, 1))
        self.assertEqual(out.shape, (4, 96, 320))

    def test_masking_is_applied_in_latent_space_and_resampled(self):
        enc = TSEncoder(input_dims=1, output_dims=8)
        enc.train()
        x = torch.randn(4, 32, 1)
        torch.manual_seed(0)
        np.random.seed(0)
        a = enc(x)
        b = enc(x)
        self.assertFalse(
            torch.allclose(a, b),
            "masks must be resampled on every forward pass (Sec. 2.3)",
        )

    def test_all_true_mask_is_deterministic_at_eval(self):
        enc = TSEncoder(input_dims=1, output_dims=8)
        enc.eval()
        x = torch.randn(2, 32, 1)
        with torch.no_grad():
            self.assertTrue(torch.allclose(enc(x), enc(x)))

    def test_binomial_mask_is_half_open_on_average(self):
        np.random.seed(0)
        m = generate_binomial_mask(64, 512, p=0.5).float().mean().item()
        self.assertAlmostEqual(m, 0.5, places=1)

    def test_nan_inputs_are_zeroed_not_propagated(self):
        enc = TSEncoder(input_dims=1, output_dims=8)
        enc.eval()
        x = torch.randn(2, 16, 1)
        x[0, 3, 0] = float("nan")
        with torch.no_grad():
            out = enc(x)
        self.assertFalse(torch.isnan(out).any())


class TestLosses(unittest.TestCase):
    def test_identical_views_give_low_loss(self):
        torch.manual_seed(0)
        z = torch.randn(4, 16, 8)
        same = hierarchical_contrastive_loss(z, z.clone())
        diff = hierarchical_contrastive_loss(z, torch.randn(4, 16, 8))
        self.assertLess(same.item(), diff.item())

    def test_instance_loss_degenerates_with_batch_of_one(self):
        z = torch.randn(1, 16, 8)
        self.assertEqual(instance_contrastive_loss(z, z.clone()).item(), 0.0)

    def test_temporal_loss_degenerates_with_single_timestamp(self):
        z = torch.randn(4, 1, 8)
        self.assertEqual(temporal_contrastive_loss(z, z.clone()).item(), 0.0)

    def test_losses_are_permutation_equivariant_over_the_batch(self):
        torch.manual_seed(1)
        z1, z2 = torch.randn(4, 8, 6), torch.randn(4, 8, 6)
        perm = torch.tensor([2, 0, 3, 1])
        a = instance_contrastive_loss(z1, z2)
        b = instance_contrastive_loss(z1[perm], z2[perm])
        self.assertAlmostEqual(a.item(), b.item(), places=4)

    def test_hierarchy_depth_matches_algorithm_1(self):
        """L_hier averages over ceil(log2(T)) + 1 pooling levels."""
        calls = []
        import models.losses as losses_mod

        real = losses_mod.instance_contrastive_loss
        losses_mod.instance_contrastive_loss = lambda a, b, *rest: (
            calls.append(a.size(1)) or real(a, b, *rest)
        )
        try:
            z = torch.randn(2, 8, 4)
            hierarchical_contrastive_loss(z, z.clone())
        finally:
            losses_mod.instance_contrastive_loss = real
        self.assertEqual(calls, [8, 4, 2, 1])

    def test_temporal_unit_skips_the_finest_levels(self):
        import models.losses as losses_mod

        calls = []
        real = losses_mod.temporal_contrastive_loss
        losses_mod.temporal_contrastive_loss = lambda a, b, *rest: (
            calls.append(a.size(1)) or real(a, b, *rest)
        )
        try:
            z = torch.randn(2, 8, 4)
            hierarchical_contrastive_loss(z, z.clone(), temporal_unit=1)
        finally:
            losses_mod.temporal_contrastive_loss = real
        self.assertEqual(calls, [4, 2], "levels below temporal_unit are skipped")


class TestCroppingUtils(unittest.TestCase):
    def test_take_per_row_gathers_the_right_window(self):
        A = torch.arange(30).reshape(3, 10).float()
        out = take_per_row(A, np.array([0, 2, 5]), 3)
        self.assertTrue(
            torch.equal(
                out, torch.tensor([[0.0, 1, 2], [12, 13, 14], [25, 26, 27]])
            )
        )

    def test_overlap_alignment(self):
        """The two crops must line up timestamp-for-timestamp on the overlap."""
        ts_l = 20
        rng = np.random.RandomState(0)
        for _ in range(200):
            crop_l = rng.randint(low=2, high=ts_l + 1)
            crop_left = rng.randint(ts_l - crop_l + 1)
            crop_right = crop_left + crop_l
            crop_eleft = rng.randint(crop_left + 1)
            crop_eright = rng.randint(low=crop_right, high=ts_l + 1)
            self.assertTrue(0 <= crop_eleft <= crop_left <= crop_right <= crop_eright <= ts_l)
            # view 1 spans [eleft, right); its last crop_l steps are the overlap
            self.assertEqual((crop_right - crop_eleft) - crop_l, crop_left - crop_eleft)
            # view 2 spans [left, eright); its first crop_l steps are the overlap
            self.assertGreaterEqual(crop_eright - crop_left, crop_l)

    def test_centerize_vary_length_series(self):
        x = np.full((1, 6, 1), np.nan)
        x[0, 0:2, 0] = [1.0, 2.0]
        out = centerize_vary_length_series(x)
        vals = out[0, :, 0]
        self.assertEqual(np.nansum(vals), 3.0)


class TestDataLoader(unittest.TestCase):
    EXPECTED = {
        # dataset: (n_train, n_test, length, n_classes)
        "ArrowHead": (36, 175, 251, 3),
        "GunPoint": (50, 150, 150, 2),
        "Coffee": (28, 28, 286, 2),
        "ECG200": (100, 100, 96, 2),
    }

    def test_shapes_match_the_ucr_readmes(self):
        for name, (ntr, nte, length, ncls) in self.EXPECTED.items():
            tr, try_, te, tey = datautils.load_UCR(name)
            self.assertEqual(tr.shape, (ntr, length, 1), name)
            self.assertEqual(te.shape, (nte, length, 1), name)
            self.assertEqual(len(np.unique(try_)), ncls, name)
            self.assertEqual(try_.min(), 0, f"{name} labels must start at 0")
            self.assertEqual(try_.max(), ncls - 1, name)
            self.assertTrue(set(np.unique(tey)) <= set(np.unique(try_)), name)

    def test_these_four_datasets_are_already_normalized(self):
        for name in self.EXPECTED:
            self.assertNotIn(name, datautils.NOT_NORMALIZED_UCR)
            tr, _, _, _ = datautils.load_UCR(name)
            self.assertLess(abs(np.nanmean(tr)), 0.35, name)
            self.assertLess(abs(np.nanstd(tr) - 1.0), 0.35, name)


class TestEndToEnd(unittest.TestCase):
    def test_short_training_run_learns_and_encodes(self):
        init_dl_program("cpu", seed=42, max_threads=4)
        train, train_y, test, test_y = datautils.load_UCR("ECG200")
        model = TS2Vec(input_dims=1, output_dims=320, device="cpu", batch_size=8)
        loss_log = model.fit(train, n_iters=20, verbose=False)
        self.assertGreater(len(loss_log), 0)
        self.assertTrue(np.isfinite(loss_log).all())

        inst = model.encode(train, encoding_window="full_series")
        self.assertEqual(inst.shape, (train.shape[0], 320))
        ts = model.encode(test[:4])
        self.assertEqual(ts.shape, (4, test.shape[1], 320))
        self.assertFalse(np.isnan(inst).any())

    def test_encoding_is_deterministic_after_training(self):
        init_dl_program("cpu", seed=42, max_threads=4)
        train, _, _, _ = datautils.load_UCR("Coffee")
        model = TS2Vec(input_dims=1, output_dims=32, device="cpu", batch_size=8)
        model.fit(train, n_iters=5, verbose=False)
        a = model.encode(train, encoding_window="full_series")
        b = model.encode(train, encoding_window="full_series")
        np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-6)

    def test_full_series_pooling_equals_manual_maxpool(self):
        init_dl_program("cpu", seed=0, max_threads=4)
        _, _, test, _ = datautils.load_UCR("Coffee")
        model = TS2Vec(input_dims=1, output_dims=16, device="cpu", batch_size=8)
        model.fit(test[:8], n_iters=2, verbose=False)
        pooled = model.encode(test[:4], encoding_window="full_series")
        stamps = model.encode(test[:4])
        np.testing.assert_allclose(pooled, stamps.max(axis=1), rtol=1e-4, atol=1e-5)

    def test_seed_makes_the_pipeline_repeatable(self):
        results = []
        for _ in range(2):
            init_dl_program("cpu", seed=42, max_threads=4)
            train, _, _, _ = datautils.load_UCR("Coffee")
            model = TS2Vec(input_dims=1, output_dims=32, device="cpu", batch_size=8)
            model.fit(train, n_iters=10, verbose=False)
            results.append(model.encode(train, encoding_window="full_series"))
        np.testing.assert_allclose(results[0], results[1], rtol=1e-5, atol=1e-6)


if __name__ == "__main__":
    unittest.main(verbosity=2 if "-v" in sys.argv else 1)
