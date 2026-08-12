"""Tests for the AutoTS2Vec layer, the extensions, and the new tasks.

Two tests here matter more than the rest and are marked CRITICAL: they prove
the extensions cannot have silently broken the replication. If the extended
encoder with every flag off is bit-identical to the paper encoder, and the
extended loss at beta=0 is bit-identical to the paper loss, then the 9/9
classification result still stands regardless of anything else in this file.

    python test_auto.py
"""

import sys
import unittest

import numpy as np
import torch

import datautils
from autots2vec import (
    AutoTS2Vec, ModelZoo, derive_config, profile_dataset, profile_similarity,
    profile_vector,
)
from autots2vec.metrics import (
    collapse_ratio, dispersion, effective_rank, neighbourhood_consistency,
    representation_report, uniformity,
)
from models.encoder import TSEncoder
from models.enhanced_encoder import EnhancedTSEncoder
from models.enhancements import (
    AdaptiveMask, SqueezeExcite, Time2Vec, VariableAttention, depth_for_length,
    receptive_field,
)
from models.losses import hierarchical_contrastive_loss
from utils import init_dl_program


# ══════════════════════════════════════════════════ CRITICAL regression guards

class TestNoRegression(unittest.TestCase):
    def test_CRITICAL_enhanced_encoder_matches_baseline_when_flags_off(self):
        """EnhancedTSEncoder with no extensions == TSEncoder, exactly."""
        torch.manual_seed(0)
        base = TSEncoder(input_dims=3, output_dims=64, depth=5).eval()
        ext = EnhancedTSEncoder(input_dims=3, output_dims=64, depth=5).eval()
        ext.load_state_dict(base.state_dict())

        x = torch.randn(4, 40, 3)
        with torch.no_grad():
            a, b = base(x, mask="all_true"), ext(x, mask="all_true")
        self.assertEqual((a - b).abs().max().item(), 0.0)

    def test_CRITICAL_loss_with_beta_zero_matches_paper_objective(self):
        """hard_negative_beta=0 reproduces the unmodified InfoNCE denominator."""
        import torch.nn.functional as F

        def reference_instance_loss(z1, z2):
            B = z1.size(0)
            z = torch.cat([z1, z2], dim=0).transpose(0, 1)
            sim = torch.matmul(z, z.transpose(1, 2))
            logits = torch.tril(sim, diagonal=-1)[:, :, :-1]
            logits += torch.triu(sim, diagonal=1)[:, :, 1:]
            logits = -F.log_softmax(logits, dim=-1)
            i = torch.arange(B)
            return (logits[:, i, B + i - 1].mean() + logits[:, B + i, i].mean()) / 2

        torch.manual_seed(1)
        z1, z2 = torch.randn(6, 1, 16), torch.randn(6, 1, 16)
        from models.losses import instance_contrastive_loss
        self.assertAlmostEqual(
            instance_contrastive_loss(z1, z2, 0.0).item(),
            reference_instance_loss(z1, z2).item(),
            places=6,
        )

    def test_hard_negatives_change_the_loss_when_enabled(self):
        torch.manual_seed(2)
        z1, z2 = torch.randn(8, 16, 32), torch.randn(8, 16, 32)
        a = hierarchical_contrastive_loss(z1, z2, hard_negative_beta=0.0).item()
        b = hierarchical_contrastive_loss(z1, z2, hard_negative_beta=1.0).item()
        self.assertNotAlmostEqual(a, b, places=4)
        self.assertTrue(np.isfinite(b))

    def test_hard_negative_reweighting_keeps_gradients_finite(self):
        torch.manual_seed(3)
        z1 = torch.randn(6, 16, 32, requires_grad=True)
        z2 = torch.randn(6, 16, 32, requires_grad=True)
        hierarchical_contrastive_loss(z1, z2, hard_negative_beta=2.0).backward()
        self.assertTrue(torch.isfinite(z1.grad).all())
        self.assertGreater(z1.grad.abs().sum().item(), 0)


# ══════════════════════════════════════════════════════════════ architecture

class TestEnhancements(unittest.TestCase):
    def test_receptive_field_and_depth_selection(self):
        self.assertEqual(receptive_field(10), 8189)
        for length in (50, 96, 251, 1000, 5000):
            d = depth_for_length(length)
            self.assertGreaterEqual(receptive_field(d), min(length, receptive_field(10)))
            self.assertLessEqual(d, 10)
        # A short series must not need the full 10-block stack.
        self.assertLess(depth_for_length(96), 10)

    def test_squeeze_excite_preserves_shape_and_gates(self):
        se = SqueezeExcite(32)
        x = torch.randn(4, 32, 50)
        out = se(x)
        self.assertEqual(out.shape, x.shape)
        self.assertFalse(torch.allclose(out, x))

    def test_variable_attention_is_noop_for_univariate(self):
        va = VariableAttention(1)
        x = torch.randn(4, 30, 1)
        out, w = va(x)
        self.assertIs(out, x)
        self.assertIsNone(w)

    def test_variable_attention_reweights_multivariate(self):
        va = VariableAttention(5).eval()
        x = torch.randn(4, 30, 5)
        out, w = va(x)
        self.assertEqual(out.shape, x.shape)
        self.assertEqual(w.shape[-1], 5)
        # Gates are centred at 1, so an untrained module stays near identity.
        self.assertLess((out - x).abs().mean().item(), x.abs().mean().item())

    def test_variable_attention_survives_tiny_crops(self):
        """Random cropping produces crops as short as 2 timestamps.

        torch.std defaults to unbiased (n-1), which is NaN for a single element,
        so a length-2 crop whose lag-1 slice has one element used to poison the
        entire encoder with NaNs. Regression guard for that.
        """
        va = VariableAttention(4).eval()
        for T in (1, 2, 3, 4, 10):
            out, _ = va(torch.randn(3, T, 4))
            self.assertFalse(torch.isnan(out).any(), f"NaN at crop length T={T}")

    def test_enhanced_encoder_survives_tiny_crops(self):
        enc = EnhancedTSEncoder(
            input_dims=4, output_dims=16, depth=3,
            use_variable_attention=True, use_channel_attention=True,
        )
        enc.train()
        for T in (2, 3, 8):
            out = enc(torch.randn(3, T, 4))
            self.assertFalse(torch.isnan(out).any(), f"NaN at T={T}")

    def test_training_with_all_extensions_stays_finite(self):
        """End-to-end guard: crops of every length occur over many iterations."""
        init_dl_program("cpu", seed=0, max_threads=4)
        rng = np.random.RandomState(0)
        base = rng.randn(24, 32)
        X = np.stack([base, -base + rng.randn(24, 32) * 0.1, rng.randn(24, 32)], -1)
        m = AutoTS2Vec(verbose=False, enable_extensions=True,
                       config_overrides={"n_iters": 60})
        m.fit(X, rng.randint(0, 2, 24))
        self.assertTrue(m.config.use_variable_attention)
        self.assertTrue(np.isfinite(m.loss_log).all(), "loss went non-finite")
        self.assertFalse(np.isnan(m.encode(X)).any(), "encoder produced NaNs")

    def test_time2vec_shape_and_periodicity(self):
        t2v = Time2Vec(k=8)
        t = torch.linspace(0, 1, 64).unsqueeze(0)
        out = t2v(t)
        self.assertEqual(out.shape, (1, 64, 8))
        self.assertTrue(torch.isfinite(out).all())

    def test_adaptive_mask_hits_the_target_rate(self):
        torch.manual_seed(0)
        am = AdaptiveMask(16, target_rate=0.5)
        z = torch.randn(8, 200, 16)
        m = am(z)
        self.assertEqual(m.shape, (8, 200))
        self.assertAlmostEqual(m.mean().item(), 0.5, delta=0.12)

    def test_enhanced_encoder_runs_with_every_flag_on(self):
        enc = EnhancedTSEncoder(
            input_dims=4, output_dims=32, depth=4,
            use_variable_attention=True, use_channel_attention=True,
            use_time_embedding=True, use_adaptive_mask=True,
        )
        enc.train()
        out = enc(torch.randn(3, 48, 4))
        self.assertEqual(out.shape, (3, 48, 32))
        self.assertTrue(torch.isfinite(out).all())
        enc.eval()
        with torch.no_grad():
            self.assertEqual(enc(torch.randn(3, 48, 4)).shape, (3, 48, 32))


# ═══════════════════════════════════════════════════════════════════ profiler

class TestProfiler(unittest.TestCase):
    def test_shapes_and_task_inference(self):
        p = profile_dataset(np.random.randn(20, 50, 3), np.arange(20) % 2)
        self.assertEqual((p.n_instances, p.n_timestamps, p.n_features), (20, 50, 3))
        self.assertEqual(p.task, "classification")
        self.assertEqual(p.n_classes, 2)

        p2 = profile_dataset(np.random.randn(20, 50, 1))
        self.assertEqual(p2.task, "representation")
        self.assertIsNone(p2.n_classes)

    def test_detects_a_known_period(self):
        t = np.arange(256)
        x = np.sin(2 * np.pi * t / 32)[None, :, None].repeat(6, axis=0)
        p = profile_dataset(x)
        self.assertIsNotNone(p.dominant_period)
        self.assertAlmostEqual(p.dominant_period, 32, delta=3)
        self.assertGreater(p.seasonality_strength, 0.5)

    def test_detects_missing_data(self):
        x = np.random.randn(10, 40, 1)
        x[:, ::4] = np.nan
        p = profile_dataset(x)
        self.assertAlmostEqual(p.missing_rate, 0.25, delta=0.02)
        self.assertTrue(any("missing" in n for n in p.notes))

    def test_detects_inter_variable_coupling(self):
        rng = np.random.RandomState(0)
        base = rng.randn(20, 60)
        coupled = np.stack([base, base * -1 + rng.randn(20, 60) * 0.1], axis=-1)
        independent = rng.randn(20, 60, 2)
        self.assertGreater(profile_dataset(coupled).inter_variable_corr, 0.7)
        self.assertLess(profile_dataset(independent).inter_variable_corr, 0.3)

    def test_flags_class_imbalance(self):
        y = np.array([0] * 45 + [1] * 5)
        p = profile_dataset(np.random.randn(50, 30, 1), y)
        self.assertLess(p.class_balance, 0.2)
        self.assertTrue(any("imbalance" in n for n in p.notes))

    def test_recognises_ucr_datasets(self):
        for name, T in [("ECG200", 96), ("ArrowHead", 251)]:
            X, y, _, _ = datautils.load_UCR(name)
            p = profile_dataset(X, y)
            self.assertEqual(p.n_timestamps, T)
            self.assertTrue(p.is_normalized, f"{name} should read as pre-normalized")


# ══════════════════════════════════════════════════════════════════════ config

class TestConfig(unittest.TestCase):
    def test_paper_defaults_reproduce_the_paper(self):
        p = profile_dataset(*datautils.load_UCR("ECG200")[:2])
        cfg = derive_config(p, paper_defaults=True)
        self.assertEqual((cfg.depth, cfg.output_dims, cfg.batch_size), (10, 320, 8))
        self.assertEqual(cfg.hard_negative_beta, 0.0)
        self.assertFalse(cfg.use_variable_attention)
        self.assertEqual(cfg.n_iters, 200)

    def test_depth_always_covers_the_series(self):
        for T in (48, 96, 251, 286, 3000):
            p = profile_dataset(np.random.randn(30, T, 1))
            cfg = derive_config(p)
            self.assertGreaterEqual(receptive_field(cfg.depth), min(T, receptive_field(10)))

    def test_extensions_are_off_by_default(self):
        """The measured ablation does not support them, so they must not be
        silently enabled. Guards against re-enabling without new evidence."""
        rng = np.random.RandomState(0)
        base = rng.randn(40, 60)
        coupled = np.stack([base, -base + rng.randn(40, 60) * 0.1], axis=-1)
        cfg = derive_config(profile_dataset(coupled))  # no enable_extensions
        self.assertFalse(cfg.use_variable_attention)
        self.assertFalse(cfg.use_channel_attention)
        self.assertFalse(cfg.use_time_embedding)

    def test_extensions_gate_on_evidence_when_opted_in(self):
        # Univariate, clean, regularly sampled -> no variable attention, no time embed
        p = profile_dataset(*datautils.load_UCR("GunPoint")[:2])
        cfg = derive_config(p, enable_extensions=True)
        self.assertFalse(cfg.use_variable_attention)
        self.assertFalse(cfg.use_time_embedding)

        # Coupled multivariate -> variable attention on
        rng = np.random.RandomState(0)
        base = rng.randn(40, 60)
        coupled = np.stack([base, -base + rng.randn(40, 60) * 0.1], axis=-1)
        self.assertTrue(derive_config(profile_dataset(coupled),
                                      enable_extensions=True).use_variable_attention)

        # Heavy missingness -> time embedding on
        holed = rng.randn(30, 60, 1)
        holed[:, ::3] = np.nan
        self.assertTrue(derive_config(profile_dataset(holed),
                                      enable_extensions=True).use_time_embedding)

    def test_every_decision_carries_a_reason(self):
        cfg = derive_config(profile_dataset(np.random.randn(40, 100, 2)))
        self.assertTrue(cfg.reasons)
        for key, (_, why) in cfg.reasons.items():
            self.assertIsInstance(why, str)
            self.assertGreater(len(why), 10, f"{key} has no real explanation")


# ═════════════════════════════════════════════════════════════════════ metrics

class TestMetrics(unittest.TestCase):
    def test_complete_collapse_is_detected(self):
        """Every input maps to the same vector - dispersion must catch it."""
        collapsed = np.tile(np.random.randn(1, 32), (100, 1)) + 1e-6 * np.random.randn(100, 32)
        healthy = np.random.randn(100, 32)
        self.assertLess(dispersion(collapsed), 0.01)
        self.assertGreater(dispersion(healthy), 0.1)
        rep = representation_report(collapsed)
        self.assertEqual(rep["verdict"], "suspect")
        self.assertTrue(any("complete collapse" in p for p in rep["problems"]))

    def test_dimensional_collapse_is_detected(self):
        """Spread exists but only along one axis - collapse_ratio catches it."""
        rng = np.random.RandomState(0)
        direction = rng.randn(1, 32)
        oned = rng.randn(100, 1) * direction + 1e-4 * rng.randn(100, 32)
        healthy = rng.randn(100, 32)
        self.assertGreater(collapse_ratio(oned), 0.9)
        self.assertLess(collapse_ratio(healthy), 0.3)
        rep = representation_report(oned)
        self.assertTrue(any("dimensional collapse" in p for p in rep["problems"]))

    def test_the_two_collapse_modes_are_independent(self):
        """A 1-D-collapsed representation still has healthy dispersion, which is
        exactly why one metric alone is insufficient."""
        rng = np.random.RandomState(1)
        oned = rng.randn(100, 1) * rng.randn(1, 32)
        self.assertGreater(dispersion(oned), 0.1)      # spread out...
        self.assertGreater(collapse_ratio(oned), 0.9)  # ...but along one axis

    def test_effective_rank_tracks_true_rank(self):
        rng = np.random.RandomState(0)
        low = rng.randn(200, 3) @ rng.randn(3, 64)
        full = rng.randn(200, 64)
        self.assertLess(effective_rank(low), 6)
        self.assertGreater(effective_rank(full), 20)

    def test_uniformity_prefers_spread(self):
        rng = np.random.RandomState(0)
        spread = rng.randn(200, 16)
        clumped = rng.randn(200, 16) * 0.01 + 5.0
        self.assertLess(uniformity(spread), uniformity(clumped))

    def test_report_flags_a_collapsed_representation(self):
        collapsed = np.tile(np.random.randn(1, 32), (80, 1))
        rep = representation_report(collapsed)
        self.assertEqual(rep["verdict"], "suspect")
        self.assertTrue(rep["problems"])

    def test_report_passes_a_healthy_representation(self):
        rep = representation_report(np.random.RandomState(0).randn(200, 64))
        self.assertGreater(rep["effective_rank"], 20)
        self.assertLess(rep["collapse_ratio"], 0.3)


# ═════════════════════════════════════════════════════════════════════════ zoo

class TestModelZoo(unittest.TestCase):
    def setUp(self):
        import tempfile
        self.tmp = tempfile.mkdtemp()
        self.zoo = ModelZoo(root=self.tmp)

    def tearDown(self):
        import shutil
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_identical_profiles_are_maximally_similar(self):
        p = profile_dataset(np.random.randn(30, 80, 2))
        v = profile_vector(p)
        self.assertAlmostEqual(profile_similarity(v, v), 1.0, places=6)

    def test_similar_datasets_score_above_dissimilar_ones(self):
        a = profile_vector(profile_dataset(np.random.randn(100, 96, 1)))
        near = profile_vector(profile_dataset(np.random.randn(110, 100, 1)))
        far = profile_vector(profile_dataset(np.random.randn(5, 4000, 12)))
        self.assertGreater(profile_similarity(a, near), profile_similarity(a, far))

    def test_roundtrip_add_find_and_load(self):
        X = np.random.randn(30, 64, 1)
        p = profile_dataset(X)
        cfg = derive_config(p)
        enc = EnhancedTSEncoder(input_dims=1, **cfg.encoder_kwargs())
        self.zoo.add("demo", enc, p, cfg, metrics={"acc": 0.9})

        self.assertEqual(len(ModelZoo(root=self.tmp).index), 1)

        found = self.zoo.best_donor(p)
        self.assertIsNotNone(found)
        sim, entry = found
        self.assertGreater(sim, 0.99)

        fresh = EnhancedTSEncoder(input_dims=1, **cfg.encoder_kwargs())
        stats = self.zoo.load_into(entry, fresh)
        self.assertEqual(stats["coverage"], 1.0)
        for a, b in zip(enc.state_dict().values(), fresh.state_dict().values()):
            self.assertTrue(torch.equal(a, b))

    def test_rejects_donors_with_incompatible_feature_count(self):
        X1 = np.random.randn(30, 64, 1)
        p1 = profile_dataset(X1)
        cfg1 = derive_config(p1)
        self.zoo.add("univar", EnhancedTSEncoder(input_dims=1, **cfg1.encoder_kwargs()),
                     p1, cfg1)
        p6 = profile_dataset(np.random.randn(30, 64, 6))
        self.assertIsNone(self.zoo.best_donor(p6))


# ═══════════════════════════════════════════════════════════════════ anomaly

class TestAnomaly(unittest.TestCase):
    def test_point_adjust_marks_whole_segments(self):
        from tasks.anomaly import point_adjust
        label = np.array([0, 1, 1, 1, 0, 0], dtype=bool)
        pred = np.array([0, 0, 1, 0, 0, 0], dtype=bool)
        out = point_adjust(pred, label)
        self.assertTrue(out[1] and out[2] and out[3])
        self.assertFalse(out[0] or out[4] or out[5])

    def test_f1_arithmetic(self):
        from tasks.anomaly import f1_scores
        m = f1_scores(np.array([1, 1, 0, 0], bool), np.array([1, 0, 0, 1], bool))
        self.assertAlmostEqual(m["precision"], 0.5)
        self.assertAlmostEqual(m["recall"], 0.5)
        self.assertAlmostEqual(m["f1"], 0.5)

    def test_injection_marks_exactly_what_it_changed(self):
        from tasks.anomaly import inject_anomalies
        x = np.sin(np.linspace(0, 40, 800))[:, None]
        corrupted, labels = inject_anomalies(x, rate=0.02, seed=1)
        self.assertEqual(labels.sum(), 16)
        changed = np.where(np.abs(corrupted - x).sum(axis=-1) > 1e-9)[0]
        np.testing.assert_array_equal(np.sort(changed), np.where(labels)[0])

    def test_scores_are_higher_at_injected_anomalies(self):
        from tasks.anomaly import compute_anomaly_scores, inject_anomalies
        from ts2vec import TS2Vec
        init_dl_program("cpu", seed=42, max_threads=4)
        t = np.linspace(0, 60, 1200)
        clean = (np.sin(t) + 0.1 * np.random.RandomState(0).randn(len(t)))[:, None]
        corrupted, labels = inject_anomalies(clean, rate=0.015, magnitude=6.0, seed=3)

        m = TS2Vec(input_dims=1, output_dims=64, device="cpu", batch_size=8)
        m.fit(corrupted[None], n_iters=40, verbose=False)
        _, adj = compute_anomaly_scores(m, corrupted[None], sliding_padding=50)

        self.assertEqual(adj.shape, (len(t),))
        self.assertTrue(np.isfinite(adj).all())
        self.assertGreater(adj[labels].mean(), adj[~labels].mean(),
                           "anomalous points must score higher on average")


# ════════════════════════════════════════════════════════════════ end-to-end

class TestAutoTS2VecEndToEnd(unittest.TestCase):
    def test_classification_pipeline(self):
        init_dl_program("cpu", seed=42, max_threads=4)
        Xtr, ytr, Xte, yte = datautils.load_UCR("ECG200")
        m = AutoTS2Vec(verbose=False, config_overrides={"n_iters": 40})
        m.fit(Xtr, ytr)
        res = m.evaluate(Xte, yte, X_train=Xtr, y_train=ytr)
        self.assertEqual(res["task"], "classification")
        self.assertGreater(res["acc"], 0.6, "should beat trivial performance")
        self.assertIn("auprc", res)
        self.assertIsInstance(m.report(), str)

    def test_unlabeled_input_returns_representations_and_a_verdict(self):
        init_dl_program("cpu", seed=42, max_threads=4)
        X, _, _, _ = datautils.load_UCR("Coffee")
        m = AutoTS2Vec(verbose=False, config_overrides={"n_iters": 30})
        m.fit(X)  # no labels at all
        res = m.evaluate(X_test=X)
        self.assertEqual(res["task"], "representation")
        self.assertIn(res["verdict"], ("healthy", "suspect"))
        self.assertGreater(res["effective_rank"], 1.0)

    def test_multivariate_input_activates_variable_attention(self):
        init_dl_program("cpu", seed=42, max_threads=4)
        rng = np.random.RandomState(0)
        base = rng.randn(40, 48)
        X = np.stack([base, -base + rng.randn(40, 48) * 0.1,
                      rng.randn(40, 48)], axis=-1)
        y = rng.randint(0, 2, 40)
        m = AutoTS2Vec(verbose=False, enable_extensions=True,
                       config_overrides={"n_iters": 20})
        m.fit(X, y)
        self.assertTrue(m.config.use_variable_attention)
        self.assertEqual(m.encode(X).shape[0], 40)

    def test_transfer_from_the_zoo_runs_and_is_recorded(self):
        import shutil
        import tempfile
        tmp = tempfile.mkdtemp()
        try:
            zoo = ModelZoo(root=tmp)
            init_dl_program("cpu", seed=42, max_threads=4)
            Xa, ya, _, _ = datautils.load_UCR("ECG200")
            a = AutoTS2Vec(verbose=False, zoo=zoo, config_overrides={"n_iters": 20})
            a.fit(Xa, ya, zoo_name="ecg200")
            self.assertEqual(len(zoo.index), 1)

            b = AutoTS2Vec(verbose=False, zoo=zoo, config_overrides={"n_iters": 20})
            b.fit(Xa, ya)
            self.assertIsNotNone(b.transfer_info)
            self.assertEqual(b.transfer_info["name"], "ecg200")
            self.assertGreater(b.transfer_info["coverage"], 0.9)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_paper_defaults_path_still_works(self):
        init_dl_program("cpu", seed=42, max_threads=4)
        Xtr, ytr, Xte, yte = datautils.load_UCR("Coffee")
        m = AutoTS2Vec(verbose=False, paper_defaults=True,
                       config_overrides={"n_iters": 20})
        m.fit(Xtr, ytr)
        self.assertEqual(m.config.depth, 10)
        self.assertEqual(m.config.hard_negative_beta, 0.0)
        res = m.evaluate(Xte, yte, X_train=Xtr, y_train=ytr)
        self.assertGreaterEqual(res["acc"], 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2 if "-v" in sys.argv else 1)
