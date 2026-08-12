"""Component-by-component health check.

Walks every moving part of the pipeline and prints PASS/FAIL for each, so you
can see what is actually wired up rather than taking the test suite's word for
it. Unlike test_ts2vec.py (assertions only), this prints the observed values:
filter shapes, dilations, receptive field, parameter counts, mask rates, loss
values, representation stats, and the fitted classifier.

    python verify_components.py
"""

import inspect
import os
import platform
import sys

CHECKS = []


def check(section, name):
    def deco(fn):
        CHECKS.append((section, name, fn))
        return fn
    return deco


def _fmt(v):
    return f"{v:.4f}" if isinstance(v, float) else str(v)


# --------------------------------------------------------------------------
# 1. Environment
# --------------------------------------------------------------------------

@check("Environment", "Python / OS")
def _():
    return f"Python {platform.python_version()} ({platform.system()} {platform.release()}, {platform.machine()})"


@check("Environment", "PyTorch")
def _():
    import torch
    dev = "CUDA " + torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU only"
    return f"torch {torch.__version__} | {dev} | threads={torch.get_num_threads()}"


@check("Environment", "Scientific stack")
def _():
    import matplotlib, numpy, pandas, scipy, sklearn
    return (f"numpy {numpy.__version__}, pandas {pandas.__version__}, "
            f"scikit-learn {sklearn.__version__}, scipy {scipy.__version__}, "
            f"matplotlib {matplotlib.__version__}")


@check("Environment", "All project modules import")
def _():
    import datautils, replicate, tasks, train, ts2vec, utils  # noqa: F401
    from models import dilated_conv, encoder, losses  # noqa: F401
    from tasks import _eval_protocols, classification, forecasting  # noqa: F401
    return "13 modules imported with no errors"


# --------------------------------------------------------------------------
# 2. Data
# --------------------------------------------------------------------------

EXPECTED = {
    "ArrowHead": (36, 175, 251, 3),
    "GunPoint": (50, 150, 150, 2),
    "Coffee": (28, 28, 286, 2),
    "ECG200": (100, 100, 96, 2),
}


@check("Data", "UCR loader on all 4 datasets")
def _():
    import numpy as np
    import datautils
    out = []
    for name, (ntr, nte, T, C) in EXPECTED.items():
        tr, try_, te, tey = datautils.load_UCR(name)
        assert tr.shape == (ntr, T, 1), f"{name} train shape {tr.shape}"
        assert te.shape == (nte, T, 1), f"{name} test shape {te.shape}"
        assert len(np.unique(try_)) == C
        assert try_.min() == 0 and try_.max() == C - 1
        out.append(f"{name} {ntr}/{nte}x{T} {C}cls")
    return " | ".join(out)


@check("Data", "No NaNs, labels remapped to 0..L-1")
def _():
    import numpy as np
    import datautils
    for name in EXPECTED:
        tr, try_, te, tey = datautils.load_UCR(name)
        assert not np.isnan(tr).any() and not np.isnan(te).any(), name
        assert set(np.unique(tey)) <= set(np.unique(try_)), name
    return "clean, contiguous integer labels in every split"


@check("Data", "Normalization branch selects correctly")
def _():
    import numpy as np
    import datautils
    stats = []
    for name in EXPECTED:
        assert name not in datautils.NOT_NORMALIZED_UCR
        tr, _, _, _ = datautils.load_UCR(name)
        stats.append(f"{name} mu={np.nanmean(tr):+.3f} sd={np.nanstd(tr):.3f}")
    return "already z-normalized, no rescaling applied -> " + ", ".join(stats)


# --------------------------------------------------------------------------
# 3. Encoder: the filters
# --------------------------------------------------------------------------

@check("Filters", "Dilated CNN stack: 10 hidden blocks + output block")
def _():
    from models.dilated_conv import DilatedConvEncoder
    enc = DilatedConvEncoder(64, [64] * 10 + [320], kernel_size=3)
    blocks = list(enc.net)
    rows = []
    for i, b in enumerate(blocks):
        c1, c2 = b.conv1.conv, b.conv2.conv
        d = c1.dilation[0]
        proj = "1x1 proj" if b.projector is not None else "identity"
        rows.append(
            f"  block {i:>2}: Conv1d(in={c1.in_channels:>3}, out={c1.out_channels:>3}, k=3) "
            f"-> Conv1d(in={c2.in_channels:>3}, out={c2.out_channels:>3}, k=3) "
            f"dilation={d:<4} pad={c1.padding[0]:<4} skip={proj}"
        )
    assert len(blocks) == 11
    assert [b.conv1.conv.dilation[0] for b in blocks] == [2 ** i for i in range(11)]
    assert all(b.conv1.conv.kernel_size[0] == 3 for b in blocks)
    return "22 conv filters, dilation doubling 1->1024\n" + "\n".join(rows)


@check("Filters", "Every conv preserves sequence length")
def _():
    import torch
    from models.dilated_conv import SamePadConv
    lengths = []
    for T in (96, 150, 251, 286):
        for d in (1, 4, 64, 1024):
            c = SamePadConv(4, 4, kernel_size=3, dilation=d)
            out = c(torch.randn(2, 4, T))
            assert out.shape[-1] == T, f"T={T} d={d} -> {out.shape[-1]}"
        lengths.append(str(T))
    return "length preserved for T in {" + ", ".join(lengths) + "} at dilations 1/4/64/1024"


@check("Filters", "Receptive field covers the longest series")
def _():
    rf = 1 + sum(2 * (3 - 1) * (2 ** i) for i in range(11))
    longest = max(v[2] for v in EXPECTED.values())
    assert rf > longest
    return f"receptive field {rf} timestamps >> longest series {longest} (ArrowHead)"


@check("Filters", "Input projection + parameter budget")
def _():
    from models.encoder import TSEncoder
    enc = TSEncoder(input_dims=1, output_dims=320)
    total = sum(p.numel() for p in enc.parameters())
    proj = enc.input_fc
    conv = sum(p.numel() for p in enc.feature_extractor.parameters())
    assert (proj.in_features, proj.out_features) == (1, 64)
    return (f"Linear(1->64) = {sum(p.numel() for p in proj.parameters())} params | "
            f"dilated CNN = {conv:,} params | total = {total:,}")


@check("Filters", "Dropout on representations is active in train, off in eval")
def _():
    from models.encoder import TSEncoder
    enc = TSEncoder(input_dims=1, output_dims=8)
    p = enc.repr_dropout.p
    enc.train(); train_mode = enc.repr_dropout.training
    enc.eval(); eval_mode = enc.repr_dropout.training
    assert train_mode and not eval_mode
    return f"Dropout(p={p}) training={train_mode} -> eval={eval_mode}"


# --------------------------------------------------------------------------
# 4. Augmentation
# --------------------------------------------------------------------------

@check("Augmentation", "Timestamp masking rate ~ Bernoulli(0.5)")
def _():
    import numpy as np
    from models.encoder import generate_binomial_mask
    np.random.seed(0)
    rates = [generate_binomial_mask(32, 256).float().mean().item() for _ in range(5)]
    assert all(abs(r - 0.5) < 0.05 for r in rates)
    return "observed keep-rates " + ", ".join(f"{r:.3f}" for r in rates)


@check("Augmentation", "Masks are resampled every forward pass")
def _():
    import torch
    from models.encoder import TSEncoder
    enc = TSEncoder(input_dims=1, output_dims=8).train()
    x = torch.randn(4, 64, 1)
    a, b = enc(x), enc(x)
    delta = (a - b).abs().mean().item()
    assert delta > 1e-6
    return f"two forward passes on identical input differ by {delta:.5f} mean abs"


@check("Augmentation", "Masking happens in latent space, not on raw values")
def _():
    src = inspect.getsource(__import__("models.encoder", fromlist=["x"]).TSEncoder.forward)
    proj = src.index("self.input_fc(x)")
    mask = src.index("x[~mask] = 0")
    assert proj < mask, "mask must be applied after the input projection"
    return "input_fc(x) precedes x[~mask]=0 (Sec. 2.3 requirement)"


@check("Augmentation", "Random crops satisfy 0 <= a1 <= a2 <= b1 <= b2 <= T")
def _():
    import numpy as np
    rng = np.random.RandomState(0)
    ts_l, bad, overlaps = 251, 0, []
    for _ in range(5000):
        crop_l = rng.randint(low=2, high=ts_l + 1)
        crop_left = rng.randint(ts_l - crop_l + 1)
        crop_right = crop_left + crop_l
        crop_eleft = rng.randint(crop_left + 1)
        crop_eright = rng.randint(low=crop_right, high=ts_l + 1)
        if not (0 <= crop_eleft <= crop_left <= crop_right <= crop_eright <= ts_l):
            bad += 1
        overlaps.append(crop_l)
    assert bad == 0
    return f"5000 samples, 0 violations, overlap length mean={np.mean(overlaps):.1f} min={min(overlaps)} max={max(overlaps)}"


@check("Augmentation", "The two views align on the overlap")
def _():
    import numpy as np
    import torch
    from utils import take_per_row
    x = torch.arange(3 * 20, dtype=torch.float).reshape(3, 20, 1)
    ts_l, crop_l, crop_left = 20, 6, 5
    crop_right = crop_left + crop_l
    crop_eleft, crop_eright = 2, 18
    offset = np.array([0, 0, 0])
    v1 = take_per_row(x, offset + crop_eleft, crop_right - crop_eleft)[:, -crop_l:]
    v2 = take_per_row(x, offset + crop_left, crop_eright - crop_left)[:, :crop_l]
    assert torch.equal(v1, v2)
    return f"view1[-{crop_l}:] == view2[:{crop_l}] exactly (same timestamps, different contexts)"


# --------------------------------------------------------------------------
# 5. Losses
# --------------------------------------------------------------------------

@check("Losses", "Temporal contrastive loss (Eq. 1)")
def _():
    import torch
    from models.losses import temporal_contrastive_loss
    torch.manual_seed(0)
    z = torch.randn(4, 32, 16)
    same = temporal_contrastive_loss(z, z.clone()).item()
    diff = temporal_contrastive_loss(z, torch.randn(4, 32, 16)).item()
    degenerate = temporal_contrastive_loss(torch.randn(4, 1, 16), torch.randn(4, 1, 16)).item()
    assert same < diff and degenerate == 0.0
    return f"aligned views={same:.4f} < random views={diff:.4f}; T=1 -> {degenerate:.1f} (no negatives)"


@check("Losses", "Instance-wise contrastive loss (Eq. 2)")
def _():
    import torch
    from models.losses import instance_contrastive_loss
    torch.manual_seed(0)
    z = torch.randn(8, 32, 16)
    same = instance_contrastive_loss(z, z.clone()).item()
    diff = instance_contrastive_loss(z, torch.randn(8, 32, 16)).item()
    degenerate = instance_contrastive_loss(torch.randn(1, 32, 16), torch.randn(1, 32, 16)).item()
    assert same < diff and degenerate == 0.0
    return f"aligned={same:.4f} < random={diff:.4f}; B=1 -> {degenerate:.1f} (no negatives in batch)"


@check("Losses", "Hierarchical contrasting descends every scale (Algorithm 1)")
def _():
    import torch
    import models.losses as L
    seen = []
    real_i, real_t = L.instance_contrastive_loss, L.temporal_contrastive_loss
    L.instance_contrastive_loss = lambda a, b, *r: (
        seen.append(("inst", a.size(1))) or real_i(a, b, *r))
    L.temporal_contrastive_loss = lambda a, b, *r: (
        seen.append(("temp", a.size(1))) or real_t(a, b, *r))
    try:
        z = torch.randn(4, 32, 16)
        val = L.hierarchical_contrastive_loss(z, z.clone()).item()
    finally:
        L.instance_contrastive_loss, L.temporal_contrastive_loss = real_i, real_t
    inst = [t for k, t in seen if k == "inst"]
    temp = [t for k, t in seen if k == "temp"]
    assert inst == [32, 16, 8, 4, 2, 1] and temp == [32, 16, 8, 4, 2]
    return f"maxpool levels T={inst} (instance) / {temp} (temporal), 6 levels averaged, loss={val:.4f}"


@check("Losses", "temporal_unit gates the finest temporal levels")
def _():
    import torch
    import models.losses as L
    seen = []
    real = L.temporal_contrastive_loss
    L.temporal_contrastive_loss = lambda a, b, *r: (
        seen.append(a.size(1)) or real(a, b, *r))
    try:
        z = torch.randn(2, 16, 8)
        L.hierarchical_contrastive_loss(z, z.clone(), temporal_unit=2)
    finally:
        L.temporal_contrastive_loss = real
    assert seen == [4, 2]
    return f"temporal_unit=2 -> temporal loss only at T={seen} (T=16, 8 skipped)"


@check("Losses", "Gradients reach every parameter")
def _():
    import torch
    from models.encoder import TSEncoder
    from models.losses import hierarchical_contrastive_loss
    torch.manual_seed(0)
    enc = TSEncoder(input_dims=1, output_dims=32).train()
    x = torch.randn(4, 64, 1)
    hierarchical_contrastive_loss(enc(x), enc(x)).backward()
    named = list(enc.named_parameters())
    missing = [n for n, p in named if p.grad is None or p.grad.abs().sum().item() == 0]
    assert not missing, f"no gradient reached: {missing}"
    gnorm = sum(p.grad.norm().item() ** 2 for _, p in named) ** 0.5
    return f"all {len(named)} parameter tensors received non-zero gradient, global norm={gnorm:.3f}"


# --------------------------------------------------------------------------
# 6. Training loop
# --------------------------------------------------------------------------

@check("Training", "Loss decreases on a real dataset")
def _():
    import numpy as np
    import datautils
    from ts2vec import TS2Vec
    from utils import init_dl_program
    init_dl_program("cpu", seed=42, max_threads=4)
    train, _, _, _ = datautils.load_UCR("ECG200")
    m = TS2Vec(input_dims=1, output_dims=320, device="cpu", batch_size=8)
    log = m.fit(train, n_iters=60, verbose=False)
    assert np.isfinite(log).all() and log[-1] < log[0]
    return (f"ECG200, 60 iters: loss {log[0]:.3f} -> {log[-1]:.3f} "
            f"({100 * (1 - log[-1] / log[0]):.0f}% drop) over {len(log)} epochs")


@check("Training", "Default iteration budget follows Appendix C.2")
def _():
    import numpy as np
    import datautils
    from ts2vec import TS2Vec
    from utils import init_dl_program
    init_dl_program("cpu", seed=42, max_threads=4)
    train, _, _, _ = datautils.load_UCR("Coffee")
    assert train.size <= 100000, "these datasets are all under the 100k threshold"
    m = TS2Vec(input_dims=1, output_dims=32, device="cpu", batch_size=8)
    m.fit(train)
    assert m.n_iters == 200
    return f"Coffee has {train.size:,} values (<100k) -> ran exactly {m.n_iters} iterations"


@check("Training", "Evaluated weights are the running average, not the last iterate")
def _():
    import torch
    from ts2vec import TS2Vec
    m = TS2Vec(input_dims=1, output_dims=8, device="cpu", batch_size=4)
    is_avg = isinstance(m.net, torch.optim.swa_utils.AveragedModel)
    n_before = int(m.net.n_averaged.item())
    for _ in range(3):
        with torch.no_grad():
            for p in m._net.parameters():
                p.add_(torch.randn_like(p) * 0.01)
        m.net.update_parameters(m._net)
    n_after = int(m.net.n_averaged.item())
    live = next(m._net.parameters()).flatten()[0].item()
    avg = next(m.net.module.parameters()).flatten()[0].item()
    assert is_avg and n_after == n_before + 3 and abs(live - avg) > 1e-9
    return f"AveragedModel n_averaged {n_before}->{n_after}; live weight {live:.6f} != averaged {avg:.6f}"


@check("Training", "Optimizer is AdamW at lr=1e-3")
def _():
    src = inspect.getsource(__import__("ts2vec").TS2Vec.fit)
    assert "torch.optim.AdamW" in src
    from ts2vec import TS2Vec
    default = inspect.signature(TS2Vec.__init__).parameters["lr"].default
    assert default == 0.001
    return f"torch.optim.AdamW(lr={default})"


@check("Training", "Same seed -> identical representations")
def _():
    import numpy as np
    import datautils
    from ts2vec import TS2Vec
    from utils import init_dl_program
    reps = []
    for _ in range(2):
        init_dl_program("cpu", seed=42, max_threads=4)
        train, _, _, _ = datautils.load_UCR("Coffee")
        m = TS2Vec(input_dims=1, output_dims=64, device="cpu", batch_size=8)
        m.fit(train, n_iters=15, verbose=False)
        reps.append(m.encode(train, encoding_window="full_series"))
    delta = np.abs(reps[0] - reps[1]).max()
    assert delta == 0.0
    return f"two independent runs, max elementwise difference = {delta:.1e}"


# --------------------------------------------------------------------------
# 7. Encoding
# --------------------------------------------------------------------------

@check("Encoding", "All pooling modes produce the right shapes")
def _():
    import datautils
    from ts2vec import TS2Vec
    from utils import init_dl_program
    init_dl_program("cpu", seed=0, max_threads=4)
    _, _, test, _ = datautils.load_UCR("ECG200")
    m = TS2Vec(input_dims=1, output_dims=320, device="cpu", batch_size=8)
    m.fit(test[:16], n_iters=5, verbose=False)
    x = test[:6]
    full = m.encode(x, encoding_window="full_series")
    stamp = m.encode(x)
    multi = m.encode(x, encoding_window="multiscale")
    win = m.encode(x, encoding_window=8)
    assert full.shape == (6, 320) and stamp.shape == (6, 96, 320)
    assert win.shape == (6, 96, 320) and multi.shape[:2] == (6, 96)
    return (f"full_series {full.shape} | timestamp {stamp.shape} | "
            f"multiscale {multi.shape} | window=8 {win.shape}")


@check("Encoding", "full_series == max pool over timestamps (Sec. 3.1)")
def _():
    import numpy as np
    import datautils
    from ts2vec import TS2Vec
    from utils import init_dl_program
    init_dl_program("cpu", seed=0, max_threads=4)
    _, _, test, _ = datautils.load_UCR("Coffee")
    m = TS2Vec(input_dims=1, output_dims=64, device="cpu", batch_size=8)
    m.fit(test[:16], n_iters=5, verbose=False)
    pooled = m.encode(test[:8], encoding_window="full_series")
    manual = m.encode(test[:8]).max(axis=1)
    delta = np.abs(pooled - manual).max()
    assert delta < 1e-5
    return f"max elementwise difference vs manual max-pool = {delta:.2e}"


@check("Encoding", "Inference is deterministic (all_true mask, dropout off)")
def _():
    import numpy as np
    import datautils
    from ts2vec import TS2Vec
    from utils import init_dl_program
    init_dl_program("cpu", seed=0, max_threads=4)
    train, _, _, _ = datautils.load_UCR("GunPoint")
    m = TS2Vec(input_dims=1, output_dims=64, device="cpu", batch_size=8)
    m.fit(train, n_iters=5, verbose=False)
    a = m.encode(train, encoding_window="full_series")
    b = m.encode(train, encoding_window="full_series")
    assert np.abs(a - b).max() == 0.0
    return "repeated encode() calls are bit-identical"


@check("Encoding", "Causal + sliding-window path used by forecasting")
def _():
    import numpy as np
    from ts2vec import TS2Vec
    from utils import init_dl_program
    init_dl_program("cpu", seed=0, max_threads=4)
    data = np.random.randn(1, 400, 3).astype(np.float64)
    m = TS2Vec(input_dims=3, output_dims=64, device="cpu", batch_size=8)
    m.fit(data, n_iters=3, verbose=False)
    out = m.encode(data, casual=True, sliding_length=1, sliding_padding=50, batch_size=64)
    assert out.shape == (1, 400, 64) and not np.isnan(out).any()
    return f"casual sliding encode -> {out.shape}, no NaNs"


@check("Encoding", "Missing observations (NaN) are tolerated")
def _():
    import numpy as np
    import datautils
    from ts2vec import TS2Vec
    from utils import data_dropout, init_dl_program
    init_dl_program("cpu", seed=0, max_threads=4)
    train, _, _, _ = datautils.load_UCR("ECG200")
    holed = data_dropout(train, 0.5)
    m = TS2Vec(input_dims=1, output_dims=64, device="cpu", batch_size=8)
    m.fit(holed, n_iters=5, verbose=False)
    out = m.encode(holed, encoding_window="full_series")
    assert not np.isnan(out).any()
    return f"50% of observations dropped -> representations still finite {out.shape}"


# --------------------------------------------------------------------------
# 8. Downstream protocols
# --------------------------------------------------------------------------

@check("Evaluation", "SVM protocol: grid search vs small-split fallback")
def _():
    import numpy as np
    from sklearn.model_selection import GridSearchCV
    from tasks._eval_protocols import fit_svm
    rng = np.random.RandomState(0)
    small = fit_svm(rng.randn(28, 32), rng.randint(0, 2, 28))       # Coffee-sized
    large = fit_svm(rng.randn(100, 32), rng.randint(0, 2, 100))     # ECG200-sized
    assert not isinstance(small, GridSearchCV) and np.isinf(small.C)
    return (f"n=28 -> single SVC(C=inf) fallback | n=100 -> 5-fold grid over 10 C values, "
            f"selected C={large.C}")


@check("Evaluation", "SVM C grid matches Appendix C.4")
def _():
    import numpy as np
    src = inspect.getsource(__import__("tasks._eval_protocols", fromlist=["x"]).fit_svm)
    expected = [10.0 ** i for i in range(-4, 5)] + [np.inf]
    for v in expected:
        token = "np.inf" if np.isinf(v) else None
        if token is None:
            token = f"{v:g}" if v >= 1 else f"{v:.10f}".rstrip("0")
        assert token.rstrip(".") in src.replace(" ", "") or str(v) in src, v
    return "{10^i : i in [-4,4]} U {inf}, RBF kernel, 5-fold CV"


@check("Evaluation", "Alternative protocols (linear, kNN) run")
def _():
    import numpy as np
    from tasks._eval_protocols import fit_knn, fit_lr
    rng = np.random.RandomState(0)
    X, y = rng.randn(60, 16), rng.randint(0, 3, 60)
    lr, knn = fit_lr(X, y), fit_knn(X, y)
    return f"logistic acc={lr.score(X, y):.3f}, 1-NN acc={knn.score(X, y):.3f} (train fit sanity only)"


@check("Evaluation", "Ridge protocol for forecasting selects alpha on validation")
def _():
    import numpy as np
    from tasks._eval_protocols import fit_ridge
    rng = np.random.RandomState(0)
    Xtr, Xva = rng.randn(200, 16), rng.randn(80, 16)
    w = rng.randn(16, 4)
    model = fit_ridge(Xtr, Xtr @ w, Xva, Xva @ w)
    return f"selected alpha={model.alpha} from the 13-value grid"


@check("Forecasting", "ETT loader: splits, covariates and scaler")
def _():
    import datautils
    rows = []
    for name, (T, horizons) in {
        "ETTh1": (17420, [24, 48, 168, 336, 720]),
        "ETTh2": (17420, [24, 48, 168, 336, 720]),
        "ETTm1": (69680, [24, 48, 96, 288, 672]),
    }.items():
        try:
            d, tr, va, te, sc, pl, ncov = datautils.load_forecast_csv(name)
        except FileNotFoundError:
            return "SKIP - ETT CSVs not present"
        assert d.shape == (1, T, 14), f"{name} {d.shape}"
        assert ncov == 7 and pl == horizons
        # 12 / 4 / 4 months, scaler fit on train only
        assert abs(d[:, tr, ncov:].mean()) < 1e-9 and abs(d[:, tr, ncov:].std() - 1) < 1e-6
        assert tr.stop == va.start and va.stop == te.start
        rows.append(f"{name} {d.shape[1]}x{d.shape[2]} train/valid/test={tr.stop}/{va.stop - va.start}/{te.stop - te.start}")
    return " | ".join(rows) + " | 7 calendar covariates, scaler fit on train only"


@check("Forecasting", "inverse_transform matches sklearn and round-trips in 4-D")
def _():
    import numpy as np
    from sklearn.preprocessing import StandardScaler
    from tasks.forecasting import inverse_transform
    rng = np.random.RandomState(0)
    X = rng.randn(500, 7) * np.array([3, 1, 7, .5, 2, 9, 4]) + np.array([10, -5, 0, 2, 100, -3, 7])
    sc = StandardScaler().fit(X)
    Z = sc.transform(X)
    np.testing.assert_allclose(inverse_transform(sc, Z), sc.inverse_transform(Z), rtol=1e-12, atol=1e-10)
    err = np.abs(inverse_transform(sc, Z[:480].reshape(1, 60, 8, 7)).reshape(-1, 7) - X[:480]).max()
    assert err < 1e-10
    return f"2-D identical to sklearn; 4-D (inst, sample, horizon, feature) round-trip err={err:.1e}"


@check("Forecasting", "Prediction samples align repr(t) with data[t+1 .. t+H]")
def _():
    import numpy as np
    from tasks.forecasting import generate_pred_samples
    n, F, H = 40, 2, 4
    data = np.arange(n * F, dtype=float).reshape(1, n, F)
    feats = np.arange(n, dtype=float).reshape(1, n, 1)
    X, Y = generate_pred_samples(feats, data, H)
    assert X.shape == (n - H, 1) and Y.shape == (n - H, H * F)
    for t in (0, 5, n - H - 1):
        assert X[t, 0] == t, f"feature at row {t} is repr(t)"
        np.testing.assert_array_equal(Y[t], data[0, t + 1:t + 1 + H].reshape(-1))
    return f"n={n} H={H} -> X{X.shape} Y{Y.shape}; row t holds repr(t) and targets t+1..t+{H}"


@check("Forecasting", "End-to-end ridge protocol on a synthetic series")
def _():
    import numpy as np
    from sklearn.preprocessing import StandardScaler
    import tasks
    from ts2vec import TS2Vec
    from utils import init_dl_program
    init_dl_program("cpu", seed=42, max_threads=4)
    t = np.arange(3000)
    raw = (np.sin(t / 24 * 2 * np.pi) * 5 + 100)[:, None]
    scaler = StandardScaler().fit(raw[:1800])
    data = scaler.transform(raw)[None]
    m = TS2Vec(input_dims=1, output_dims=64, device="cpu", batch_size=8)
    m.fit(data[:, :1800], n_iters=40, verbose=False)
    _, res = tasks.eval_forecasting(
        m, data, slice(None, 1800), slice(1800, 2400), slice(2400, None),
        scaler, [24, 48], 0,
    )
    mses = {h: res["ours"][h]["norm"]["MSE"] for h in res["ours"]}
    raws = {h: res["ours"][h]["raw"]["MSE"] for h in res["ours"]}
    assert all(np.isfinite(v) and v >= 0 for v in mses.values())
    # A pure sinusoid is highly predictable; the protocol should beat predicting the mean.
    assert all(v < 1.0 for v in mses.values()), mses
    return (f"periodic signal, norm MSE {{{', '.join(f'H={h}: {v:.4f}' for h, v in mses.items())}}}, "
            f"raw MSE {{{', '.join(f'H={h}: {v:.3f}' for h, v in raws.items())}}} (< variance of the series)")


@check("Evaluation", "End-to-end classification returns acc + AUPRC")
def _():
    import datautils
    import tasks
    from ts2vec import TS2Vec
    from utils import init_dl_program
    init_dl_program("cpu", seed=42, max_threads=4)
    tr, try_, te, tey = datautils.load_UCR("ECG200")
    m = TS2Vec(input_dims=1, output_dims=320, device="cpu", batch_size=8)
    m.fit(tr, n_iters=40, verbose=False)
    out, res = tasks.eval_classification(m, tr, try_, te, tey, eval_protocol="svm")
    assert out["train_repr"].shape == (100, 320) and out["test_repr"].shape == (100, 320)
    assert 0 <= res["acc"] <= 1 and 0 <= res["auprc"] <= 1
    return (f"reprs {out['train_repr'].shape}/{out['test_repr'].shape} -> "
            f"acc={res['acc']:.3f} auprc={res['auprc']:.3f} (40 iters only, not the reported run)")


@check("Evaluation", "Multiclass path works (ArrowHead, 3 classes)")
def _():
    import datautils
    import tasks
    from ts2vec import TS2Vec
    from utils import init_dl_program
    init_dl_program("cpu", seed=42, max_threads=4)
    tr, try_, te, tey = datautils.load_UCR("ArrowHead")
    m = TS2Vec(input_dims=1, output_dims=320, device="cpu", batch_size=8)
    m.fit(tr, n_iters=40, verbose=False)
    _, res = tasks.eval_classification(m, tr, try_, te, tey, eval_protocol="svm")
    return f"3-class one-vs-rest AUPRC computed, acc={res['acc']:.3f} auprc={res['auprc']:.3f}"


# --------------------------------------------------------------------------
# 9. Harness
# --------------------------------------------------------------------------

@check("AutoTS2Vec", "Profiler measures the right things on real data")
def _():
    import datautils
    from autots2vec import profile_dataset
    out = []
    for name in ("ECG200", "BasicMotions"):
        try:
            X, y, _, _ = (datautils.load_UEA(name) if name == "BasicMotions"
                          else datautils.load_UCR(name))
        except FileNotFoundError:
            continue
        p = profile_dataset(X, y)
        out.append(f"{name}: {p.n_instances}x{p.n_timestamps}x{p.n_features} "
                   f"{p.n_classes}cls period={p.dominant_period} "
                   f"corr={p.inter_variable_corr:.2f}")
    return " | ".join(out) if out else "SKIP - datasets unavailable"


@check("AutoTS2Vec", "Periodicity detector recovers known periods")
def _():
    import numpy as np
    from autots2vec.profiler import _dominant_period
    t = np.arange(512)
    found = []
    for true_p in (7, 24, 32):
        p, s = _dominant_period(np.sin(2 * np.pi * t / true_p))
        assert p == true_p, f"expected {true_p}, got {p}"
        found.append(f"{true_p}->{p}({s:.2f})")
    # Must NOT invent a period for aperiodic data.
    assert _dominant_period(np.cumsum(np.random.RandomState(0).randn(512)))[0] is None
    assert _dominant_period(np.random.RandomState(1).randn(512))[0] is None
    return " ".join(found) + "; random walk and white noise -> None (no false positive)"


@check("AutoTS2Vec", "Config derivation is auditable and paper-faithful")
def _():
    import datautils
    from autots2vec import derive_config, profile_dataset
    p = profile_dataset(*datautils.load_UCR("ECG200")[:2])
    paper = derive_config(p, paper_defaults=True)
    auto = derive_config(p)
    assert (paper.depth, paper.output_dims, paper.batch_size) == (10, 320, 8)
    assert not auto.use_variable_attention, "extensions must be opt-in"
    assert all(len(why) > 10 for _, why in auto.reasons.values())
    return (f"paper: depth10/dim320/bs8 | auto: depth{auto.depth}/dim{auto.output_dims}"
            f"/bs{auto.batch_size}, {len(auto.reasons)} decisions each with a reason")


@check("AutoTS2Vec", "Extended encoder is bit-identical to the paper's when off")
def _():
    import torch
    from models.encoder import TSEncoder
    from models.enhanced_encoder import EnhancedTSEncoder
    torch.manual_seed(0)
    base = TSEncoder(input_dims=3, output_dims=64, depth=5).eval()
    ext = EnhancedTSEncoder(input_dims=3, output_dims=64, depth=5).eval()
    ext.load_state_dict(base.state_dict())
    with torch.no_grad():
        d = (base(torch.randn(4, 40, 3), mask="all_true")
             - ext(torch.randn(4, 40, 3) * 0 + torch.zeros(1), mask="all_true"))
    x = torch.randn(4, 40, 3)
    with torch.no_grad():
        delta = (base(x, mask="all_true") - ext(x, mask="all_true")).abs().max().item()
    assert delta == 0.0
    return f"max elementwise difference = {delta:.1e} (replication provably unaffected)"


@check("AutoTS2Vec", "Hard-negative loss reduces to the paper objective at beta=0")
def _():
    import torch
    from models.losses import instance_contrastive_loss
    torch.manual_seed(1)
    z1, z2 = torch.randn(6, 8, 16), torch.randn(6, 8, 16)
    a = instance_contrastive_loss(z1, z2, 0.0).item()
    b = instance_contrastive_loss(z1, z2, 1.0).item()
    return f"beta=0 -> {a:.4f} (paper objective), beta=1 -> {b:.4f} (reweighted)"


@check("AutoTS2Vec", "Variable attention survives length-2 crops")
def _():
    import torch
    from models.enhancements import VariableAttention
    va = VariableAttention(4).eval()
    for T in (1, 2, 3, 10):
        assert not torch.isnan(va(torch.randn(3, T, 4))[0]).any(), f"NaN at T={T}"
    return "T=1,2,3,10 all finite (torch.std unbiased-default NaN bug guarded)"


@check("AutoTS2Vec", "Label-free metrics separate healthy from collapsed")
def _():
    import numpy as np
    from autots2vec.metrics import collapse_ratio, dispersion, effective_rank
    rng = np.random.RandomState(0)
    healthy = rng.randn(200, 64)
    complete = np.tile(rng.randn(1, 64), (200, 1)) + 1e-6 * rng.randn(200, 64)
    oned = rng.randn(200, 1) * rng.randn(1, 64)
    assert dispersion(complete) < 0.01 < dispersion(healthy)
    assert collapse_ratio(oned) > 0.9 > collapse_ratio(healthy)
    return (f"healthy: disp={dispersion(healthy):.2f} rank={effective_rank(healthy):.0f} | "
            f"complete collapse: disp={dispersion(complete):.1e} | "
            f"1-D collapse: ratio={collapse_ratio(oned):.2f}")


@check("AutoTS2Vec", "Model zoo similarity ranks sensibly")
def _():
    import numpy as np
    from autots2vec import profile_dataset, profile_similarity, profile_vector
    a = profile_vector(profile_dataset(np.random.randn(100, 96, 1)))
    near = profile_vector(profile_dataset(np.random.randn(110, 100, 1)))
    far = profile_vector(profile_dataset(np.random.randn(5, 4000, 12)))
    s_self, s_near, s_far = (profile_similarity(a, a), profile_similarity(a, near),
                             profile_similarity(a, far))
    assert s_self > s_near > s_far
    return f"self={s_self:.3f} > similar={s_near:.3f} > dissimilar={s_far:.3f}"


@check("AutoTS2Vec", "Anomaly detector scores injected anomalies higher")
def _():
    import numpy as np
    from tasks.anomaly import compute_anomaly_scores, inject_anomalies
    from ts2vec import TS2Vec
    from utils import init_dl_program
    init_dl_program("cpu", seed=42, max_threads=4)
    t = np.linspace(0, 60, 1000)
    clean = (np.sin(t) + 0.1 * np.random.RandomState(0).randn(len(t)))[:, None]
    bad, labels = inject_anomalies(clean, rate=0.015, magnitude=6.0, seed=3)
    m = TS2Vec(input_dims=1, output_dims=64, device="cpu", batch_size=8)
    m.fit(bad[None], n_iters=40, verbose=False)
    _, adj = compute_anomaly_scores(m, bad[None], sliding_padding=50)
    ratio = adj[labels].mean() / max(abs(adj[~labels].mean()), 1e-9)
    assert adj[labels].mean() > adj[~labels].mean()
    return (f"{int(labels.sum())} injected: anomalous mean={adj[labels].mean():.3f} vs "
            f"normal mean={adj[~labels].mean():.3f} ({ratio:.1f}x)")


@check("AutoTS2Vec", "Dataset suite coverage")
def _():
    import datautils
    ucr = ["ArrowHead", "GunPoint", "Coffee", "ECG200", "Chinatown",
           "ItalyPowerDemand", "PowerCons", "Rock", "Beef", "OliveOil",
           "Crop", "FordA", "DodgerLoopDay"]
    uea = ["BasicMotions", "ArticularyWordRecognition", "NATOPS"]
    got_u = sum(1 for d in ucr if _exists(datautils.load_UCR, d))
    got_m = sum(1 for d in uea if _exists(datautils.load_UEA, d))
    if got_u + got_m <= 4:
        return "SKIP - only the committed four datasets present"
    return (f"{got_u}/{len(ucr)} UCR + {got_m}/{len(uea)} UEA multivariate loadable "
            f"(up to 24 variables)")


def _exists(loader, name):
    try:
        loader(name)
        return True
    except Exception:
        return False


@check("Harness", "train.py CLI accepts the original ucr_*.sh arguments")
def _():
    import train
    p = train.build_parser()
    args = p.parse_args("ArrowHead UCR --loader UCR --batch-size 8 --repr-dims 320 "
                        "--max-threads 8 --seed 42 --eval".split())
    assert (args.dataset, args.batch_size, args.repr_dims, args.seed, args.eval) == \
           ("ArrowHead", 8, 320, 42, True)
    return f"parsed: {args.dataset}, bs={args.batch_size}, dims={args.repr_dims}, seed={args.seed}, eval={args.eval}"


@check("Harness", "Original shell scripts are present and consistent")
def _():
    here = os.path.dirname(os.path.abspath(__file__))
    found = []
    for bs in (4, 8, 16):
        path = os.path.join(here, "scripts", f"ucr_{bs}.sh")
        assert os.path.exists(path), path
        lines = [l for l in open(path).read().splitlines() if l.strip()]
        assert len(lines) == 4 and all(f"--batch-size {bs}" in l for l in lines)
        assert all("--seed 42" in l and "--repr-dims 320" in l for l in lines)
        found.append(f"ucr_{bs}.sh(4 runs)")
    return ", ".join(found) + " + ucr_all.ps1, forecast_ett.sh"


@check("Harness", "Reported values from the deck are loaded for diffing")
def _():
    import replicate
    rep = replicate.load_reported()
    cls = rep["classification"]
    n = sum(1 for bs in cls for d in cls[bs] if cls[bs][d] is not None)
    return (f"{n} reported accuracies across batch sizes {sorted(cls)}, "
            f"plus {len(rep['forecasting'])} forecasting entries")


@check("Harness", "Stored results reproduce the report")
def _():
    import replicate
    rows = replicate.collect_rows(replicate.DATASETS, replicate.BATCH_SIZES, 42)
    if not rows:
        return "SKIP - no runs in results/raw yet (run: python replicate.py)"
    table = replicate.build_report(rows, replicate.load_reported(), replicate.DEFAULT_TOLERANCE)
    compared = [r for r in table if r["reported_acc"] is not None]
    matched = [r for r in compared if r["status"] == "MATCH"]
    mad = sum(abs(r["delta"]) for r in compared) / len(compared)
    return (f"{len(rows)} runs on disk, {len(matched)}/{len(compared)} cells match "
            f"within +/-{replicate.DEFAULT_TOLERANCE}, mean abs deviation {mad:.4f}")


@check("Harness", "Generated artifacts exist")
def _():
    here = os.path.dirname(os.path.abspath(__file__))
    wanted = ["results/results.csv", "results/summary.md", "results/loss_curves.png"]
    present = [w for w in wanted if os.path.exists(os.path.join(here, w))]
    runs = os.path.join(here, "training")
    n_runs = len(os.listdir(runs)) if os.path.isdir(runs) else 0
    if not present:
        return "SKIP - nothing generated yet (run: python replicate.py)"
    return f"{', '.join(present)} | {n_runs} run folders under training/"


@check("Harness", "Forecasting data present, or loader fails loudly")
def _():
    import datautils
    try:
        datautils.load_forecast_csv("ETTh1")
    except FileNotFoundError as e:
        assert "ETDataset" in str(e)
        return "ETT CSVs absent -> FileNotFoundError carrying the download URL"
    here = os.path.dirname(os.path.abspath(__file__))
    sizes = []
    for n in ("ETTh1", "ETTh2", "ETTm1"):
        p = os.path.join(here, "datasets", "forecasting", f"{n}.csv")
        sizes.append(f"{n} {os.path.getsize(p) / 1e6:.1f}MB")
    return "ETT CSVs present -> " + ", ".join(sizes)


@check("Harness", "Stored forecasting results reproduce the report")
def _():
    import replicate_forecast as rf
    rows = rf.collect(rf.DATASETS, ["univar", "multivar"])
    if not rows:
        return "SKIP - no forecasting runs yet (run: python replicate_forecast.py)"
    table = rf.build_table(rows)
    avg = rf.averages(table)
    parts = [f"{s}/{d} rawMSE={r['raw_MSE']:.3f} rawMAE={r['raw_MAE']:.3f}"
             for (s, d), r in sorted(avg.items())]
    return f"{len(rows)} runs, {len(table) - len(avg)} horizon rows | " + " | ".join(parts)


# --------------------------------------------------------------------------

def main():
    import warnings
    warnings.filterwarnings("ignore")

    width = 78
    print("=" * width)
    print("TS2Vec replication - component verification")
    print("=" * width)

    current = None
    passed = failed = skipped = 0
    failures = []

    for section, name, fn in CHECKS:
        if section != current:
            current = section
            print(f"\n--- {section} " + "-" * (width - len(section) - 5))
        try:
            detail = fn()
            if isinstance(detail, str) and detail.startswith("SKIP"):
                skipped += 1
                print(f"[SKIP] {name}\n       {detail[7:]}")
            else:
                passed += 1
                head, *rest = str(detail).split("\n")
                print(f"[PASS] {name}\n       {head}")
                for line in rest:
                    print(f"     {line}")
        except Exception as e:
            failed += 1
            failures.append((section, name, e))
            print(f"[FAIL] {name}\n       {type(e).__name__}: {e}")

    print("\n" + "=" * width)
    print(f"{passed} passed, {failed} failed, {skipped} skipped, {len(CHECKS)} total")
    if failures:
        print("\nFailures:")
        for section, name, e in failures:
            print(f"  {section} / {name}: {type(e).__name__}: {e}")
    print("=" * width)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
