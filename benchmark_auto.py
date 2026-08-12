"""Ablation: do the extensions actually help, or just add parameters?

Runs each variant over multiple seeds and reports mean +/- std, because with
test splits of 28-175 items a single seed proves nothing. Variants:

  paper      Appendix C.2 settings, baseline encoder. The control.
  auto       Auto-derived depth/width/batch. Same objective, same architecture.
  auto+hard  Auto config plus hard-negative reweighting (slide 17, gap 3).
  auto+all   Everything the profiler considers applicable to the dataset.

Experiment 2 is a controlled test of variable attention on synthetic
multivariate data where the label is carried *only* by the correlation between
two variables - each variable alone is uninformative by construction, so a
model that cannot see inter-variable structure is pinned at chance.

    python benchmark_auto.py                 # both experiments, 3 seeds
    python benchmark_auto.py --seeds 5
    python benchmark_auto.py --only multivariate
"""

import argparse
import json
import os
import time
import warnings

import numpy as np

import datautils
from autots2vec import AutoTS2Vec
from utils import init_dl_program

warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
UCR_DATASETS = ["ArrowHead", "GunPoint", "Coffee", "ECG200"]

VARIANTS = {
    "paper":     dict(paper_defaults=True, enable_extensions=False),
    "auto":      dict(paper_defaults=False, enable_extensions=False),
    "auto+hard": dict(paper_defaults=False, enable_extensions=False,
                      overrides={"hard_negative_beta": 0.5}),
    "auto+all":  dict(paper_defaults=False, enable_extensions=True),
}


def make_coupled_multivariate(n_per_class=30, T=64, n_vars=12, noise=1.5, seed=0):
    """Synthetic data where the label lives in the inter-variable correlation.

    Both classes share the same per-variable marginal distribution: same mean,
    same variance, same spectrum. The only difference is whether variables 0
    and 1 move together or in opposition, and the pair is buried among
    `n_vars - 2` independent distractors.

    Note this is a *hard* task, not an impossible one for the baseline: the
    encoder's `Linear(F -> 64)` input projection already mixes variables, so it
    can represent correlation in principle. The question the experiment asks is
    whether making that interaction explicit helps when the signal is weak and
    the distractors are many. Difficulty is calibrated so the baseline scores
    ~0.69 - clear of both the 0.50 chance floor and the 1.00 ceiling, where no
    variant could be distinguished from another.
    """
    rng = np.random.RandomState(seed)
    X, y = [], []
    for label in (0, 1):
        for _ in range(n_per_class):
            t = np.linspace(0, 4 * np.pi, T)
            base = np.sin(t + rng.uniform(0, 2 * np.pi)) * rng.uniform(0.8, 1.2)
            partner = base if label == 0 else -base
            series = [
                base + rng.randn(T) * noise,
                partner + rng.randn(T) * noise,
            ]
            for _ in range(n_vars - 2):
                series.append(rng.randn(T) * noise + np.sin(t + rng.uniform(0, 2 * np.pi)))
            X.append(np.stack(series, axis=-1))
            y.append(label)
    X = np.asarray(X)
    y = np.asarray(y)
    idx = rng.permutation(len(X))
    return X[idx], y[idx]


def run_variant(Xtr, ytr, Xte, yte, spec, seed, device="cpu"):
    init_dl_program(device, seed=seed, max_threads=8)
    overrides = spec.get("overrides")
    model = AutoTS2Vec(
        device=device, seed=seed, verbose=False,
        paper_defaults=spec["paper_defaults"],
        enable_extensions=spec["enable_extensions"],
        config_overrides=overrides,
    )
    t0 = time.time()
    model.fit(Xtr, ytr)
    res = model.evaluate(Xte, yte, X_train=Xtr, y_train=ytr)
    res["wall_sec"] = time.time() - t0
    res["params"] = sum(p.numel() for p in model._net.parameters())
    res["depth"] = model.config.depth
    return res


def agg(values):
    a = np.asarray(values, dtype=float)
    return a.mean(), (a.std(ddof=1) if len(a) > 1 else 0.0)


def experiment_ucr(seeds, device):
    print("\n" + "=" * 78)
    print("EXPERIMENT 1 - four real UCR datasets, univariate")
    print("=" * 78)
    rows = {}
    for ds in UCR_DATASETS:
        Xtr, ytr, Xte, yte = datautils.load_UCR(ds)
        print(f"\n{ds}  (train {len(Xtr)}, test {len(Xte)}, T={Xtr.shape[1]})")
        print(f"  {'variant':<11} {'accuracy':>16} {'AUPRC':>8} {'params':>9} {'depth':>6} {'sec':>7}")
        for name, spec in VARIANTS.items():
            accs, aucs, secs = [], [], []
            info = None
            for s in seeds:
                r = run_variant(Xtr, ytr, Xte, yte, spec, s, device)
                accs.append(r["acc"]); aucs.append(r["auprc"]); secs.append(r["wall_sec"])
                info = r
            m, sd = agg(accs)
            am, _ = agg(aucs)
            sm, _ = agg(secs)
            rows[(ds, name)] = dict(acc_mean=m, acc_std=sd, auprc=am,
                                    params=info["params"], depth=info["depth"], sec=sm)
            print(f"  {name:<11} {m:>9.4f} ±{sd:<5.4f} {am:>8.4f} "
                  f"{info['params']:>9,} {info['depth']:>6} {sm:>7.1f}")
    return rows


def experiment_multivariate(seeds, device):
    print("\n" + "=" * 78)
    print("EXPERIMENT 2 - synthetic multivariate: label is in the CORRELATION")
    print("=" * 78)
    print("Both classes have identical per-variable statistics. Only the sign of")
    print("the coupling between variable 0 and variable 1 differs, and that pair")
    print("is buried among 10 independent distractor variables.\n")

    rows = {}
    Xtr, ytr = make_coupled_multivariate(seed=0)
    Xte, yte = make_coupled_multivariate(n_per_class=40, seed=999)
    print(f"train {Xtr.shape}, test {Xte.shape}")
    print(f"  {'variant':<11} {'accuracy':>16} {'AUPRC':>8} {'params':>9} {'sec':>7}")
    for name in ("paper", "auto", "auto+all"):
        spec = VARIANTS[name]
        accs, aucs, secs = [], [], []
        info = None
        for s in seeds:
            r = run_variant(Xtr, ytr, Xte, yte, spec, s, device)
            accs.append(r["acc"]); aucs.append(r["auprc"]); secs.append(r["wall_sec"])
            info = r
        m, sd = agg(accs)
        am, _ = agg(aucs)
        sm, _ = agg(secs)
        rows[name] = dict(acc_mean=m, acc_std=sd, auprc=am,
                          params=info["params"], sec=sm)
        print(f"  {name:<11} {m:>9.4f} ±{sd:<5.4f} {am:>8.4f} {info['params']:>9,} {sm:>7.1f}")
    return rows


def experiment_diverse(seeds, device, datasets, loader, title):
    """Same ablation over a wider spread of real datasets."""
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)
    rows = {}
    for ds in datasets:
        try:
            Xtr, ytr, Xte, yte = loader(ds)
        except FileNotFoundError:
            print(f"\n{ds}: not downloaded, skipping "
                  f"(python scripts/fetch_datasets.py --only {ds})")
            continue
        print(f"\n{ds}  (train {Xtr.shape}, test {len(Xte)}, "
              f"{len(np.unique(ytr))} classes)")
        print(f"  {'variant':<11} {'accuracy':>16} {'AUPRC':>8} {'params':>9} {'sec':>7}")
        for name in ("paper", "auto", "auto+all"):
            spec = VARIANTS[name]
            accs, aucs, secs, info = [], [], [], None
            for s in seeds:
                r = run_variant(Xtr, ytr, Xte, yte, spec, s, device)
                accs.append(r["acc"]); aucs.append(r["auprc"]); secs.append(r["wall_sec"])
                info = r
            m, sd = agg(accs)
            am, _ = agg(aucs)
            sm, _ = agg(secs)
            rows[f"{ds}|{name}"] = dict(acc_mean=m, acc_std=sd, auprc=am,
                                        params=info["params"], sec=sm)
            print(f"  {name:<11} {m:>9.4f} ±{sd:<5.4f} {am:>8.4f} "
                  f"{info['params']:>9,} {sm:>7.1f}")
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--only", choices=["ucr", "multivariate", "uea", "diverse"])
    args = ap.parse_args()
    seeds = [42 + i for i in range(args.seeds)]

    out = {"seeds": seeds}
    t0 = time.time()
    only = args.only
    if only in (None, "ucr"):
        out["ucr"] = {f"{d}|{v}": r for (d, v), r in experiment_ucr(seeds, args.device).items()}
    if only in (None, "multivariate"):
        out["multivariate"] = experiment_multivariate(seeds, args.device)
    if only in (None, "uea"):
        out["uea"] = experiment_diverse(
            seeds, args.device,
            ["BasicMotions", "NATOPS", "ArticularyWordRecognition"],
            datautils.load_UEA,
            "EXPERIMENT 3 - REAL multivariate (UEA): 6, 24 and 9 variables",
        )
    if only in (None, "diverse"):
        out["diverse"] = experiment_diverse(
            seeds, args.device,
            ["Chinatown", "ItalyPowerDemand", "PowerCons", "Beef", "OliveOil",
             "DodgerLoopDay"],
            datautils.load_UCR,
            "EXPERIMENT 4 - wider univariate spread (short / imbalanced / gappy)",
        )

    # Verdict table
    if "ucr" in out:
        print("\n" + "=" * 78)
        print("VERDICT - mean accuracy across the four UCR datasets")
        print("=" * 78)
        for v in VARIANTS:
            accs = [out["ucr"][f"{d}|{v}"]["acc_mean"] for d in UCR_DATASETS]
            prm = [out["ucr"][f"{d}|{v}"]["params"] for d in UCR_DATASETS]
            sec = [out["ucr"][f"{d}|{v}"]["sec"] for d in UCR_DATASETS]
            print(f"  {v:<11} acc {np.mean(accs):.4f}   "
                  f"params {int(np.mean(prm)):,}   {np.mean(sec):.1f}s/run")

    path = os.path.join(HERE, "results", "ablation.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(out, f, indent=2, default=float)
    print(f"\ntotal {time.time() - t0:.0f}s   wrote {path}")


if __name__ == "__main__":
    main()
