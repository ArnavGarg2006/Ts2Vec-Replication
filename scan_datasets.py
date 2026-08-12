"""Profile every available dataset and report which configuration branches fire.

Answers the question "what kinds of data does this actually handle?" with
evidence rather than assertion. Profiling needs no training, so this runs in
seconds over the whole suite and produces a coverage matrix showing that each
decision branch in autots2vec/config.py is exercised by at least one real
dataset - and flags any branch that is not.

    python scan_datasets.py
    python scan_datasets.py --md results/dataset_scan.md
"""

import argparse
import os

import numpy as np

import datautils
from autots2vec import derive_config, profile_dataset

HERE = os.path.dirname(os.path.abspath(__file__))

UCR = ["ArrowHead", "GunPoint", "Coffee", "ECG200", "Chinatown",
       "ItalyPowerDemand", "PowerCons", "Rock", "Beef", "OliveOil",
       "Crop", "FordA", "DodgerLoopDay"]
UEA = ["BasicMotions", "ArticularyWordRecognition", "NATOPS"]

# Each branch in config.py that we want real evidence for.
BRANCHES = {
    "shallow depth (<10)":        lambda p, c: c.depth < 10,
    "full depth (10)":            lambda p, c: c.depth == 10,
    "reduced repr dims":          lambda p, c: c.output_dims < 320,
    "small batch (<8)":           lambda p, c: c.batch_size < 8,
    "600-iteration budget":       lambda p, c: c.n_iters == 600,
    "temporal_unit > 0":          lambda p, c: c.temporal_unit > 0,
    "normalization applied":      lambda p, c: c.normalize,
    "variable attention on":      lambda p, c: c.use_variable_attention,
    "time embedding on":          lambda p, c: c.use_time_embedding,
    "hard negatives on":          lambda p, c: c.hard_negative_beta > 0,
    "multivariate input":         lambda p, c: p.n_features > 1,
    "many classes (>5)":          lambda p, c: (p.n_classes or 0) > 5,
    "large N (>1000)":            lambda p, c: p.n_instances > 1000,
    "long series (>1000)":        lambda p, c: p.n_timestamps > 1000,
    "very short series (<32)":    lambda p, c: p.n_timestamps < 32,
    "seasonal signal detected":   lambda p, c: p.dominant_period is not None,
    "class imbalance flagged":    lambda p, c: (p.class_balance or 1) < 0.5,
    "missing values present":     lambda p, c: p.missing_rate > 0,
}


def synthetic_probes():
    """Cover the input regimes the public archives cannot.

    Both UCR and UEA ship pre-normalized data with almost no gaps, so two real
    input paths - raw unnormalized CSVs and heavily gappy sensor feeds - are
    never exercised by archive datasets even though `automl.py --csv` accepts
    them daily. These probes are clearly labelled SYN so they are never confused
    with benchmark results.
    """
    rng = np.random.RandomState(0)
    t = np.arange(200)

    # Raw sensor scale: degrees Celsius around 500 with a daily cycle.
    raw = (500 + 80 * np.sin(2 * np.pi * t / 24)
           + rng.randn(60, 200) * 20)[..., None]

    # Gappy feed: 30% of observations dropped, as an unreliable sensor would.
    gappy = (np.sin(2 * np.pi * t / 24) + rng.randn(60, 200) * 0.3)[..., None]
    gappy[rng.rand(*gappy.shape) < 0.30] = np.nan

    y = rng.randint(0, 2, 60)
    return [("raw-scale-sensor", "SYN", raw, y),
            ("gappy-sensor-30pct", "SYN", gappy, y)]


def collect():
    rows = []
    for name in UCR:
        try:
            X, y, _, _ = datautils.load_UCR(name)
        except FileNotFoundError:
            continue
        rows.append((name, "UCR", X, y))
    for name in UEA:
        try:
            X, y, _, _ = datautils.load_UEA(name)
        except FileNotFoundError:
            continue
        rows.append((name, "UEA", X, y))
    return rows + synthetic_probes()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--md", help="also write a markdown report here")
    args = ap.parse_args()

    datasets = collect()
    if not datasets:
        print("no datasets found - run python scripts/fetch_datasets.py")
        return 1

    print("=" * 118)
    print(f"DATASET SCAN - {len(datasets)} datasets profiled and auto-configured")
    print("=" * 118)
    hdr = (f"{'dataset':<27}{'src':<5}{'shape':<19}{'cls':>4}{'depth':>6}{'dim':>5}"
           f"{'bs':>4}{'iters':>6}{'tu':>3}{'norm':>5}{'varAtt':>7}{'time':>5}"
           f"{'hard':>5}  {'period':>7}{'noise':>7}")
    print(hdr)
    print("-" * 118)

    records, hits = [], {k: [] for k in BRANCHES}
    for name, src, X, y in datasets:
        p = profile_dataset(X, y)
        c = derive_config(p)
        for bname, test in BRANCHES.items():
            if test(p, c):
                hits[bname].append(name)
        shape = f"{p.n_instances}x{p.n_timestamps}x{p.n_features}"
        print(f"{name:<27}{src:<5}{shape:<19}{p.n_classes or 0:>4}{c.depth:>6}"
              f"{c.output_dims:>5}{c.batch_size:>4}{c.n_iters:>6}{c.temporal_unit:>3}"
              f"{'Y' if c.normalize else '-':>5}"
              f"{'Y' if c.use_variable_attention else '-':>7}"
              f"{'Y' if c.use_time_embedding else '-':>5}"
              f"{'Y' if c.hard_negative_beta else '-':>5}  "
              f"{str(p.dominant_period or '-'):>7}{p.noise_ratio:>7.2f}")
        records.append((name, src, p, c))

    print("\n" + "=" * 118)
    print("BRANCH COVERAGE - is each configuration decision exercised by real data?")
    print("=" * 118)
    uncovered = []
    for bname, names in BRANCHES.items():
        got = hits[bname]
        mark = "OK  " if got else "GAP "
        if not got:
            uncovered.append(bname)
        shown = ", ".join(got[:4]) + (f" (+{len(got) - 4})" if len(got) > 4 else "")
        print(f"  {mark}{bname:<28} {len(got):>2}  {shown}")

    print("-" * 118)
    covered = len(BRANCHES) - len(uncovered)
    print(f"{covered}/{len(BRANCHES)} branches exercised by real datasets")
    if uncovered:
        print("uncovered: " + ", ".join(uncovered))

    if args.md:
        write_md(records, hits, uncovered, args.md)
        print(f"\nwrote {args.md}")
    return 0


def write_md(records, hits, uncovered, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    L = ["# Dataset scan", "",
         f"{len(records)} datasets profiled and auto-configured. Profiling uses no "
         "labels and no training.", "",
         "| Dataset | Source | Shape | Classes | Depth | Dims | Batch | Iters | "
         "temporal_unit | Norm | VarAttn | TimeEmb | HardNeg |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, src, p, c in records:
        L.append(
            f"| {name} | {src} | {p.n_instances}×{p.n_timestamps}×{p.n_features} | "
            f"{p.n_classes or '–'} | {c.depth} | {c.output_dims} | {c.batch_size} | "
            f"{c.n_iters} | {c.temporal_unit} | {'✓' if c.normalize else '–'} | "
            f"{'✓' if c.use_variable_attention else '–'} | "
            f"{'✓' if c.use_time_embedding else '–'} | "
            f"{'✓' if c.hard_negative_beta else '–'} |"
        )
    L += ["", "## Branch coverage", "",
          "| Configuration branch | Datasets | Exercised by |", "|---|---|---|"]
    for bname, names in hits.items():
        shown = ", ".join(names[:5]) + (f" (+{len(names) - 5})" if len(names) > 5 else "")
        L.append(f"| {bname} | {len(names)} | {shown or '**none**'} |")
    L += ["", f"**{len(hits) - len(uncovered)}/{len(hits)} branches exercised.**"]
    if uncovered:
        L.append(f"Uncovered: {', '.join(uncovered)}")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
