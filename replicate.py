"""Run the full replication grid and check it against the reported numbers.

Reproduces the classification experiments from the deck: 4 UCR datasets x
3 batch sizes {4, 8, 16}, all with seed 42 and repr-dim 320. Each cell is a
fresh `train.py` subprocess, exactly as the ucr_*.sh scripts do it, so runs
cannot leak RNG state into each other.

    python replicate.py                       # everything
    python replicate.py --batch-sizes 8       # just the headline configuration
    python replicate.py --datasets ECG200 --batch-sizes 4 8 16
    python replicate.py --report-only         # rebuild the report from results/

Outputs: results/results.csv, results/summary.md, results/loss_curves.png
"""

import argparse
import csv
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(HERE, "results")
RAW_DIR = os.path.join(RESULTS_DIR, "raw")

DATASETS = ["ArrowHead", "GunPoint", "Coffee", "ECG200"]
BATCH_SIZES = [4, 8, 16]

# The deck's numbers are quoted to 3 decimals, and a single test-set item is
# worth 0.57%-3.6% depending on the split size, so an exact match is not the
# bar. Anything inside this band is a successful replication.
DEFAULT_TOLERANCE = 0.05


def load_reported():
    with open(os.path.join(HERE, "reported_results.json")) as f:
        return json.load(f)


def run_one(dataset, batch_size, seed, repr_dims, max_threads, extra_args):
    os.makedirs(RAW_DIR, exist_ok=True)
    result_json = os.path.join(RAW_DIR, f"{dataset}_bs{batch_size}_seed{seed}.json")
    cmd = [
        sys.executable, "-u", os.path.join(HERE, "train.py"),
        dataset, "UCR",
        "--loader", "UCR",
        "--batch-size", str(batch_size),
        "--repr-dims", str(repr_dims),
        "--max-threads", str(max_threads),
        "--seed", str(seed),
        "--eval",
        "--result-json", result_json,
    ] + list(extra_args)

    print("\n" + "=" * 78)
    print(f"RUN  dataset={dataset}  batch_size={batch_size}  seed={seed}")
    print("=" * 78, flush=True)

    t0 = time.time()
    proc = subprocess.run(cmd, cwd=HERE)
    if proc.returncode != 0:
        raise RuntimeError(
            f"train.py failed for {dataset} bs={batch_size} (exit {proc.returncode})"
        )
    print(f"[{dataset} bs={batch_size}] wall clock {time.time() - t0:.1f}s")

    with open(result_json) as f:
        return json.load(f)


def collect_rows(datasets, batch_sizes, seed):
    """Read whatever result JSONs exist for the requested grid."""
    rows = []
    for bs in batch_sizes:
        for ds in datasets:
            path = os.path.join(RAW_DIR, f"{ds}_bs{bs}_seed{seed}.json")
            if not os.path.exists(path):
                continue
            with open(path) as f:
                rows.append(json.load(f))
    return rows


def build_report(rows, reported, tolerance):
    table = []
    for r in rows:
        bs = str(r["batch_size"])
        ds = r["dataset"]
        acc = r["eval_res"]["acc"]
        auprc = r["eval_res"].get("auprc")
        ref = reported["classification"].get(bs, {}).get(ds)
        if ref is None:
            delta, status = None, "no reported value"
        else:
            delta = acc - ref
            status = "MATCH" if abs(delta) <= tolerance else "MISMATCH"
        table.append(
            {
                "batch_size": int(bs),
                "dataset": ds,
                "reported_acc": ref,
                "replicated_acc": round(acc, 4),
                "delta": None if delta is None else round(delta, 4),
                "auprc": None if auprc is None else round(auprc, 4),
                "final_loss": None if r.get("final_loss") is None else round(r["final_loss"], 4),
                "train_sec": round(r["training_time_sec"], 1),
                "status": status,
            }
        )
    table.sort(key=lambda x: (x["batch_size"], DATASETS.index(x["dataset"])
                              if x["dataset"] in DATASETS else 99))
    return table


def write_csv(table, path):
    if not table:
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0].keys()))
        w.writeheader()
        w.writerows(table)


def write_markdown(table, path, tolerance, seed):
    compared = [r for r in table if r["reported_acc"] is not None]
    matches = [r for r in compared if r["status"] == "MATCH"]

    lines = [
        "# TS2Vec replication - results",
        "",
        f"Seed {seed}, representation dim 320, SVM (RBF) evaluation protocol, "
        f"match tolerance +/-{tolerance:.3f} absolute accuracy.",
        "",
        "| Batch | Dataset | Reported acc | Replicated acc | Delta | AUPRC | Final loss | Train (s) | Status |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in table:
        rep = "-" if r["reported_acc"] is None else f"{r['reported_acc']:.3f}"
        dlt = "-" if r["delta"] is None else f"{r['delta']:+.3f}"
        aup = "-" if r["auprc"] is None else f"{r['auprc']:.3f}"
        fl = "-" if r["final_loss"] is None else f"{r['final_loss']:.3f}"
        lines.append(
            f"| {r['batch_size']} | {r['dataset']} | {rep} | {r['replicated_acc']:.3f} "
            f"| {dlt} | {aup} | {fl} | {r['train_sec']:.0f} | {r['status']} |"
        )

    lines += [
        "",
        f"**{len(matches)}/{len(compared)} reported cells reproduced within tolerance.**",
        "",
    ]
    if compared:
        worst = max(compared, key=lambda r: abs(r["delta"]))
        mean_abs = sum(abs(r["delta"]) for r in compared) / len(compared)
        lines += [
            f"- Mean absolute deviation from the deck: {mean_abs:.4f}",
            f"- Largest deviation: {worst['dataset']} at batch size "
            f"{worst['batch_size']} ({worst['delta']:+.4f})",
            "",
        ]

    by_bs = {}
    for r in table:
        by_bs.setdefault(r["batch_size"], []).append(r["replicated_acc"])
    lines.append("Mean replicated accuracy per batch size: " + ", ".join(
        f"bs={bs}: {sum(v) / len(v):.3f}" for bs, v in sorted(by_bs.items())
    ))
    lines.append("")

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def plot_loss_curves(datasets, batch_sizes, seed, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        print("matplotlib/numpy not available - skipping the loss-curve figure.")
        return

    curves = {}
    for bs in batch_sizes:
        for ds in datasets:
            p = os.path.join(RAW_DIR, f"{ds}_bs{bs}_seed{seed}.json")
            if not os.path.exists(p):
                continue
            with open(p) as f:
                run_dir = json.load(f)["run_dir"]
            loss_path = os.path.join(run_dir, "loss_log.npy")
            if not os.path.isabs(loss_path):
                loss_path = os.path.join(HERE, loss_path)
            if os.path.exists(loss_path):
                curves.setdefault(ds, {})[bs] = np.load(loss_path)

    if not curves:
        return

    n = len(curves)
    fig, axes = plt.subplots(1, n, figsize=(4 * n, 3.2), squeeze=False)
    for ax, (ds, per_bs) in zip(axes[0], curves.items()):
        for bs, log in sorted(per_bs.items()):
            ax.plot(range(1, len(log) + 1), log, label=f"bs={bs}")
        ax.set_title(ds)
        ax.set_xlabel("epoch")
        ax.set_ylabel("hierarchical contrastive loss")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    fig.suptitle("Stage 1: unsupervised training loss")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    print(f"Wrote {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=DATASETS)
    ap.add_argument("--batch-sizes", nargs="+", type=int, default=BATCH_SIZES)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--repr-dims", type=int, default=320)
    ap.add_argument("--max-threads", type=int, default=8)
    ap.add_argument("--tolerance", type=float, default=DEFAULT_TOLERANCE)
    ap.add_argument("--report-only", action="store_true",
                    help="Skip training; rebuild the report from results/raw/")
    ap.add_argument("--extra", nargs=argparse.REMAINDER, default=[],
                    help="Extra args forwarded verbatim to train.py")
    args = ap.parse_args()

    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(RAW_DIR, exist_ok=True)
    reported = load_reported()

    if not args.report_only:
        t0 = time.time()
        for bs in args.batch_sizes:
            for ds in args.datasets:
                run_one(ds, bs, args.seed, args.repr_dims, args.max_threads, args.extra)
        print(f"\nAll runs finished in {time.time() - t0:.1f}s")

    rows = collect_rows(args.datasets, args.batch_sizes, args.seed)
    if not rows:
        print("No results found. Run without --report-only first.")
        return 1

    table = build_report(rows, reported, args.tolerance)
    write_csv(table, os.path.join(RESULTS_DIR, "results.csv"))
    write_markdown(table, os.path.join(RESULTS_DIR, "summary.md"), args.tolerance, args.seed)
    plot_loss_curves(args.datasets, args.batch_sizes, args.seed,
                     os.path.join(RESULTS_DIR, "loss_curves.png"))

    print("\n" + "=" * 78)
    print("REPLICATION SUMMARY")
    print("=" * 78)
    header = f"{'bs':>3}  {'dataset':<12} {'reported':>9} {'replicated':>11} {'delta':>8}  status"
    print(header)
    print("-" * len(header))
    for r in table:
        rep = "   -   " if r["reported_acc"] is None else f"{r['reported_acc']:.3f}"
        dlt = "   -  " if r["delta"] is None else f"{r['delta']:+.3f}"
        print(f"{r['batch_size']:>3}  {r['dataset']:<12} {rep:>9} "
              f"{r['replicated_acc']:>11.3f} {dlt:>8}  {r['status']}")

    compared = [r for r in table if r["reported_acc"] is not None]
    matched = sum(1 for r in compared if r["status"] == "MATCH")
    print("-" * len(header))
    print(f"{matched}/{len(compared)} reported cells reproduced within "
          f"+/-{args.tolerance:.3f}")
    print(f"\nWrote {os.path.join(RESULTS_DIR, 'results.csv')}")
    print(f"Wrote {os.path.join(RESULTS_DIR, 'summary.md')}")
    return 0 if matched == len(compared) else 2


if __name__ == "__main__":
    sys.exit(main())
