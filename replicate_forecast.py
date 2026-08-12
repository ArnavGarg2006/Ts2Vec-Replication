"""Run the forecasting experiments and tabulate them against the deck.

Mirrors replicate.py, but for Sec. 3.2: the encoder is trained once per dataset,
then a ridge regression on the last-timestamp representation predicts each
horizon H. Metrics are reported per horizon and averaged, on both the
normalized scale and the raw (inverse-transformed) scale.

    python replicate_forecast.py                      # univariate, all 3
    python replicate_forecast.py --setting multivar
    python replicate_forecast.py --setting both --datasets ETTh1 ETTh2
    python replicate_forecast.py --report-only

Outputs: results/forecasting.csv, results/forecasting.md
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

DATASETS = ["ETTh1", "ETTh2", "ETTm1"]
LOADERS = {"univar": "forecast_csv_univar", "multivar": "forecast_csv"}


def load_reported():
    with open(os.path.join(HERE, "reported_results.json")) as f:
        return json.load(f)["forecasting"]


def raw_path(dataset, setting):
    return os.path.join(RAW_DIR, f"fc_{dataset}_{setting}.json")


def run_one(dataset, setting, seed, batch_size, repr_dims, max_threads):
    os.makedirs(RAW_DIR, exist_ok=True)
    out = raw_path(dataset, setting)
    cmd = [
        sys.executable, "-u", os.path.join(HERE, "train.py"),
        dataset, f"forecast_{setting}",
        "--loader", LOADERS[setting],
        "--batch-size", str(batch_size),
        "--repr-dims", str(repr_dims),
        "--max-threads", str(max_threads),
        "--seed", str(seed),
        "--eval",
        "--result-json", out,
    ]
    print("\n" + "=" * 78)
    print(f"RUN  {dataset}  setting={setting}  seed={seed}")
    print("=" * 78, flush=True)

    t0 = time.time()
    proc = subprocess.run(cmd, cwd=HERE)
    if proc.returncode != 0:
        raise RuntimeError(f"train.py failed for {dataset}/{setting} (exit {proc.returncode})")
    print(f"[{dataset}/{setting}] wall clock {time.time() - t0:.1f}s")

    with open(out) as f:
        return json.load(f)


def collect(datasets, settings):
    rows = []
    for setting in settings:
        for ds in datasets:
            p = raw_path(ds, setting)
            if os.path.exists(p):
                with open(p) as f:
                    rows.append((setting, json.load(f)))
    return rows


def build_table(rows):
    """Flatten to one record per (setting, dataset, horizon), plus an AVG row."""
    table = []
    for setting, r in rows:
        ours = r["eval_res"]["ours"]
        horizons = sorted(ours, key=lambda k: int(k))
        acc = {"norm_MSE": [], "norm_MAE": [], "raw_MSE": [], "raw_MAE": []}
        for h in horizons:
            m = ours[h]
            table.append({
                "setting": setting,
                "dataset": r["dataset"],
                "horizon": int(h),
                "norm_MSE": round(m["norm"]["MSE"], 4),
                "norm_MAE": round(m["norm"]["MAE"], 4),
                "raw_MSE": round(m["raw"]["MSE"], 4),
                "raw_MAE": round(m["raw"]["MAE"], 4),
            })
            for k in acc:
                scale, metric = k.split("_")
                acc[k].append(m[scale][metric])
        table.append({
            "setting": setting,
            "dataset": r["dataset"],
            "horizon": "AVG",
            **{k: round(sum(v) / len(v), 4) for k, v in acc.items()},
        })
    return table


def averages(table):
    return {
        (r["setting"], r["dataset"]): r
        for r in table if r["horizon"] == "AVG"
    }


def best_matches(table, reported):
    """Rank every replicated cell against each reported MSE/MAE pair.

    The deck does not say which setting, scale or horizon its forecasting
    numbers came from, so instead of assuming, score all of them by summed
    absolute error and report the closest.
    """
    out = {}
    for ds, ref in reported.items():
        ranked = []
        for r in table:
            if r["dataset"] != ds:
                continue
            for scale in ("norm", "raw"):
                mse, mae = r[f"{scale}_MSE"], r[f"{scale}_MAE"]
                dist = abs(mse - ref["MSE"]) + abs(mae - ref["MAE"])
                ranked.append((dist, r["setting"], scale, r["horizon"], mse, mae))
        if ranked:
            out[ds] = sorted(ranked, key=lambda x: x[0])
    return out


def write_csv(table, path):
    if not table:
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0].keys()))
        w.writeheader()
        w.writerows(table)


def write_markdown(table, reported, path):
    lines = [
        "# TS2Vec replication - forecasting results",
        "",
        "Ridge regression on the last-timestamp representation (Sec. 3.2). "
        "`norm` is the normalized scale the model is trained on; `raw` is after "
        "inverting the StandardScaler. Seed 42, repr-dim 320.",
        "",
    ]
    for setting in ("univar", "multivar"):
        subset = [r for r in table if r["setting"] == setting]
        if not subset:
            continue
        lines += [
            f"## {'Univariate' if setting == 'univar' else 'Multivariate'}",
            "",
            "| Dataset | H | norm MSE | norm MAE | raw MSE | raw MAE |",
            "|---|---|---|---|---|---|",
        ]
        for r in subset:
            bold = "**" if r["horizon"] == "AVG" else ""
            lines.append(
                f"| {bold}{r['dataset']}{bold} | {bold}{r['horizon']}{bold} "
                f"| {bold}{r['norm_MSE']:.4f}{bold} | {bold}{r['norm_MAE']:.4f}{bold} "
                f"| {bold}{r['raw_MSE']:.4f}{bold} | {bold}{r['raw_MAE']:.4f}{bold} |"
            )
        lines.append("")

    matches = best_matches(table, reported)
    if matches:
        lines += [
            "## Against the deck (slide 16)",
            "",
            "The deck gives a single MSE/MAE pair per dataset without stating the "
            "setting, the scale, or whether it is one horizon or an average. Each "
            "reported pair is therefore matched against every replicated cell and "
            "the closest one is shown, with the runner-up for context.",
            "",
            "| Dataset | Reported MSE/MAE | Closest replicated cell | Repl. MSE/MAE | Abs. diff |",
            "|---|---|---|---|---|",
        ]
        for ds, ranked in matches.items():
            for rank, (dist, setting, scale, horizon, mse, mae) in enumerate(ranked[:2]):
                ref = reported[ds]
                label = f"{setting}, {scale}, H={horizon}"
                tag = f"**{ds}**" if rank == 0 else ""
                lines.append(
                    f"| {tag} | {ref['MSE']:.3f} / {ref['MAE']:.3f} | {label} "
                    f"| {mse:.4f} / {mae:.4f} | {dist:.4f} |"
                )
        lines.append("")

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=DATASETS)
    ap.add_argument("--setting", choices=["univar", "multivar", "both"], default="univar")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--repr-dims", type=int, default=320)
    ap.add_argument("--max-threads", type=int, default=8)
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()

    settings = ["univar", "multivar"] if args.setting == "both" else [args.setting]
    os.makedirs(RAW_DIR, exist_ok=True)

    if not args.report_only:
        t0 = time.time()
        for setting in settings:
            for ds in args.datasets:
                run_one(ds, setting, args.seed, args.batch_size,
                        args.repr_dims, args.max_threads)
        print(f"\nAll forecasting runs finished in {time.time() - t0:.1f}s")

    rows = collect(args.datasets, ["univar", "multivar"])
    if not rows:
        print("No forecasting results found. Run without --report-only first.")
        return 1

    reported = load_reported()
    table = build_table(rows)
    write_csv(table, os.path.join(RESULTS_DIR, "forecasting.csv"))
    write_markdown(table, reported, os.path.join(RESULTS_DIR, "forecasting.md"))

    print("\n" + "=" * 78)
    print("FORECASTING SUMMARY (averaged over horizons)")
    print("=" * 78)
    hdr = f"{'setting':<9} {'dataset':<7} {'normMSE':>8} {'normMAE':>8} {'rawMSE':>10} {'rawMAE':>9}"
    print(hdr)
    print("-" * len(hdr))
    for (setting, ds), r in sorted(averages(table).items()):
        print(f"{setting:<9} {ds:<7} {r['norm_MSE']:>8.4f} {r['norm_MAE']:>8.4f} "
              f"{r['raw_MSE']:>10.4f} {r['raw_MAE']:>9.4f}")
    print("-" * len(hdr))
    print("\nClosest replicated cell to each number on slide 16:")
    for ds, ranked in best_matches(table, reported).items():
        dist, setting, scale, horizon, mse, mae = ranked[0]
        ref = reported[ds]
        print(f"  {ds}: deck {ref['MSE']:.3f}/{ref['MAE']:.3f} -> "
              f"{setting}, {scale} scale, H={horizon}: {mse:.4f}/{mae:.4f} "
              f"(abs diff {dist:.4f})")
    print(f"\nWrote {os.path.join(RESULTS_DIR, 'forecasting.csv')}")
    print(f"Wrote {os.path.join(RESULTS_DIR, 'forecasting.md')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
