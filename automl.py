"""One command, any time series dataset.

    python automl.py --ucr ECG200
    python automl.py --csv mydata.csv --label-col 0
    python automl.py --npz mydata.npz
    python automl.py --ucr GunPoint --paper-defaults     # reproduce the paper

Accepts a UCR dataset name, a CSV (label in one column, series across the
remaining columns), or an .npz with X_train/y_train/X_test/y_test arrays. The
model profiles whatever it is given, configures itself, trains without labels,
and reports a downstream result.
"""

import argparse
import json
import os
import sys

import numpy as np

from autots2vec import AutoTS2Vec
from utils import init_dl_program


def load_csv(path, label_col=0, test_path=None, test_frac=0.3, seed=42):
    import pandas as pd

    df = pd.read_csv(path, sep=None, engine="python", header=None)
    arr = df.to_numpy(dtype=np.float64)
    if label_col is None:
        X, y = arr[:, :, None], None
    else:
        y_raw = arr[:, label_col]
        X = np.delete(arr, label_col, axis=1)[:, :, None]
        classes = np.unique(y_raw)
        y = np.searchsorted(classes, y_raw)

    if test_path:
        return (X, y) + load_csv(test_path, label_col)[:2]

    rng = np.random.RandomState(seed)
    idx = rng.permutation(len(X))
    cut = int(len(X) * (1 - test_frac))
    tr, te = idx[:cut], idx[cut:]
    return X[tr], (y[tr] if y is not None else None), X[te], (y[te] if y is not None else None)


def load_npz(path):
    d = np.load(path, allow_pickle=False)
    return d["X_train"], d.get("y_train"), d["X_test"], d.get("y_test")


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--ucr", help="UCR dataset name under datasets/UCR/")
    src.add_argument("--csv", help="CSV file; one row per series")
    src.add_argument("--npz", help=".npz with X_train/y_train/X_test/y_test")

    ap.add_argument("--test-csv", help="separate test CSV (used with --csv)")
    ap.add_argument("--label-col", type=int, default=0,
                    help="label column index in the CSV, or -1 for unlabeled")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--paper-defaults", action="store_true",
                    help="ignore the profile and use the paper's exact settings")
    ap.add_argument("--extensions", action="store_true",
                    help="opt in to the experimental architectural extensions "
                         "(variable attention etc.); off by default because the "
                         "measured ablation does not support them")
    ap.add_argument("--iters", type=int, help="override the iteration budget")
    ap.add_argument("--json-out", help="write the full report to this path")
    args = ap.parse_args()

    init_dl_program(args.device, seed=args.seed, max_threads=8)

    if args.ucr:
        import datautils
        Xtr, ytr, Xte, yte = datautils.load_UCR(args.ucr)
        name = args.ucr
    elif args.csv:
        lc = None if args.label_col < 0 else args.label_col
        Xtr, ytr, Xte, yte = load_csv(args.csv, lc, args.test_csv, seed=args.seed)
        name = os.path.basename(args.csv)
    else:
        Xtr, ytr, Xte, yte = load_npz(args.npz)
        name = os.path.basename(args.npz)

    print(f"\n{'=' * 70}\nAutoTS2Vec  ·  {name}\n{'=' * 70}\n")

    overrides = {"n_iters": args.iters} if args.iters else None
    model = AutoTS2Vec(
        device=args.device,
        seed=args.seed,
        enable_extensions=args.extensions,
        paper_defaults=args.paper_defaults,
        config_overrides=overrides,
    )
    model.fit(Xtr, ytr)

    out = {
        "dataset": name,
        "profile": model.profile.to_dict(),
        "config": {k: v for k, v in vars(model.config).items() if k != "reasons"},
        "train_time_sec": model.train_time,
        "final_loss": model.loss_log[-1] if model.loss_log else None,
    }

    if ytr is not None and yte is not None:
        res = model.evaluate(Xte, yte, X_train=Xtr, y_train=ytr)
        out["result"] = res
        print(f"\n── Result " + "─" * 59)
        print(f"accuracy  {res['acc']:.4f}")
        print(f"AUPRC     {res['auprc']:.4f}")
        print(f"repr dim  {res['repr_dim']}")
        imp = model.variable_importance()
        if imp is not None:
            top = np.argsort(imp)[::-1][:5]
            print("variable attention (top): " + ", ".join(
                f"v{i}={imp[i]:.3f}" for i in top))
    else:
        reprs = model.encode(Xte)
        out["repr_shape"] = list(reprs.shape)
        print(f"\n── Result " + "─" * 59)
        print(f"no labels supplied; produced representations of shape {reprs.shape}")
        print("these are ready for clustering, retrieval, or a downstream head")

    if args.json_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.json_out)), exist_ok=True)
        with open(args.json_out, "w") as f:
            json.dump(out, f, indent=2, default=float)
        print(f"\nwrote {args.json_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
