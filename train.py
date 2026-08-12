"""Stage 1 + Stage 2 entry point.

CLI is compatible with the scripts used for the replication, e.g.

    python -u train.py ArrowHead UCR --loader UCR --batch-size 8 \
        --repr-dims 320 --max-threads 8 --seed 42 --eval
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

import datautils
import tasks
from ts2vec import TS2Vec
from utils import init_dl_program, name_with_datetime, pkl_save


def save_checkpoint_callback(save_every=1, unit="epoch"):
    assert unit in ("epoch", "iter")

    def callback(model, loss):
        n = model.n_epochs if unit == "epoch" else model.n_iters
        if n % save_every == 0:
            model.save(f"{run_dir}/model_{n}.pkl")

    return callback


def build_parser():
    parser = argparse.ArgumentParser(description="Train and evaluate TS2Vec.")
    parser.add_argument("dataset", help="The dataset name, e.g. ArrowHead")
    parser.add_argument(
        "run_name", help="The folder name used to save model, output and evaluation metrics"
    )
    parser.add_argument(
        "--loader",
        type=str,
        required=True,
        help="The data loader used to load the experimental data: UCR, UEA, forecast_csv, forecast_csv_univar",
    )
    parser.add_argument("--gpu", type=int, default=0, help="The gpu number to use")
    parser.add_argument("--batch-size", type=int, default=8, help="The batch size")
    parser.add_argument("--lr", type=float, default=0.001, help="The learning rate")
    parser.add_argument(
        "--repr-dims", type=int, default=320, help="The representation dimension"
    )
    parser.add_argument(
        "--max-train-length",
        type=int,
        default=3000,
        help="For a sequence with a length greater than this, it would be cropped into several sequences",
    )
    parser.add_argument("--iters", type=int, default=None, help="The number of iterations")
    parser.add_argument("--epochs", type=int, default=None, help="The number of epochs")
    parser.add_argument(
        "--save-every",
        type=int,
        default=None,
        help="Save the checkpoint every <save_every> iterations/epochs",
    )
    parser.add_argument("--seed", type=int, default=None, help="The random seed")
    parser.add_argument(
        "--max-threads",
        type=int,
        default=None,
        help="The maximum allowed number of threads used by this process",
    )
    parser.add_argument(
        "--eval", action="store_true", help="Whether to perform evaluation after training"
    )
    parser.add_argument(
        "--eval-protocol",
        type=str,
        default="svm",
        choices=["svm", "linear", "knn"],
        help="Downstream classifier for the classification protocol",
    )
    parser.add_argument(
        "--irregular",
        type=float,
        default=0,
        help="The ratio of missing observations (defaults to 0)",
    )
    parser.add_argument(
        "--datadir",
        type=str,
        default=None,
        help="Root folder containing UCR/ (defaults to <repo>/datasets)",
    )
    parser.add_argument(
        "--outdir",
        type=str,
        default="training",
        help="Root folder for run artifacts",
    )
    parser.add_argument(
        "--result-json",
        type=str,
        default=None,
        help="Also write a one-run summary (config + metrics) to this exact path",
    )
    return parser


def run(args):
    print("Dataset:", args.dataset)
    print("Arguments:", str(args))

    device = init_dl_program(
        args.gpu if torch.cuda.is_available() else "cpu",
        seed=args.seed,
        max_threads=args.max_threads,
    )

    if args.loader == "UCR":
        task_type = "classification"
        train_data, train_labels, test_data, test_labels = datautils.load_UCR(
            args.dataset, data_root=args.datadir
        )

    elif args.loader == "UEA":
        task_type = "classification"
        train_data, train_labels, test_data, test_labels = datautils.load_UEA(
            args.dataset, data_root=args.datadir
        )

    elif args.loader == "forecast_csv":
        task_type = "forecasting"
        (
            data,
            train_slice,
            valid_slice,
            test_slice,
            scaler,
            pred_lens,
            n_covariate_cols,
        ) = datautils.load_forecast_csv(args.dataset, data_root=args.datadir)
        train_data = data[:, train_slice]

    elif args.loader == "forecast_csv_univar":
        task_type = "forecasting"
        (
            data,
            train_slice,
            valid_slice,
            test_slice,
            scaler,
            pred_lens,
            n_covariate_cols,
        ) = datautils.load_forecast_csv(
            args.dataset, univar=True, data_root=args.datadir
        )
        train_data = data[:, train_slice]

    else:
        raise ValueError(f"unknown loader: {args.loader}")

    if args.irregular > 0:
        if task_type == "classification":
            from utils import data_dropout

            train_data = data_dropout(train_data, args.irregular)
            test_data = data_dropout(test_data, args.irregular)
        else:
            raise ValueError(
                f"irregular data injection is not supported for {task_type}"
            )

    config = dict(
        batch_size=args.batch_size,
        lr=args.lr,
        output_dims=args.repr_dims,
        max_train_length=args.max_train_length,
    )

    if args.save_every is not None:
        unit = "epoch" if args.epochs is not None else "iter"
        config[f"after_{unit}_callback"] = save_checkpoint_callback(args.save_every, unit)

    global run_dir
    run_dir = os.path.join(
        args.outdir, args.dataset + "__" + name_with_datetime(args.run_name)
    )
    os.makedirs(run_dir, exist_ok=True)

    t = time.time()

    model = TS2Vec(input_dims=train_data.shape[-1], device=device, **config)
    loss_log = model.fit(train_data, n_epochs=args.epochs, n_iters=args.iters, verbose=True)
    model.save(f"{run_dir}/model.pkl")

    t = time.time() - t
    print(f"\nTraining time: {t:.4f}s\n")

    eval_res = None
    if args.eval:
        if task_type == "classification":
            out, eval_res = tasks.eval_classification(
                model,
                train_data,
                train_labels,
                test_data,
                test_labels,
                eval_protocol=args.eval_protocol,
            )
        elif task_type == "forecasting":
            out, eval_res = tasks.eval_forecasting(
                model,
                data,
                train_slice,
                valid_slice,
                test_slice,
                scaler,
                pred_lens,
                n_covariate_cols,
            )
        pkl_save(f"{run_dir}/out.pkl", out)
        pkl_save(f"{run_dir}/eval_res.pkl", eval_res)
        with open(f"{run_dir}/eval_res.json", "w") as f:
            json.dump(_jsonable(eval_res), f, indent=2)
        print("Evaluation result:", eval_res)

    np.save(f"{run_dir}/loss_log.npy", np.asarray(loss_log))

    summary = {
        "dataset": args.dataset,
        "loader": args.loader,
        "batch_size": args.batch_size,
        "repr_dims": args.repr_dims,
        "seed": args.seed,
        "eval_protocol": args.eval_protocol,
        "device": str(device),
        "n_iters": model.n_iters,
        "n_epochs": model.n_epochs,
        "final_loss": loss_log[-1] if loss_log else None,
        "training_time_sec": t,
        "run_dir": run_dir,
        "eval_res": _jsonable(eval_res) if eval_res is not None else None,
    }
    with open(f"{run_dir}/summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    if args.result_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.result_json)), exist_ok=True)
        with open(args.result_json, "w") as f:
            json.dump(summary, f, indent=2)

    print("Finished.")
    return summary


def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


if __name__ == "__main__":
    args = build_parser().parse_args()
    run(args)
    sys.exit(0)
