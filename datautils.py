"""Dataset loaders.

UCR archive files are plain TSVs: column 0 is the class label, the remaining
columns are the univariate series. Most UCR datasets ship z-normalized; the
ones that do not are listed in NOT_NORMALIZED_UCR and are normalized here with
the training-set statistics (this mirrors the reference implementation so the
numbers stay comparable).
"""

import os

import numpy as np
import pandas as pd

DEFAULT_DATA_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "datasets")

# UCR datasets that are *not* already normalized in the archive.
NOT_NORMALIZED_UCR = {
    "AllGestureWiimoteX", "AllGestureWiimoteY", "AllGestureWiimoteZ", "BME",
    "Chinatown", "Crop", "EOGHorizontalSignal", "EOGVerticalSignal", "Fungi",
    "GestureMidAirD1", "GestureMidAirD2", "GestureMidAirD3", "GesturePebbleZ1",
    "GesturePebbleZ2", "GunPointAgeSpan", "GunPointMaleVersusFemale",
    "GunPointOldVersusYoung", "HouseTwenty", "InsectEPGRegularTrain",
    "InsectEPGSmallTrain", "MelbournePedestrian", "PickupGestureWiimoteZ",
    "PigAirwayPressure", "PigArtPressure", "PigCVP", "PLAID", "PowerCons",
    "Rock", "SemgHandGenderCh2", "SemgHandMovementCh2", "SemgHandSubjectCh2",
    "ShakeGestureWiimoteZ", "SmoothSubspace", "UMD",
}


def load_UCR(dataset, data_root=None):
    """Load a UCR dataset.

    Returns:
        train_X (N, T, 1), train_y (N,), test_X (M, T, 1), test_y (M,)
        Labels are remapped to 0..L-1.
    """
    root = os.path.join(data_root or DEFAULT_DATA_ROOT, "UCR")
    train_file = os.path.join(root, dataset, dataset + "_TRAIN.tsv")
    test_file = os.path.join(root, dataset, dataset + "_TEST.tsv")

    if not os.path.exists(train_file):
        # The aeon mirror ships `.ts` rather than `.tsv`; fall back to it so
        # freshly fetched datasets work without conversion.
        ts_train = os.path.join(root, dataset, dataset + "_TRAIN.ts")
        ts_test = os.path.join(root, dataset, dataset + "_TEST.ts")
        if os.path.exists(ts_train) and os.path.exists(ts_test):
            return _load_univariate_ts(dataset, ts_train, ts_test)
        raise FileNotFoundError(
            f"{train_file} not found. Put the UCR folder for '{dataset}' under "
            f"{root}, or fetch it with: "
            f"python scripts/fetch_datasets.py --only {dataset}"
        )
    if not os.path.exists(test_file):
        raise FileNotFoundError(f"{test_file} not found.")

    train_df = pd.read_csv(train_file, sep="\t", header=None)
    test_df = pd.read_csv(test_file, sep="\t", header=None)
    train_array = np.array(train_df)
    test_array = np.array(test_df)

    # Move the labels to {0, ..., L-1}
    labels = np.unique(train_array[:, 0])
    transform = {k: i for i, k in enumerate(labels)}
    train = train_array[:, 1:].astype(np.float64)
    train_labels = np.vectorize(transform.get)(train_array[:, 0])
    test = test_array[:, 1:].astype(np.float64)
    test_labels = np.vectorize(transform.get)(test_array[:, 0])

    if dataset not in NOT_NORMALIZED_UCR:
        return (
            train[..., np.newaxis],
            train_labels,
            test[..., np.newaxis],
            test_labels,
        )

    mean = np.nanmean(train)
    std = np.nanstd(train)
    train = (train - mean) / std
    test = (test - mean) / std
    return train[..., np.newaxis], train_labels, test[..., np.newaxis], test_labels


def _load_univariate_ts(dataset, train_path, test_path):
    """Load a univariate dataset stored in `.ts` form, applying the same
    normalization policy as the `.tsv` path."""
    train, train_y = parse_ts_file(train_path)
    test, test_y = parse_ts_file(test_path)

    labels = np.unique(train_y)
    transform = {k: i for i, k in enumerate(labels)}
    train_labels = np.vectorize(transform.get)(train_y)
    test_labels = np.vectorize(transform.get)(test_y)

    if dataset in NOT_NORMALIZED_UCR:
        mean = np.nanmean(train)
        std = np.nanstd(train)
        train = (train - mean) / std
        test = (test - mean) / std
    return train, train_labels, test, test_labels


def parse_ts_file(path):
    """Parse a UEA/UCR `.ts` file into (X, y) without any external dependency.

    The format is a header of `@`-directives followed by `@data` and one row per
    instance. Within a row, dimensions are separated by `:` and timestamps by
    `,`; when the header declares `@classLabel true`, the final colon-separated
    field is the label. Missing values appear as `?`.

    Returns:
        X: (n_instances, n_timestamps, n_dimensions) float array, NaN for missing
        y: (n_instances,) array of raw label strings, or None if unlabeled
    """
    has_labels = False
    rows = []
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        in_data = False
        for line in f:
            line = line.strip()
            if not line:
                continue
            if not in_data:
                low = line.lower()
                if low.startswith("@classlabel"):
                    has_labels = low.split()[1] == "true"
                elif low.startswith("@data"):
                    in_data = True
                continue
            if line.startswith("#"):
                continue
            rows.append(line)

    X, y = [], []
    for row in rows:
        parts = row.split(":")
        if has_labels:
            y.append(parts[-1].strip())
            parts = parts[:-1]
        dims = []
        for p in parts:
            vals = [np.nan if v.strip() in ("?", "") else float(v)
                    for v in p.split(",")]
            dims.append(vals)
        width = max(len(d) for d in dims)
        dims = [d + [np.nan] * (width - len(d)) for d in dims]
        X.append(np.asarray(dims, dtype=np.float64).T)  # T x D

    lengths = {a.shape[0] for a in X}
    if len(lengths) > 1:
        # Unequal-length series: NaN-pad to the longest, which the encoder
        # already handles (NaNs are zeroed after the projection).
        longest = max(lengths)
        X = [pad_nan_to_target_2d(a, longest) for a in X]

    return np.stack(X, axis=0), (np.asarray(y) if has_labels else None)


def pad_nan_to_target_2d(a, target_len):
    if a.shape[0] >= target_len:
        return a
    pad = np.full((target_len - a.shape[0], a.shape[1]), np.nan)
    return np.concatenate([a, pad], axis=0)


def load_UEA(dataset, data_root=None):
    """Load a multivariate UEA dataset from its `.ts` files."""
    root = os.path.join(data_root or DEFAULT_DATA_ROOT, "UEA")
    train_file = os.path.join(root, dataset, dataset + "_TRAIN.ts")
    test_file = os.path.join(root, dataset, dataset + "_TEST.ts")
    for f in (train_file, test_file):
        if not os.path.exists(f):
            raise FileNotFoundError(
                f"{f} not found. Fetch it with: "
                f"python scripts/fetch_datasets.py --only {dataset}"
            )

    train_X, train_y = parse_ts_file(train_file)
    test_X, test_y = parse_ts_file(test_file)

    labels = np.unique(train_y)
    transform = {k: i for i, k in enumerate(labels)}
    train_y = np.vectorize(transform.get)(train_y)
    test_y = np.vectorize(transform.get)(test_y)

    # Instance-wise standardization over the concatenated split statistics.
    scaler_mean = np.nanmean(train_X, axis=(0, 1), keepdims=True)
    scaler_std = np.nanstd(train_X, axis=(0, 1), keepdims=True)
    scaler_std[scaler_std == 0] = 1.0
    train_X = (train_X - scaler_mean) / scaler_std
    test_X = (test_X - scaler_mean) / scaler_std
    return train_X, train_y, test_X, test_y


def _get_time_features(dt):
    return np.stack(
        [
            dt.minute.to_numpy(),
            dt.hour.to_numpy(),
            dt.dayofweek.to_numpy(),
            dt.day.to_numpy(),
            dt.dayofyear.to_numpy(),
            dt.month.to_numpy(),
            dt.weekofyear.to_numpy() if hasattr(dt, "weekofyear") else dt.isocalendar().week.to_numpy(),
        ],
        axis=1,
    ).astype(np.float64)


def load_forecast_csv(name, univar=False, data_root=None):
    """Load an ETT-style forecasting CSV.

    Expects `<data_root>/forecasting/<name>.csv` with a `date` column.
    Returns (data, train_slice, valid_slice, test_slice, scaler, pred_lens,
    n_covariate_cols).
    """
    root = os.path.join(data_root or DEFAULT_DATA_ROOT, "forecasting")
    path = os.path.join(root, name + ".csv")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} not found. Download the ETT CSVs (ETTh1/ETTh2/ETTm1) from "
            "https://github.com/zhouhaoyi/ETDataset and place them there."
        )

    from sklearn.preprocessing import StandardScaler

    data = pd.read_csv(path, index_col="date", parse_dates=True)
    dt_embed = _get_time_features(data.index)
    n_covariate_cols = dt_embed.shape[-1]

    if univar:
        if name in ("ETTh1", "ETTh2", "ETTm1", "ETTm2"):
            data = data[["OT"]]
        elif name == "electricity":
            data = data[["MT_001"]]
        else:
            data = data.iloc[:, -1:]

    data = data.to_numpy()
    if name in ("ETTh1", "ETTh2"):
        train_slice = slice(None, 12 * 30 * 24)
        valid_slice = slice(12 * 30 * 24, 16 * 30 * 24)
        test_slice = slice(16 * 30 * 24, 20 * 30 * 24)
    elif name in ("ETTm1", "ETTm2"):
        train_slice = slice(None, 12 * 30 * 24 * 4)
        valid_slice = slice(12 * 30 * 24 * 4, 16 * 30 * 24 * 4)
        test_slice = slice(16 * 30 * 24 * 4, 20 * 30 * 24 * 4)
    else:
        train_slice = slice(None, int(0.6 * len(data)))
        valid_slice = slice(int(0.6 * len(data)), int(0.8 * len(data)))
        test_slice = slice(int(0.8 * len(data)), None)

    scaler = StandardScaler().fit(data[train_slice])
    data = scaler.transform(data)
    data = np.expand_dims(data, 0)

    if n_covariate_cols > 0:
        dt_scaler = StandardScaler().fit(dt_embed[train_slice])
        dt_embed = np.expand_dims(dt_scaler.transform(dt_embed), 0)
        data = np.concatenate([dt_embed, data], axis=-1)

    if name in ("ETTh1", "ETTh2", "electricity"):
        pred_lens = [24, 48, 168, 336, 720]
    else:
        pred_lens = [24, 48, 96, 288, 672]

    return data, train_slice, valid_slice, test_slice, scaler, pred_lens, n_covariate_cols
