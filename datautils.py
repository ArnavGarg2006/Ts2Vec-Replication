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
    for f in (train_file, test_file):
        if not os.path.exists(f):
            raise FileNotFoundError(
                f"{f} not found. Put the UCR folder for '{dataset}' under {root}."
            )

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


def load_UEA(dataset, data_root=None):
    """Load a multivariate UEA dataset (requires `sktime`)."""
    from sktime.datasets import load_from_tsfile_to_dataframe

    root = os.path.join(data_root or DEFAULT_DATA_ROOT, "UEA")
    train_x, train_y = load_from_tsfile_to_dataframe(
        os.path.join(root, dataset, dataset + "_TRAIN.ts")
    )
    test_x, test_y = load_from_tsfile_to_dataframe(
        os.path.join(root, dataset, dataset + "_TEST.ts")
    )

    def to_array(df):
        return np.stack(
            [
                np.stack([sample[c].to_numpy() for c in df.columns], axis=-1)
                for _, sample in df.iterrows()
            ],
            axis=0,
        )

    train_X = to_array(train_x)
    test_X = to_array(test_x)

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
