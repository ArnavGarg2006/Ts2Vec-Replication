"""Anomaly detection (Sec. 3.3) - the third task the frozen encoder supports.

The insight is that TS2Vec is trained to make a timestamp's representation
recoverable from its context. So if masking a point barely changes its
representation, the context predicted it well and it is normal; if masking it
changes the representation a lot, the point disagrees with its own context and
is anomalous. No anomaly labels are needed to compute this.

Protocol, exactly as the paper states it:

    alpha_t     = || r_t^unmasked - r_t^masked ||_1                      (Eq. 4)
    alpha_bar_t = (1/Z) * sum_{i=t-Z}^{t-1} alpha_i    (local average, drift)
    alpha_adj_t = (alpha_t - alpha_bar_t) / alpha_bar_t
    anomaly     <=> alpha_adj_t > mu + beta * sigma

where mu and sigma are the mean and standard deviation of the historical
adjusted scores and beta is the only hyper-parameter.
"""

import numpy as np


def compute_anomaly_scores(model, data, Z=21, sliding_padding=200, batch_size=64):
    """Per-timestamp anomaly scores for a single series.

    Args:
        model: a trained TS2Vec (needs `encode` with mask/casual/sliding support).
        data: (1, T, F) array - one continuous series.
        Z: window for the local average used to de-drift the raw score.

    Returns:
        alpha: raw scores (Eq. 4), shape (T,)
        alpha_adj: drift-adjusted scores, shape (T,)
    """
    data = np.asarray(data, dtype=np.float64)
    if data.ndim == 2:
        data = data[np.newaxis]
    if data.shape[0] != 1:
        raise ValueError("anomaly detection expects a single continuous series")

    # Two causal passes over the same series: one clean, one with the *current*
    # timestamp masked out. sliding_length=1 makes the "last" timestamp of each
    # window equal to t, so mask_last masks exactly the point under test.
    common = dict(
        casual=True, sliding_length=1, sliding_padding=sliding_padding,
        batch_size=batch_size,
    )
    repr_unmasked = model.encode(data, mask="all_true", **common)[0]
    repr_masked = model.encode(data, mask="mask_last", **common)[0]

    alpha = np.abs(repr_unmasked - repr_masked).sum(axis=-1)  # L1, Eq. 4

    # Local average of the preceding Z points.
    cumsum = np.cumsum(np.concatenate([[0.0], alpha]))
    alpha_bar = np.empty_like(alpha)
    for t in range(len(alpha)):
        lo = max(0, t - Z)
        n = t - lo
        alpha_bar[t] = (cumsum[t] - cumsum[lo]) / n if n > 0 else alpha[t]

    alpha_adj = (alpha - alpha_bar) / np.maximum(alpha_bar, 1e-8)
    return alpha, alpha_adj


def threshold_scores(alpha_adj, beta=4.0, warmup=100):
    """Flag a timestamp when its adjusted score exceeds mu + beta*sigma.

    mu and sigma are computed over the *history* only (everything before t), so
    the detector is genuinely streaming and never sees the future.
    """
    n = len(alpha_adj)
    flags = np.zeros(n, dtype=bool)
    csum = np.cumsum(alpha_adj)
    csum2 = np.cumsum(alpha_adj ** 2)
    for t in range(warmup, n):
        mu = csum[t - 1] / t
        var = max(csum2[t - 1] / t - mu ** 2, 0.0)
        flags[t] = alpha_adj[t] > mu + beta * np.sqrt(var)
    return flags


def point_adjust(pred, label):
    """Standard point-adjustment for time series anomaly detection.

    If any point inside a true anomaly segment is flagged, the whole segment
    counts as detected. This is the convention used by the KPI/Yahoo protocol
    the paper follows, and it is applied to every method being compared, so it
    does not favour any one of them.
    """
    pred = pred.copy()
    anomaly = False
    for i in range(len(label)):
        if label[i] and pred[i] and not anomaly:
            anomaly = True
            for j in range(i, -1, -1):
                if not label[j]:
                    break
                pred[j] = True
        elif not label[i]:
            anomaly = False
        if anomaly:
            pred[i] = True
    return pred


def f1_scores(pred, label):
    tp = int(np.sum(pred & label))
    fp = int(np.sum(pred & ~label))
    fn = int(np.sum(~pred & label))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"f1": f1, "precision": precision, "recall": recall,
            "tp": tp, "fp": fp, "fn": fn}


def eval_anomaly_detection(model, data, labels, Z=21, betas=None, adjust=True):
    """Score a series and sweep beta for the best F1.

    Args:
        data: (1, T, F) series.
        labels: (T,) boolean/0-1 array marking true anomalies.
        betas: thresholds to try; the best is reported alongside the full sweep.

    Returns:
        (scores dict, eval_res dict)
    """
    labels = np.asarray(labels).astype(bool).ravel()
    alpha, alpha_adj = compute_anomaly_scores(model, data, Z=Z)

    if betas is None:
        betas = [1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0]

    sweep = {}
    best = None
    for beta in betas:
        pred = threshold_scores(alpha_adj, beta=beta)
        if adjust:
            pred = point_adjust(pred, labels)
        m = f1_scores(pred, labels)
        sweep[beta] = m
        if best is None or m["f1"] > best[1]["f1"]:
            best = (beta, m)

    return (
        {"alpha": alpha, "alpha_adj": alpha_adj},
        {"best_beta": best[0], **best[1], "sweep": sweep,
         "n_anomalies": int(labels.sum()), "n_points": int(len(labels))},
    )


def inject_anomalies(series, rate=0.01, magnitude=4.0, seed=0):
    """Inject synthetic point anomalies - for testing the detector end to end.

    Returns (corrupted_series, boolean_labels).
    """
    rng = np.random.RandomState(seed)
    x = np.asarray(series, dtype=np.float64).copy()
    T = x.shape[-2] if x.ndim >= 2 else len(x)
    flat = x.reshape(-1, x.shape[-1]) if x.ndim >= 2 else x[:, None]
    n_anom = max(1, int(T * rate))
    idx = rng.choice(np.arange(T // 10, T), size=n_anom, replace=False)
    labels = np.zeros(T, dtype=bool)
    scale = np.nanstd(flat, axis=0)
    for i in idx:
        sign = rng.choice([-1.0, 1.0])
        flat[i] = flat[i] + sign * magnitude * scale
        labels[i] = True
    return flat.reshape(x.shape), labels
