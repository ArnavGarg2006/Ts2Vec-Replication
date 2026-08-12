"""Dataset profiling: look at the data before deciding how to model it.

The paper deliberately fixes one hyper-parameter set for all 128 UCR datasets,
because tuning per dataset would need the labels that stage 1 is supposed to do
without. That is the right call for a benchmark, but it leaves performance on
the table for any *individual* dataset.

This module extracts properties that can be measured **without labels** -
length, dimensionality, missing rate, periodicity, trend, noise, inter-variable
coupling - so the configuration can adapt while stage 1 stays honestly
unsupervised. Labels, when present, are used only to describe the downstream
task, never to choose encoder hyper-parameters.
"""

from dataclasses import asdict, dataclass, field
from typing import Optional

import numpy as np


@dataclass
class DatasetProfile:
    # Shape
    n_instances: int
    n_timestamps: int
    n_features: int
    n_values: int

    # Task
    task: str                      # classification | forecasting | representation
    n_classes: Optional[int] = None
    class_balance: Optional[float] = None   # min/max class frequency ratio
    smallest_class: Optional[int] = None

    # Quality
    missing_rate: float = 0.0
    constant_features: int = 0
    is_normalized: bool = False
    global_mean: float = 0.0
    global_std: float = 1.0

    # Structure (all label-free)
    dominant_period: Optional[int] = None
    seasonality_strength: float = 0.0
    trend_strength: float = 0.0
    noise_ratio: float = 0.0
    inter_variable_corr: float = 0.0
    stationarity: float = 1.0

    notes: list = field(default_factory=list)

    def to_dict(self):
        return asdict(self)

    def summary(self):
        lines = [
            f"shape          {self.n_instances} x {self.n_timestamps} x {self.n_features}"
            f"  ({self.n_values:,} values)",
            f"task           {self.task}"
            + (f", {self.n_classes} classes" if self.n_classes else "")
            + (
                f", balance {self.class_balance:.2f}, smallest class {self.smallest_class}"
                if self.class_balance is not None
                else ""
            ),
            f"quality        missing {self.missing_rate:.1%}, "
            f"{'pre-normalized' if self.is_normalized else f'mean {self.global_mean:+.3f} std {self.global_std:.3f}'}"
            + (f", {self.constant_features} constant feature(s)" if self.constant_features else ""),
            f"periodicity    "
            + (
                f"period ~{self.dominant_period}, strength {self.seasonality_strength:.2f}"
                if self.dominant_period
                else "none detected"
            ),
            f"dynamics       trend {self.trend_strength:.2f}, noise {self.noise_ratio:.2f}, "
            f"stationarity {self.stationarity:.2f}",
        ]
        if self.n_features > 1:
            lines.append(f"coupling       mean |inter-variable corr| {self.inter_variable_corr:.3f}")
        for n in self.notes:
            lines.append(f"note           {n}")
        return "\n".join(lines)


def _autocorrelation(x, max_lag):
    """Normalised autocorrelation of a 1-D series for lags 1..max_lag."""
    x = x - x.mean()
    denom = np.dot(x, x)
    if denom <= 1e-12:
        return np.zeros(max_lag)
    return np.array([np.dot(x[:-l], x[l:]) / denom for l in range(1, max_lag + 1)])


def _dominant_period(series, min_strength=0.2):
    """Strongest genuine periodic component of a series.

    Uses the standard first-zero-crossing method: the autocorrelation of any
    smooth series is near 1 at small lags simply because neighbouring points are
    similar, so taking the argmax over all lags always returns lag 2 and means
    nothing. A real period shows up as a *local maximum* of the autocorrelation
    after it has first crossed zero - i.e. after the series has decorrelated
    from itself and then come back into phase.

    Returns (period, strength), or (None, strength) when nothing periodic
    stands out.
    """
    T = series.shape[-1]
    if T < 8:
        return None, 0.0
    max_lag = min(T // 2, 512)
    ac = _autocorrelation(series.astype(np.float64), max_lag)
    if ac.size < 4:
        return None, 0.0

    # Skip past the initial decay: find where the autocorrelation first goes
    # negative. Everything before that is smoothness, not seasonality.
    negative = np.where(ac < 0)[0]
    if negative.size == 0:
        # Never decorrelates within the window -> dominated by trend, not season.
        return None, 0.0
    start = int(negative[0]) + 1
    if start >= ac.size - 1:
        return None, 0.0

    # Local maxima in the remaining region.
    region = ac[start:]
    if region.size < 3:
        return None, 0.0
    interior = region[1:-1]
    is_peak = (interior > region[:-2]) & (interior > region[2:])
    peak_idx = np.where(is_peak)[0] + 1
    if peak_idx.size == 0:
        return None, float(max(region.max(), 0.0))

    best = peak_idx[int(np.argmax(region[peak_idx]))]
    strength = float(region[best])
    period = int(start + best + 1)  # +1 because ac[0] is lag 1
    if strength < min_strength:
        return None, max(strength, 0.0)
    return period, strength


def profile_dataset(X, y=None, task=None, max_probe=64):
    """Profile an (n_instances, n_timestamps, n_features) array.

    Args:
        X: the data. NaN marks missing observations.
        y: optional labels; presence implies a classification task.
        task: override the inferred task.
        max_probe: cap on how many instances are used for the expensive
            structural statistics (they are averages, so a sample suffices).
    """
    X = np.asarray(X, dtype=np.float64)
    if X.ndim == 2:
        X = X[..., np.newaxis]
    if X.ndim != 3:
        raise ValueError(f"expected a 2-d or 3-d array, got shape {X.shape}")

    n, T, F = X.shape
    notes = []

    finite = np.isfinite(X)
    missing_rate = float(1.0 - finite.mean())

    with np.errstate(invalid="ignore"):
        gmean = float(np.nanmean(X)) if finite.any() else 0.0
        gstd = float(np.nanstd(X)) if finite.any() else 1.0
    is_normalized = abs(gmean) < 0.15 and abs(gstd - 1.0) < 0.25

    per_feature_std = np.nanstd(X.reshape(-1, F), axis=0)
    constant_features = int((per_feature_std < 1e-8).sum())
    if constant_features:
        notes.append(f"{constant_features} feature(s) are constant and carry no signal")

    # Infer the task.
    if task is None:
        if y is not None:
            task = "classification"
        elif n == 1 and T > 1000:
            task = "forecasting"
        else:
            task = "representation"

    n_classes = class_balance = smallest_class = None
    if y is not None:
        y = np.asarray(y).ravel()
        classes, counts = np.unique(y, return_counts=True)
        n_classes = int(len(classes))
        class_balance = float(counts.min() / counts.max())
        smallest_class = int(counts.min())
        if class_balance < 0.5:
            notes.append(
                f"class imbalance {class_balance:.2f} - accuracy alone will be misleading, "
                "AUPRC is also reported"
            )
        if smallest_class < 5:
            notes.append(
                f"smallest class has {smallest_class} instances - cross-validated "
                "model selection is not reliable, using the single-fit protocol"
            )

    # Structural statistics on a subsample, with NaNs filled so FFT/AC behave.
    probe = X[: min(n, max_probe)]
    filled = np.where(np.isfinite(probe), probe, 0.0)
    mean_series = filled.mean(axis=2)  # (probe_n, T)

    periods, strengths, trends, noises, stats = [], [], [], [], []
    for s in mean_series:
        p, st = _dominant_period(s)
        if p:
            periods.append(p)
        strengths.append(st)

        # Trend: |correlation| between value and time index.
        t = np.arange(T, dtype=np.float64)
        if s.std() > 1e-12:
            trends.append(abs(float(np.corrcoef(t, s)[0, 1])))
        else:
            trends.append(0.0)

        # Noise: variance of the first difference vs variance of the level.
        if T > 2 and s.std() > 1e-12:
            noises.append(float(np.var(np.diff(s)) / (2 * np.var(s) + 1e-12)))
            # Stationarity: variance ratio between the two halves (1 = stable).
            h = T // 2
            v1, v2 = np.var(s[:h]) + 1e-12, np.var(s[h:]) + 1e-12
            stats.append(float(min(v1, v2) / max(v1, v2)))

    inter_var = 0.0
    if F > 1:
        cors = []
        for inst in filled[: min(len(filled), 32)]:
            if np.all(inst.std(axis=0) < 1e-12):
                continue
            c = np.corrcoef(inst.T)
            if np.isfinite(c).all() and c.ndim == 2:
                off = c[~np.eye(F, dtype=bool)]
                cors.append(float(np.abs(off).mean()))
        inter_var = float(np.mean(cors)) if cors else 0.0
        if inter_var > 0.3:
            notes.append(
                f"variables are strongly coupled (mean |corr| {inter_var:.2f}) - "
                "variable attention is likely to help"
            )

    if missing_rate > 0.05:
        notes.append(
            f"{missing_rate:.1%} of observations are missing - enabling the "
            "time embedding so gaps are represented explicitly"
        )
    if not is_normalized:
        notes.append(
            f"data is not z-normalized (mean {gmean:+.3f}, std {gstd:.3f}) - "
            "normalizing with training-set statistics"
        )

    dominant = int(np.median(periods)) if periods else None
    return DatasetProfile(
        n_instances=n,
        n_timestamps=T,
        n_features=F,
        n_values=int(X.size),
        task=task,
        n_classes=n_classes,
        class_balance=class_balance,
        smallest_class=smallest_class,
        missing_rate=missing_rate,
        constant_features=constant_features,
        is_normalized=is_normalized,
        global_mean=gmean,
        global_std=gstd,
        dominant_period=dominant,
        seasonality_strength=float(np.mean(strengths)) if strengths else 0.0,
        trend_strength=float(np.mean(trends)) if trends else 0.0,
        noise_ratio=float(np.mean(noises)) if noises else 0.0,
        inter_variable_corr=inter_var,
        stationarity=float(np.mean(stats)) if stats else 1.0,
        notes=notes,
    )
