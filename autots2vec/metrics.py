"""Representation quality metrics that need no labels.

The awkward truth about self-supervised learning: if you have no labels, you
have no accuracy, so how do you know the encoder learned anything? Loss going
down is not sufficient - a collapsed encoder that maps everything to one point
also has a low contrastive loss under some configurations.

These diagnostics answer that without labels:

  alignment    Are two augmented views of the SAME series close?
               (Lower is better. Measures whether the objective was achieved.)
  uniformity   Are different series spread over the representation sphere?
               (Lower is better. Detects collapse, which alignment alone cannot.)
  collapse     Fraction of representation variance in the top component.
               (Near 1.0 means everything fell onto one direction.)
  effective_rank  Entropy-based rank of the representation covariance.
               (How many dimensions are actually being used out of 320.)

alignment and uniformity are from Wang & Isola, "Understanding Contrastive
Representation Learning through Alignment and Uniformity on the Hypersphere"
(ICML 2020). Together they are the standard way to diagnose a contrastive
encoder without downstream labels.
"""

import numpy as np


def _l2_normalize(x, eps=1e-8):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), eps)


def alignment(z1, z2, alpha=2.0):
    """Mean distance between paired views. Lower = views agree."""
    a, b = _l2_normalize(np.asarray(z1)), _l2_normalize(np.asarray(z2))
    return float((np.linalg.norm(a - b, axis=-1) ** alpha).mean())


def uniformity(z, t=2.0, max_samples=512, seed=0):
    """Log mean pairwise Gaussian potential. Lower = better spread."""
    z = _l2_normalize(np.asarray(z))
    if len(z) > max_samples:
        z = z[np.random.RandomState(seed).choice(len(z), max_samples, replace=False)]
    if len(z) < 2:
        return 0.0
    sq = np.sum((z[:, None, :] - z[None, :, :]) ** 2, axis=-1)
    iu = np.triu_indices(len(z), k=1)
    return float(np.log(np.exp(-t * sq[iu]).mean() + 1e-12))


def dispersion(z):
    """Are the representations distinguishable from each other at all?

    Mean distance from the centroid, normalised by the representation scale.
    Near 0 means every input collapsed onto essentially the same vector - the
    classic failure mode of contrastive learning.

    This is deliberately *not* mean-centred first: centring subtracts exactly
    the shared component that complete collapse consists of, which is why
    variance-ratio measures like `collapse_ratio` cannot see it.
    """
    z = np.asarray(z, dtype=np.float64)
    if z.shape[0] < 2:
        return 0.0
    centre = z.mean(axis=0)
    scale = np.linalg.norm(centre) + np.linalg.norm(z, axis=1).mean() + 1e-12
    return float(np.linalg.norm(z - centre, axis=1).mean() / scale)


def collapse_ratio(z):
    """Share of the *centred* variance on the single largest direction.

    Detects DIMENSIONAL collapse - the representation spreading out along only
    one axis. It cannot detect complete collapse (all vectors identical),
    because centring removes the shared component; use `dispersion` for that.
    The two are complementary and `representation_report` checks both.
    """
    z = np.asarray(z, dtype=np.float64)
    z = z - z.mean(axis=0, keepdims=True)
    if z.shape[0] < 2:
        return 1.0
    s = np.linalg.svd(z, compute_uv=False)
    var = s ** 2
    total = var.sum()
    return float(var[0] / total) if total > 0 else 1.0


def effective_rank(z):
    """Entropy-based effective rank of the representation covariance.

    exp(H) where H is the Shannon entropy of the normalised eigenvalue
    spectrum. A 320-dim representation using only 3 directions has an effective
    rank near 3, no matter how many columns it nominally has.
    """
    z = np.asarray(z, dtype=np.float64)
    z = z - z.mean(axis=0, keepdims=True)
    if z.shape[0] < 2:
        return 0.0
    s = np.linalg.svd(z, compute_uv=False)
    var = s ** 2
    total = var.sum()
    if total <= 0:
        return 0.0
    p = var / total
    p = p[p > 1e-12]
    return float(np.exp(-(p * np.log(p)).sum()))


def neighbourhood_consistency(z, k=5, seed=0, max_samples=512):
    """Do near neighbours stay near under a small perturbation of the metric?

    A stability proxy: split the representation dimensions in half, compute
    k-NN sets under each half independently, and measure their overlap. A
    representation encoding genuine structure agrees with itself across
    dimension subsets; one encoding noise does not.
    """
    z = np.asarray(z, dtype=np.float64)
    if len(z) > max_samples:
        z = z[np.random.RandomState(seed).choice(len(z), max_samples, replace=False)]
    n, d = z.shape
    if n <= k + 1 or d < 4:
        return float("nan")
    rng = np.random.RandomState(seed)
    perm = rng.permutation(d)
    halves = [z[:, perm[: d // 2]], z[:, perm[d // 2:]]]

    knn = []
    for h in halves:
        h = _l2_normalize(h)
        sim = h @ h.T
        np.fill_diagonal(sim, -np.inf)
        knn.append(np.argsort(-sim, axis=1)[:, :k])

    overlap = [len(set(a) & set(b)) / k for a, b in zip(knn[0], knn[1])]
    return float(np.mean(overlap))


def representation_report(z, z_view2=None):
    """Bundle every label-free diagnostic into one dict, with a verdict."""
    out = {
        "n": int(z.shape[0]),
        "dim": int(z.shape[1]),
        "uniformity": uniformity(z),
        "dispersion": dispersion(z),
        "collapse_ratio": collapse_ratio(z),
        "effective_rank": effective_rank(z),
        "neighbourhood_consistency": neighbourhood_consistency(z),
    }
    if z_view2 is not None:
        out["alignment"] = alignment(z, z_view2)

    problems = []
    if out["dispersion"] < 0.01:
        problems.append(
            f"complete collapse: dispersion {out['dispersion']:.2e} - every input "
            "maps to essentially the same vector"
        )
    if out["collapse_ratio"] > 0.9:
        problems.append(
            f"dimensional collapse: {out['collapse_ratio']:.0%} of variance is on "
            "one direction"
        )
    if out["effective_rank"] < 3:
        problems.append(
            f"effective rank {out['effective_rank']:.1f} - almost no dimensions in use"
        )
    if out["uniformity"] > -0.5:
        problems.append("points are clustered rather than spread; may be under-trained")
    nc = out["neighbourhood_consistency"]
    if nc == nc and nc < 0.2:  # not NaN
        problems.append(
            f"neighbourhood consistency {nc:.2f} - neighbours disagree across "
            "dimension subsets, structure may be noise"
        )

    out["problems"] = problems
    out["verdict"] = "healthy" if not problems else "suspect"
    return out


def format_report(rep):
    lines = [
        f"representations  {rep['n']} x {rep['dim']}",
        f"effective rank   {rep['effective_rank']:.1f} / {rep['dim']}"
        f"   (dimensions actually carrying signal)",
        f"dispersion       {rep['dispersion']:.4f}   (0 = every input maps alike)",
        f"collapse ratio   {rep['collapse_ratio']:.3f}   (1.0 = collapsed to one axis)",
        f"uniformity       {rep['uniformity']:.3f}   (lower = better spread)",
        f"neighbour cons.  {rep['neighbourhood_consistency']:.3f}   (1.0 = perfectly stable)",
    ]
    if "alignment" in rep:
        lines.append(f"alignment        {rep['alignment']:.4f}   (lower = views agree)")
    lines.append(f"verdict          {rep['verdict'].upper()}")
    for p in rep["problems"]:
        lines.append(f"  ! {p}")
    return "\n".join(lines)
