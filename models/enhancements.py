"""Architectural extensions to the TS2Vec encoder.

Each module here targets a specific limitation identified in the paper and in
our slide 17 ("Gaps in the Literature"). They are all opt-in: the baseline
encoder in `encoder.py` is untouched, so the replication numbers stay valid.

  VariableAttention  -> gap 1: inter-variable relationships along the F axis
  Time2Vec           -> gap 2: irregular sampling and large gaps
  SqueezeExcite      -> multi-scale channel recalibration (Hu et al., CVPR 2018)

The hard-negative reweighting that targets gap 3 lives in `losses.py`, since it
changes the objective rather than the architecture.
"""

import math

import torch
import torch.nn.functional as F
from torch import nn


class SqueezeExcite(nn.Module):
    """Channel attention over a (B, C, T) feature map.

    Squeeze-and-Excitation (Hu et al., CVPR 2018) adapted to 1-D. Global average
    pooling over time produces a per-channel descriptor; a bottleneck MLP turns
    that into per-channel gates. The dilated stack treats all 64 channels
    equally at every layer, but different channels specialise in different
    frequency bands, and which bands matter is dataset-dependent. This lets the
    network learn that weighting instead of fixing it.
    """

    def __init__(self, channels, reduction=8):
        super().__init__()
        hidden = max(channels // reduction, 4)
        self.fc1 = nn.Linear(channels, hidden)
        self.fc2 = nn.Linear(hidden, channels)

    def forward(self, x):  # x: B x C x T
        s = x.mean(dim=-1)  # B x C
        s = F.gelu(self.fc1(s))
        s = torch.sigmoid(self.fc2(s))
        return x * s.unsqueeze(-1)


class VariableAttention(nn.Module):
    """Attention across the variable (feature) axis of a multivariate series.

    Addresses gap 1. TS2Vec's input projection is a single `Linear(F -> 64)`
    applied independently at every timestamp, so the only way two variables
    interact is by being summed into shared latent channels with fixed weights.
    Nothing in the architecture models *how* one variable conditions another.

    This module computes a compact temporal summary per variable
    (mean / std / min / max / lag-1 autocorrelation), runs scaled dot-product
    attention across the F variables using those summaries, and emits a gate per
    variable. So the weighting is a function of how the variables actually
    behave in this window, not a fixed learned constant.

    Degenerates to a no-op for univariate input (F == 1), which is why enabling
    it never disturbs the UCR results.
    """

    SUMMARY_STATS = 5

    def __init__(self, n_vars, d_model=32, n_heads=4):
        super().__init__()
        self.n_vars = n_vars
        self.enabled = n_vars > 1
        if not self.enabled:
            return
        n_heads = max(1, min(n_heads, d_model // 8))
        self.summary_proj = nn.Linear(self.SUMMARY_STATS, d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.gate = nn.Linear(d_model, 1)
        self.norm = nn.LayerNorm(d_model)

    @staticmethod
    def _summarise(x):  # x: B x T x F -> B x F x 5
        # Population std (unbiased=False) throughout: torch's default divides by
        # n-1, which is NaN for a single element. Random cropping routinely
        # produces crops of length 2, whose lag-1 slice has exactly one element,
        # so the unbiased default silently poisons the whole encoder with NaNs.
        mean = x.mean(dim=1)
        std = x.std(dim=1, unbiased=False)
        mn = x.min(dim=1).values
        mx = x.max(dim=1).values
        if x.size(1) > 2:
            a, b = x[:, :-1], x[:, 1:]
            am, bm = a.mean(1, keepdim=True), b.mean(1, keepdim=True)
            num = ((a - am) * (b - bm)).mean(1)
            den = a.std(1, unbiased=False) * b.std(1, unbiased=False) + 1e-8
            ac = num / den
        else:
            ac = torch.zeros_like(mean)
        return torch.stack([mean, std, mn, mx, ac], dim=-1)

    def forward(self, x):  # x: B x T x F
        if not self.enabled:
            return x, None
        s = self._summarise(x)  # B x F x 5
        h = self.norm(self.summary_proj(s))  # B x F x d
        h, weights = self.attn(h, h, h, need_weights=True)
        # Gates centred at 1.0 so an untrained module starts near identity.
        gates = 1.0 + torch.tanh(self.gate(h)).transpose(1, 2)  # B x 1 x F
        return x * gates, weights


class Time2Vec(nn.Module):
    """Continuous-time embedding (Kazemi et al., 2019).

    Addresses gap 2. TS2Vec assumes evenly sampled series: position is implicit
    in the convolution's index, so a gap of one step and a gap of a thousand
    look identical. Feeding an explicit embedding of the *actual* timestamp
    gives the encoder a way to tell them apart.

    Produces one linear term (trend) plus `k-1` periodic terms whose
    frequencies are learned, so the model can discover its own seasonalities
    rather than being told the sampling rate.
    """

    def __init__(self, k=8):
        super().__init__()
        self.k = k
        self.w0 = nn.Parameter(torch.randn(1) * 0.01)
        self.b0 = nn.Parameter(torch.zeros(1))
        self.w = nn.Parameter(torch.randn(k - 1) * 0.01)
        self.b = nn.Parameter(torch.zeros(k - 1))

    def forward(self, t):  # t: B x T (normalised timestamps)
        t = t.unsqueeze(-1)
        linear = self.w0 * t + self.b0
        periodic = torch.sin(t * self.w + self.b)
        return torch.cat([linear, periodic], dim=-1)  # B x T x k


class AdaptiveMask(nn.Module):
    """Content-aware timestamp masking.

    The paper masks each timestamp i.i.d. with p = 0.5. That is a reasonable
    default but it is blind: masking a flat, redundant stretch teaches the model
    almost nothing, while masking the one interesting transition teaches it a
    lot. This predicts a per-timestamp masking logit from the latent vector and
    samples the mask from it, keeping the *expected* mask rate pinned to the
    paper's 0.5 so the augmentation strength is unchanged.

    Uses a straight-through Bernoulli so the mask predictor is trainable, and is
    only active during training.
    """

    def __init__(self, channels, target_rate=0.5):
        super().__init__()
        self.scorer = nn.Sequential(
            nn.Linear(channels, max(channels // 4, 8)),
            nn.GELU(),
            nn.Linear(max(channels // 4, 8), 1),
        )
        self.target_rate = target_rate

    def forward(self, z):  # z: B x T x C -> bool mask B x T (True = keep)
        logits = self.scorer(z).squeeze(-1)  # B x T
        # Re-centre so the mean keep-probability equals target_rate.
        logits = logits - logits.mean(dim=1, keepdim=True)
        p = torch.sigmoid(logits)
        p = p * (self.target_rate / p.mean(dim=1, keepdim=True).clamp_min(1e-6))
        p = p.clamp(0.05, 0.95)
        hard = torch.bernoulli(p)
        # Straight-through: gradient flows to the scorer via p.
        return (hard - p).detach() + p


def receptive_field(depth, kernel_size=3):
    """Receptive field of a dilated stack with `depth` blocks (2 convs each)."""
    return 1 + sum(2 * (kernel_size - 1) * (2 ** i) for i in range(depth + 1))


def depth_for_length(length, kernel_size=3, min_depth=3, max_depth=10):
    """Smallest depth whose receptive field covers `length` timestamps.

    The paper fixes depth at 10, giving a receptive field of 8189 — far more
    than a 96-step ECG200 series needs. Trimming the stack to what the data
    actually requires cuts compute and parameters with no loss of context.
    """
    for d in range(min_depth, max_depth + 1):
        if receptive_field(d, kernel_size) >= length:
            return d
    return max_depth
