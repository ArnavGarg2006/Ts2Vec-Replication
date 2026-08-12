"""Hierarchical contrastive loss (Algorithm 1, Equations 1-3)."""

import math

import torch
import torch.nn.functional as F


def hierarchical_contrastive_loss(
    z1, z2, alpha=0.5, temporal_unit=0, hard_negative_beta=0.0
):
    """L_hier: sum L_dual over max-pooled scales, then divide by the depth d.

    alpha balances the instance-wise term (Eq. 2) against the temporal term
    (Eq. 1); alpha = 0.5 reproduces L_dual of Eq. 3.

    hard_negative_beta > 0 enables hard-negative reweighting (see
    `_reweight_hard_negatives`). It defaults to 0, which is exactly the paper's
    objective, so the replication results are unaffected.
    """
    loss = torch.tensor(0.0, device=z1.device)
    d = 0
    while z1.size(1) > 1:
        if alpha != 0:
            loss = loss + alpha * instance_contrastive_loss(z1, z2, hard_negative_beta)
        if d >= temporal_unit and 1 - alpha != 0:
            loss = loss + (1 - alpha) * temporal_contrastive_loss(
                z1, z2, hard_negative_beta
            )
        d += 1
        z1 = F.max_pool1d(z1.transpose(1, 2), kernel_size=2).transpose(1, 2)
        z2 = F.max_pool1d(z2.transpose(1, 2), kernel_size=2).transpose(1, 2)
    if z1.size(1) == 1 and alpha != 0:
        loss = loss + alpha * instance_contrastive_loss(z1, z2, hard_negative_beta)
        d += 1
    return loss / d


def _reweight_hard_negatives(logits, pos_idx, beta):
    """Up-weight negatives that the encoder currently finds confusable.

    Targets the third gap on our slide 17: because time series are locally
    smooth, most negatives (adjacent timestamps, unrelated series) are trivially
    easy, and an easy negative contributes almost nothing to the gradient.

    Follows the importance-weighting scheme of Robinson et al., "Contrastive
    Learning with Hard Negative Samples" (ICLR 2021): each negative j is given
    weight w_j proportional to exp(beta * sim_j), normalised over the negatives
    so they still average to 1. In log-space this is just an additive shift on
    the negative logits, which keeps the softmax normalised and leaves the
    positive term untouched. beta = 0 recovers the standard InfoNCE denominator.

    Args:
        logits: (..., M, M-1) raw similarities, self-similarity already removed.
        pos_idx: (M,) column holding the positive for each row.
        beta: concentration; 0 disables, higher focuses harder on hard negatives.
    """
    if beta <= 0:
        return logits
    n = logits.size(-1)
    neg = torch.ones_like(logits, dtype=torch.bool)
    rows = torch.arange(logits.size(-2), device=logits.device)
    neg[..., rows, pos_idx] = False

    log_w = beta * logits.detach()
    log_w = log_w.masked_fill(~neg, float("-inf"))
    # Normalise so the weights over the negatives average to exactly 1.
    log_w = log_w - torch.logsumexp(log_w, dim=-1, keepdim=True) + math.log(n - 1)
    return logits + torch.where(neg, log_w, torch.zeros_like(log_w))


def instance_contrastive_loss(z1, z2, hard_negative_beta=0.0):
    """Eq. 2 - negatives are other series in the batch at the same timestamp."""
    B, T = z1.size(0), z1.size(1)
    if B == 1:
        return z1.new_tensor(0.0)
    z = torch.cat([z1, z2], dim=0)  # 2B x T x C
    z = z.transpose(0, 1)  # T x 2B x C
    sim = torch.matmul(z, z.transpose(1, 2))  # T x 2B x 2B
    logits = torch.tril(sim, diagonal=-1)[:, :, :-1]  # drop the self-similarity
    logits += torch.triu(sim, diagonal=1)[:, :, 1:]

    i = torch.arange(B, device=z1.device)
    if hard_negative_beta > 0:
        pos_idx = torch.cat([B + i - 1, i])
        logits = _reweight_hard_negatives(logits, pos_idx, hard_negative_beta)

    logits = -F.log_softmax(logits, dim=-1)
    loss = (logits[:, i, B + i - 1].mean() + logits[:, B + i, i].mean()) / 2
    return loss


def temporal_contrastive_loss(z1, z2, hard_negative_beta=0.0):
    """Eq. 1 - negatives are other timestamps within the same series."""
    B, T = z1.size(0), z1.size(1)
    if T == 1:
        return z1.new_tensor(0.0)
    z = torch.cat([z1, z2], dim=1)  # B x 2T x C
    sim = torch.matmul(z, z.transpose(1, 2))  # B x 2T x 2T
    logits = torch.tril(sim, diagonal=-1)[:, :, :-1]
    logits += torch.triu(sim, diagonal=1)[:, :, 1:]

    t = torch.arange(T, device=z1.device)
    if hard_negative_beta > 0:
        pos_idx = torch.cat([T + t - 1, t])
        logits = _reweight_hard_negatives(logits, pos_idx, hard_negative_beta)

    logits = -F.log_softmax(logits, dim=-1)
    loss = (logits[:, t, T + t - 1].mean() + logits[:, T + t, t].mean()) / 2
    return loss
