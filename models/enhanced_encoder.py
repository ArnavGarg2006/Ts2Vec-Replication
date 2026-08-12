"""Encoder with the optional extensions wired in.

`EnhancedTSEncoder` is a strict superset of `TSEncoder`: with every flag off it
computes exactly the same function (verified in test_auto.py), so any measured
difference is attributable to the feature under test and nothing else.
"""

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .dilated_conv import DilatedConvEncoder
from .encoder import generate_binomial_mask, generate_continuous_mask
from .enhancements import AdaptiveMask, SqueezeExcite, Time2Vec, VariableAttention


class EnhancedTSEncoder(nn.Module):
    def __init__(
        self,
        input_dims,
        output_dims=320,
        hidden_dims=64,
        depth=10,
        mask_mode="binomial",
        use_variable_attention=False,
        use_channel_attention=False,
        use_time_embedding=False,
        use_adaptive_mask=False,
        time_embed_dims=8,
    ):
        super().__init__()
        self.input_dims = input_dims
        self.output_dims = output_dims
        self.hidden_dims = hidden_dims
        self.mask_mode = mask_mode
        self.use_variable_attention = use_variable_attention and input_dims > 1
        self.use_channel_attention = use_channel_attention
        self.use_time_embedding = use_time_embedding
        self.use_adaptive_mask = use_adaptive_mask

        if self.use_variable_attention:
            self.var_attn = VariableAttention(input_dims)

        proj_in = input_dims
        if self.use_time_embedding:
            self.time2vec = Time2Vec(time_embed_dims)
            proj_in += time_embed_dims

        self.input_fc = nn.Linear(proj_in, hidden_dims)

        if self.use_adaptive_mask:
            self.adaptive_mask = AdaptiveMask(hidden_dims)

        self.feature_extractor = DilatedConvEncoder(
            hidden_dims, [hidden_dims] * depth + [output_dims], kernel_size=3
        )
        if self.use_channel_attention:
            self.se = SqueezeExcite(output_dims)

        self.repr_dropout = nn.Dropout(p=0.1)
        self.last_variable_weights = None

    def forward(self, x, mask=None, timestamps=None):  # x: B x T x input_dims
        nan_mask = ~x.isnan().any(axis=-1)
        x = x.clone()
        x[~nan_mask] = 0

        if self.use_variable_attention:
            x, w = self.var_attn(x)
            self.last_variable_weights = w.detach() if w is not None else None

        if self.use_time_embedding:
            if timestamps is None:
                # Fall back to the implicit uniform grid, normalised to [0, 1].
                timestamps = (
                    torch.arange(x.size(1), device=x.device, dtype=x.dtype)
                    / max(x.size(1) - 1, 1)
                ).expand(x.size(0), -1)
            x = torch.cat([x, self.time2vec(timestamps)], dim=-1)

        x = self.input_fc(x)  # B x T x Ch

        if mask is None:
            mask = self.mask_mode if self.training else "all_true"

        if mask == "binomial":
            if self.use_adaptive_mask and self.training:
                soft = self.adaptive_mask(x)  # B x T, differentiable in [0,1]
                x = x * soft.unsqueeze(-1)
                x = x * nan_mask.unsqueeze(-1)
                x = x.transpose(1, 2)
                x = self.repr_dropout(self.feature_extractor(x))
                if self.use_channel_attention:
                    x = self.se(x)
                return x.transpose(1, 2)
            mask = generate_binomial_mask(x.size(0), x.size(1)).to(x.device)
        elif mask == "continuous":
            mask = generate_continuous_mask(x.size(0), x.size(1)).to(x.device)
        elif mask == "all_true":
            mask = x.new_full((x.size(0), x.size(1)), True, dtype=torch.bool)
        elif mask == "all_false":
            mask = x.new_full((x.size(0), x.size(1)), False, dtype=torch.bool)
        elif mask == "mask_last":
            mask = x.new_full((x.size(0), x.size(1)), True, dtype=torch.bool)
            mask[:, -1] = False

        mask &= nan_mask
        x[~mask] = 0

        x = x.transpose(1, 2)  # B x Ch x T
        x = self.repr_dropout(self.feature_extractor(x))
        if self.use_channel_attention:
            x = self.se(x)
        return x.transpose(1, 2)  # B x T x Co

    def describe(self):
        on = [
            name
            for name, flag in [
                ("variable-attention", self.use_variable_attention),
                ("channel-attention", self.use_channel_attention),
                ("time-embedding", self.use_time_embedding),
                ("adaptive-mask", self.use_adaptive_mask),
            ]
            if flag
        ]
        return ", ".join(on) if on else "baseline (paper-equivalent)"
