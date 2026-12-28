"""The CPU reference: the decoder as one torch module whose parameter names and shapes are those of the published
checkpoint, with torch.nn.GRU for the recurrence (written for this port; no upstream code).

`ref_fp32` runs it in float32, `ref_bf16` after `.to(torch.bfloat16)` with the smoothed features cast to bfloat16
(GATES.md). The device path is checked against it stage by stage.
"""

from __future__ import annotations

import torch
from torch import nn

from . import preprocess
from .arch import CLASSES, INPUT0, LAYERS, N_DAYS, NEURAL_DIM, UNITS


class T15Decoder(nn.Module):
    def __init__(self, n_days: int = N_DAYS):
        super().__init__()
        self.day_weights = nn.ParameterList([nn.Parameter(torch.eye(NEURAL_DIM)) for _ in range(n_days)])
        self.day_biases = nn.ParameterList([nn.Parameter(torch.zeros(1, NEURAL_DIM)) for _ in range(n_days)])
        self.gru = nn.GRU(INPUT0, UNITS, num_layers=LAYERS, batch_first=True)
        self.out = nn.Linear(UNITS, CLASSES)
        self.h0 = nn.Parameter(torch.zeros(1, 1, UNITS))

    def day_layer(self, x: torch.Tensor, day: int) -> torch.Tensor:
        """(B, T, 512) smoothed features -> softsign(x @ W_day + b_day)."""
        return nn.functional.softsign(x @ self.day_weights[day] + self.day_biases[day])

    def forward(self, x: torch.Tensor, day: int, return_stages: bool = False):
        """x: (B, T, 512) smoothed features in the module's dtype -> logits (B, N, 41)."""
        y = self.day_layer(x, day)
        p = preprocess.patches(y)
        h = self.h0.expand(LAYERS, x.shape[0], UNITS).contiguous()
        o, hn = self.gru(p, h)
        logits = self.out(o)
        if return_stages:
            return logits, {"day": y, "patches": p, "gru_out": o, "h_last": hn}
        return logits


def strip_prefixes(sd: dict) -> dict:
    """Checkpoint keys may carry 'module.' (DataParallel) or '_orig_mod.' (torch.compile) prefixes."""
    out = {}
    for k, v in sd.items():
        for p in ("module.", "_orig_mod."):
            k = k.replace(p, "")
        out[k] = v
    return out


def build(state_dict: dict, dtype: torch.dtype = torch.float32) -> T15Decoder:
    sd = strip_prefixes(state_dict)
    n_days = sum(1 for k in sd if k.startswith("day_weights."))
    m = T15Decoder(n_days)
    m.load_state_dict(sd, strict=True)
    return m.to(dtype).eval()


@torch.no_grad()
def run_trial(model: T15Decoder, features: torch.Tensor, day: int) -> torch.Tensor:
    """Raw (T, 512) features -> fp32 logits (N, 41): fp32 host smoothing, then the model in its own dtype."""
    dtype = next(model.parameters()).dtype
    s = preprocess.smooth(features.float())[None].to(dtype)
    return model(s, day)[0].float()
