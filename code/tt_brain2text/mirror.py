"""The device math on the host, in torch: one streaming GRU step at a time over the `weights.layout` tensors.

Per step k the device reads the 14 smoothed bins of patch k and runs, with the gate order r, z, n:
  y  = softsign(bins @ day_w + day_b)            (14, 512) -> x = y flattened bin-major (1, 7168)
  per layer l:  gx = x @ wx[l] + bx[l]           one matmul for the three input gates
                gh = h[l] @ wh[l] + bh[l]        one matmul for the three hidden gates
                r, z = sigmoid(gx[:, :1536] + gh[:, :1536]) split in two
                n  = tanh(gx[:, 1536:] + r * gh[:, 1536:])
                h[l] = n + z * (h[l] - n)        (= (1 - z) * n + z * h[l], PyTorch's GRU)
                x  = h[l]
  logits = x @ out_w + out_b                     (1, 41)
Every h[l] starts at h0. The tests check this against torch.nn.GRU (reference.py).
"""

from __future__ import annotations

import torch

from .arch import CLASSES, LAYERS, UNITS


def gru_cell(gx: torch.Tensor, gh: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
    u = UNITS
    rz = torch.sigmoid(gx[:, :2 * u] + gh[:, :2 * u])
    r, z = rz[:, :u], rz[:, u:]
    n = torch.tanh(gx[:, 2 * u:] + r * gh[:, 2 * u:])
    return n + z * (h - n)


class MirrorStream:
    def __init__(self, lay: dict, dtype: torch.dtype = torch.float32):
        self.lay = {k: ([t.to(dtype) for t in v] if isinstance(v, list) else v.to(dtype)) for k, v in lay.items()}
        self.dtype = dtype
        self.reset()

    def reset(self) -> None:
        self.h = [self.lay["h0"].clone() for _ in range(LAYERS)]

    @torch.no_grad()
    def step(self, bins: torch.Tensor, stages: dict | None = None) -> torch.Tensor:
        L = self.lay
        y = torch.nn.functional.softsign(bins.to(self.dtype) @ L["day_w"] + L["day_b"])
        x = y.reshape(1, -1)
        if stages is not None:
            stages["day"] = y
        for l in range(LAYERS):
            gx = x @ L["wx"][l] + L["bx"][l]
            gh = self.h[l] @ L["wh"][l] + L["bh"][l]
            self.h[l] = gru_cell(gx, gh, self.h[l])
            x = self.h[l]
            if stages is not None:
                stages[f"gx{l}"], stages[f"gh{l}"], stages[f"h{l}"] = gx, gh, x
        logits = x @ L["out_w"] + L["out_b"]
        assert logits.shape == (1, CLASSES)
        return logits

    def run(self, smoothed: torch.Tensor) -> torch.Tensor:
        """(T', 512) smoothed features -> (N, 41) logits, from h0."""
        from .preprocess import patch_bins
        from .arch import PATCH, STRIDE

        self.reset()
        n = 0 if smoothed.shape[0] < PATCH else (smoothed.shape[0] - PATCH) // STRIDE + 1
        return torch.cat([self.step(patch_bins(smoothed, k)) for k in range(n)], 0) if n else torch.zeros(0, CLASSES)
