"""Host preprocessing, fp32 for every run (CPU references and device): Gaussian smoothing along time, then the patch
view the first GRU layer reads.

The smoothing kernel is a sampled Gaussian of std SMOOTH_STD bins (radius int(4 * std + 0.5), the usual truncation),
normalised, then cut to the taps above SMOOTH_MIN and normalised again; for std 2 that is 9 taps. It is applied as a
'valid' correlation along time, so a trial of T bins gives T - 8 smoothed bins. The kernel is symmetric, so
correlation and convolution agree.
"""

from __future__ import annotations

import numpy as np
import torch

from .arch import NEURAL_DIM, PATCH, SMOOTH_MIN, SMOOTH_STD, STRIDE


def gauss_kernel(std: float = SMOOTH_STD, min_weight: float = SMOOTH_MIN) -> np.ndarray:
    radius = int(4.0 * std + 0.5)
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    k = np.exp(-0.5 * (x / std) ** 2)
    k = (k / k.sum()).astype(np.float32)
    k = k[k > min_weight]
    return (k / k.sum()).astype(np.float32)


KERNEL = gauss_kernel()
TAPS = len(KERNEL)


def smooth(x: torch.Tensor, kernel: np.ndarray = KERNEL) -> torch.Tensor:
    """(B, T, C) or (T, C) fp32 -> same rank with T - taps + 1 bins; fp32 depthwise conv1d, 'valid'."""
    squeeze = x.dim() == 2
    x = x[None] if squeeze else x
    b, t, c = x.shape
    w = torch.as_tensor(kernel, dtype=torch.float32).view(1, 1, -1).repeat(c, 1, 1)
    y = torch.nn.functional.conv1d(x.float().permute(0, 2, 1), w, groups=c).permute(0, 2, 1)
    return y[0] if squeeze else y


def patches(y: torch.Tensor) -> torch.Tensor:
    """Day-layer output (B, T, C) -> (B, N, PATCH * C): patch k is bins [k*STRIDE, k*STRIDE + PATCH), bin-major."""
    b, t, c = y.shape
    n = 0 if t < PATCH else (t - PATCH) // STRIDE + 1
    u = y.unfold(1, PATCH, STRIDE)  # (B, N, C, PATCH)
    return u.permute(0, 1, 3, 2).reshape(b, n, PATCH * c)


def patch_bins(smoothed: torch.Tensor, k: int) -> torch.Tensor:
    """The PATCH smoothed bins (PATCH, C) GRU step k reads (the device's per-step input)."""
    return smoothed[k * STRIDE:k * STRIDE + PATCH]


def check_features(x: np.ndarray) -> None:
    if x.ndim != 2 or x.shape[1] != NEURAL_DIM:
        raise ValueError(f"neural features {x.shape}: expected (T, {NEURAL_DIM})")
    if not np.isfinite(x).all():
        raise ValueError("neural features hold non-finite values")
