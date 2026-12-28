"""Checkpoint reading and the device weight layout.

Device layout (`layout`), per session (day) and per GRU layer l, with the PyTorch gate order r, z, n:
  day_w (512, 512) = W_day (the model computes x @ W_day), day_b (1, 512)
  wx[l] (in_l, 2304) = weight_ih_l{l}^T, bx[l] (1, 2304)   -- the three input gates in one matmul
  wh[l] (768, 2304)  = weight_hh_l{l}^T, bh[l] (1, 2304)   -- the three hidden gates in one matmul
  out_w (768, 41) = out.weight^T, out_b (1, 41), h0 (1, 768)

`synthetic_state_dict` draws random weights of the checkpoint's exact names and shapes. It exists to test the device
path before the checkpoint is available; no accuracy claim is made from it.
"""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import torch

from .arch import CLASSES, GATES, INPUT0, LAYERS, N_DAYS, NEURAL_DIM, UNITS
from .reference import strip_prefixes


def expected_shapes(n_days: int = N_DAYS) -> dict:
    s = {}
    for d in range(n_days):
        s[f"day_weights.{d}"] = (NEURAL_DIM, NEURAL_DIM)
        s[f"day_biases.{d}"] = (1, NEURAL_DIM)
    for l in range(LAYERS):
        s[f"gru.weight_ih_l{l}"] = (GATES * UNITS, INPUT0 if l == 0 else UNITS)
        s[f"gru.weight_hh_l{l}"] = (GATES * UNITS, UNITS)
        s[f"gru.bias_ih_l{l}"] = (GATES * UNITS,)
        s[f"gru.bias_hh_l{l}"] = (GATES * UNITS,)
    s["out.weight"] = (CLASSES, UNITS)
    s["out.bias"] = (CLASSES,)
    s["h0"] = (1, 1, UNITS)
    return s


def check_state_dict(sd: dict) -> list[str]:
    """Problems of a state dict against the expected names and shapes; empty when it matches."""
    sd = strip_prefixes(sd)
    want = expected_shapes()
    out = [f"missing {k}" for k in want if k not in sd]
    out += [f"unexpected {k}" for k in sd if k not in want]
    out += [f"{k}: shape {tuple(sd[k].shape)} != {v}" for k, v in want.items() if k in sd and tuple(sd[k].shape) != v]
    return out


def _numpy_data_globals() -> list:
    """numpy scalar and dtype classes: the checkpoint stores its validation metrics as numpy scalars. These are plain
    data types; allow-listing them lets weights_only=True read the file without running pickled code."""
    import importlib
    import warnings

    import numpy as np

    out = [np.dtype]
    for mod in ("numpy.core.multiarray", "numpy._core.multiarray"):  # numpy 1.x and 2.x spellings
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                out.append(importlib.import_module(mod).scalar)
        except (ImportError, AttributeError):
            pass
    out += [getattr(np.dtypes, n) for n in dir(np.dtypes) if n.endswith("DType")]
    return out


def _safe_load(f):
    with torch.serialization.safe_globals(_numpy_data_globals()):
        return torch.load(f, map_location="cpu", weights_only=True)


def load_checkpoint(path: Path) -> dict:
    """The model state dict of the baseline checkpoint, read with torch.load(weights_only=True) so no pickled code
    runs. `path` is the checkpoint file or a zip holding exactly one `*/checkpoint/best_checkpoint`."""
    path = Path(path)
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as z:
            names = [n for n in z.namelist() if n.endswith("checkpoint/best_checkpoint")]
            if len(names) != 1:
                raise ValueError(f"{path}: expected one */checkpoint/best_checkpoint, found {names}")
            blob = io.BytesIO(z.read(names[0]))
        ck = _safe_load(blob)
    else:
        ck = _safe_load(path)
    sd = ck["model_state_dict"] if "model_state_dict" in ck else ck
    sd = {k: v.float() for k, v in strip_prefixes(sd).items()}
    bad = check_state_dict(sd)
    if bad:
        raise ValueError(f"{path}: state dict does not match the baseline: {bad[:5]}")
    return sd


def synthetic_state_dict(seed: int = 0, n_days: int = N_DAYS) -> dict:
    """Random weights with the checkpoint's names and shapes and init-like scales (day layers near identity,
    Xavier input weights, orthogonal recurrent weights, small biases)."""
    g = torch.Generator().manual_seed(seed)
    sd = {}
    for d in range(n_days):
        sd[f"day_weights.{d}"] = torch.eye(NEURAL_DIM) + 0.05 * torch.randn(NEURAL_DIM, NEURAL_DIM, generator=g)
        sd[f"day_biases.{d}"] = 0.1 * torch.randn(1, NEURAL_DIM, generator=g)
    for l in range(LAYERS):
        fan_in = INPUT0 if l == 0 else UNITS
        a = (6.0 / (fan_in + GATES * UNITS)) ** 0.5
        sd[f"gru.weight_ih_l{l}"] = (torch.rand(GATES * UNITS, fan_in, generator=g) * 2 - 1) * a
        q = torch.linalg.qr(torch.randn(GATES * UNITS, UNITS, generator=g))[0]
        sd[f"gru.weight_hh_l{l}"] = q.contiguous()
        sd[f"gru.bias_ih_l{l}"] = 0.05 * torch.randn(GATES * UNITS, generator=g)
        sd[f"gru.bias_hh_l{l}"] = 0.05 * torch.randn(GATES * UNITS, generator=g)
    a = (6.0 / (UNITS + CLASSES)) ** 0.5
    sd["out.weight"] = (torch.rand(CLASSES, UNITS, generator=g) * 2 - 1) * a
    sd["out.bias"] = 0.05 * torch.randn(CLASSES, generator=g)
    sd["h0"] = 0.05 * torch.randn(1, 1, UNITS, generator=g)
    return sd


def layout(sd: dict, day: int) -> dict:
    """The device weight layout of one session (module docstring), fp32 host tensors."""
    sd = strip_prefixes(sd)
    t = lambda k: sd[k].float()
    return {
        "day_w": t(f"day_weights.{day}").contiguous(),
        "day_b": t(f"day_biases.{day}").reshape(1, NEURAL_DIM),
        "wx": [t(f"gru.weight_ih_l{l}").T.contiguous() for l in range(LAYERS)],
        "bx": [t(f"gru.bias_ih_l{l}").reshape(1, -1) for l in range(LAYERS)],
        "wh": [t(f"gru.weight_hh_l{l}").T.contiguous() for l in range(LAYERS)],
        "bh": [t(f"gru.bias_hh_l{l}").reshape(1, -1) for l in range(LAYERS)],
        "out_w": t("out.weight").T.contiguous(),
        "out_b": t("out.bias").reshape(1, CLASSES),
        "h0": t("h0").reshape(1, UNITS),
    }


def checkpoint_sessions(path: Path) -> tuple[str, ...] | None:
    """The `dataset.sessions` list of the checkpoint's args.yaml (read as text, no YAML loader); None when the zip or
    folder has no args.yaml."""
    import re

    path = Path(path)
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as z:
            names = [n for n in z.namelist() if n.endswith("checkpoint/args.yaml")]
            if not names:
                return None
            text = z.read(names[0]).decode()
    else:
        p = path.parent / "args.yaml"
        if not p.exists():
            return None
        text = p.read_text()
    m = re.search(r"^  sessions:[^\n]*\n((?:  - .*\n)+)", text, re.M)
    if not m:
        return None
    return tuple(line.split("- ", 1)[1].strip() for line in m.group(1).splitlines())
