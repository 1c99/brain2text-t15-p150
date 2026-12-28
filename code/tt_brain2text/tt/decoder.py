"""The streaming decoder on the p150a: one GRU step (all 5 layers and the head) per call, the hidden states kept on
the device between steps, and the steady-state step recorded once as a metal trace and replayed.

The math is mirror.MirrorStream's. Per step the host writes the 14 smoothed bins of the patch (14, 512) into one
persistent device tensor, runs the step (eager or trace replay) and reads the (1, 41) logits.

Profile `accurate` (docs/GATES.md): weights bfloat16; matmuls HiFi4 with fp32 accumulation and fp32 outputs; the
day-layer activation, every gate, the state update and the five hidden states in fp32. Matmul inputs are the fp32
tensors themselves (no bf16 cast of the activations), so the only bf16 rounding is the weights'.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import ttnn

from .. import gcfreeze
from .._vendor.tt_med_common.vit import HIFI4_FP32, Kernel, kernel_config
from ..arch import CLASSES, INPUT0, LAYERS, NEURAL_DIM, PATCH, UNITS


@dataclass(frozen=True)
class Profile:
    name: str
    weight_dtype: str
    matmul: Kernel
    act_dtype: str  # matmul input dtype of the activations


TANH = ttnn.tanh

PROFILES = {"accurate": Profile("accurate", "bfloat16", HIFI4_FP32, "float32")}


class DeviceDecoder:
    def __init__(self, device, lay: dict, profile: str = "accurate"):
        self.device = device
        self.profile = PROFILES[profile]
        self.mm = kernel_config(self.profile.matmul)
        wdt = getattr(ttnn, self.profile.weight_dtype)
        self.act = getattr(ttnn, self.profile.act_dtype)
        f32 = ttnn.float32

        def up(t, dtype):
            return ttnn.from_torch(t.float(), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)

        self.day_w, self.day_b = up(lay["day_w"], wdt), up(lay["day_b"], f32)
        self.wx = [up(w, wdt) for w in lay["wx"]]
        self.bx = [up(b, f32) for b in lay["bx"]]
        self.wh = [up(w, wdt) for w in lay["wh"]]
        self.bh = [up(b, f32) for b in lay["bh"]]
        self.out_w, self.out_b = up(lay["out_w"], wdt), up(lay["out_b"], f32)
        self.h0 = up(lay["h0"], f32)
        self.h = [up(lay["h0"], f32) for _ in range(LAYERS)]
        self.inp = up(torch.zeros(PATCH, NEURAL_DIM), f32)
        self.logits = None
        self.trace_id = None

    # --- ops ------------------------------------------------------------------------------------------------------
    def linear(self, x, w, b):
        if self.act != ttnn.float32:
            x = ttnn.typecast(x, self.act)
        return ttnn.linear(x, w, bias=b, compute_kernel_config=self.mm, dtype=ttnn.float32)

    def day_layer(self, bins):
        y0 = self.linear(bins, self.day_w, self.day_b)
        y = ttnn.softsign(y0)
        ttnn.deallocate(y0)
        x = ttnn.reshape(y, (1, INPUT0))
        return y, x

    def cell(self, l: int, x):
        """Layer l: new hidden state written into self.h[l] in place; returns it."""
        u, f32, free = UNITS, ttnn.float32, ttnn.deallocate
        h = self.h[l]
        gx = self.linear(x, self.wx[l], self.bx[l])
        gh = self.linear(h, self.wh[l], self.bh[l])
        sl = ttnn.slice
        gx_rz, gh_rz = sl(gx, [0, 0], [1, 2 * u]), sl(gh, [0, 0], [1, 2 * u])
        gx_n, gh_n = sl(gx, [0, 2 * u], [1, 3 * u]), sl(gh, [0, 2 * u], [1, 3 * u])
        free(gx), free(gh)
        s = ttnn.add(gx_rz, gh_rz, dtype=f32)
        free(gx_rz), free(gh_rz)
        rz = ttnn.sigmoid_accurate(s)
        free(s)
        r, z = sl(rz, [0, 0], [1, u]), sl(rz, [0, u], [1, 2 * u])
        free(rz)
        a = ttnn.addcmul(gx_n, r, gh_n, value=1.0)  # gx_n + r * gh_n
        free(gx_n), free(gh_n), free(r)
        n = TANH(a)
        free(a)
        d = ttnn.subtract(h, n, dtype=f32)
        hn = ttnn.addcmul(n, z, d, value=1.0)  # n + z * (h - n)
        free(n), free(d), free(z)
        ttnn.copy(hn, h)
        free(hn)
        return h

    def _step(self, bins, stages: dict | None = None):
        y, x = self.day_layer(bins)
        if stages is not None:
            stages["day"] = y
        else:
            ttnn.deallocate(y)
        for l in range(LAYERS):
            x = self.cell(l, x)
            if stages is not None:
                stages[f"h{l}"] = ttnn.clone(x)
        return self.linear(x, self.out_w, self.out_b)

    # --- streaming API --------------------------------------------------------------------------------------------
    def reset(self) -> None:
        """New trial: every hidden state back to h0, in place (a captured trace stays valid)."""
        for h in self.h:
            ttnn.copy(self.h0, h)

    def set_day(self, day_w: torch.Tensor, day_b: torch.Tensor) -> None:
        """Swap the day layer (another session) in place: same device buffers, so a captured trace stays valid."""
        wdt = getattr(ttnn, self.profile.weight_dtype)
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(day_w.float(), dtype=wdt, layout=ttnn.TILE_LAYOUT), self.day_w)
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(day_b.float().reshape(1, NEURAL_DIM), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT),
            self.day_b)

    def _write(self, bins: torch.Tensor) -> None:
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(bins.float().reshape(PATCH, NEURAL_DIM), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT),
            self.inp)

    def step_eager(self, bins: torch.Tensor, stages: dict | None = None) -> torch.Tensor:
        self._write(bins)
        out = self._step(self.inp, stages)
        lg = ttnn.to_torch(out).float().reshape(-1)[:CLASSES].reshape(1, CLASSES)
        ttnn.deallocate(out)
        return lg

    def capture(self) -> None:
        """Record one step as a trace. Run one eager step first so every program is compiled; needs the device
        opened with trace_region_size > 0. Capturing runs the step once on whatever the states hold, so reset()
        before the next trial."""
        if self.trace_id is not None:
            return
        self.trace_id = ttnn.begin_trace_capture(self.device, cq_id=0)
        self.logits = self._step(self.inp)
        ttnn.end_trace_capture(self.device, self.trace_id, cq_id=0)
        gcfreeze.hold(self)

    def step(self, bins: torch.Tensor) -> torch.Tensor:
        """One step by trace replay (capture() first)."""
        self._write(bins)
        ttnn.execute_trace(self.device, self.trace_id, cq_id=0, blocking=False)
        return ttnn.to_torch(self.logits).float().reshape(-1)[:CLASSES].reshape(1, CLASSES)

    def run(self, smoothed: torch.Tensor, traced: bool = True) -> torch.Tensor:
        """(T', 512) smoothed features -> (N, 41) logits, from h0."""
        from ..preprocess import patch_bins
        from ..arch import STRIDE

        n = 0 if smoothed.shape[0] < PATCH else (smoothed.shape[0] - PATCH) // STRIDE + 1
        self.reset()
        f = self.step if traced else self.step_eager
        rows = [f(patch_bins(smoothed, k)) for k in range(n)]
        return torch.cat(rows, 0) if rows else torch.zeros(0, CLASSES)

    def states(self) -> torch.Tensor:
        return torch.cat([ttnn.to_torch(h).float().reshape(-1)[:UNITS].reshape(1, UNITS) for h in self.h], 0)

    def release(self) -> None:
        try:
            if self.trace_id is not None:
                trace_id, self.trace_id = self.trace_id, None
                ttnn.release_trace(self.device, trace_id)
        finally:
            gcfreeze.drop(self)
