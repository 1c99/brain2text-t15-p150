"""The M3 accuracy gate of docs/GATES.md: metric definitions and the v2 rule (tt_med_common.gates_v2).

All metrics compare a run's logits with ref_fp32 on the same trial. The constants here are pre-registered in
docs/GATES.md and checked by tests/test_gate.py; they are not edited after the measured run.
"""

from __future__ import annotations

import numpy as np
import torch

from ._vendor.tt_med_common import gates_v2
from ._vendor.tt_med_common.metrics import nrmse, pcc
from .ctc import greedy

K = 1.5
FLOORS = {"relative_error": 2e-3, "similarity": 1e-5, "agreement": 1e-3}
GATE_SPLIT = "test"
# Gate rows: name -> (aggregation, v2 metric type). The names resolve to these types under the v2 rules.
ROWS = {
    "logits_nrmse_median": "relative_error",
    "logits_nrmse_p95": "relative_error",
    "logits_pcc_min": "similarity",
    "frame_argmax_agreement": "agreement",
    "greedy_seq_match": "agreement",
}


def trial_metrics(ref: torch.Tensor, x: torch.Tensor) -> dict:
    """One trial's (N, 41) logits against ref_fp32's."""
    if ref.shape != x.shape:
        raise ValueError(f"shape {tuple(x.shape)} != reference {tuple(ref.shape)}")
    ra, xa = ref.argmax(-1), x.argmax(-1)
    return {
        "nrmse": nrmse(ref, x),
        "pcc": pcc(ref, x),
        "frames": int(ref.shape[0]),
        "frames_equal": int((ra == xa).sum()),
        "seq_equal": greedy(ref.numpy()) == greedy(x.numpy()),
    }


def aggregate(per_trial: list[dict]) -> dict:
    """Gate metric values over the trials of the split (a non-finite trial value makes its row non-finite)."""
    nr = np.array([m["nrmse"] for m in per_trial], dtype=np.float64)
    pc = np.array([m["pcc"] for m in per_trial], dtype=np.float64)
    bad = lambda a: not np.isfinite(a).all()
    return {
        "logits_nrmse_median": float("nan") if bad(nr) else float(np.median(nr)),
        "logits_nrmse_p95": float("nan") if bad(nr) else float(np.percentile(nr, 95)),
        "logits_pcc_min": float("nan") if bad(pc) else float(pc.min()),
        "frame_argmax_agreement": sum(m["frames_equal"] for m in per_trial) / sum(m["frames"] for m in per_trial),
        "greedy_seq_match": sum(m["seq_equal"] for m in per_trial) / len(per_trial),
    }


def rows(device: dict, bf16: dict, fp32_ref: gates_v2.Ref, bf16_ref: gates_v2.Ref, profile: str):
    return [gates_v2.Row(key=f"{profile}/{GATE_SPLIT}/{name}", metric=name, device=device.get(name),
                         ref_bf16=bf16.get(name), fp32=fp32_ref, bf16=bf16_ref) for name in ROWS]


def verdict(device: dict, bf16: dict, fp32_ref, bf16_ref, profile: str) -> dict:
    res = [gates_v2.evaluate(r) for r in rows(device, bf16, fp32_ref, bf16_ref, profile)]
    return {"verdict": gates_v2.port_verdict(res),
            "rows": [{"key": r.key, "verdict": r.verdict, "type": r.type, "d_device": r.d_device, "e_ref": r.e_ref,
                      "bound": r.bound, "reason": r.reason} for r in res]}
