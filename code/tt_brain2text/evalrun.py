"""Shared pieces of the M1/M3 runs: per-trial logits of the CPU references, their files, the report metrics.

A logits file (torch.save, git-ignored under eval/cache/) holds {"tags": [...], "logits": [(N_i, 41) fp32], "meta":
{...}} in `data.load_split` order. The tensor the v2 manifest hashes is the concatenation of all logits of the split.
"""

from __future__ import annotations

import time
from pathlib import Path

import torch

from . import ctc, data, gate, reference


def cpu_logits(sd: dict, trials: list, dtype: torch.dtype) -> tuple[list[torch.Tensor], float]:
    m = reference.build(sd, dtype)
    t0 = time.perf_counter()
    out = [reference.run_trial(m, torch.from_numpy(t.features), t.day) for t in trials]
    return out, time.perf_counter() - t0


def save(path: Path, trials: list, logits: list, meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"tags": [t.tag for t in trials], "logits": [x.float().contiguous() for x in logits], "meta": meta},
               path)


def load(path: Path) -> dict:
    return torch.load(path, map_location="cpu", weights_only=True)


def concat(logits: list) -> torch.Tensor:
    return torch.cat([x.reshape(-1, x.shape[-1]) for x in logits], 0)


def compare(ref: dict, run: dict) -> dict:
    """Gate metrics of `run` against `ref` (both logits files of one split, same tags)."""
    if ref["tags"] != run["tags"]:
        raise ValueError("the two runs cover different trials")
    if not len(ref["tags"]) == len(ref["logits"]) == len(run["logits"]):
        raise ValueError("a logits file does not hold one entry per trial")
    return gate.aggregate([gate.trial_metrics(r, x) for r, x in zip(ref["logits"], run["logits"])])


def per_report(run: dict, trials: list) -> dict:
    """Aggregate greedy-CTC PER of a run's logits against the labels of `trials` (same order)."""
    if run["tags"] != [t.tag for t in trials]:
        raise ValueError("logits and trials differ")
    dec = [ctc.greedy(x.numpy()) for x in run["logits"]]
    return ctc.per(dec, [t.phonemes for t in trials])


def trials_for(data_root: Path, split: str, limit_per_session: int | None = None) -> list:
    return data.load_split(Path(data_root), split, limit_per_session=limit_per_session)
