"""Greedy CTC decoding and the phoneme error rate.

Greedy decode: argmax class per step, merge repeats, drop the blank (0). PER of a set of trials = the summed
Levenshtein distance between decoded and true phoneme ids over the summed true lengths (the aggregate PER the
Brain-to-Text '25 baseline reports).
"""

from __future__ import annotations

import numpy as np

from .arch import BLANK, PHONEMES


def greedy(logits) -> list[int]:
    ids = np.asarray(logits).argmax(-1).tolist()
    out, prev = [], None
    for i in ids:
        if i != prev and i != BLANK:
            out.append(int(i))
        prev = i
    return out


def edit_distance(a, b) -> int:
    a, b = list(a), list(b)
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, y in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y))
        prev = cur
    return prev[-1]


def per(decoded: list[list[int]], truth: list[list[int]]) -> dict:
    if len(decoded) != len(truth):
        raise ValueError("decoded and truth differ in length")
    errs = sum(edit_distance(d, t) for d, t in zip(decoded, truth))
    n = sum(len(t) for t in truth)
    return {"per": errs / n if n else float("nan"), "edits": errs, "phonemes": n, "trials": len(truth)}


def symbols(ids) -> str:
    return " ".join(PHONEMES[i] for i in ids)
