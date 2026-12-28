"""Reader of the T15 copy-task HDF5 files (hdf5_data_final/<session>/data_<split>.hdf5): one group per trial with
`input_features` (T, 512) float32, attrs `n_time_steps`, `session`, `block_num`, `trial_num`, and on train/val
`seq_class_ids` (padded) with attr `seq_len`. The test split has no labels.

Run scripts that read the downloaded files with `python -I`, so nothing from the data folder can be imported.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .arch import SESSIONS

SPLITS = ("train", "val", "test")


@dataclass
class Trial:
    session: str
    day: int
    key: str
    block: int
    trial: int
    features: np.ndarray  # (T, 512) float32
    phonemes: list[int] | None  # true class ids, None on the test split

    @property
    def tag(self) -> str:
        return f"{self.session}/{self.key}"


def split_file(root: Path, session: str, split: str) -> Path:
    return Path(root) / session / f"data_{split}.hdf5"


def load_split(root: Path, split: str, sessions=SESSIONS, limit_per_session: int | None = None) -> list[Trial]:
    """Every trial of `split` in session order, trials in the file's key order (sorted by name)."""
    import h5py

    if split not in SPLITS:
        raise ValueError(split)
    out = []
    for session in sessions:
        f = split_file(root, session, split)
        if not f.exists():
            continue
        with h5py.File(f, "r") as h:
            keys = sorted(h.keys())[:limit_per_session]
            for k in keys:
                g = h[k]
                x = np.asarray(g["input_features"][:], dtype=np.float32)
                n = int(g.attrs["n_time_steps"])
                if x.shape != (n, 512):
                    raise ValueError(f"{f}:{k}: features {x.shape}, n_time_steps {n}")
                ph = None
                if "seq_class_ids" in g:
                    ph = [int(v) for v in g["seq_class_ids"][: int(g.attrs["seq_len"])]]
                out.append(Trial(session, SESSIONS.index(session), k, int(g.attrs["block_num"]),
                                 int(g.attrs["trial_num"]), x, ph))
    return out
