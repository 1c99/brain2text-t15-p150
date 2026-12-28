"""End-to-end host test of the M1/M3 scripts on a tiny synthetic dataset and checkpoint (smoke mode, no card): the
device run is stood in by a copy of the bf16 reference."""

import io
import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest
import torch

h5py = pytest.importorskip("h5py")

from tt_brain2text import arch, weights

CODE = Path(__file__).resolve().parents[2]


def make_data(root: Path, sessions, split, n, labels, seed):
    rng = np.random.default_rng(seed)
    for s in sessions:
        (root / s).mkdir(parents=True, exist_ok=True)
        with h5py.File(root / s / f"data_{split}.hdf5", "w") as f:
            for i in range(n):
                g = f.create_group(f"trial_{i:04d}")
                t = int(rng.integers(40, 90))
                g.create_dataset("input_features", data=rng.standard_normal((t, 512)).astype(np.float32))
                g.attrs["n_time_steps"] = t
                g.attrs["session"] = s
                g.attrs["block_num"] = 1
                g.attrs["trial_num"] = i
                if labels:
                    ph = rng.integers(1, 41, size=6)
                    pad = np.zeros(500, dtype=np.int32)
                    pad[:6] = ph
                    g.create_dataset("seq_class_ids", data=pad)
                    g.attrs["seq_len"] = 6


def make_ckpt(path: Path):
    buf = io.BytesIO()
    torch.save({"model_state_dict": {"_orig_mod." + k: v for k, v in weights.synthetic_state_dict(1).items()}}, buf)
    args = "dataset:\n  sessions:\n" + "".join(f"  - {s}\n" for s in arch.SESSIONS) + "  other: 1\n"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("t15_pretrained_rnn_baseline/checkpoint/best_checkpoint", buf.getvalue())
        z.writestr("t15_pretrained_rnn_baseline/checkpoint/args.yaml", args)


def run(*a):
    p = subprocess.run([sys.executable, "-I", *map(str, a)], capture_output=True, text=True)
    assert p.returncode == 0, p.stderr[-3000:]
    return p.stdout


def test_smoke_pipeline(tmp_path):
    repo = tmp_path / "repo"
    shutil.copytree(CODE, repo / "code", ignore=shutil.ignore_patterns("__pycache__"))
    data = tmp_path / "data"
    sessions = arch.SESSIONS[1:3]
    make_data(data, sessions, "val", 3, True, 0)
    make_data(data, sessions, "test", 3, False, 1)
    ck = tmp_path / "ckpt.zip"
    make_ckpt(ck)
    assert weights.checkpoint_sessions(ck) == arch.SESSIONS
    scripts = repo / "code/scripts"
    for split in ("val", "test"):
        run(scripts / "refs.py", repo / "code", "--ckpt", ck, "--data", data, "--split", split, "--smoke")
        shutil.copy(repo / f"eval/smoke/ref_bf16_{split}.pt", repo / f"eval/smoke/device_accurate_{split}.pt")
    out = json.loads(run(scripts / "m1_per.py", repo / "code", "--data", data, "--logits",
                         repo / "eval/smoke/ref_fp32_val.pt"))
    assert out["trials"] == 6 and out["phonemes"] == 36 and out["full_val_split"]
    txt = run(scripts / "m3_gate.py", repo / "code", "--data", data, "--smoke")
    res = json.loads(txt[: txt.rindex("VERDICT")])
    # no manifest in smoke mode: the references are missing, so the gate is INCONCLUSIVE, never PASS
    assert res["test"]["gate"]["verdict"] == "INCONCLUSIVE"
    assert res["test"]["trials"] == 6 and res["val"]["per"]["fp32"]["trials"] == 6
    assert res["test"]["bf16_vs_fp32"] == res["test"]["device_vs_fp32"]


def test_quickstart_example(tmp_path):
    sessions = arch.SESSIONS[1:3]
    make_data(tmp_path / "data", sessions, "val", 2, True, 0)
    make_ckpt(tmp_path / "ckpt.zip")
    p = subprocess.run(
        [sys.executable, str(CODE.parent / "examples/quickstart.py"), "--ckpt", str(tmp_path / "ckpt.zip"), "--data",
         str(tmp_path / "data")], capture_output=True, text=True, env={**os.environ, "PYTHONPATH": str(CODE)})
    assert p.returncode == 0, p.stderr[-3000:]
    lines = p.stdout.splitlines()
    assert lines[0] == f"trial   {sessions[0]}/trial_0000"
    assert lines[1].startswith("true    ") and lines[2].startswith("decoded ")
