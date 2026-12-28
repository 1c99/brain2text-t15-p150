"""Device logits of one split (GATES.md section 2, run `device`): the traced streaming step, every trial from h0.

    python -I code/scripts/device_eval.py <repo>/code --ckpt <zip> --data <hdf5_data_final> --split test

The trace is captured once, on a warm-up patch of zeros after one eager step; each session's day layer is then copied
into the same device buffers (`set_day`), and every trial is replayed from the one trace. Writes
eval/cache/device_<profile>_<split>.pt and packaging/evidence/.../m3/device_<profile>_<split>.json (timing).
"""

import argparse
import datetime
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("code")
ap.add_argument("--ckpt", required=True)
ap.add_argument("--data", required=True)
ap.add_argument("--split", required=True, choices=["val", "test"])
ap.add_argument("--profile", default="accurate")
ap.add_argument("--limit-per-session", type=int)
ap.add_argument("--smoke", action="store_true")
args = ap.parse_args()
sys.path.insert(0, args.code)

import numpy as np  # noqa: E402
import torch  # noqa: E402

from tt_brain2text import arch, evalrun, preprocess, weights  # noqa: E402
from tt_brain2text._vendor.tt_med_common.device import open_p150  # noqa: E402
from tt_brain2text.tt.decoder import DeviceDecoder  # noqa: E402

repo = Path(args.code).resolve().parent
git = lambda *a: subprocess.run(["git", "-C", *a], capture_output=True, text=True).stdout.strip()
commit = git(str(repo), "rev-parse", "--short=7", "HEAD")
if git(str(repo), "status", "--porcelain", "--", "code") and not args.smoke:
    sys.exit("code/ has uncommitted changes")
if args.limit_per_session and not args.smoke:
    sys.exit("--limit-per-session is for --smoke runs only")
sessions = weights.checkpoint_sessions(Path(args.ckpt))
if sessions is not None and sessions != arch.SESSIONS:
    sys.exit("the checkpoint's session list differs from arch.SESSIONS")
sd = weights.load_checkpoint(Path(args.ckpt))
trials = evalrun.trials_for(Path(args.data), args.split, args.limit_per_session)
print(f"{len(trials)} {args.split} trials", flush=True)

logits, step_ms, trial_s = [None] * len(trials), [], []
by_day = {}
for i, t in enumerate(trials):
    by_day.setdefault(t.day, []).append(i)
with open_p150(trace_region_size=64 << 20) as dev:
    first = next(iter(by_day))
    dd = DeviceDecoder(dev, weights.layout(sd, first), args.profile)
    try:
        dd.step_eager(torch.zeros(arch.PATCH, arch.NEURAL_DIM))  # compile every program
        dd.capture()
        for day, idx in by_day.items():
            lay = weights.layout(sd, day)
            dd.set_day(lay["day_w"], lay["day_b"])
            for i in idx:
                sm = preprocess.smooth(torch.from_numpy(trials[i].features))
                n = arch.n_steps(trials[i].features.shape[0], preprocess.TAPS)
                dd.reset()
                rows = []
                t0 = time.perf_counter()
                for k in range(n):
                    s0 = time.perf_counter()
                    rows.append(dd.step(preprocess.patch_bins(sm, k)))
                    step_ms.append((time.perf_counter() - s0) * 1e3)
                trial_s.append(time.perf_counter() - t0)
                logits[i] = torch.cat(rows, 0) if rows else torch.zeros(0, arch.CLASSES)
            print(f"day {day}: {len(idx)} trials", flush=True)
    finally:
        dd.release()

ms = np.array(step_ms)
tt_home = os.environ.get("TT_METAL_HOME", "")
meta = {"date": datetime.datetime.now().astimezone().isoformat(timespec="seconds"), "commit": commit,
        "tt_metal": git(tt_home, "rev-parse", "--short=8", "HEAD") if tt_home else "", "profile": args.profile,
        "split": args.split, "trials": len(trials), "steps": int(ms.size),
        "step_ms": {"median": float(np.median(ms)), "p99": float(np.percentile(ms, 99)), "max": float(ms.max()),
                    "mean": float(ms.mean())},
        "step_budget_ms": arch.STEP_MS, "bin_ms": arch.BIN_MS,
        "trial_s_median": float(np.median(trial_s))}
sub = "eval/smoke" if args.smoke else "eval/cache"
evalrun.save(repo / sub / f"device_{args.profile}_{args.split}.pt", trials, logits, meta)
ev = repo / ("eval/smoke" if args.smoke else "packaging/evidence/p150/wavefive-r7-9700x/m3")
ev.mkdir(parents=True, exist_ok=True)
(ev / f"device_{args.profile}_{args.split}.json").write_text(json.dumps(meta, indent=1))
print(json.dumps(meta, indent=1))
