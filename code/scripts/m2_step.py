"""M2: the streaming GRU step on the p150a, stage by stage against the host mirror (fp32), then the traced step over
a whole trial, with per-step timing.

    python -I code/scripts/m2_step.py <repo>/code --weights synthetic|<checkpoint.zip> --out <dir> [--steps 120]

`--weights synthetic` uses `weights.synthetic_state_dict(0)` and random features: it tests the device path and
measures its speed; it says nothing about accuracy on the real model. Per stage it records PCC, NRMSE and max |err|
of the device against the fp32 mirror at step 0 and after the last step (the carried states); then eager vs traced
logits over the trial, and the traced per-step time.
"""

import argparse
import json
import sys
import time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("code")
ap.add_argument("--weights", default="synthetic")
ap.add_argument("--day", type=int, default=0)
ap.add_argument("--steps", type=int, default=120)
ap.add_argument("--out", required=True)
args = ap.parse_args()
sys.path.insert(0, args.code)

import numpy as np  # noqa: E402
import torch  # noqa: E402
import ttnn  # noqa: E402

from tt_brain2text import arch, mirror, preprocess, reference, weights  # noqa: E402
from tt_brain2text._vendor.tt_med_common.device import open_p150  # noqa: E402
from tt_brain2text._vendor.tt_med_common.metrics import stage_metrics  # noqa: E402
from tt_brain2text.tt.decoder import DeviceDecoder  # noqa: E402

TRACE_REGION = 64 << 20
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
torch.manual_seed(0)
sd = weights.synthetic_state_dict(0) if args.weights == "synthetic" else weights.load_checkpoint(Path(args.weights))
lay = weights.layout(sd, args.day)
n_bins = (args.steps - 1) * arch.STRIDE + arch.PATCH + preprocess.TAPS - 1
feats = torch.randn(n_bins, arch.NEURAL_DIM)
sm = preprocess.smooth(feats)
assert arch.n_steps(n_bins, preprocess.TAPS) == args.steps

ref = reference.run_trial(reference.build(sd), feats, args.day)  # torch.nn.GRU fp32
mi = mirror.MirrorStream(lay)
mir = mi.run(sm)
import datetime  # noqa: E402
import os  # noqa: E402
import subprocess  # noqa: E402

repo = Path(args.code).resolve().parent
commit = subprocess.run(["git", "-C", str(repo), "rev-parse", "--short=7", "HEAD"], capture_output=True,
                        text=True).stdout.strip()
dirty = bool(subprocess.run(["git", "-C", str(repo), "status", "--porcelain", "--", "code"], capture_output=True,
                            text=True).stdout.strip())
tt_home = os.environ.get("TT_METAL_HOME", "")
tt_commit = subprocess.run(["git", "-C", tt_home, "rev-parse", "--short=8", "HEAD"], capture_output=True,
                           text=True).stdout.strip() if tt_home else ""
res = {"date": datetime.datetime.now().astimezone().isoformat(timespec="seconds"), "commit": commit,
       "code_dirty": dirty, "tt_metal": tt_commit, "weights": Path(args.weights).name, "day": args.day, "steps": args.steps,
       "bins": n_bins,
       "mirror_vs_torch_gru": stage_metrics(ref, mir)}

host = lambda t, shape: ttnn.to_torch(t).float().reshape(-1)[: int(np.prod(shape))].reshape(shape)
with open_p150(trace_region_size=TRACE_REGION) as dev:
    dd = DeviceDecoder(dev, lay)
    try:
        # stage by stage at step 0 and at the last step (eager), states carried
        mi.reset()
        dd.reset()
        stage_rows = {}
        for k in range(args.steps):
            want, got = {}, {}
            bins = preprocess.patch_bins(sm, k)
            lw = mi.step(bins, want)
            lg = dd.step_eager(bins, got)
            if k in (0, args.steps - 1):
                rows = {"day": stage_metrics(want["day"], host(got["day"], (arch.PATCH, arch.NEURAL_DIM)))}
                for l in range(arch.LAYERS):
                    rows[f"h{l}"] = stage_metrics(want[f"h{l}"], host(got[f"h{l}"], (1, arch.UNITS)))
                rows["logits"] = stage_metrics(lw, lg)
                stage_rows[f"step{k}"] = rows
            for t in got.values():
                ttnn.deallocate(t)
        res["stages_eager"] = stage_rows
        t0 = time.perf_counter()
        eager = dd.run(sm, traced=False)
        res["eager_trial_s"] = time.perf_counter() - t0
        dd.capture()
        traced = dd.run(sm, traced=True)
        res["eager_vs_mirror"] = stage_metrics(mir, eager)
        res["traced_vs_mirror"] = stage_metrics(mir, traced)
        res["traced_vs_torch_gru"] = stage_metrics(ref, traced)
        res["traced_equals_eager"] = bool(torch.equal(traced, eager))
        # per-step timing of the traced step, 3 trials
        times = []
        for _ in range(3):
            dd.reset()
            for k in range(args.steps):
                bins = preprocess.patch_bins(sm, k)
                t0 = time.perf_counter()
                dd.step(bins)
                times.append(time.perf_counter() - t0)
        ms = np.array(times) * 1e3
        res["traced_step_ms"] = {"median": float(np.median(ms)), "p99": float(np.percentile(ms, 99)),
                                 "min": float(ms.min()), "max": float(ms.max()), "n": int(ms.size)}
        res["real_time"] = {"step_budget_ms": arch.STEP_MS, "bin_ms": arch.BIN_MS,
                            "median_fraction_of_step": float(np.median(ms)) / arch.STEP_MS}
    finally:
        dd.release()

# CPU fp32 per-step time of the mirror on this host, for context
mi.reset()
t0 = time.perf_counter()
for k in range(args.steps):
    mi.step(preprocess.patch_bins(sm, k))
res["cpu_mirror_fp32_step_ms"] = (time.perf_counter() - t0) / args.steps * 1e3
res["torch_threads"] = torch.get_num_threads()
(out / "m2_step.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
