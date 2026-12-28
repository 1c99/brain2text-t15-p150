"""Run one checkout's unchanged code/scripts/device_eval.py (--smoke, full split), then report step-time percentiles,
the GC passes between trace capture and release, and whether the logits equal the recorded ones bit for bit.

    python -I ab_gc.py <checkout>/code <name> <recorded .pt> <out dir> <device_eval args...>

Only DeviceDecoder.capture and .release are wrapped (to mark the window). The step loop and step() are untouched.
"""
import gc
import json
import runpy
import sys
import time
from pathlib import Path

code, name, recorded, out, *rest = sys.argv[1:]
sys.path.insert(0, code)
import numpy as np  # noqa: E402
import torch  # noqa: E402

from tt_brain2text.tt.decoder import DeviceDecoder  # noqa: E402

passes, marks, begun = [], {}, [0.0]
capture, release = DeviceDecoder.capture, DeviceDecoder.release


def on_gc(phase, info):
    if phase == "start":
        begun[0] = time.perf_counter()
    else:
        passes.append((info["generation"], (time.perf_counter() - begun[0]) * 1e3))


def snapshot():
    return {"collections": [s["collections"] for s in gc.get_stats()], "count": list(gc.get_count()),
            "freeze_count": gc.get_freeze_count()}


def marked_capture(self):
    capture(self)
    marks["after_capture"] = snapshot()
    gc.callbacks.append(on_gc)


def marked_release(self):
    gc.callbacks.remove(on_gc)
    marks["after_loop"] = snapshot()
    release(self)


DeviceDecoder.capture, DeviceDecoder.release = marked_capture, marked_release
script = str(Path(code) / "scripts" / "device_eval.py")
sys.argv = [script, code, *rest, "--smoke"]
g = runpy.run_path(script, run_name="__main__")

split, profile = g["args"].split, g["args"].profile
new = torch.load(Path(code).parent / "eval/smoke" / f"device_{profile}_{split}.pt", weights_only=True)
ref = torch.load(recorded, weights_only=True)
equal = sum(a.shape == b.shape and torch.equal(a, b) for a, b in zip(new["logits"], ref["logits"]))
t0 = time.perf_counter()
gc.collect()
full_pass_after_ms = (time.perf_counter() - t0) * 1e3

ms = np.array(g["step_ms"])
summary = {
    "name": name, "commit": g["commit"], "date": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "steps": int(ms.size),
    "step_ms": {"median": round(float(np.median(ms)), 4), "p99": round(float(np.percentile(ms, 99)), 4),
                "p99.9": round(float(np.percentile(ms, 99.9)), 4), "max": round(float(ms.max()), 4)},
    "steps_over_5ms": np.nonzero(ms > 5)[0].tolist(),
    "gc": {**marks, "passes_in_window": {str(n): sum(p[0] == n for p in passes) for n in (0, 1, 2)},
           "longest_pass_ms": {str(n): round(max((p[1] for p in passes if p[0] == n), default=0), 3)
                               for n in (0, 1, 2)},
           "forced_full_pass_after_run_ms": round(full_pass_after_ms, 3)},
    "logits": {"trials": len(new["logits"]), "recorded_trials": len(ref["logits"]), "same_tags": new["tags"] == ref["tags"],
               "bit_identical_trials": int(equal)},
}
(Path(out) / f"{name}.json").write_text(json.dumps(summary) + "\n")
print("SUMMARY", json.dumps(summary))
