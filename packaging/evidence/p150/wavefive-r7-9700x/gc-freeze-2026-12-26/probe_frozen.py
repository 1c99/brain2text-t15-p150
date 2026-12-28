"""One run of the fixed checkout: what would a full (gen-2) GC pass cost at the END of the test split, while the setup
objects are still frozen? The pass is forced after the last step and before release(), so no step time includes it.
(ab_gc.py's `forced_full_pass_after_run_ms` runs after release() has unfrozen everything and does not answer this.)

    python -I probe_frozen.py <checkout>/code <out dir> <device_eval args...>
"""
import gc
import json
import runpy
import sys
import time
from pathlib import Path

code, out, *rest = sys.argv[1:]
sys.path.insert(0, code)

from tt_brain2text.tt.decoder import DeviceDecoder  # noqa: E402

result = {}
release = DeviceDecoder.release


def probed_release(self):
    result.update(freeze_count=gc.get_freeze_count(), unfrozen_tracked_objects=len(gc.get_objects()))
    passes = []
    for _ in range(3):
        t0 = time.perf_counter()
        gc.collect()
        passes.append(round((time.perf_counter() - t0) * 1e3, 3))
    result["full_pass_ms_frozen"] = passes
    release(self)


DeviceDecoder.release = probed_release
script = str(Path(code) / "scripts" / "device_eval.py")
sys.argv = [script, code, *rest, "--smoke"]
g = runpy.run_path(script, run_name="__main__")
result.update(commit=g["commit"], steps=len(g["step_ms"]), date=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
(Path(out) / "probe_frozen.json").write_text(json.dumps(result) + "\n")
print("SUMMARY", json.dumps(result))
