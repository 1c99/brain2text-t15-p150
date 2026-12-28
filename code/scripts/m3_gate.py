"""M3: the frozen gate of docs/GATES.md on the test split, and the reported (not gated) val metrics and PER.

    python -I code/scripts/m3_gate.py <repo>/code --data <hdf5_data_final> [--profile accurate]

Reads eval/cache/{ref_fp32,ref_bf16,device_<profile>}_{test,val}.pt and the reference manifest; writes
packaging/evidence/p150/wavefive-r7-9700x/m3/m3_gate_<profile>.json. Val files that do not exist are reported as
missing; the gate needs only the test split.
"""

import argparse
import json
import sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("code")
ap.add_argument("--data", required=True)
ap.add_argument("--profile", default="accurate")
ap.add_argument("--smoke", action="store_true")
args = ap.parse_args()
sys.path.insert(0, args.code)

from tt_brain2text import evalrun, gate  # noqa: E402
from tt_brain2text._vendor.tt_med_common import refmanifest  # noqa: E402

repo = Path(args.code).resolve().parent
cache = repo / ("eval/smoke" if args.smoke else "eval/cache")
ev = repo / ("eval/smoke" if args.smoke else "packaging/evidence/p150/wavefive-r7-9700x/m3")
man_path = repo / "packaging/evidence/p150/wavefive-r7-9700x/refs/reference_manifest.v2.json"
man = json.loads(man_path.read_text()) if man_path.exists() else {"entries": [], "host": {}}
f = lambda name, split: cache / f"{name}_{split}.pt"
res = {"profile": args.profile, "gate_split": gate.GATE_SPLIT}

split = gate.GATE_SPLIT
r32, r16, dv = (evalrun.load(f(n, split)) for n in ("ref_fp32", "ref_bf16", f"device_{args.profile}"))
m16, mdv = evalrun.compare(r32, r16), evalrun.compare(r32, dv)
ref32 = refmanifest.ref_for(man, repo, role="fp32", sample="all", split=split)
ref16 = refmanifest.ref_for(man, repo, role="bf16", sample="all", split=split)
res["test"] = {"trials": len(r32["tags"]), "bf16_vs_fp32": m16, "device_vs_fp32": mdv,
               "gate": gate.verdict(mdv, m16, ref32, ref16, args.profile), "device_meta": dv["meta"]}

trials = None
if all(f(n, "val").exists() for n in ("ref_fp32", "ref_bf16", f"device_{args.profile}")):
    v32, v16, vdv = (evalrun.load(f(n, "val")) for n in ("ref_fp32", "ref_bf16", f"device_{args.profile}"))
    trials = evalrun.trials_for(Path(args.data), "val")
    res["val"] = {"trials": len(v32["tags"]), "bf16_vs_fp32": evalrun.compare(v32, v16),
                  "device_vs_fp32": evalrun.compare(v32, vdv),
                  "per": {k: evalrun.per_report(x, trials) for k, x in (("fp32", v32), ("bf16", v16),
                                                                       ("device", vdv))}}
else:
    res["val"] = "missing"
ev.mkdir(parents=True, exist_ok=True)
(ev / f"m3_gate_{args.profile}.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
print("VERDICT", res["test"]["gate"]["verdict"])
