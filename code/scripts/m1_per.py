"""M1: the fp32 CPU reference's aggregate greedy PER on the val split against the README's 10.1 % (GATES.md
section 5: REPRODUCED iff within 10.1 +- 1.0 points on the full val split).

    python -I code/scripts/m1_per.py <repo>/code --data <hdf5_data_final> [--logits eval/cache/ref_fp32_val.pt]
"""

import argparse
import json
import sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("code")
ap.add_argument("--data", required=True)
ap.add_argument("--logits")
ap.add_argument("--out")
args = ap.parse_args()
sys.path.insert(0, args.code)

from tt_brain2text import ctc, evalrun  # noqa: E402

TARGET, TOL = 0.101, 0.010
repo = Path(args.code).resolve().parent
lp = Path(args.logits) if args.logits else repo / "eval/cache/ref_fp32_val.pt"
run = evalrun.load(lp)
tags = set(run["tags"])
trials = [t for t in evalrun.trials_for(Path(args.data), "val") if t.tag in tags]
full = len(trials) == len(evalrun.trials_for(Path(args.data), "val"))
r = evalrun.per_report(run, trials)
res = {"logits": lp.name, "meta": run["meta"], "full_val_split": full, **r, "target": TARGET, "tolerance": TOL,
       "verdict": ("REPRODUCED" if abs(r["per"] - TARGET) <= TOL else "NOT REPRODUCED") if full
       else "SUBSET (not the M1 result)",
       "examples": [{"tag": t.tag, "true": ctc.symbols(t.phonemes), "decoded": ctc.symbols(ctc.greedy(x.numpy()))}
                    for t, x in list(zip(trials, run["logits"]))[:5]]}
if args.out:
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
