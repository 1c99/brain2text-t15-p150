"""CPU references of one split (GATES.md section 2): ref_fp32 and ref_bf16 logits of every trial, and their entries in
the v2 reference manifest.

    ATEN_CPU_CAPABILITY=avx2 MKL_CBWR=AVX2,STRICT ONEDNN_MAX_CPU_ISA=AVX2 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 \
    python -I code/scripts/refs.py <repo>/code --ckpt <zip> --data <hdf5_data_final> --split test [--roles fp32,bf16]

Writes eval/cache/ref_<role>_<split>.pt (git-ignored) and merges its entries into
packaging/evidence/p150/wavefive-r7-9700x/refs/reference_manifest.v2.json. Refuses to run outside the canonical
environment unless --smoke (then the files go to eval/smoke/ and no manifest is written).
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("code")
ap.add_argument("--ckpt", required=True)
ap.add_argument("--data", required=True)
ap.add_argument("--split", required=True, choices=["val", "test"])
ap.add_argument("--roles", default="fp32,bf16")
ap.add_argument("--limit-per-session", type=int)
ap.add_argument("--smoke", action="store_true")
args = ap.parse_args()
sys.path.insert(0, args.code)

import torch  # noqa: E402

from tt_brain2text import arch, evalrun, weights  # noqa: E402
from tt_brain2text._vendor.tt_med_common import refmanifest  # noqa: E402

repo = Path(args.code).resolve().parent
host = refmanifest.host_env()
if host["deviations"] and not args.smoke:
    sys.exit(f"not the canonical environment: {host['deviations']}")
if args.limit_per_session and not args.smoke:
    sys.exit("--limit-per-session is for --smoke runs only")
commit = subprocess.run(["git", "-C", str(repo), "rev-parse", "--short=7", "HEAD"], capture_output=True,
                        text=True).stdout.strip()
if subprocess.run(["git", "-C", str(repo), "status", "--porcelain", "--", "code"], capture_output=True,
                  text=True).stdout.strip() and not args.smoke:
    sys.exit("code/ has uncommitted changes")

sessions = weights.checkpoint_sessions(Path(args.ckpt))
if sessions is not None and sessions != arch.SESSIONS:
    sys.exit("the checkpoint's session list differs from arch.SESSIONS")
sd = weights.load_checkpoint(Path(args.ckpt))
trials = evalrun.trials_for(Path(args.data), args.split, args.limit_per_session)
print(f"{len(trials)} {args.split} trials", flush=True)
cache = repo / ("eval/smoke" if args.smoke else "eval/cache")
entries = []
for role in args.roles.split(","):
    dtype = {"fp32": torch.float32, "bf16": torch.bfloat16}[role]
    logits, secs = evalrun.cpu_logits(sd, trials, dtype)
    path = cache / f"ref_{role}_{args.split}.pt"
    meta = {"role": role, "split": args.split, "commit": commit, "seconds": secs, "trials": len(trials),
            "steps": sum(int(x.shape[0]) for x in logits), "torch_threads": torch.get_num_threads()}
    evalrun.save(path, trials, logits, meta)
    print(json.dumps(meta), flush=True)
    entries.append(refmanifest.entry(repo, path, role=role, sample="all", split=args.split,
                                     tensor=evalrun.concat(logits)))
if not args.smoke:
    man = repo / "packaging/evidence/p150/wavefive-r7-9700x/refs/reference_manifest.v2.json"
    old = json.loads(man.read_text())["entries"] if man.exists() else []
    keep = [e for e in old if (e["role"], e["split"]) not in {(n["role"], n["split"]) for n in entries}]
    doc = refmanifest.build("brain2text-t15-p150", commit, keep + entries, host)
    man.parent.mkdir(parents=True, exist_ok=True)
    man.write_text(json.dumps(doc, indent=1))
    print("manifest", man.relative_to(repo), "problems:", refmanifest.verify(doc, repo))
