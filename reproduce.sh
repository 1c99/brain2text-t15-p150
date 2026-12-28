#!/usr/bin/env bash
# reproduce.sh: rerun the published result chain of this repository on one p150a (docs/REPRODUCE.md).
#
#   ./reproduce.sh --ckpt <t15_pretrained_rnn_baseline.zip> --data-zip <t15_copyTask_neuralData.zip> [options]
#
# The steps never write a tracked file of this checkout. A real run makes a local scratch clone of its committed HEAD,
# <work>/clone (git clone --no-hardlinks, no network, no remote, marked as made by this script), runs every step there
# and ends with the rerun against the record. Steps, in this order:
#   inputs   both zips against the byte size and sha256 of Dryad's listing
#            (packaging/evidence/provenance/dryad_listing.json); stops on a missing or different file
#   clone    the scratch clone; a later call with the same --work reuses it only if this script made it at this commit
#   extract  data_val.hdf5 and data_test.hdf5 of every session, from the data zip into <work>/hdf5_data_final
#   refs     fp32 and bf16 CPU references of the val and test splits, in the canonical CPU environment
#   m1       phoneme error rate of the fp32 reference on the full val split
#   device   device logits and step times of the test and val splits on the p150a
#   gate     the frozen gate of docs/GATES.md on the test split, and the reported val metrics
# A step refuses to start if the clone already holds one of its output files, or if one is a link: use a fresh --work.
#
# Options:
#   --hdf5 DIR    an hdf5_data_final folder already extracted from the data zip, instead of the extract step; each of
#                 its val and test files must have the size the zip lists
#   --work DIR    the scratch folder: the default eval/repro of this checkout (git-ignored), or a folder outside every
#                 git work tree; no '..' in the value
#   --steps LIST  comma list out of refs,m1,device,gate (default: all four, in that order); inputs always runs
#   --dry-run     print every step and its exact command, and run only the cheap checks: the sizes of the inputs, the
#                 checkout, the work folder, the scratch clone, the data folder and the Python environment. Nothing is
#                 hashed, extracted, cloned or written.
#
# Environment: PYTHON (default python3) runs every step with -I. The device steps need ttnn (the tt-metal Python
# environment at 18b718f8) and TT_METAL_HOME; TT_DISPATCH_CORE_TYPE defaults to worker.
# Exit status: 0 done (or a dry run with no problem); 1 the gate is not PASS (or a dry run found a PROBLEM); 2 a STOP
# (in a dry run too) or a PROBLEM in a real run; 3 a step or another command failed (docs/REPRODUCE.md).
set -euo pipefail

REPO=$(cd -P "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
GUARD=$REPO/code/tt_brain2text/repro_guard.py
EV=packaging/evidence/p150/wavefive-r7-9700x/  # the recorded run's evidence folder, inside the clone
LISTING=$REPO/packaging/evidence/provenance/dryad_listing.json
PYTHON=${PYTHON:-python3}
CANON=(ATEN_CPU_CAPABILITY=avx2 MKL_CBWR=AVX2,STRICT ONEDNN_MAX_CPU_ISA=AVX2 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8)
CKPT='' DATA_ZIP='' HDF5='' WORK='' STEPS=refs,m1,device,gate DRY=0
export GIT_OPTIONAL_LOCKS=0  # git status here must not rewrite an index

usage() { sed -n '2,32s/^# \{0,1\}//p' "$0"; }
stop() { echo "STOP: $*" >&2; exit 2; }
abspath() { [[ $1 == /* ]] && printf '%s\n' "$1" || printf '%s/%s\n' "$PWD" "$1"; }
while (( $# )); do
  case $1 in
    --ckpt) (( $# > 1 )) && [[ -n $2 ]] || stop "--ckpt needs a path"; CKPT=$(abspath "$2"); shift 2 ;;
    --data-zip) (( $# > 1 )) && [[ -n $2 ]] || stop "--data-zip needs a path"; DATA_ZIP=$(abspath "$2"); shift 2 ;;
    --hdf5) (( $# > 1 )) && [[ -n $2 ]] || stop "--hdf5 needs a folder"; HDF5=$(abspath "$2"); shift 2 ;;
    --work)  # the raw value is checked before any normalisation: abspath would drop '..' before links are resolved,
      # and $(...) would strip a trailing newline, so a value with a newline is refused first
      (( $# > 1 )) && [[ -n $2 ]] || stop "--work needs a folder"
      [[ $2 != *$'\n'* ]] || stop "--work holds a newline: give the folder on one line"
      [[ /$2/ != */../* ]] || stop "--work $2 has a '..' component: give the folder without '..'"
      WORK=$(abspath "$2"); shift 2 ;;
    --steps) (( $# > 1 )) && [[ -n $2 ]] || stop "--steps needs a list"; STEPS=$2; shift 2 ;;
    --dry-run) DRY=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "STOP: unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done
want() { [[ ,$STEPS, == *,$1,* ]]; }
for s in ${STEPS//,/ }; do
  [[ $s == refs || $s == m1 || $s == device || $s == gate ]] || stop "--steps: unknown step '$s'"
done
WANTED=$(for s in refs m1 device gate; do if want "$s"; then printf '%s ' "$s"; fi; done)

PROBLEMS=0
problem() {  # in --dry-run, list every problem and go on; otherwise stop at the first one
  echo "PROBLEM: $*" >&2
  (( DRY )) || exit 2
  PROBLEMS=$((PROBLEMS + 1))
}
run() {  # print the exact command, then run it unless --dry-run; a failing command stops the script with status 3
  printf '  $'; printf ' %q' "$@"; printf '\n'
  (( DRY )) && return 0
  "$@" || { local rc=$?; echo "FAILED (status $rc): $*" >&2; exit 3; }
}
guard() { "$PYTHON" -I -B "$GUARD" "$@"; }  # code/tt_brain2text/repro_guard.py: the path checks

if (( DRY )); then echo "reproduce.sh --dry-run: nothing is hashed, extracted, cloned or written, and no step runs"; fi
echo "checkout: $REPO (no tracked file of it is written)"

# 1. Inputs: the sizes of the two Dryad zips (their sha256 comes after the cheap checks).
inputs() {  # <sizes|sha256>
  "$PYTHON" -I -B - "$LISTING" "$CKPT" "$DATA_ZIP" "$1" <<'PY'
import hashlib
import json
import os
import sys

listing, ckpt, data, mode = sys.argv[1:5]
files = {f["path"]: f for f in json.load(open(listing))["files"]}
wanted = [("--ckpt", ckpt, files["t15_pretrained_rnn_baseline.zip"]),
          ("--data-zip", data, files["t15_copyTask_neuralData.zip"])]
if mode == "sizes":
    bad = 0
    for opt, path, f in wanted:
        if not path or not os.path.isfile(path):
            print(f"  MISSING {f['path']} ({opt} {path or 'not given'}). Download it by hand from Dryad "
                  "doi:10.5061/dryad.dncjsxm85 (https://doi.org/10.5061/dryad.dncjsxm85): Dryad's own download did "
                  "not accept scripted clients, so this script does not fetch it.", file=sys.stderr)
            bad += 1
        elif os.path.getsize(path) != f["size"]:
            print(f"  WRONG SIZE {path}: {os.path.getsize(path):,} bytes; Dryad lists {f['size']:,} for {f['path']}",
                  file=sys.stderr)
            bad += 1
        else:
            print(f"  ok {f['path']}: {f['size']:,} bytes, as Dryad lists")
    sys.exit(1 if bad else 0)
for opt, path, f in wanted:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 24), b""):
            h.update(block)
    if h.hexdigest() != f["digest"]:
        print(f"  WRONG SHA256 {path}: {h.hexdigest()}; Dryad lists {f['digest']} for {f['path']}", file=sys.stderr)
        sys.exit(1)
    print(f"  ok {f['path']}: sha256 {f['digest']}, as Dryad lists")
PY
}
echo "step inputs: both zips against Dryad's listing (sizes now, sha256 after the other checks)"
inputs sizes || problem "inputs (see above)"

# 2. The checkout, the work folder and the scratch clone, compared by identity on resolved paths (repro_guard.py).
SHA=''
if ! git -C "$REPO" rev-parse --is-inside-work-tree > /dev/null 2>&1; then
  problem "$REPO is not a git clone: the scripts record its commit (git clone the repository)"
else
  SHA=$(git -C "$REPO" rev-parse HEAD)
  if [[ -n $(git -C "$REPO" status --porcelain -- code) ]]; then
    problem "code/ has uncommitted changes; the rerun runs the committed HEAD in a scratch clone, so commit them first"
  else
    echo "commit: ${SHA:0:7}, code/ clean"
  fi
fi
WORK=$(guard real "${WORK:-$REPO/eval/repro}") || stop "cannot run $PYTHON"
CLONE=$WORK/clone
CODE=$CLONE/code  # the steps run the clone's code, so they write only inside the clone
DATA=$WORK/hdf5_data_final
WORK_OK=0 CLONE_STATE=''
if guard work "$WORK" "$REPO"; then WORK_OK=1; else problem "the work folder is refused (see above)"; fi
if (( WORK_OK )) && [[ -n $SHA ]]; then
  if CLONE_STATE=$(guard clone "$CLONE" "$REPO" "$SHA"); then
    if [[ $CLONE_STATE == reused ]]; then echo "clone: $CLONE, made by this script at ${SHA:0:7}, reused"
    else echo "clone: $CLONE, made at ${SHA:0:7} after the checks"; fi
    # shellcheck disable=SC2086  # WANTED is a list of step names
    guard outputs "$CLONE" "$EV" $WANTED > /dev/null || problem "an output file of a step is refused (see above)"
  else
    problem "the scratch clone is refused (see above)"
  fi
fi
need() {  # <step> <files...>: the files, relative to the clone, that a step reads from an earlier call
  local f; for f in "${@:2}"; do
    [[ -f $CLONE/$f ]] || problem "step $1 needs $f in the clone, which an earlier step writes: run it first (--steps)"
  done
}
want m1 && ! want refs && need m1 eval/cache/ref_fp32_val.pt
want gate && ! want refs \
  && need gate eval/cache/ref_fp32_test.pt eval/cache/ref_bf16_test.pt "${EV}refs/reference_manifest.v2.json"
want gate && ! want device && need gate eval/cache/device_accurate_test.pt

# 3. The data folder: --hdf5, or the extract step's own folder (absent, or complete from an earlier call).
DATA_STATE=''
if [[ -n $HDF5 ]]; then
  echo "step inputs: --hdf5 folder against the data zip"
  if [[ ! -f $DATA_ZIP ]]; then problem "--hdf5 needs the data zip to check against"
  else guard data "$HDF5" "$DATA_ZIP" given || problem "--hdf5 $HDF5 (see above)"; fi
elif (( WORK_OK )); then
  DATA_STATE=$(guard data "$DATA" "$DATA_ZIP" extracted) || problem "the data folder is refused (see above)"
fi

# 4. The Python environment.
echo "python: $(command -v "$PYTHON" || echo "$PYTHON (not found)")"
if want refs; then
  env "${CANON[@]}" "$PYTHON" -I -B - "$REPO/code" <<'PY' || problem "refs.py would refuse this Python environment"
import sys

sys.path.insert(0, sys.argv[1])
try:
    import h5py  # noqa: F401
    from tt_brain2text._vendor.tt_med_common import refmanifest
except ImportError as e:
    sys.exit(f"  cannot import {e.name}")
host = refmanifest.host_env()
print(f"  torch {host['torch']}, numpy {host['numpy']}, python {host['python']}, ATen {host['aten_cpu_capability']}")
if host["deviations"]:
    sys.exit(f"  not the canonical CPU environment: {host['deviations']}")
print("  canonical CPU environment: ok")
PY
fi
if want device; then
  "$PYTHON" -I -B -c 'import importlib.util, sys; sys.exit(importlib.util.find_spec("ttnn") is None)' \
    || problem "ttnn is not importable with $PYTHON: use the tt-metal Python environment at 18b718f8"
  [[ -n ${TT_METAL_HOME:-} ]] || problem "TT_METAL_HOME is not set (device_eval.py records the tt-metal commit from it)"
fi

# 5. The sha256 of both zips (a real run only: it reads about 11.5 GB).
if (( DRY )); then
  echo "step inputs: sha256 of both zips (not read in --dry-run)"
else
  echo "step inputs: sha256 of both zips"
  inputs sha256 || problem "inputs (see above)"
fi

# 6. The first writes, all inside --work: the scratch clone and the extracted data.
if [[ $CLONE_STATE != reused ]]; then
  echo "step clone: $CLONE at ${SHA:0:7}"
  run mkdir -p "$WORK"
  run git clone -q --no-hardlinks --no-checkout "$REPO" "$CLONE"
  run git -C "$CLONE" checkout -q --detach "$SHA"
  run git -C "$CLONE" remote remove origin
  run git -C "$CLONE" config --local reproduce.scratch "$SHA"  # the mark a later call needs to reuse this clone
fi
if [[ -z $HDF5 ]]; then
  HDF5=$DATA
  echo "step extract: data_val.hdf5 and data_test.hdf5 of every session into $HDF5"
  if [[ $DATA_STATE == reused ]]; then
    echo "  reused: an earlier call extracted it, and every file has the zip's size"
  else
    run "$PYTHON" -I -B "$GUARD" extract "$DATA_ZIP" "$WORK"
    if (( ! DRY )); then
      [[ $(guard data "$HDF5" "$DATA_ZIP" extracted) == reused ]] \
        || problem "the extracted folder does not match the zip"
    fi
  fi
fi

# 7. The chain, in the clone. Right before each step the clone and that step's output files are checked again.
# The recorded run (m3/m1m3_run.sh) ran the same commands from a neutral working directory.
precheck() {  # <step>
  (( DRY )) && return 0
  [[ $(guard clone "$CLONE" "$REPO" "$SHA") == reused ]] || problem "step $1: the scratch clone is refused (see above)"
  guard outputs "$CLONE" "$EV" "$1" > /dev/null || problem "step $1: an output file is refused (see above)"
}
if (( ! DRY )); then cd "$WORK"; fi
if want refs; then
  echo "step refs: fp32 and bf16 CPU references, val then test, canonical CPU environment"
  precheck refs
  for split in val test; do
    run env "${CANON[@]}" "$PYTHON" -I "$CODE/scripts/refs.py" "$CODE" --ckpt "$CKPT" --data "$HDF5" --split "$split"
  done
fi
if want m1; then
  echo "step m1: phoneme error rate of the fp32 reference, full val split"
  precheck m1
  run "$PYTHON" -I "$CODE/scripts/m1_per.py" "$CODE" --data "$HDF5" --out "$CLONE/${EV}m1/m1_per.json"
fi
if want device; then
  echo "step device: device logits and step times on the p150a, test then val"
  precheck device
  for split in test val; do
    run env OMP_NUM_THREADS=8 TT_DISPATCH_CORE_TYPE="${TT_DISPATCH_CORE_TYPE:-worker}" \
      "$PYTHON" -I "$CODE/scripts/device_eval.py" "$CODE" --ckpt "$CKPT" --data "$HDF5" --split "$split"
  done
fi
if want gate; then
  echo "step gate: docs/GATES.md on the test split, val metrics reported"
  if ! want refs && ! want device; then
    echo "  (re-scores the references and device logits an earlier call left in $CLONE/eval/cache)"
  fi
  precheck gate
  run "$PYTHON" -I "$CODE/scripts/m3_gate.py" "$CODE" --data "$HDF5"
fi

if (( DRY )); then
  if (( PROBLEMS )); then echo "dry run: $PROBLEMS problem(s) listed above"; exit 1; fi
  echo "dry run: no problem found"
  exit 0
fi

# 7. The rerun against the record: the clone's committed evidence (HEAD) against what the steps wrote.
echo "== rerun (in $CLONE) against the record (its HEAD, ${SHA:0:7}); no tracked file of $REPO was written"
git -C "$CLONE" status --short -- packaging/evidence
"$PYTHON" -I -B - "$CLONE" "$EV" <<'PY'
import json
import subprocess
import sys
from pathlib import Path

clone, ev = Path(sys.argv[1]), sys.argv[2]


def record(rel):
    r = subprocess.run(["git", "-C", str(clone), "show", f"HEAD:{rel}"], capture_output=True, text=True)
    return json.loads(r.stdout) if r.returncode == 0 else None


def rerun(rel):
    p = clone / rel
    return json.loads(p.read_text()) if p.exists() else None


def show(label, rec, new):
    print(f"  {label:<44} record {rec!s:<24} rerun {new}")


m1 = ev + "m1/m1_per.json"
if (new := rerun(m1)) is not None and new != (rec := record(m1)):
    for k in ("per", "verdict", "trials"):
        show(f"m1 {k}", (rec or {}).get(k), new.get(k))
for split in ("test", "val"):
    p = ev + f"m3/device_accurate_{split}.json"
    if (new := rerun(p)) is not None and new != (rec := record(p)):
        show(f"device {split} commit", (rec or {}).get("commit"), new.get("commit"))
        for k in ("median", "p99", "max"):
            show(f"device {split} step ms {k}", (rec or {}).get("step_ms", {}).get(k), new["step_ms"][k])
g = ev + "m3/m3_gate_accurate.json"
if (new := rerun(g)) is not None and new != (rec := record(g)):
    old_rows = {r["key"]: r for r in (rec or {}).get("test", {}).get("gate", {}).get("rows", [])}
    show("gate verdict", (rec or {}).get("test", {}).get("gate", {}).get("verdict"), new["test"]["gate"]["verdict"])
    for r in new["test"]["gate"]["rows"]:
        o = old_rows.get(r["key"], {})
        name = r["key"].rsplit("/", 1)[1]
        show(f"gate {name} d_device", o.get("d_device"), r["d_device"])
        show(f"gate {name} e_ref, bound", (o.get("e_ref"), o.get("bound")), (r["e_ref"], r["bound"]))
PY
if want m1; then
  m1=$("$PYTHON" -I -B -c 'import json, sys; d = json.load(open(sys.argv[1]))
print("%s, PER %.2f %% on %d trials" % (d["verdict"], 100 * d["per"], d["trials"]))' "$CLONE/${EV}m1/m1_per.json")
  echo "M1 on this rerun: $m1 (record: REPRODUCED, PER 10.19 % on 1426 trials)"
fi
if want gate; then
  verdict=$("$PYTHON" -I -B -c 'import json, sys; print(json.load(open(sys.argv[1]))["test"]["gate"]["verdict"])' \
    "$CLONE/${EV}m3/m3_gate_accurate.json")
  echo "gate verdict on this rerun: $verdict (record: PASS on all 5 rows); full diff: git -C $CLONE diff"
  [[ $verdict == PASS ]] || exit 1
fi
