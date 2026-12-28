# Reproduce the published results

`reproduce.sh` reruns, from a clone of this repository, the chain behind the accuracy and timing results in the
README: the CPU references, the phoneme error rate (M1), the device run of both splits and the frozen gate of
[GATES.md](GATES.md) (M3). It needs no file outside the clone except the two Dryad zips.

## What you need

- One Tenstorrent p150a and tt-metal `18b718f8` (v0.81.0-rc1) with its Python environment. The recorded run used that
  environment for every step.
- In that environment: torch `2.11.0+cpu` and h5py. `code/scripts/refs.py` refuses to write references in any other
  CPU environment (`CANONICAL_ENV` and `CANONICAL_TORCH` in `code/tt_brain2text/_vendor/tt_med_common/refmanifest.py`);
  `reproduce.sh` sets the canonical variables for that step.
- `TT_METAL_HOME` set to the tt-metal tree. `TT_DISPATCH_CORE_TYPE` defaults to `worker`, as in the recorded run.
- The two zips of Dryad [doi:10.5061/dryad.dncjsxm85](https://doi.org/10.5061/dryad.dncjsxm85) (CC0 1.0), downloaded by
  hand: Dryad's own download did not accept scripted clients when this port was made, so the script does not fetch
  them. It checks them against Dryad's listing (`packaging/evidence/provenance/dryad_listing.json`) and stops on a
  missing or different file:

  | file | bytes | sha256 |
  | --- | --- | --- |
  | `t15_pretrained_rnn_baseline.zip` | 484,944,889 | `04ab2275eeb48abad9b4011dde6f7c9e5dd9f643b8a677c1ba5e06dc53bb4111` |
  | `t15_copyTask_neuralData.zip` | 11,051,034,483 | `fb828fa7ef937aca405d6912addc876f6747f75a8a1711f6d2052aacf34ec5b5` |

- Disk for the extracted val and test files: 82 files, 3,507,362,087 bytes by the zip's own listing
  ([data_zip_members.json](../packaging/evidence/provenance/data_zip_members.json)).

## Run it

```bash
git clone https://github.com/1c99/brain2text-t15-p150
cd brain2text-t15-p150
# put the two Dryad zips in this folder (or give their paths)
# in the tt-metal Python environment at 18b718f8, with TT_METAL_HOME set:
./reproduce.sh --ckpt t15_pretrained_rnn_baseline.zip --data-zip t15_copyTask_neuralData.zip --dry-run
./reproduce.sh --ckpt t15_pretrained_rnn_baseline.zip --data-zip t15_copyTask_neuralData.zip
```

No tracked file of the clone you start from is written. A real run first checks the inputs and the folders, then
makes a scratch clone of its committed HEAD in `<work>/clone` (`git clone --no-hardlinks` from your clone, no network),
extracts the data next to it and runs every step in the scratch clone. It ends with the rerun against the record (next
section). By default `<work>` is `eval/repro/` inside your clone: it is git-ignored, so the scratch clone and the
extracted data there are untracked files, and your clone's `eval/cache/` and evidence files are not touched.

`--dry-run` prints every step with its exact command. It runs only the cheap checks: the sizes of the two zips, a clean
`code/`, the work folder, the scratch clone and the data folder if they exist, and the Python environment. It hashes,
extracts, clones and writes nothing. It exits 1 if it found a `PROBLEM:` (it lists all of them), and 2 on a `STOP:`,
an option value it refuses outright, as a real run does.

| step | what runs | writes, inside `<work>` |
| --- | --- | --- |
| inputs | size and sha256 of both zips against Dryad's listing | nothing |
| clone | `git clone -q --no-hardlinks --no-checkout`, a checkout of your HEAD, no remote, and the mark `git config --local reproduce.scratch <commit>` | `clone/` |
| extract | `data_val.hdf5` and `data_test.hdf5` of every session, from the data zip; never over an existing file | `hdf5_data_final/` |
| refs | `code/scripts/refs.py`, fp32 and bf16, val then test, canonical CPU environment | `clone/eval/cache/ref_*.pt`, `clone/<ev>refs/reference_manifest.v2.json` |
| m1 | `code/scripts/m1_per.py`, the fp32 phoneme error rate on the full val split | `clone/<ev>m1/m1_per.json` |
| device | `code/scripts/device_eval.py`, profile `accurate`, test then val | `clone/eval/cache/device_accurate_*.pt`, `clone/<ev>m3/device_accurate_{test,val}.json` |
| gate | `code/scripts/m3_gate.py`, the gate on the test split and the reported val metrics | `clone/<ev>m3/m3_gate_accurate.json` |

`<ev>` is the evidence folder `packaging/evidence/p150/wavefive-r7-9700x/`. `code/tt_brain2text/repro_guard.py` holds the
list of files each step writes, and a host test keeps it equal to the scripts.

### The folders it accepts

- `--work` is either the default `eval/repro/` of this clone, or a folder outside every git work tree. The value may not
  be empty or hold a `..` component; it is refused before any normalisation. Both places are compared by identity
  (same device and inode) after every link is resolved, never as text. The default is refused if `eval/` or
  `eval/repro/` is a symbolic link or if `eval/repro/` is not git-ignored. Any other folder of this clone, of another
  git clone, or a link into one of them is refused.
- `<work>/clone` is reused only if this script made it: it has the `reproduce.scratch` mark for your HEAD, no remote,
  HEAD at that commit and a clean `code/`. A symbolic link, your clone itself, or any other checkout is refused.
- A step refuses to start if the scratch clone already holds one of its output files from an earlier call (an untracked
  file that exists, or a tracked file that differs from the clone's HEAD), or if an output file or a folder on its way
  is a symbolic link, a hard-linked file or the wrong kind of entry. This includes the gate: `--steps gate` on its own
  re-scores the references and device logits an earlier call left in the scratch clone, and says so, but only while
  the clone's gate record is unchanged. Use a fresh `--work` to rerun a step.
- `<work>/hdf5_data_final` is reused only if every val and test file of the zip is there with its size. A folder that
  holds only part of them is refused: remove that folder and run again.

Exit status:

- 0: every step ran, and the gate (if it ran) is PASS; or a dry run found no problem.
- 1: the gate is not PASS; or a dry run found a `PROBLEM:` (all of them are listed).
- 2: a `STOP:` line (a missing, empty or refused option value, or an unknown argument; in a dry run too), or a
  `PROBLEM:` line in a real run (a check refused). Every check runs before the first write except three,
  which check what the script itself just wrote inside `<work>`: the extracted data against the zip, and the scratch
  clone and the step's output files again right before each step. Nothing outside `<work>` is written before any exit.
- 3: a step or another command failed (a line starting `FAILED`).

Options:

- `--hdf5 DIR` uses a folder already extracted from the data zip instead of the extract step. Each val and test file in
  it must have the size the zip lists, because the loader skips a missing session file without an error.
- `--steps refs,m1` and then `--steps device,gate` with the same `--work` split the CPU part from the card part, for
  example to hold the lock of a shared card only for the device steps. Each call checks the inputs again. The second
  call reuses the scratch clone and the extracted data of the first under the rules above.
- `--work DIR` puts the scratch clone and the extracted files elsewhere, outside every git work tree.

In the recorded run on the test PC (a shared, loaded PC, `<ev>m3/m1m3_run.log`), the references took 46 min on the CPU.
Plan for at least that before the card steps. It ran the reference and device steps with a cap of 10,000 MB of RAM
each (`<ev>m3/m1m3_run.sh`).

## What to compare

The steps write into the evidence folder of the scratch clone, `<work>/clone/packaging/evidence/p150/wavefive-r7-9700x/`,
whatever machine runs them. At the end `reproduce.sh` prints `git status` of that folder and, for each JSON the rerun
changed, the main values of the record (the clone's HEAD) next to the rerun's, then the M1 result and the gate
verdict of the rerun. `git -C <work>/clone diff` shows everything. These files describe your rerun, not the recorded
run: keep them apart from the record. Paths below without a folder are under `<ev>`.

- Gate: `m3/m3_gate_accurate.json`, `test.gate`. The record is PASS on all 5 rows. The gate compares your device run
  with your own CPU references, so its verdict does not depend on your references matching the recorded ones bit for
  bit. `reproduce.sh` prints the verdict and exits 1 if it is not PASS.
- M1: `m1/m1_per.json`, `per` and `verdict`. The record is 10.19 % on 1426 trials, REPRODUCED.
- Whether the CPU references come out bit for bit on other CPUs was not tested. `refs.py` records the sha256 of each
  reference tensor in `refs/reference_manifest.v2.json`, which is not shipped.
- Step times: `m3/device_accurate_{test,val}.json`. They depend on the host and its load. The recorded times are from
  `eb13fce`, before the garbage-collection fix. With the fix, the maximum step of the 7 new runs of the A/B (one on
  the final code `9cbb8f1`, six on earlier versions of the fix), on the shared, loaded test PC, was 0.87 to 4.27 ms
  (`gc-freeze-2026-12-26/SUMMARY.md`). None of the recorded times is a quiet-host figure.

## The recorded run

`packaging/evidence/p150/wavefive-r7-9700x/m3/m1m3_run.sh` is the development wrapper of the recorded run (2026-12-24,
commit `eb13fce`). It ran the same scripts in the same order, from a neutral working directory, with the same
canonical CPU variables. It does not run from a clone: it sources two development files that are not in this
repository (the environment activation and the shared-card lock) and uses that machine's data paths. `reproduce.sh`
is the shipped equivalent. It adds the input checks, the scratch clone and `TT_DISPATCH_CORE_TYPE=worker`, which the
development environment file set.
