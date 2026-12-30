# Evidence: the test PC (AMD Ryzen 7 9700X), one p150a, tt-metal 18b718f8

The M1, M2 and M3 numbers below were measured on this PC on 2026-12-24 (KST). The PC was shared with other jobs at the time
(no load figure was logged), which slows the CPU runs and can add host jitter to device timing.

| folder | what | port commit |
|---|---|---|
| `probe/` | TTNN op probe on random data: sigmoid, tanh, softsign, reshape, fp32-in/bf16-weight linear, slice, addcmul, copy | 10f174b |
| `m2_synthetic/` | the device step on **synthetic** weights of the checkpoint's shapes, stage by stage vs the fp32 mirror; trace vs eager; step time. No accuracy claim. | 1317699 |
| `m2_real/` | the same on the **real checkpoint** (day layer 20) with random Gaussian features (not neural data): day layer, h0-h4 and logits PCC >= 0.99999 at steps 0 and 119; trace bit-identical to eager; step median 0.619 ms over 360 steps | a8c9fec |
| `refs/` (not in this repository) | the run's v2 reference manifest, sha256 `de89ba25f6f57904a0a55ca71a5dd86073f63a60daf0cea0f5f258849e6cc960`: ref_fp32 and ref_bf16 logits of the val and test splits. `code/scripts/refs.py` writes references only in the canonical CPU environment | eb13fce |
| `m1/` | M1: fp32 reference, aggregate greedy PER on the full val split | eb13fce |
| `m3/` | M3: device logits of the test and val splits (profile `accurate`, traced), the gate of docs/GATES.md, the run log and script | eb13fce |
| `rerun-2026-12-28/` | a reproduction test of the gate from a clean clone, not the gate result: `card.log` (quickstart, device test, then `reproduce.sh --steps device,gate`). See the last section | 45e8ddd |
| `gc-freeze-2026-12-26/` | the A/B of the garbage-collection fix: `SUMMARY.md`, run records, logs and wrappers, pinned by `SHA256SUMS` | 541429b (old), 7144cde to 9cbb8f1 (new) |

No neural data file is here. `m1/m1_per.json` and `m3/m1m3_run.log` quote the true and decoded phonemes of five
validation sentences of the public CC0 dataset (Dryad doi:10.5061/dryad.dncjsxm85); see `NOTICE`.

`SPEED.md` has the device step times and lists, with their sha256, the run records that hold CPU run times.

## M1 (GATES.md section 5)
fp32 CPU, full val split (1426 trials, 41,392 phonemes): aggregate greedy PER **10.19 %** (4219 edits) against the
upstream code README's 10.1 %. Rule 10.1 +- 1.0 points:
**REPRODUCED**.

## M3 gate (test split, 1450 trials, 325,182 steps): **PASS**, first complete run
| row | device d | bf16 e_ref | bound 1.5 e + floor | verdict |
|---|---|---|---|---|
| logits_nrmse_median | 0.00111 | 0.00313 | 0.00670 | PASS |
| logits_nrmse_p95 | 0.00171 | 0.00549 | 0.01023 | PASS |
| logits_pcc_min (1 - pcc) | 6.9e-6 | 1.10e-4 | 1.75e-4 | PASS |
| frame_argmax_agreement (1 - a) | 0.000228 | 0.000803 | 0.00220 | PASS |
| greedy_seq_match (1 - a) | 0.00828 | 0.0317 | 0.0486 | PASS |

The device is closer to fp32 than the bf16 CPU run on every row. It keeps activations, gates and states in fp32 and
rounds only the weights to bf16; that is the likely reason, not tested by changing one at a time.

## Reported, not gated
- Val split PER (greedy CTC, 1426 trials): fp32 **10.19 %**, bf16 CPU 10.20 %, device **10.18 %** (4219 / 4222 /
  4214 edits of 41,392). The device is not better than fp32 in any meaningful sense; 5 edits is noise.
- Val split, device vs fp32: NRMSE median 0.00111, p95 0.00169, min PCC 0.9999906, argmax agreement 99.976 %,
  greedy sequence equal on 99.23 % of trials (bf16 CPU: 0.00312, 0.00591, 0.9998937, 99.911 %, 96.35 %).
- Device step time, traced (host write of 14 x 512 bins, replay, read of 41 logits), batch 1:
  test median **0.621 ms**, p99 2.01 ms, max 101.7 ms; val median 0.619 ms, p99 2.00 ms, max 99.8 ms. One step
  covers 80 ms of signal (4 bins of 20 ms): the median is 0.8 % of that budget and 3.1 % of one 20 ms bin. The
  maximum exceeds the 80 ms step budget at least once per split. Its cause (host jitter on the loaded PC or a
  device stall) was not investigated at the time (the note of 2026-12-26 below has the later finding), and the per-step times were not kept beyond median, p99, max and mean.
- Per trial (median, all steps of a trial): 0.145 s test, 0.144 s val.

## Notes added 2026-12-26 (the measured records are unchanged)
- `m3/m1m3_run.sh` is the recorded development wrapper of the run above. It sources two development files that are
  not in the public repository and uses the data paths of the test PC, so it does not run from a clone. The shipped
  equivalent is `reproduce.sh` at the top of the repository (`docs/REPRODUCE.md`).
- The maximum step above is inferred to be a Python generation-2 garbage-collection pass inside the step. The run
  above did not log garbage-collection passes; in the later A/B each old-code run had one such pass, of about the
  length of its maximum step, and the fix removed both. The fix (`gc.freeze()` after trace capture) and its 7-pair A/B
  are in `gc-freeze-2026-12-26/SUMMARY.md`, which also says what those runs did not record.

## Notes added 2026-12-28 (no measured number changed; the edits of two record files are said below)
- `gc-freeze-2026-12-26/run_ab.sh` and `run_probe.sh` are the A/B's own wrappers. Like `m3/m1m3_run.sh` they use
  folders under the home folder of the test PC (`$HOME/...`) and do not run from a clone. They ship as recorded.
- `gc-freeze-2026-12-26/SUMMARY.md` also states some things that no other file here records: the host-test and ruff
  results under "Checks", step 261613 of the earlier diagnosis, the `nanobind: leaked` message, and that the 375
  startup objects are back after the next collection, with a review's repeat of that measurement (the 375 itself is in
  the `old*.json` records). They are the author's notes of those runs.
- `gc-freeze-2026-12-26/SUMMARY.md` says the other job on the PC held 11.8 GB throughout. Its `load.txt` shows that for
  old1 to old5 and new1 to new4; the same column shows 13.8 GB at new5 and 17.0 GB in pairs 6 and 7.
- For publication, a bullet that quoted CPU reference times for context was removed from the summary above, the title
  now says "the test PC", and the note on the five quoted sentences was added. The 10.1 % is now named as the upstream
  code README's, and two sentences now separate what was inferred or left open from what was measured. A load figure for
  the CPU references that no record holds, a quoted training-log line that no file here holds, and the words "no
  deviations" in the `refs/` row were removed.
- For publication, "a review" also replaces a named review tool in `gc-freeze-2026-12-26/SUMMARY.md` and
  `gc-freeze-2026-12-26/mutation.txt`, the review round numbers in them were dropped, and the sha256 of these two files in `gc-freeze-2026-12-26/SHA256SUMS` was updated.
- For publication, the name of a remote-access program in the process lists of `gc-freeze-2026-12-26/load.txt` (11
  lines) was replaced with "(name removed)", and the sha256 of that file in `gc-freeze-2026-12-26/SHA256SUMS` was updated.

## Reproduction test of 2026-12-28 (`rerun-2026-12-28/card.log`)
The gate result of this port is the run of 2026-12-24 above. This is a later rerun from a clean clone, both splits on
the card. It ran at commit 45e8ddd, a build of the public tree made before version 0.1.0 was published; that commit does
not resolve here. Its `code/` differs from 0.1.0 by two input checks (`evalrun.py`, `weights.py`) and tests.
The gate passed on all 5 rows again, and the device distance, the bf16 distance and the bound of every row equal the
record's digit for digit, as does the M1 phoneme error rate. The references were computed again in that clone. The
step times in the log were taken at a load average of 10 to 17 and are not speed figures. The log is as recorded, except
that the path of the home folder is written as `~` (11 lines).
