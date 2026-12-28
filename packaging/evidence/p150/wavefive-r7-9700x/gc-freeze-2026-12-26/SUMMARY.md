# brain2text-t15-p150: gc.freeze() after trace capture (2026-12-26)

Three rounds of code; the version to merge is round 3 (9cbb8f1).
- Round 1 (7144cde): bare freeze in `capture()`, unfreeze in `release()`. It has the 5 A/B pairs below. Review: the GC
  state is process-wide and was not owned.
- Round 2 (bbc7d4d): a holder count in `tt_brain2text/gcfreeze.py`, `release()` in `finally`, and a rule that compared
  the frozen count with CPython 3.12's startup count. Review: that rule could not tell owners apart and was untested, and
  a second decoder was not frozen.
- Round 3 (9cbb8f1): every capture freezes, the last release unfreezes, no startup-count rule.

Fix for the latency tail diagnosed on `perf/latency-tail-2026-12-25` (bb742ee): a Python generation-2 garbage
collection inside `DeviceDecoder.step`. Branch `fix/gc-freeze`, from 541429b. No gate file, verdict or m3 record
changed, and no gate was re-scored.

## Output
Every run below (7 old, 7 new, all rounds) saved logits equal to the recorded `eval/cache/device_accurate_test.pt` bit for bit:
1450/1450 trials, same tags (`torch.equal` per trial, `ab_gc.py`). The M3 gate result therefore still holds.

## Latency A/B
Unchanged `code/scripts/device_eval.py --smoke`, full test split (1450 trials, 325182 steps), old = 541429b and
new = 7144cde alternately, 5 pairs, one card hold per pair, the same wrapper on both sides. Times in ms.

| run | median | p99 | p99.9 | max | steps > 5 ms | gen-2 passes (longest) |
|---|---|---|---|---|---|---|
| old1 | 0.581 | 0.638 | 0.709 | 50.74 | 1 | 1 (50.15) |
| new1 | 0.581 | 0.642 | 0.718 | 3.47 | 0 | 0 |
| old2 | 0.582 | 0.640 | 0.716 | 54.49 | 1 | 1 (53.90) |
| new2 | 0.582 | 0.635 | 0.711 | 1.27 | 0 | 0 |
| old3 | 0.581 | 0.639 | 0.714 | 53.29 | 1 | 1 (52.70) |
| new3 | 0.582 | 0.639 | 0.714 | 0.87 | 0 | 0 |
| old4 | 0.581 | 0.641 | 0.714 | 50.90 | 1 | 1 (50.32) |
| new4 | 0.581 | 0.646 | 0.719 | 1.40 | 0 | 0 |
| old5 | 0.582 | 0.659 | 0.743 | 53.19 | 1 | 1 (52.59) |
| new5 | 0.585 | 0.669 | 0.791 | 3.80 | 0 | 0 |
| old6 (round 2) | 0.581 | 0.640 | 0.713 | 49.79 | 1 | 1 (49.20) |
| new6 (round 2, bbc7d4d) | 0.581 | 0.646 | 0.723 | 1.25 | 0 | 0 |
| old7 (round 3) | 0.585 | 0.677 | 1.000 | 50.60 | 1 | 1 (50.00) |
| new7 (round 3, 9cbb8f1) | 0.581 | 0.650 | 0.723 | 4.27 | 0 | 0 |

- Max: 49.8 to 54.5 ms old, 0.87 to 4.27 ms new. Medians and tail percentiles are similar. The largest p99.9
  increase in a new run is pair 5's 0.048 ms (0.791 new against 0.743 old), with the load average rising to 6.5 across
  those two runs. The largest p99.9 gap overall is pair 7's 0.277 ms, where old is slower (1.000 old against 0.723 new);
  its 1-minute load average was 3.1 to 5.3. No equivalence test was done.
- The old max step is 307242 in all 7 runs. Each old run has one gen-2 pass of about the same length (these runs do
  not assign passes to steps). The diagnosis, which did, saw step 261613. Inferred: the step where the pass lands
  depends on the allocation count, which differs between the two measurement wrappers.
- The test PC was not idle: the world-bf16 job held about one core and 11.8 GB throughout (load average about 3;
  up to 6.5 around old5/new5; rounds 2 and 3 ran later, see `load.txt`). Per run: `load.txt` (uptime, CPU pressure, top processes). Peak RSS 3.8 GB.
- `forced_full_pass_after_run_ms` in the run jsons is a full pass forced after `release()`: 50 to 57 ms in all 14 runs.
  It shows that the unfreeze happened in the new runs: the setup objects are back in the collected generations. With
  them still frozen, a full pass takes 0.05 to 0.10 ms (`probe_frozen.json`).

## Can a gen-2 pass still happen in a long-running process?
Yes. `freeze()` does not disable the collector.
- `gc.get_stats()` collections over one full split (after capture, after the last step): old [444, 40, 3] to
  [539, 49, 4]; new [444, 40, 4] to [540, 48, 4] (same in rounds 2 and 3) (the extra gen-2 before the window is the fix's own collect).
  So new has 96 gen-0, 8 gen-1 and 0 gen-2 passes in the window.
- CPython 3.12.12, thresholds (700, 10, 10): gen-2 becomes eligible after more than 10 gen-1 passes, and then runs
  only if the objects waiting for it exceed a quarter of the last full-pass total. One split is 7.2 h of 80 ms signal
  and reached 8. So the earliest gen-2 is after roughly 10 h of signal at this loop's allocation rate (inferred,
  not run).
- Its cost does not include the frozen setup objects. `probe_frozen.py`, one extra run: at the end of the split,
  239548 objects frozen and 1988 tracked outside them, three forced full passes took 0.10, 0.05 and 0.05 ms.
- No server exists in this port (M4 is planned). A server that keeps more Python objects per step would pay more,
  in proportion to what it keeps; it should be measured then.

## Contract of the freeze (round 3)
- While any decoder is captured, this port owns the GC permanent generation. Every capture runs
  `gc.collect(); gc.freeze()`, so a later decoder's setup objects are frozen too. The last release runs `gc.unfreeze()`.
- A caller that uses `gc.freeze()` itself must not hold a captured decoder at the same time: the last release unfreezes
  its objects as well.
- CPython 3.12 keeps its immortal startup objects in the permanent generation (375 on the builds used here).
  Unfreezing them is harmless: the next full collection puts them back. Measured on the test PC, 3.12.12: 375 at start,
  0 after `unfreeze()`, 375 after the next `gc.collect()`; a review measured the same on 3.12.10.
- Release is idempotent and still unfreezes if releasing the trace raises. `device_eval.py` and `m2_step.py` release in
  `finally`. Without the unfreeze, ttnn printed `nanobind: leaked ...` at exit; no committed run or device log has it.

## Limits
- A `gc.freeze()` or `gc.unfreeze()` by a caller while a decoder is held is not detected.
- Capture and release from several threads are not handled.
- A repeated `capture()` on a captured decoder returns early and does not freeze again.
- Objects made while streaming are still collectible (see the previous sections).

## Checks (9cbb8f1)
- Device test `test_device.py`: 1 passed (`device_test3.log`). It asserts that `gc.get_freeze_count()` rises at capture
  and is 0 after release.
- Host tests, `-m "not device"`: 15 passed, 1 deselected on the test PC; 15 passed, 1 skipped on the Mac.
  `test_gcfreeze.py` (mock ttnn) looks at the real GC: a probe object missing from `gc.get_objects()` is frozen.
- Mutation check on a scratch copy (`mutation.txt`): deleting `gc.freeze()`, `gc.unfreeze()`, `hold()` or `drop()` each
  fails tests, as do freezing only for the first holder, unfreezing on any release, and dropping the `finally`.
- ruff: clean with 0.17.7 on the Mac and on the test PC (and with 0.17.8 there).
- `ports/tools/refresh_check.sh` is not wired for this port (no `build_info.json` or `tt-model.yaml`).
- README still shows max 101.7 ms from the m3 record; not changed.

## Commands
`run_ab.sh 5`, then `run_probe.sh`; rounds 2 and 3 are `run_ab.sh pair 6` and `pair 7`. Each pair was one hold of the card lock (`flock -n`,
`timeout 900`, `nice -n 10`), each run in a systemd scope with `MemoryMax=8000M` and `OMP_NUM_THREADS=8`. The raw run
logs are in `logs/`. `probe_frozen.json` is from round 1 code.
