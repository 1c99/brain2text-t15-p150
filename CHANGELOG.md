# Changelog

All notable changes to brain2text-t15-p150 are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.1] - 2026-12-30

No code change to the model or the device path, and no new measurement.

### Added

- The log of a reproduction test of 2026-12-28 (`packaging/evidence/p150/wavefive-r7-9700x/rerun-2026-12-28/card.log`):
  a clean clone ran the device step on both splits and the gate again, and every gate row's distances and bound equal
  the record's. The gate result stays the run of 2026-12-24.

### Changed

- Evidence notes: the heading of the notes of 2026-12-28 no longer says the records are unchanged without saying which
  files were edited, and the edit of the two files says that review round numbers were dropped.

## [0.1.0] - 2026-12-28

### Added

- The Brain-to-Text '25 T15 baseline phoneme decoder on a Tenstorrent Blackhole p150a: fp32 and bf16 CPU references,
  the traced streaming device step, the accuracy check v2 and its evidence, and `examples/quickstart.py`, which
  releases the trace in a `finally` block, so the garbage collector is unfrozen on errors too.
- `reproduce.sh` and `docs/REPRODUCE.md`: one command reruns the published chain (CPU references, phoneme error rate,
  device run of both splits, gate) in a scratch clone after it checks both Dryad zips against the pinned sha256
  values, and prints the rerun against the record. `--dry-run` prints every step.
- `docs/ENGINEERING.md`: what runs where, the accuracy result, the slow step and its fix, and what is not done.
- `packaging/evidence/p150/wavefive-r7-9700x/SPEED.md`: our own device step times, what is timed, and the run records
  that hold CPU run times, with their sha256.

### Fixed

- The rare slow streaming step (about 50 ms in the A/B below, and 101.7 ms in the gated run, which is more than the 80
  ms a step covers; both on the shared, loaded test PC) was a Python generation-2 garbage-collection pass that ran
  inside a step. The gated run did not log garbage-collection passes, so for its own maximum this is inferred. The
  decoder now freezes the garbage collector after trace capture and unfreezes it at the last release
  (`code/tt_brain2text/gcfreeze.py`). In a 7-pair A/B on the test split, on the test PC while it was shared with other
  jobs (a loaded PC, not a quiet-host measurement), the maximum step was 49.8 to 54.5 ms in the old runs and 0.87
  to 4.27 ms in the new runs; medians, p99 and p99.9 are about the same (no equivalence test was done), and the logits
  are bit-identical. Of the A/B runs, only one, `new7`, ran the final code `9cbb8f1` (maximum 4.27 ms against 50.60 ms for its pair
  `old7`); the other new runs used earlier versions of the same fix (`7144cde` in pairs 1 to 5, `bbc7d4d` in pair 6)
  (`packaging/evidence/p150/wavefive-r7-9700x/gc-freeze-2026-12-26/SUMMARY.md`).
