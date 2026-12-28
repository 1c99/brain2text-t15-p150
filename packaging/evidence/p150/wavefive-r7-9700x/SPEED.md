# Speed on a p150a

Our own times on one p150a in the test PC (AMD Ryzen 7 9700X, tt-metal `18b718f8`), measured on 2026-12-24 at port
commit `eb13fce`, the commit the gate ran on. Batch 1, profile `accurate`. The test PC was shared with other jobs: no
time here is a quiet-host figure.

## What is timed
One traced decoder step: the host writes 14 x 512 bins, the trace is replayed, the host reads 41 logits. One step covers
80 ms of signal. Host smoothing, CTC decoding and the input-layer swap between sessions are not timed.

| split | steps | median ms | p99 ms | maximum ms | source |
| --- | --- | --- | --- | --- | --- |
| test | 325,182 | 0.621 | 2.01 | 101.7 | `m3/device_accurate_test.json` |
| val | 321,773 | 0.619 | 2.00 | 99.8 | `m3/device_accurate_val.json` |

These are from before the garbage-collection fix. The A/B of the fix, with its own times, is in
[gc-freeze-2026-12-26/SUMMARY.md](gc-freeze-2026-12-26/SUMMARY.md). Only the rare stall is gone: medians and p99 are
about the same, and of the A/B runs only `new7` used the final code `9cbb8f1`.

## Run records that hold CPU run times
The four files below are records of reference and development runs. They ship as recorded, except that in
`m2_real/m2_step.json` the checkpoint's path was shortened to its file name right after the run (no number changed). They
hold CPU run times and no computed CPU speed ratio. The two `m2_step.json` records also hold the device step as a fraction
of the 80 ms a step covers (`real_time`); it is not a speed claim. Those times are not speed results and no claim rests on them. One duration from the run log is
quoted in `docs/REPRODUCE.md`, to plan a rerun.

| file | what it records | sha256 |
| --- | --- | --- |
| `m1/m1_per.json` | the fp32 reference's phoneme error rate on val | `03d62d484b9dd8592234308396881441fd2bceb2a1a97a7a581af15787649be7` |
| `m3/m1m3_run.log` | the log of the recorded M1 and M3 run | `b9227a47c2017dc5c35c3b7518957d8bd2ac8f03ab978f7330e7037dc1756ca6` |
| `m2_real/m2_step.json` | development run, real checkpoint on random features | `925c5ea6871a51a68a07570802d7c260fe99ec20de66ed88c76d230dfce89e2a` |
| `m2_synthetic/m2_step.json` | development run, synthetic weights | `299dac32aaf4a38cb2f9d04fb651d4b0c06501d59568d9a3c2d8b159a03952da` |
