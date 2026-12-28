**Research use only. Not a medical device. Not for diagnosis or treatment.**

# Brain-to-Text '25 T15 phoneme decoder on Tenstorrent p150a

The Brain-to-Text '25 baseline GRU phoneme decoder (BrainGate2 participant T15) on one Tenstorrent Blackhole p150a, with
fp32 and bf16 CPU references. The authors of Card et al. (NEJM 2024) published it with their data: it is their PyTorch
baseline, based on the paper's model with changes, not the model that produced the paper's results
([their model_training/README.md](https://github.com/Neuroprosthetics-Lab/nejm-brain-to-text/blob/980a5b7e96392210edf976d76bdb5d15d2e0e62b/model_training/README.md)).
The output is phonemes, not words. Unofficial port: not affiliated with or endorsed by the authors, UC Davis, BrainGate or
Tenstorrent.

[![Licence: Apache-2.0](https://img.shields.io/badge/licence-Apache--2.0-blue)](LICENSE)
[![CI](https://github.com/1c99/brain2text-t15-p150/actions/workflows/ci.yml/badge.svg)](https://github.com/1c99/brain2text-t15-p150/actions/workflows/ci.yml)
[![tt-metal 18b718f8](https://img.shields.io/badge/tt--metal-18b718f8-6f42c1)](https://github.com/tenstorrent/tt-metal/tree/18b718f8cc9c9f15ecec754e28489d1dc915dd81)
[![Status: Runs on p150a](https://img.shields.io/badge/status-Runs%20on%20p150a-green)](#results-on-tenstorrent-p150a)

**Accuracy check v2: PASS on all 5 rows** against a limit fixed before the measured run (test split, 1450 trials): on
every row the p150a is at most 1.5 times as far from fp32 as a bf16 CPU run, plus a floor. That is agreement with fp32,
not decoding quality ([Validation](#validation)). It is one research participant's recorded data, replayed offline: no
words, no live signal and no other person ([Limitations](#limitations)).

## What it does

- Takes the recorded neural features of one trial: 512 values per 20 ms bin (threshold crossings and spike-band power of 256 electrodes).
- Smooths them on the host, applies the session's input layer, then a 5-layer GRU (768 units) and a 41-class CTC head: blank, 39 ARPAbet phonemes and a word boundary. 44.3 M parameters (`code/tt_brain2text/weights.py`, `expected_shapes`).
- Runs one GRU step per 4 bins (80 ms of signal), keeps the hidden states on the device and replays one metal trace per step.
- Decodes greedily to a phoneme string. There is no language model, so there are no words and no word error rate.
- One precision profile, `accurate`: bfloat16 weights, matmuls at HiFi4 with fp32 accumulation, and activations, gates and hidden states in fp32.

## Results on Tenstorrent p150a

| measurement | accurate | unit |
| --- | --- | --- |
| Decoder step, traced: write 14 x 512 bins, replay, read 41 logits (median) | 0.621 | ms |
| same, 99th percentile | 2.01 | ms |
| same, maximum (inferred to be a garbage-collection pass, fixed later: see below) | 101.7 | ms |
| All steps of one trial (median over trials) | 0.145 | s |

Times only, with what is timed and what is not: [SPEED.md](packaging/evidence/p150/wavefive-r7-9700x/SPEED.md).

Source: [`m3/device_accurate_test.json`](packaging/evidence/p150/wavefive-r7-9700x/m3/device_accurate_test.json) in [`packaging/evidence/p150/wavefive-r7-9700x/`](https://github.com/1c99/brain2text-t15-p150/tree/main/packaging/evidence/p150/wavefive-r7-9700x/).

Test split, 1450 trials, 325,182 steps, batch 1. On the val split (321,773 steps) the step was 0.619 ms median, 2.00 ms p99 and 99.8 ms maximum ([`m3/device_accurate_val.json`](packaging/evidence/p150/wavefive-r7-9700x/m3/device_accurate_val.json)).

Commit ids such as `eb13fce` and `9cbb8f1` belong to the development repository and do not resolve in this one
([which code was measured](docs/ENGINEERING.md#which-code-was-measured)).

Measured on 2026-12-24 on one p150a in the test PC (AMD Ryzen 7 9700X, tt-metal `18b718f8`), port commit `eb13fce`, the commit the gate ran on. Status: **Runs on p150a**.

**Speed figures come from a shared, loaded PC.** The test PC was shared with other jobs during every timed run in this README, and no quiet-host re-measure exists. No step time here is a quiet-host figure.

### The rare slow step and its fix

The rare slow step, about 50 to 100 ms, was a Python generation-2 garbage-collection pass that ran inside a step.
The gated run did not log garbage-collection passes, so for its own maximum this is inferred. The fix, in the final
code `9cbb8f1`, freezes the garbage collector (`gc.freeze()`) after the trace is captured and unfreezes it
at the last release (`code/tt_brain2text/gcfreeze.py`). That removes the pass from the step. The table above is the
gated run of `eb13fce`, from before the fix.

The fix was measured as an A/B on 2026-12-26: the full test split (1450 trials, 325,182 steps per run), old and new
code run alternately in 7 pairs on the same card
([`gc-freeze-2026-12-26/SUMMARY.md`](packaging/evidence/p150/wavefive-r7-9700x/gc-freeze-2026-12-26/SUMMARY.md)):

- Maximum step: 49.8 to 54.5 ms in the old runs, 0.87 to 4.27 ms in the new runs. Each old run had one step over
  5 ms and one gen-2 pass (49.20 to 53.90 ms); no new run had either.
- Medians, p99 and p99.9 are about the same with and without the fix; only the rare stall is gone. Medians were
  0.581 to 0.585 ms on both sides. The largest p99.9 increase in a new run was 0.048 ms (pair 5). No equivalence test
  was done.
- Of the A/B runs, only one, `new7`, ran the final code `9cbb8f1`. Its maximum was 4.27 ms against 50.60 ms for its pair `old7`;
  median 0.581 against 0.585 ms, p99 0.650 against 0.677 ms, p99.9 0.723 against 1.000 ms
  ([`new7.json`](packaging/evidence/p150/wavefive-r7-9700x/gc-freeze-2026-12-26/new7.json),
  [`old7.json`](packaging/evidence/p150/wavefive-r7-9700x/gc-freeze-2026-12-26/old7.json)). The other six new runs
  used earlier versions of the same fix (`7144cde` in pairs 1 to 5, `bbc7d4d` in pair 6).
- The logits did not change: in all 14 runs they equal the recorded device logits bit for bit, 1450/1450 test trials
  (`new7`: 1450/1450), so the M3 gate result still holds.
- The A/B is not a quiet-host measurement either: other jobs ran on the test PC throughout (one held about one core;
  load average about 3, up to 6.5). It ran under its own wrapper, on another day and load than the gated run, so its
  medians (about 0.58 ms) are not comparable with the gated run's 0.621 ms.

## Quickstart

**Install.**

```bash
git clone https://github.com/1c99/brain2text-t15-p150
cd brain2text-t15-p150
pip install -e .
# Data: download t15_pretrained_rnn_baseline.zip and t15_copyTask_neuralData.zip into this folder from Dryad
# doi:10.5061/dryad.dncjsxm85 (CC0), check their sha256 (see Model licence and weights), then:
unzip t15_copyTask_neuralData.zip 'hdf5_data_final/*/data_val.hdf5' 'hdf5_data_final/*/data_test.hdf5'
```

**Run.**

```bash
python examples/quickstart.py --ckpt t15_pretrained_rnn_baseline.zip --data hdf5_data_final                # fp32, CPU
python examples/quickstart.py --ckpt t15_pretrained_rnn_baseline.zip --data hdf5_data_final --backend tt   # p150a
```

The script is [examples/quickstart.py](examples/quickstart.py). It decodes the first val trial and prints the true and the decoded phonemes. `--backend tt` runs in the tt-metal Python environment at `18b718f8`. There is no HTTP server and no container image.

**Reproduce the published results.** One command reruns the whole chain (CPU references, phoneme error rate, device
run of both splits, gate) in a scratch clone after it checks both zips against the pinned sha256 values, so the record
in your clone is not overwritten; `--dry-run` prints every step and runs nothing heavy:

```bash
./reproduce.sh --ckpt t15_pretrained_rnn_baseline.zip --data-zip t15_copyTask_neuralData.zip --dry-run
```

[docs/REPRODUCE.md](docs/REPRODUCE.md) gives the environments, the run time and what to compare.

## Validation

**Accuracy check v2: PASS on all 5 rows** (test split, 1450 trials). The check compares the p150a with the same
model in fp32 on a CPU. A row passes when the p150a is at most 1.5 times as far from fp32 as a bf16 CPU run is,
plus a small floor.

| distance from fp32 (lower is closer) | p150a | bf16 CPU | bound |
| --- | --- | --- | --- |
| logits NRMSE, median trial | 0.00111 | 0.00313 | 0.00670 |
| logits NRMSE, 95th percentile | 0.00171 | 0.00549 | 0.01023 |
| 1 - lowest per-trial PCC | 6.95e-6 | 1.10e-4 | 1.75e-4 |
| share of steps with another top class | 0.000228 | 0.000803 | 0.002204 |
| share of trials with another phoneme string | 0.0083 | 0.0317 | 0.0486 |

Source: [`m3/m3_gate_accurate.json`](packaging/evidence/p150/wavefive-r7-9700x/m3/m3_gate_accurate.json). Rule:
[docs/GATES.md](docs/GATES.md).

**When the rule was written, exactly.** docs/GATES.md says it was registered "before the checkpoint was
downloaded". That is wrong by about 4 minutes: the checkpoint zip was last written at 02:31:08 KST on 2026-12-24
and the rule was committed at 02:35:26. The first recorded run that computed anything with the real weights started
at 02:44:36. The rule's constants are the ones the project's other ports use. docs/GATES.md is frozen and has not
been edited. Record: [packaging/evidence/provenance/](packaging/evidence/provenance/README.md).

**Phoneme error rate** on the val split (1426 trials, greedy CTC, no language model): fp32 10.19 %, bf16 CPU
10.20 %, p150a 10.18 %. The README of the original code repository
([model_training/README.md](https://github.com/Neuroprosthetics-Lab/nejm-brain-to-text/blob/980a5b7e96392210edf976d76bdb5d15d2e0e62b/model_training/README.md))
says its baseline "should achieve an aggregate phoneme error rate of 10.1% on the validation partition"; the 10.1 % is
the figure that README states, not a run of ours. These are not held-out scores: upstream chose the checkpoint by its val
error rate, and the test split has no public labels. Sources:
[`m3/m3_gate_accurate.json`](packaging/evidence/p150/wavefive-r7-9700x/m3/m3_gate_accurate.json),
[`m1/m1_per.json`](packaging/evidence/p150/wavefive-r7-9700x/m1/m1_per.json), [docs/GATES.md](docs/GATES.md) section 5.

**Inputs.** The runs used the two zips from a Hugging Face mirror, not from Dryad's own download. The sha256 of
both equals Dryad's listing ([packaging/evidence/provenance/](packaging/evidence/provenance/README.md)).

## Limitations

- Research use only. Not a medical device, not for diagnosis, and not for any clinical decision.
- Phonemes only. The paper's n-gram and language-model stages are not ported: no words, no word error rate.
- One person, recorded data. The model was trained on participant T15, with one input layer for each of 45 recording sessions. It does not work for another person or a new session without training, and no training or recalibration code is here.
- Offline replay only: no live signal, no feature extraction, no closed loop. The smoothing kernel looks 4 bins (80 ms) ahead. Step timing excludes host smoothing, CTC decoding and the input-layer swap between sessions.
- In the gated run the slowest step took about 100 ms (101.7 ms test, 99.8 ms val), more than the 80 ms a step covers (`m3/device_accurate_test.json`, `m3/device_accurate_val.json`). The cause was a garbage-collection pass (inferred for that run, which did not log the passes), and the later fix removes it from the decode loop (see [The rare slow step and its fix](#the-rare-slow-step-and-its-fix)). The fix does not switch the collector off: in a long-running process a full pass can still come, estimated after roughly 10 h of signal at this loop's allocation rate (inferred from CPython's thresholds, not run). While a decoder holds a captured trace it owns the GC's frozen generation, so a caller must not use `gc.freeze()` itself at the same time (`gc-freeze-2026-12-26/SUMMARY.md`). The median is not a real-time guarantee.
- The check measures agreement with fp32, not decoding quality: the p150a phoneme string differs from fp32 on 0.83 % of test trials (`m3/m3_gate_accurate.json`).
- No speed-up over a CPU is claimed. The model is small. Some shipped run records hold CPU run times; they are not speed
  results ([SPEED.md](packaging/evidence/p150/wavefive-r7-9700x/SPEED.md)). Batch 1, one p150a, tt-metal 18b718f8; the
  ttsim simulator was not run.

How it runs, what was changed for accuracy and what is not done: [docs/ENGINEERING.md](docs/ENGINEERING.md).

## Citation

Cite the upstream work: N. S. Card et al., "An Accurate and Rapidly Calibrating Speech Neuroprosthesis", N Engl J
Med, 2024, [doi:10.1056/NEJMoa2314132](https://doi.org/10.1056/NEJMoa2314132). Checkpoint and data:
[Dryad doi:10.5061/dryad.dncjsxm85](https://doi.org/10.5061/dryad.dncjsxm85).

## Model licence and weights

The code in this repository is Apache-2.0 ([LICENSE](LICENSE), [NOTICE](NOTICE)). The weights and the neural data are
not included and are never redistributed here: you download them from
[Dryad doi:10.5061/dryad.dncjsxm85](https://doi.org/10.5061/dryad.dncjsxm85), released there under CC0 1.0, and your
use of them is governed by their terms on that page. The results here used these two files, pinned by the sha256 of
Dryad's listing of API version id 374060
([`dryad_listing.json`](packaging/evidence/provenance/dryad_listing.json)):

| file | bytes | sha256 |
| --- | --- | --- |
| `t15_pretrained_rnn_baseline.zip` | 484,944,889 | `04ab2275eeb48abad9b4011dde6f7c9e5dd9f643b8a677c1ba5e06dc53bb4111` |
| `t15_copyTask_neuralData.zip` | 11,051,034,483 | `fb828fa7ef937aca405d6912addc876f6747f75a8a1711f6d2052aacf34ec5b5` |

Download both by hand from the Dryad page (Dryad's own download did not accept scripted clients when this port was
made), then check them with `sha256sum` or with `./reproduce.sh`, which stops on a missing or different file. The
upstream training code
([Neuroprosthetics-Lab/nejm-brain-to-text](https://github.com/Neuroprosthetics-Lab/nejm-brain-to-text)) has no
licence file, and none of it is copied here: the model is re-implemented from the paper, the checkpoint's parameter
names and shapes, and the published hyperparameters.
