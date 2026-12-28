# Engineering notes

The short version is in the [README](../README.md). This page says what runs where, what keeps the output close to
fp32, what went wrong on the way and what is not done.

| page | what it holds |
| --- | --- |
| [REPRODUCE.md](REPRODUCE.md) | one command that reruns the published chain, and what to compare |
| [GATES.md](GATES.md) | the accuracy rule, fixed before the measured run and not edited since |
| [evidence summary](../packaging/evidence/p150/wavefive-r7-9700x/README.md) | every run record, folder by folder |
| [SPEED.md](../packaging/evidence/p150/wavefive-r7-9700x/SPEED.md) | our device step times and what is timed |
| [GC fix A/B](../packaging/evidence/p150/wavefive-r7-9700x/gc-freeze-2026-12-26/SUMMARY.md) | the rare slow step, its fix and the fix's limits |
| [provenance](../packaging/evidence/provenance/README.md) | the input files, and a correction to the rule file's date line |

## What runs where

| stage | where | code |
| --- | --- | --- |
| Gaussian smoothing over time (std 2 bins, 9 taps) | host, fp32 | `code/tt_brain2text/preprocess.py` |
| the session's input layer and softsign | p150a | `code/tt_brain2text/tt/decoder.py` |
| 5 GRU layers of 768 units and the 41-class head, one step per 4 bins | p150a | same |
| greedy CTC decode to phonemes | host | `code/tt_brain2text/ctc.py` |

## How the step runs

- The GRU is written out with TTNN operations (linear, slice, add, sigmoid, addcmul, tanh, subtract, copy). The five
  hidden states stay on the device between steps.
- One step is recorded as a metal trace and replayed. Each new trial copies `h0` back into the states in place.
- Each of the 45 recording sessions has its own input layer. `set_day` copies another one into the same device buffers,
  so one trace serves every session.

## Precision

Profile `accurate`, the only one: weights in bfloat16, biases in fp32, matmuls at HiFi4 with fp32 accumulation, and
activations, gates and hidden states in fp32. The only bfloat16 rounding is that of the weights. On the gate's five rows
the p150a is closer to the fp32 CPU run than a CPU run of the model in bfloat16 is
([`m3_gate_accurate.json`](../packaging/evidence/p150/wavefive-r7-9700x/m3/m3_gate_accurate.json)). The likely reason
is that the CPU run rounds every operation and the device only the weights; this was not tested by changing one at a time.

## The rare slow step

In the gated run the slowest step took about 100 ms, more than the 80 ms a step covers. A later diagnosis put such a
step on a Python generation-2 garbage-collection pass; for the gated run itself this is inferred, because it did not log
the passes. The first two versions of the fix were replaced after review (who owns the frozen objects when there are
several decoders); the third, `9cbb8f1`, is the shipped one. It removes the stall; medians and p99 are about the same.
Numbers and limits: [SUMMARY.md](../packaging/evidence/p150/wavefive-r7-9700x/gc-freeze-2026-12-26/SUMMARY.md).

## Which code was measured

Commit ids in the evidence and on these pages (`eb13fce`, `9cbb8f1` and others) belong to the development repository.
This repository starts with one commit, so they do not resolve here.

- The gate and the step times in the README ran on `eb13fce`, before the fix.
- The device code, the CPU reference and the run scripts shipped here are those of `9cbb8f1`, apart from two input
  checks added for publication: `evalrun.compare` and `weights.check_state_dict` now refuse a logits file or a
  checkpoint with missing entries. With `9cbb8f1`, one run over the full test split (`new7`) saved the same logits as
  the recorded gate run, bit for bit, in 1450 of 1450 trials.

## Corrections to the record

- `GATES.md` says the rule was registered before the checkpoint was downloaded. That is wrong by about 4 minutes
  ([provenance](../packaging/evidence/provenance/README.md)). The file is left as it was.
- `GATES.md` section 5 lists an eager per-step time among the reported figures. The gate run did not record it
  ([provenance](../packaging/evidence/provenance/README.md)).

## Not done

- No language model, so no words and no word error rate.
- No live signal, feature extraction, server or closed loop.
- No training or recalibration, so no other person and no new session.
- No speed figure from an idle PC, and no run on the ttsim simulator.
