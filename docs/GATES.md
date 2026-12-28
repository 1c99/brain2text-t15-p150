# M3 accuracy gate: pre-registration

Status: registered 2026-12-24, before the checkpoint was downloaded. No real-weight output exists yet, on any machine.
This file and the constants in `code/tt_brain2text/gate.py` (`K`, `FLOORS`, `GATE_SPLIT`, `ROWS`) are fixed; the host
test `test_gate_constants_and_types` checks the code against the v2 rule. They are not edited after the measured run.
The first complete run is the result, PASS or FAIL. A rerun is allowed only after an infrastructure fault (card hang,
process killed for memory), and the faulted run is kept in the evidence too. A change before the first output exists
is an amendment at the end of this file, dated, with its reason.

The rule is the project's v2 rule (`ports/GATES_V2_PREREG.md`): the device may be at most 1.5 times as far from the
fp32 CPU output as a bf16 CPU run is, plus a floor. Speed is reported, not gated.

## 1. Inputs
- Checkpoint: `t15_pretrained_rnn_baseline.zip` from Dryad doi:10.5061/dryad.dncjsxm85 (CC0), sha256
  `04ab2275eeb48abad9b4011dde6f7c9e5dd9f643b8a677c1ba5e06dc53bb4111` (the Dryad listing), read with
  `torch.load(weights_only=True)`; its state dict must match `weights.expected_shapes()` exactly.
- Data: `t15_copyTask_neuralData.zip` from the same dataset, sha256
  `fb828fa7ef937aca405d6912addc876f6747f75a8a1711f6d2052aacf34ec5b5`.
- Gate split: **test**, every trial of every session that has a `data_test.hdf5`, in `data.load_split` order. The
  test split has no labels and was used neither for training nor for picking the checkpoint (the baseline keeps the
  best checkpoint by validation PER), so it is held out in both senses. The gate needs no labels.
- Trial i of the split is session `s`, day layer `SESSIONS.index(s)`, as in the checkpoint's session list. The
  checkpoint's own `args.yaml` session list must equal `arch.SESSIONS`; if it does not, the run stops.

## 2. The three runs
| run | what runs |
|---|---|
| `fp32` | `reference.T15Decoder` in float32 on the CPU: the day layer, softsign, patching, `torch.nn.GRU` (5 layers), the head |
| `bf16` | the same module after `.to(torch.bfloat16)`, the smoothed features cast to bfloat16, every op in bfloat16; logits cast back to float32 |
| `device` | `tt.decoder.DeviceDecoder`, profile `accurate`, on the p150a: one traced streaming step per patch, the 5 hidden states on the device |

All three share the host preprocessing, in float32: `preprocess.smooth` (Gaussian, std 2 bins, 9 taps, 'valid').
The device run gets the same 14 smoothed bins per step that `preprocess.patches` gives the CPU runs.

Profile `accurate`: matmul weights bfloat16 (day layer, the 10 GRU gate matrices, the head); biases fp32; matmuls
HiFi4 with fp32 accumulation, fp32 activations in and out; softsign, sigmoid (`sigmoid_accurate`), tanh, the state
update `n + z * (h - n)` and the five hidden states in fp32. Each trial starts from `h0` (`reset()`); the trace is
captured once on a warm-up input before the first gate trial, and every gate trial is replayed from it.

CPU runs use the canonical v2 environment (`refmanifest.CANONICAL_ENV`: `ATEN_CPU_CAPABILITY=avx2`,
`MKL_CBWR=AVX2,STRICT`, `ONEDNN_MAX_CPU_ISA=AVX2`, 8 threads, torch 2.11.0+cpu of the WAVEFIVE tt-metal Python
environment), and write `reference_manifest.v2.json` with `tensor_sha256` of the concatenated logits of the split.

## 3. Metrics
For each trial, the run's logits `x` (N x 41) against ref_fp32's `r` (`gate.trial_metrics`):
- `nrmse`: rms(x - r) / std(r), over all N x 41 values of the trial;
- `pcc`: Pearson correlation of the trial's N x 41 values;
- the per-step argmax class, and the greedy CTC phoneme sequence (argmax, merge repeats, drop blanks).

## 4. The gate
`e_ref` is the bf16 run's value, `d_dev` the device's; each row passes iff `d_dev <= 1.5 * e_ref + floor`:

| row | aggregation over the test trials | v2 type | floor |
|---|---|---|---|
| `logits_nrmse_median` | median of the per-trial NRMSE | relative_error | 2e-3 |
| `logits_nrmse_p95` | 95th percentile (numpy linear) of the per-trial NRMSE | relative_error | 2e-3 |
| `logits_pcc_min` | minimum per-trial PCC, distance `1 - pcc` | similarity | 1e-5 |
| `frame_argmax_agreement` | steps whose argmax equals fp32's, pooled over trials, distance `1 - a` | agreement | 1e-3 |
| `greedy_seq_match` | fraction of trials whose greedy phoneme sequence equals fp32's, distance `1 - a` | agreement | 1e-3 |

The verdict is PASS iff all five rows pass; a missing or non-finite value fails its row; the v2 NO-DATA and
INCONCLUSIVE cases of `GATES_V2_PREREG.md` section 4 apply as written.

## 5. Reported, not gated
- Phoneme error rate (greedy CTC, aggregate edits over true phonemes) of fp32, bf16 and device on the **val** split
  (the split with labels), and the same five metrics as section 4 on val.
- M1 reproduction check (fixed now): the upstream README states the baseline "should achieve an aggregate phoneme
  error rate of 10.1 % on the validation partition". M1 reports REPRODUCED iff the fp32 run's aggregate greedy PER
  on the full val split is within 10.1 +- 1.0 percentage points, else NOT REPRODUCED (then the cause is found
  before any device claim). A first look on a small val subset is reported as such and is not the M1 result.
- Device timing: per-step latency of the traced step (host write of the 14 bins, replay, read of the logits),
  median and p99 over all gate steps, and the real-time margin against the 80 ms of signal each step covers (and
  against one 20 ms bin). Eager per-step time and CPU fp32 per-step time on the same PC for context.
- Language-model stages (n-gram, LLM rescoring) are out of scope; no word error rate is claimed.

## Amendments
None.
