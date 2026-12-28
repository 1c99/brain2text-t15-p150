"""Host tests: preprocessing, the reference module, the streaming mirror against torch.nn.GRU, CTC, the gate."""

import numpy as np
import pytest
import torch

from tt_brain2text import arch, ctc, evalrun, gate, mirror, preprocess, reference, weights


def small_sd(seed=0, n_days=3):
    return weights.synthetic_state_dict(seed, n_days=n_days)


def test_kernel_matches_scipy():
    scipy = pytest.importorskip("scipy.ndimage")
    inp = np.zeros(arch.SMOOTH_SIZE, dtype=np.float32)
    inp[arch.SMOOTH_SIZE // 2] = 1
    k = scipy.gaussian_filter1d(inp, arch.SMOOTH_STD)
    k = k[k > arch.SMOOTH_MIN]
    k = k / k.sum()
    assert preprocess.TAPS == len(k) == 9
    np.testing.assert_allclose(preprocess.KERNEL, k, rtol=0, atol=2e-7)


def test_smooth_valid_and_patches():
    x = torch.randn(1, 60, arch.NEURAL_DIM)
    s = preprocess.smooth(x)
    assert s.shape == (1, 60 - preprocess.TAPS + 1, arch.NEURAL_DIM)
    # 'valid' correlation by hand at one position
    want = sum(float(preprocess.KERNEL[j]) * x[0, 5 + j, 7] for j in range(preprocess.TAPS))
    assert abs(float(s[0, 5, 7]) - float(want)) < 1e-5
    p = preprocess.patches(s)
    n = arch.n_steps(60, preprocess.TAPS)
    assert p.shape == (1, n, arch.INPUT0)
    k = n - 1
    torch.testing.assert_close(p[0, k].reshape(arch.PATCH, -1), preprocess.patch_bins(s[0], k))


def test_state_dict_shapes():
    full = weights.expected_shapes()
    sd = {k: torch.empty(v, device="meta") for k, v in full.items()}  # names and shapes only
    assert weights.check_state_dict(sd) == []
    assert weights.check_state_dict({("_orig_mod." + k): v for k, v in sd.items()}) == []
    bad = dict(sd)
    bad.pop("h0")
    assert weights.check_state_dict(bad) == ["missing h0"]
    last = (f"day_weights.{arch.N_DAYS - 1}", f"day_biases.{arch.N_DAYS - 1}")
    short = {k: v for k, v in sd.items() if k not in last}
    assert weights.check_state_dict(short) == [f"missing {k}" for k in last]
    n = sum(int(np.prod(v)) for v in full.values())
    assert 44_000_000 < n < 45_000_000  # ~44.3M parameters


def test_mirror_matches_torch_gru_fp64():
    sd = small_sd()
    m = reference.build(sd, torch.float64)
    x = torch.randn(1, 80, arch.NEURAL_DIM, dtype=torch.float64)
    s = preprocess.smooth(x.float()).double()
    ref, stages = m(s, 1, return_stages=True)
    mi = mirror.MirrorStream(weights.layout(sd, 1), torch.float64)
    got = mi.run(s[0])
    assert got.shape == ref[0].shape
    torch.testing.assert_close(got, ref[0], rtol=1e-10, atol=1e-10)
    torch.testing.assert_close(torch.cat(mi.h, 0), stages["h_last"][:, 0], rtol=1e-10, atol=1e-10)


def test_run_trial_bf16_differs_but_close():
    sd = small_sd()
    f32 = reference.build(sd)
    b16 = reference.build(sd, torch.bfloat16)
    x = torch.randn(70, arch.NEURAL_DIM)
    a = reference.run_trial(f32, x, 0)
    b = reference.run_trial(b16, x, 0)
    assert a.dtype == b.dtype == torch.float32 and a.shape == b.shape
    assert not torch.equal(a, b)
    assert gate.trial_metrics(a, b)["pcc"] > 0.95


def test_ctc_and_per():
    lg = np.full((7, arch.CLASSES), -5.0)
    for t, c in enumerate([0, 3, 3, 0, 3, 40, 40]):
        lg[t, c] = 1
    assert ctc.greedy(lg) == [3, 3, 40]
    assert ctc.edit_distance([1, 2, 3], [1, 3]) == 1
    assert ctc.edit_distance([], [1, 2]) == 2
    r = ctc.per([[1, 2, 3], [4]], [[1, 3], [4, 5]])
    assert r["edits"] == 2 and r["phonemes"] == 4 and r["per"] == 0.5


def test_gate_constants_and_types():
    from tt_brain2text._vendor.tt_med_common import gates_v2

    assert gate.K == gates_v2.K
    for name, kind in gate.ROWS.items():
        assert gates_v2.metric_type(name) == kind
        assert gate.FLOORS[kind] == gates_v2.FLOORS[kind]
    assert gate.GATE_SPLIT == "test"


@pytest.mark.parametrize("short", ["ref", "run"])
def test_compare_refuses_a_missing_logits_entry(short):
    files = {k: {"tags": ["a", "b"], "logits": [torch.zeros(3, arch.CLASSES)] * 2} for k in ("ref", "run")}
    files[short]["logits"] = files[short]["logits"][:1]
    with pytest.raises(ValueError):
        evalrun.compare(files["ref"], files["run"])


def test_gate_aggregate_and_verdict():
    from tt_brain2text._vendor.tt_med_common import gates_v2

    torch.manual_seed(0)
    ref = [torch.randn(20, arch.CLASSES) for _ in range(5)]
    near = [r + 1e-4 * torch.randn_like(r) for r in ref]
    far = [r + 1e-1 * torch.randn_like(r) for r in ref]
    agg = lambda xs: gate.aggregate([gate.trial_metrics(r, x) for r, x in zip(ref, xs)])
    ok = gates_v2.Ref("ok", "a" * 64)
    ok2 = gates_v2.Ref("ok", "b" * 64)
    v = gate.verdict(agg(near), agg(far), ok, ok2, "accurate")
    assert v["verdict"] == "PASS" and len(v["rows"]) == len(gate.ROWS)
    v = gate.verdict(agg(far), agg(near), ok, ok2, "accurate")
    assert v["verdict"] == "FAIL"
