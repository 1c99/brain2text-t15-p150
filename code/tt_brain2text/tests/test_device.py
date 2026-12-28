"""Device test: the streaming step on synthetic weights matches the fp32 mirror (needs ttnn and the p150a)."""

import gc

import pytest

pytestmark = pytest.mark.device
ttnn = pytest.importorskip("ttnn")

import torch

from tt_brain2text import arch, mirror, preprocess, weights
from tt_brain2text._vendor.tt_med_common.device import open_p150
from tt_brain2text._vendor.tt_med_common.metrics import pcc
from tt_brain2text.tt.decoder import DeviceDecoder


def test_traced_trial_matches_mirror():
    torch.manual_seed(0)
    sd = weights.synthetic_state_dict(0, n_days=1)
    lay = weights.layout(sd, 0)
    sm = preprocess.smooth(torch.randn(80, arch.NEURAL_DIM))
    want = mirror.MirrorStream(lay).run(sm)
    with open_p150(trace_region_size=64 << 20) as dev:
        dd = DeviceDecoder(dev, lay)
        try:
            eager = dd.run(sm, traced=False)
            frozen_before = gc.get_freeze_count()
            dd.capture()
            assert gc.get_freeze_count() > frozen_before  # setup objects are out of reach of a full GC pass
            traced = dd.run(sm, traced=True)
        finally:
            dd.release()
        assert gc.get_freeze_count() == 0
    assert torch.equal(eager, traced)
    assert pcc(want, traced) > 0.999
