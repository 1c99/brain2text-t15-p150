"""Host tests of the GC freeze around a captured trace (no card: ttnn is replaced by a mock). They look at the real
GC state: gc.get_objects() leaves out the permanent generation, so an object missing from it is frozen."""

import contextlib
import gc
import importlib
import sys
from pathlib import Path
from unittest import mock

import pytest
import torch  # noqa: F401  (must be in sys.modules before patch.dict snapshots it)

from tt_brain2text import arch

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"


@pytest.fixture
def fake_ttnn():
    """The decoder module imported against a mock ttnn; sys.modules is restored afterwards. The GC is left alone."""
    with mock.patch.dict(sys.modules, {"ttnn": mock.MagicMock()}):
        sys.modules.pop("tt_brain2text.tt.decoder", None)
        importlib.import_module("tt_brain2text.tt.decoder")
        yield sys.modules["ttnn"]


def decoder():
    cls = sys.modules["tt_brain2text.tt.decoder"].DeviceDecoder
    dd = cls.__new__(cls)
    dd.device, dd.trace_id, dd.inp, dd._step = None, None, None, lambda *a: None
    return dd


def frozen(obj) -> bool:
    return not any(o is obj for o in gc.get_objects())


def test_capture_freezes_and_release_unfreezes(fake_ttnn):
    probe, before = [], gc.get_freeze_count()
    dd = decoder()
    assert not frozen(probe)
    dd.capture()
    assert frozen(probe) and gc.get_freeze_count() > before
    dd.release()
    assert gc.get_freeze_count() == 0 and not frozen(probe)


@pytest.mark.parametrize("order", [(0, 1), (1, 0)])
def test_two_decoders_both_freeze_and_the_last_release_unfreezes(fake_ttnn, order):
    dds = [decoder(), decoder()]
    dds[0].capture()
    between = []  # stands for the second decoder's setup objects
    assert not frozen(between)
    dds[1].capture()
    assert frozen(between)
    dds[order[0]].release()
    dds[order[0]].release()  # releasing twice must not count twice
    assert frozen(between)
    dds[order[1]].release()
    assert gc.get_freeze_count() == 0


def test_repeated_capture_needs_one_release(fake_ttnn):
    dd = decoder()
    dd.capture()
    dd.capture()
    dd.release()
    assert gc.get_freeze_count() == 0
    assert fake_ttnn.begin_trace_capture.call_count == 1


def test_unfrozen_even_if_releasing_the_trace_fails(fake_ttnn):
    fake_ttnn.release_trace.side_effect = RuntimeError("card")
    dd = decoder()
    dd.capture()
    with pytest.raises(RuntimeError):
        dd.release()
    assert gc.get_freeze_count() == 0


def test_device_eval_releases_when_a_step_raises(fake_ttnn, tmp_path, monkeypatch):
    pytest.importorskip("h5py")
    from test_scripts import make_ckpt, make_data

    make_data(tmp_path / "data", arch.SESSIONS[1:2], "test", 1, False, 0)
    make_ckpt(tmp_path / "ckpt.zip")
    cls = sys.modules["tt_brain2text.tt.decoder"].DeviceDecoder
    monkeypatch.setattr(cls, "step", mock.Mock(side_effect=RuntimeError("step failed")))
    device = importlib.import_module("tt_brain2text._vendor.tt_med_common.device")
    monkeypatch.setattr(device, "open_p150", lambda **kw: contextlib.nullcontext())
    script = SCRIPTS / "device_eval.py"
    monkeypatch.setattr(sys, "argv", [str(script), str(SCRIPTS.parent), "--ckpt", str(tmp_path / "ckpt.zip"),
                                      "--data", str(tmp_path / "data"), "--split", "test", "--smoke"])
    monkeypatch.setattr(sys, "path", list(sys.path))
    with pytest.raises(RuntimeError, match="step failed"):
        exec(compile(script.read_text(), str(script), "exec"), {"__name__": "__main__", "__file__": str(script)})
    assert fake_ttnn.release_trace.call_count == 1
    assert gc.get_freeze_count() == 0
