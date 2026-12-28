"""The numbers in README.md, and in the model card where it is present, come from the committed evidence, and no page
quotes a CPU time."""

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pytest

from tt_brain2text import weights

ROOT = Path(__file__).resolve().parents[3]
EVIDENCE = ROOT / "packaging/evidence/p150" / "wavefive-r7-9700x"  # the evidence folder (a path segment)
PROVENANCE = ROOT / "packaging/evidence/provenance"
CARD = ROOT / "packaging/hf/MODEL_CARD.md"  # the Hugging Face page; not in the public GitHub tree
DOCS = [ROOT / "README.md", CARD]
PAGES = [*DOCS, EVIDENCE / "README.md", EVIDENCE / "SPEED.md", ROOT / "docs/ENGINEERING.md", ROOT / "CHANGELOG.md"]


def load(name):
    return json.loads((EVIDENCE / name).read_text())


def sci(x):
    return f"{x:.2e}".replace("e-0", "e-")


def expected_fragments() -> list[str]:
    test, val = load("m3/device_accurate_test.json"), load("m3/device_accurate_val.json")
    gate = load("m3/m3_gate_accurate.json")
    rows = {r["key"].rsplit("/", 1)[1]: r for r in gate["test"]["gate"]["rows"]}
    triple = lambda name, f: " | ".join(f(rows[name][k]) for k in ("d_device", "e_ref", "bound"))
    params = sum(int(np.prod(s)) for s in weights.expected_shapes().values())
    out = [
        f"{params / 1e6:.1f} M parameters",
        triple("logits_nrmse_median", lambda x: f"{x:.5f}"),
        triple("logits_nrmse_p95", lambda x: f"{x:.5f}"),
        triple("logits_pcc_min", sci),
        triple("frame_argmax_agreement", lambda x: f"{x:.6f}"),
        triple("greedy_seq_match", lambda x: f"{x:.4f}"),
        f"{100 * rows['greedy_seq_match']['d_device']:.2f} % of test trials",
        f"{gate['test']['trials']} trials",
        f"{test['steps']:,}",
        f"{val['steps']:,}",
        f"{test['step_ms']['median']:.3f}",
        f"{test['step_ms']['p99']:.2f}",
        f"{test['step_ms']['max']:.1f}",
        f"{val['step_ms']['median']:.3f}",
        f"{val['step_ms']['p99']:.2f}",
        f"{val['step_ms']['max']:.1f}",
    ]
    out += [f"{100 * gate['val']['per'][run]['per']:.2f} %" for run in ("fp32", "bf16", "device")]
    return out


@pytest.mark.parametrize("path", DOCS, ids=lambda p: p.name)
def test_numbers_match_evidence(path):
    if not path.exists():
        pytest.skip(f"{path.name} does not ship in this tree")
    text = " ".join(path.read_text().split())  # prose wraps at any space
    gate = load("m3/m3_gate_accurate.json")["test"]["gate"]
    assert gate["verdict"] == "PASS" and {r["verdict"] for r in gate["rows"]} == {"PASS"}
    assert f"PASS on all {len(gate['rows'])} rows" in text
    missing = [s for s in expected_fragments() if s not in text]
    assert not missing, f"{path.name} lacks {missing}"


def gc_freeze_fragments() -> list[str]:
    """The GC freeze A/B as the README and the card quote it, from the run records of gc-freeze-2026-12-26/."""
    d = EVIDENCE / "gc-freeze-2026-12-26"
    names = [f"{side}{i}" for side in ("old", "new") for i in range(1, 8)]
    runs = {n: json.loads((d / f"{n}.json").read_text()) for n in names}
    old, new = [r for n, r in runs.items() if n.startswith("old")], [r for n, r in runs.items() if n.startswith("new")]
    # only new7 ran the final code; every run kept the recorded logits; each old run had one gen-2 pass, no new run one
    assert [n for n, r in runs.items() if r["commit"] == "9cbb8f1"] == ["new7"]
    assert all(r["logits"]["bit_identical_trials"] == r["logits"]["trials"] == 1450 for r in runs.values())
    assert all(r["gc"]["passes_in_window"]["2"] == 1 and len(r["steps_over_5ms"]) == 1 for r in old)
    assert all(r["gc"]["passes_in_window"]["2"] == 0 and not r["steps_over_5ms"] for r in new)
    ms = lambda rs, k: [r["step_ms"][k] for r in rs]
    gen2 = [r["gc"]["longest_pass_ms"]["2"] for r in old]
    rise = {i: runs[f"new{i}"]["step_ms"]["p99.9"] - runs[f"old{i}"]["step_ms"]["p99.9"] for i in range(1, 8)}
    n7, o7 = runs["new7"]["step_ms"], runs["old7"]["step_ms"]
    return [
        f"{min(ms(old, 'max')):.1f} to {max(ms(old, 'max')):.1f} ms in the old runs",
        f"{min(ms(new, 'max')):.2f} to {max(ms(new, 'max')):.2f} ms in the new runs",
        f"one gen-2 pass ({min(gen2):.2f} to {max(gen2):.2f} ms)",
        f"{min(ms(runs.values(), 'median')):.3f} to {max(ms(runs.values(), 'median')):.3f} ms on both sides",
        f"{max(rise.values()):.3f} ms (pair {max(rise, key=rise.get)})",
        f"{n7['max']:.2f} ms against {o7['max']:.2f} ms",
        f"median {n7['median']:.3f} against {o7['median']:.3f} ms",
        f"p99 {n7['p99']:.3f} against {o7['p99']:.3f} ms",
        f"p99.9 {n7['p99.9']:.3f} against {o7['p99.9']:.3f} ms",
        "only the rare stall is gone",
        "`new7`, ran the final code `9cbb8f1`",
        "(`new7`: 1450/1450)",
        "not a quiet-host",
    ]


def test_gc_freeze_text_matches_evidence():
    text = " ".join((ROOT / "README.md").read_text().split())
    missing = [s for s in gc_freeze_fragments() if s not in text]
    assert not missing, f"README.md lacks {missing}"
    assert "not investigated" not in text and "unexplained" not in text


def test_card_gc_freeze_text_matches_evidence():
    """The card is the short page: the same A/B facts, in fewer words."""
    if not CARD.exists():
        pytest.skip(f"{CARD.name} does not ship in this tree")
    fr = gc_freeze_fragments()
    old_range, new_range = fr[0].removesuffix(" in the old runs"), fr[1].removesuffix(" in the new runs")
    text = " ".join(CARD.read_text().split())
    want = [f"{old_range} in the old runs and {new_range} in the new runs", "Medians and p99 are about the same; only the rare stall is gone",
            "Only the run `new7` used the final code `9cbb8f1`", "not a quiet-host"]
    missing = [s for s in want if s not in text]
    assert not missing, f"{CARD.name} lacks {missing}"


def cpu_times() -> list[str]:
    """The CPU run times the records hold, written the ways a page would quote them: each reference run's seconds, the
    fp32 reference's time per step over the test split, the M1 run's seconds and the two one-step host times."""
    log = (EVIDENCE / "m3/m1m3_run.log").read_text()
    runs = re.findall(r'"role": "(fp32|bf16)", "split": "(val|test)".*?"seconds": ([0-9.]+), "trials": \d+, '
                      r'"steps": (\d+)', log)
    assert len(runs) == 4
    out = [f"{float(s):.1f}" for _, _, s, _ in runs]
    out += [f"{float(s) / int(n) * 1e3:.2f} ms" for role, split, s, n in runs if (role, split) == ("fp32", "test")]
    out.append(f"{load('m1/m1_per.json')['meta']['seconds']:.1f}")
    for name in ("m2_real/m2_step.json", "m2_synthetic/m2_step.json"):
        out.append(f"{load(name)['cpu_mirror_fp32_step_ms']:.1f} ms")
    return out


@pytest.mark.parametrize("path", PAGES, ids=lambda p: p.name)
def test_no_page_quotes_a_cpu_time(path):
    if not path.exists():
        pytest.skip(f"{path.name} does not ship in this tree")
    text = " ".join(path.read_text().split())
    found = [s for s in cpu_times() if re.search(rf"(?<![0-9.]){re.escape(s)}(?![0-9])", text)]
    assert not found, f"{path.name} quotes CPU times {found}"
    if path in DOCS:
        assert "No speed-up over a CPU is claimed" in text


def test_speed_page_matches_the_records():
    """SPEED.md quotes the gated run's device times and pins the run records that hold CPU times."""
    text = (EVIDENCE / "SPEED.md").read_text()
    for split in ("test", "val"):
        d = load(f"m3/device_accurate_{split}.json")
        s = d["step_ms"]
        row = f"| {split} | {d['steps']:,} | {s['median']:.3f} | {s['p99']:.2f} | {s['max']:.1f} |"
        assert row in text
    pins = dict(re.findall(r"^\| `([^`]+)` \|[^|]*\| `([0-9a-f]{64})` \|$", text, re.M))
    assert sorted(pins) == ["m1/m1_per.json", "m2_real/m2_step.json", "m2_synthetic/m2_step.json", "m3/m1m3_run.log"]
    changed = [f for f, digest in pins.items() if hashlib.sha256((EVIDENCE / f).read_bytes()).hexdigest() != digest]
    assert not changed, f"records differ from their pins: {changed}"


def test_changelog_and_evidence_note_keep_the_limits():
    """The CHANGELOG quotes the A/B with its loaded-PC label and the one final-code run; the gated run's cause is
    written as inferred there and in the note appended to the evidence README."""
    fr = gc_freeze_fragments()
    text = " ".join((ROOT / "CHANGELOG.md").read_text().split())
    want = [fr[0], fr[1], fr[5], "`new7`, ran the final code `9cbb8f1`", "not a quiet-host", "this is inferred",
            "101.7 ms in the gated run", "both on the shared, loaded test PC", "no equivalence test was done"]
    missing = [s for s in want if s not in text]
    assert not missing, f"CHANGELOG.md lacks {missing}"
    notes = (EVIDENCE / "README.md").read_text().split("## Notes added 2026-12-26", 1)[1]
    assert "is inferred to be a Python generation-2 garbage-collection pass" in " ".join(notes.split())
    assert "found later" not in notes

def test_data_zip_members_back_the_disk_figure():
    """REPRODUCE.md's count and size of the extracted files come from the committed listing of the data zip."""
    d = json.loads((PROVENANCE / "data_zip_members.json").read_text())
    listing = json.loads((PROVENANCE / "dryad_listing.json").read_text())
    assert d["zip_sha256"] == {f["path"]: f["digest"] for f in listing["files"]}[d["zip"]]
    assert d["count"] == len(d["members"]) == len({name for name, _ in d["members"]})
    assert d["total_bytes"] == sum(size for _, size in d["members"])
    assert all(name.endswith(("/data_val.hdf5", "/data_test.hdf5")) for name, _ in d["members"])
    text = " ".join((ROOT / "docs/REPRODUCE.md").read_text().split())
    assert f"{d['count']} files, {d['total_bytes']:,} bytes" in text


def test_gate_files_are_those_of_the_gate_commit():
    """gate_commit.txt records the blob ids of the gate files at the commit that registered the gate."""
    pins = re.findall(r"^blob +([0-9a-f]{40}) +(\S+)$", (PROVENANCE / "gate_commit.txt").read_text(), re.M)
    assert [path for _, path in pins] == ["docs/GATES.md", "code/tt_brain2text/gate.py"]
    for digest, path in pins:
        data = (ROOT / path).read_bytes()
        assert hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest() == digest, path


def test_input_files_match_dryad_listing():
    listing = json.loads((PROVENANCE / "dryad_listing.json").read_text())
    log = (PROVENANCE / "dl.log").read_text()
    computed = {name: digest for digest, name in re.findall(r"^([0-9a-f]{64})\s+\S+/(\S+)$", log, re.M)}
    assert computed == {f["path"]: f["digest"] for f in listing["files"]}
    gates = (ROOT / "docs/GATES.md").read_text()
    assert all(digest in gates for digest in computed.values())
    # the pins a user checks the downloads against: NOTICE always ships, README.md in the public tree
    for doc in (ROOT / "NOTICE", ROOT / "README.md"):
        if doc.exists():
            assert all(digest in doc.read_text() for digest in computed.values()), doc.name
