"""reproduce.sh without a card or data (docs/REPRODUCE.md; the guard rules of code/tt_brain2text/repro_guard.py).

--dry-run prints the whole chain in order and writes nothing. The steps run in a scratch clone the script made, never
in a checkout. Every refused work folder, clone, data folder or output file leaves the committed record's bytes and
modification times unchanged. Each test runs the script of a disposable clone of this checkout (`src`), so a guard
that failed could not touch this checkout. The fake zips have the listed sizes; the data zip is a small real zip
behind a sparse run of zero bytes (zipfile reads past prepended data), so its listing can be read but its sha256 is
wrong, and a real run that got past every guard would stop at the sha256 check.
"""

import io
import json
import os
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

from tt_brain2text import repro_guard

ROOT = Path(__file__).resolve().parents[3]
LISTING = {f["path"]: f for f in json.loads((ROOT / "packaging/evidence/provenance/dryad_listing.json").read_text())
           ["files"]}
ME = ("-c", "user.name=1c99", "-c", "user.email=1c99@users.noreply.github.com")
MEMBERS = {"hdf5_data_final/s1/data_val.hdf5": b"v" * 10, "hdf5_data_final/s1/data_test.hdf5": b"t" * 12}


def git(cwd, *args):
    return subprocess.run(["git", "-C", str(cwd), *args], capture_output=True, text=True, check=True).stdout.strip()


def ev_of(repo: Path) -> str:
    """The evidence folder, relative and ending in '/' (one folder under packaging/evidence/p150/)."""
    (folder,) = (repo / "packaging/evidence/p150").iterdir()
    return f"packaging/evidence/p150/{folder.name}/"


@pytest.fixture
def tmp(tmp_path):
    if repro_guard._git_tree(tmp_path) is not None:
        pytest.skip(f"{tmp_path} lies in a git work tree, so no folder here counts as outside git")
    return tmp_path


def checkout(dest: Path) -> Path:
    """A full clone of this checkout, with this checkout's reproduce.sh and guard committed if they differ."""
    subprocess.run(["git", "clone", "-q", "--no-hardlinks", str(ROOT), str(dest)], check=True)
    for rel in ("reproduce.sh", "code/tt_brain2text/repro_guard.py"):
        shutil.copy2(ROOT / rel, dest / rel)
    if git(dest, "status", "--porcelain"):
        git(dest, "add", "-A")
        git(dest, *ME, "commit", "-q", "-m", "the tested reproduce.sh")
    return dest


@pytest.fixture
def src(tmp):
    return checkout(tmp / "src")


def scratch(repo: Path, work: Path) -> Path:
    """The scratch clone as reproduce.sh makes it: no hard links, detached at the checkout's HEAD, no remote, marked."""
    clone, sha = work / "clone", git(repo, "rev-parse", "HEAD")
    subprocess.run(["git", "clone", "-q", "--no-hardlinks", "--no-checkout", str(repo), str(clone)], check=True)
    git(clone, "checkout", "-q", "--detach", sha)
    git(clone, "remote", "remove", "origin")
    git(clone, "config", "--local", repro_guard.MARK, sha)
    return clone


def zips(tmp: Path):
    ck, dz = tmp / "t15_pretrained_rnn_baseline.zip", tmp / "t15_copyTask_neuralData.zip"
    with open(ck, "wb") as f:
        f.truncate(LISTING[ck.name]["size"])
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for name, data in MEMBERS.items():
            z.writestr(name, data)
    tail = buf.getvalue()
    with open(dz, "wb") as f:
        f.truncate(LISTING[dz.name]["size"] - len(tail))
        f.seek(0, 2)
        f.write(tail)
    assert dz.stat().st_size == LISTING[dz.name]["size"]
    return ck, dz


def run(repo: Path, *args, work=None, cwd=None, pwd=None):
    env = {k: v for k, v in os.environ.items() if k not in ("TT_DISPATCH_CORE_TYPE", "TT_METAL_HOME", "PWD")}
    env["PYTHON"] = sys.executable
    if pwd is not None:
        env["PWD"] = str(pwd)  # bash keeps a logical $PWD (through a link) when it names the working directory
    cmd = ["bash", str(repo / "reproduce.sh"), *map(str, args)] + ([] if work is None else ["--work", str(work)])
    return subprocess.run(cmd, cwd=cwd or repo, env=env, capture_output=True, text=True, timeout=600)


def record(repo: Path) -> dict:
    """Bytes and modification time of every committed file of the record."""
    out = {}
    for rel in git(repo, "ls-files", "--", "packaging/evidence").splitlines():
        p = repo / rel
        out[rel] = (p.read_bytes(), p.stat().st_mtime_ns)
    return out


def scripts(stdout):
    """The step commands of a dry run, as the script name each runs."""
    return [line.split("code/scripts/")[1].split()[0] for line in stdout.splitlines()
            if line.startswith("  $ ") and "code/scripts/" in line]


def refused(repo: Path, message: str, *args, work=None, cwd=None, pwd=None, watch=()):
    """A real run is refused with exit 2 and `message`, before any zip is hashed; the record and `watch` are
    unchanged."""
    before = record(repo), {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in watch}
    p = run(repo, *args, work=work, cwd=cwd, pwd=pwd)
    assert p.returncode == 2, (p.stdout, p.stderr)
    assert message in p.stderr, p.stderr
    assert "WRONG SHA256" not in p.stderr and "step clone" not in p.stdout
    assert (record(repo), {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in watch}) == before
    return p


# --- the chain ---------------------------------------------------------------------------------------------------

def test_dry_run_missing_inputs(src, tmp):
    p = run(src, "--ckpt", tmp / "a.zip", "--data-zip", tmp / "b.zip", "--dry-run", work=tmp / "work")
    assert p.returncode == 1
    for name in LISTING:
        assert f"MISSING {name}" in p.stderr
    assert "Download it by hand from Dryad doi:10.5061/dryad.dncjsxm85" in p.stderr
    assert "m3_gate.py" in p.stdout  # the plan is still printed in full
    assert not (tmp / "work").exists()


def test_dry_run_prints_the_chain_in_order(src, tmp):
    ck, dz = zips(tmp)
    p = run(src, "--ckpt", ck, "--data-zip", dz, "--dry-run", work=tmp / "work")
    assert p.returncode in (0, 1), p.stderr  # 1 where this host has no ttnn or not the canonical CPU environment
    assert "sha256 of both zips (not read in --dry-run)" in p.stdout and "WRONG" not in p.stderr
    assert scripts(p.stdout) == ["refs.py", "refs.py", "m1_per.py", "device_eval.py", "device_eval.py", "m3_gate.py"]
    cmds = [line for line in p.stdout.splitlines() if line.startswith("  $ ")]
    clone = str(Path(os.path.realpath(tmp)) / "work/clone")
    assert f"git clone -q --no-hardlinks --no-checkout {os.path.realpath(src)} {clone}" in cmds[1]
    assert f"config --local {repro_guard.MARK} {git(src, 'rev-parse', 'HEAD')}" in cmds[4]
    steps = [c for c in cmds if "code/scripts/" in c]
    # every step runs the clone's code and writes into the clone, never into the checkout
    assert all(f"{clone}/code/scripts/" in c and f"{src}/code" not in c for c in steps)
    assert "--split val" in steps[0] and "--split test" in steps[1] and f"{clone}/packaging/" in steps[2]
    assert "--split test" in steps[3] and "--split val" in steps[4]
    assert "MKL_CBWR=AVX2" in steps[0] and "OMP_NUM_THREADS=8" in steps[0]
    assert "TT_DISPATCH_CORE_TYPE=worker" in steps[3]
    assert "dev/" not in p.stdout
    assert not (tmp / "work").exists()


def test_steps_selects_part_of_the_chain(src, tmp):
    ck, dz = zips(tmp)
    p = run(src, "--ckpt", ck, "--data-zip", dz, "--steps", "device,gate", "--dry-run", work=tmp / "work")
    assert scripts(p.stdout) == ["device_eval.py", "device_eval.py", "m3_gate.py"]
    # the gate reads references that only an earlier call can have left in the clone
    assert "step gate needs eval/cache/ref_fp32_test.pt in the clone" in p.stderr
    p = run(src, "--ckpt", ck, "--data-zip", dz, "--steps", "gate", "--dry-run", work=tmp / "work")
    assert "re-scores the references and device logits an earlier call left" in p.stdout


def test_missing_input_stops_a_real_run_before_anything_is_written(src, tmp):
    p = run(src, "--ckpt", tmp / "a.zip", "--data-zip", tmp / "b.zip", work=tmp / "work")
    assert p.returncode == 2
    assert "MISSING t15_pretrained_rnn_baseline.zip" in p.stderr
    assert "step clone" not in p.stdout and "step refs" not in p.stdout
    assert not (tmp / "work").exists()


def gate_inputs(clone: Path):
    (clone / "eval/cache").mkdir(parents=True)
    for name in ("ref_fp32_test.pt", "ref_bf16_test.pt", "device_accurate_test.pt"):
        (clone / "eval/cache" / name).write_bytes(b"from an earlier call")
    manifest = clone / ev_of(clone) / "refs/reference_manifest.v2.json"
    manifest.parent.mkdir(exist_ok=True)
    if not manifest.exists():
        manifest.write_text("{}\n")


def test_wrong_sha256_stops_before_any_step(src, tmp):
    # --steps gate needs no ttnn and no canonical CPU environment, so every check before the sha256 passes on any host
    ck, dz = zips(tmp)
    clone = scratch(src, tmp / "work")
    gate_inputs(clone)
    gate = clone / ev_of(clone) / "m3/m3_gate_accurate.json"
    before = (gate.read_bytes(), gate.stat().st_mtime_ns)
    p = run(src, "--ckpt", ck, "--data-zip", dz, "--steps", "gate", work=tmp / "work")
    assert p.returncode == 2
    assert "WRONG SHA256" in p.stderr and "t15_pretrained_rnn_baseline.zip" in p.stderr
    assert "step extract" not in p.stdout and "step gate" not in p.stdout
    assert not (tmp / "work/hdf5_data_final").exists()
    assert (gate.read_bytes(), gate.stat().st_mtime_ns) == before


def test_output_list_matches_the_scripts():
    """repro_guard.step_outputs is the list of files the steps write; it must follow the write sites of the scripts."""
    ev = ev_of(ROOT)
    s = {n: (ROOT / "code/scripts" / n).read_text() for n in ("refs.py", "m1_per.py", "device_eval.py", "m3_gate.py")}
    sh = (ROOT / "reproduce.sh").read_text()
    writes = {n: len(re.findall(r"\.write_text\(|evalrun\.save\(|torch\.save\(|np\.save|open\([^)]*['\"][wax]", t))
              for n, t in s.items()}
    assert writes == {"refs.py": 2, "m1_per.py": 1, "device_eval.py": 2, "m3_gate.py": 1}
    assert 'cache / f"ref_{role}_{args.split}.pt"' in s["refs.py"] and 'default="fp32,bf16"' in s["refs.py"]
    assert "refs/reference_manifest.v2.json" in s["refs.py"]
    assert 'f"device_{args.profile}_{args.split}.pt"' in s["device_eval.py"]
    assert 'f"device_{args.profile}_{args.split}.json"' in s["device_eval.py"]
    assert 'f"m3_gate_{args.profile}.json"' in s["m3_gate.py"]
    assert all('default="accurate"' in s[n] for n in ("device_eval.py", "m3_gate.py"))
    assert '--out "$CLONE/${EV}m1/m1_per.json"' in sh
    assert "for split in val test" in sh and "for split in test val" in sh
    assert all(f"precheck {step}" in sh for step in ("refs", "m1", "device", "gate"))
    table = repro_guard.step_outputs(ev)
    assert table == {
        "refs": [f"eval/cache/ref_{r}_{s}.pt" for s in ("val", "test") for r in ("fp32", "bf16")]
        + [ev + "refs/reference_manifest.v2.json"],
        "m1": [ev + "m1/m1_per.json"],
        "device": ["eval/cache/device_accurate_val.pt", "eval/cache/device_accurate_test.pt",
                   ev + "m3/device_accurate_val.json", ev + "m3/device_accurate_test.json"],
        "gate": [ev + "m3/m3_gate_accurate.json"],
    }


# --- work folders that are refused -------------------------------------------------------------------------------

def test_refuses_the_checkout_and_its_folders(src, tmp):
    ck, dz = zips(tmp)
    ev = ev_of(src)
    for work in (src, src / ev, src / ev / "m3", src / ev / "m1", src / "packaging/evidence/provenance",
                 src / "docs", src / "code", src / "packaging/x"):
        refused(src, "lies in the git work tree", "--ckpt", ck, "--data-zip", dz, work=work)
    refused(src, "lies in the git work tree", "--ckpt", ck, "--data-zip", dz, work="./packaging/x")


def test_refuses_dotdot_before_any_normalisation(src, tmp):
    ck, dz = zips(tmp)
    link = tmp / "L"
    link.symlink_to(src / ev_of(src) / "m3")
    for work in ("code/../packaging/x", "L/../m1", "L/../m3", f"{link}/../m1"):
        refused(src, "has a '..' component", "--ckpt", ck, "--data-zip", dz, work=work, cwd=tmp)
    # typed from a shell whose $PWD is inside the link
    refused(src, "has a '..' component", "--ckpt", ck, "--data-zip", dz, work="../m1", cwd=link, pwd=link)
    refused(src, "lies in the git work tree", "--ckpt", ck, "--data-zip", dz, work="x", cwd=link, pwd=link)
    assert not (src / ev_of(src) / "m3/x").exists()


def test_refuses_a_case_variant_of_the_checkout(src, tmp):
    variant = src.parent / src.name.upper()
    if not variant.exists():
        pytest.skip("case-sensitive file system: the case variant is another folder (checked on the Mac directly)")
    ck, dz = zips(tmp)
    refused(src, "lies in the git work tree", "--ckpt", ck, "--data-zip", dz, work=variant / "packaging/x")


def test_refuses_another_clone(src, tmp):
    ck, dz = zips(tmp)
    other = tmp / "other"
    (other / "packaging/evidence/x").mkdir(parents=True)
    git(tmp, "init", "-q", str(other))
    (other / ".gitignore").write_text("eval/repro/\n")
    (other / "eval/repro").mkdir(parents=True)
    for work in (other / "packaging/evidence/x", other / "eval/repro"):
        refused(src, "lies in the git work tree", "--ckpt", ck, "--data-zip", dz, work=work)


def test_refuses_links_into_the_record(src, tmp):
    ck, dz = zips(tmp)
    m3 = src / ev_of(src) / "m3"
    (tmp / "s").symlink_to(m3)
    (tmp / "d").symlink_to(m3 / "new")  # dangling
    (tmp / "p").symlink_to(src / "packaging")
    for work in (tmp / "s", tmp / "d", tmp / "p/x"):
        refused(src, "lies in the git work tree", "--ckpt", ck, "--data-zip", dz, work=work)
    assert not (m3 / "new").exists()


def test_refuses_eval_linked_into_the_evidence(src, tmp):
    ck, dz = zips(tmp)
    (src / "eval").symlink_to(src / ev_of(src))
    refused(src, "is a symbolic link", "--ckpt", ck, "--data-zip", dz)  # the default --work
    refused(src, "is a symbolic link", "--ckpt", ck, "--data-zip", dz, work=src / "eval/repro")
    assert not (src / ev_of(src) / "repro").exists()


# --- scratch clones that are refused -----------------------------------------------------------------------------

def test_refuses_the_checkout_as_its_own_clone(tmp):
    ck, dz = zips(tmp)
    co = checkout(tmp / "p/clone")  # a checkout in a folder named clone
    refused(co, "has a '..' component", "--ckpt", ck, "--data-zip", dz, work="..")
    refused(co, "is this checkout or contains it", "--ckpt", ck, "--data-zip", dz, work=tmp / "p")


def test_refuses_a_clone_link_to_the_checkout(src, tmp):
    ck, dz = zips(tmp)
    (tmp / "work").mkdir()
    (tmp / "work/clone").symlink_to(src)
    refused(src, "is a symbolic link", "--ckpt", ck, "--data-zip", dz, work=tmp / "work")


def test_refuses_another_checkout_at_the_same_commit(src, tmp):
    ck, dz = zips(tmp)
    other = tmp / "work/clone"
    subprocess.run(["git", "clone", "-q", "--no-hardlinks", str(src), str(other)], check=True)
    assert git(other, "rev-parse", "HEAD") == git(src, "rev-parse", "HEAD") and not git(other, "status", "--porcelain")
    before = record(other)
    refused(src, "was not made by reproduce.sh", "--ckpt", ck, "--data-zip", dz, work=tmp / "work")
    assert record(other) == before


def test_refuses_a_clone_at_another_commit(src, tmp):
    ck, dz = zips(tmp)
    clone = scratch(src, tmp / "work")
    git(clone, *ME, "commit", "-q", "--allow-empty", "-m", "other")  # a commit in the temporary clone only
    refused(src, "is not at", "--ckpt", ck, "--data-zip", dz, work=tmp / "work")


# --- output files and data folders that are refused --------------------------------------------------------------

def test_refuses_earlier_outputs_and_links_in_the_clone(src, tmp):
    ck, dz = zips(tmp)
    clone = scratch(src, tmp / "work")
    ev = ev_of(clone)
    cache, other = clone / "eval/cache", tmp / "elsewhere"
    other.mkdir()

    def case(message, steps, prepare, undo):
        prepare()
        refused(src, message, "--ckpt", ck, "--data-zip", dz, "--steps", steps, work=tmp / "work",
                watch=[clone / ev / "m3/m3_gate_accurate.json", clone / ev / "m1/m1_per.json"])
        undo()

    cache.mkdir(parents=True)
    out = cache / "device_accurate_test.pt"
    case("already holds eval/cache/device_accurate_test.pt from an earlier call", "device,gate",
         lambda: out.write_bytes(b"from an earlier call"), out.unlink)
    case("is not a plain file", "device,gate", lambda: out.symlink_to(other / "x.pt"), out.unlink)
    case("is not a plain file", "refs", lambda: (cache / "ref_fp32_val.pt").mkdir(),
         lambda: (cache / "ref_fp32_val.pt").rmdir())
    cache.rmdir()
    case("is a symbolic link", "refs", lambda: cache.symlink_to(other), cache.unlink)
    gate = clone / ev / "m3/m3_gate_accurate.json"
    case("has another hard link", "gate", lambda: os.link(gate, tmp / "hardlink.json"),
         lambda: (tmp / "hardlink.json").unlink())
    saved = gate.read_bytes()
    case("already holds " + ev + "m3/m3_gate_accurate.json from an earlier call", "gate",
         lambda: gate.write_text("{}\n"), lambda: gate.write_bytes(saved))
    m1 = clone / ev / "m1/m1_per.json"
    saved_m1 = m1.read_bytes()
    case("already holds " + ev + "m1/m1_per.json", "m1", lambda: m1.write_text("{}\n"),
         lambda: m1.write_bytes(saved_m1))


def test_refuses_a_partial_extraction(src, tmp):
    ck, dz = zips(tmp)
    part = tmp / "work/hdf5_data_final/s1/data_val.hdf5"
    part.parent.mkdir(parents=True)
    part.write_bytes(MEMBERS["hdf5_data_final/s1/data_val.hdf5"])
    refused(src, "remove that folder (it is a partial extraction)", "--ckpt", ck, "--data-zip", dz,
            work=tmp / "work", watch=[part])
    assert sorted(p.name for p in part.parent.iterdir()) == ["data_val.hdf5"]


def test_refuses_a_linked_data_folder(src, tmp):
    ck, dz = zips(tmp)
    (tmp / "work").mkdir()
    (tmp / "work/hdf5_data_final").symlink_to(src / ev_of(src))
    refused(src, "is a symbolic link or not a folder", "--ckpt", ck, "--data-zip", dz, work=tmp / "work")


# --- accepted ----------------------------------------------------------------------------------------------------

def test_accepts_the_default_and_a_fresh_folder(src, tmp):
    ck, dz = zips(tmp)
    p = run(src, "--ckpt", ck, "--data-zip", dz, "--dry-run")
    assert "the default (git-ignored eval/repro/ of this checkout)" in p.stdout, p.stderr
    assert "refused" not in p.stderr and not (src / "eval").exists()
    p = run(src, "--ckpt", ck, "--data-zip", dz, "--dry-run", work=tmp / "fresh")
    assert "outside every git tree" in p.stdout and "refused" not in p.stderr
    assert not (tmp / "fresh").exists()


def test_second_phase_reuses_the_clone_and_the_data(src, tmp):
    ck, dz = zips(tmp)
    clone = scratch(src, tmp / "work")
    (clone / "eval/cache").mkdir(parents=True)
    for name in ("ref_fp32_val.pt", "ref_bf16_val.pt", "ref_fp32_test.pt", "ref_bf16_test.pt"):
        (clone / "eval/cache" / name).write_bytes(b"refs from phase 1")
    manifest = clone / ev_of(clone) / "refs/reference_manifest.v2.json"
    manifest.parent.mkdir(exist_ok=True)
    manifest.write_text("{}\n")
    for name, data in MEMBERS.items():  # a complete extraction of the (fake) data zip
        (tmp / "work" / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp / "work" / name).write_bytes(data)
    p = run(src, "--ckpt", ck, "--data-zip", dz, "--steps", "device,gate", "--dry-run", work=tmp / "work")
    assert "made by this script at " + git(src, "rev-parse", "HEAD")[:7] + ", reused" in p.stdout
    assert "reused: an earlier call extracted it" in p.stdout
    assert "refused" not in p.stderr and "needs" not in p.stderr
    assert "step clone" not in p.stdout  # no second clone


def test_guard_extract_never_writes_over_a_file(tmp):
    _, dz = zips(tmp)
    assert repro_guard.extract(dz, tmp / "w") == "extracted 2 files"
    assert repro_guard.data(tmp / "w/hdf5_data_final", dz, "extracted") == "reused"
    with pytest.raises(repro_guard.Refused, match="never extracted over"):
        repro_guard.extract(dz, tmp / "w")


# --- option values -----------------------------------------------------------------------------------------------

def test_bad_option_values_stop_with_exit_2(src, tmp):
    """A missing or empty value, an unknown argument, or a --work value with a newline (which $(...) would strip,
    dropping a '..' check on the raw value) is a STOP: exit 2, in a dry run too, before anything is read or written."""
    before = record(src)
    cases = [(["--ckpt"], "--ckpt needs a path"), (["--ckpt", ""], "--ckpt needs a path"),
             (["--data-zip"], "--data-zip needs a path"), (["--data-zip", ""], "--data-zip needs a path"),
             (["--hdf5"], "--hdf5 needs a folder"), (["--hdf5", ""], "--hdf5 needs a folder"),
             (["--steps"], "--steps needs a list"), (["--steps", ""], "--steps needs a list"),
             (["--work"], "--work needs a folder"), (["--work", ""], "--work needs a folder"),
             (["--bogus"], "unknown argument: --bogus"),
             (["--work", "..\n"], "--work holds a newline"), (["--work", "x/..\n"], "--work holds a newline"),
             (["--work", f"{tmp}/fresh\n"], "--work holds a newline")]
    for args, message in cases:
        for dry in ([], ["--dry-run"]):
            p = run(src, *dry, *args, cwd=tmp)
            assert p.returncode == 2, (args, dry, p.stdout, p.stderr)
            assert p.stderr.startswith(f"STOP: {message}"), (args, p.stderr)
            assert "checkout:" not in p.stdout  # stopped while reading the options
    assert record(src) == before and not (tmp / "fresh").exists() and not (src / "eval").exists()
    p = run(src, "--help")
    assert p.returncode == 0 and "3 a step or another command failed" in p.stdout
