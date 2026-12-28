"""Path guards of reproduce.sh: where a rerun may write, which scratch clone it may reuse, and which data folder.

Run as a script by reproduce.sh (`python -I -B repro_guard.py <check> ...`); standard library only. Each check prints
what it found on stdout, or the problem on stderr and exits 1. Paths are compared by identity (os.path.samefile:
device and inode) and built from os.path.realpath, never from abspath or strings, so a symbolic link or another
spelling of a path cannot pass for another folder. A `..` component in --work is refused before any normalisation:
abspath would drop it before the links under it are resolved.

  real   <path>                       the path with every link resolved (os.path.realpath)
  work   <work> <repo>                 the work folder is the default <repo>/eval/repro or lies outside every git tree
  clone  <clone> <repo> <sha>          absent, or a scratch clone this script made at <sha> (prints absent or reused)
  outputs <clone> <ev> <step>...       the files those steps write into the clone: no earlier output, no link
  data   <folder> <zip> extracted|given  every val and test file of the zip, with its size (prints absent or reused)
  extract <zip> <work>                 the val and test files into <work>/hdf5_data_final, never over a file
"""

import os
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

MARK = "reproduce.scratch"  # git config key reproduce.sh sets in a clone it made; its value is the commit
MEMBER = re.compile(r"hdf5_data_final/[^/]+/data_(val|test)\.hdf5")


class Refused(Exception):
    pass


def _git(path, *args):
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env["GIT_OPTIONAL_LOCKS"] = "0"
    return subprocess.run(["git", "-C", str(path), *args], capture_output=True, text=True, env=env)


def _real(path) -> Path:
    return Path(os.path.realpath(path))


def _existing(path) -> Path:
    """The real path if it exists, else its nearest existing ancestor (links resolved first)."""
    p = _real(path)
    while not os.path.lexists(p):
        p = p.parent
    return p


def _same(a, b) -> bool:
    try:
        return os.path.samefile(a, b)
    except OSError:
        return False


def _same_place(a: Path, b: Path) -> bool:
    """a and b name one place: their nearest existing ancestors are one folder and the rest of the path is equal."""
    ea, eb = _existing(a), _existing(b)
    return _real(a).relative_to(ea) == _real(b).relative_to(eb) and _same(ea, eb)


def _git_tree(path: Path):
    """The git work tree the path lies in (after resolving links), or None."""
    real = _existing(path)
    for x in (real, *real.parents):
        if os.path.lexists(x / ".git"):
            return str(x)
    r = _git(real, "rev-parse", "--show-toplevel")
    return (r.stdout.strip() or str(real)) if r.returncode == 0 else None


def _within(path, folder) -> bool:
    """path is folder or lies below it, on the chain of its real path, compared by identity."""
    real = _existing(path)
    return any(_same(x, folder) for x in (real, *real.parents))


def work(work: Path, repo: Path) -> str:
    if ".." in Path(work).parts:
        raise Refused(f"--work {work} has a '..' component: give the folder without '..'")
    if os.path.lexists(work) and not os.path.isdir(work):
        raise Refused(f"--work {work} is not a folder")
    default = repo / "eval/repro"
    if _same_place(work, default):
        for p in (repo / "eval", default):
            if os.path.islink(p):
                raise Refused(f"--work {work}: {p} is a symbolic link; remove it, or use a folder outside git")
        if _within(work, repo / "packaging/evidence"):
            raise Refused(f"--work {work} lies under packaging/evidence")
        if _git(repo, "check-ignore", "-q", "eval/repro/").returncode != 0:
            raise Refused(f"--work {work}: eval/repro/ is not git-ignored in {repo} (.gitignore needs eval/repro/)")
        return f"work: {work}, the default (git-ignored eval/repro/ of this checkout)"
    tree = _git_tree(work)
    if tree is not None:
        raise Refused(f"--work {work} lies in the git work tree {tree}: use a folder outside every git tree, or leave "
                      "--work out for the default eval/repro")
    return f"work: {work}, outside every git tree"


def clone(clone: Path, repo: Path, sha: str) -> str:
    if not os.path.lexists(clone):
        return "absent"
    why = None
    real_repo = _real(repo)
    if os.path.islink(clone):
        why = "is a symbolic link"
    elif any(_same(x, clone) for x in (real_repo, *real_repo.parents)):
        why = "is this checkout or contains it"
    elif not os.path.isdir(clone / ".git") or os.path.islink(clone / ".git"):
        why = "has no .git folder of its own"
    elif not _same(_git(clone, "rev-parse", "--show-toplevel").stdout.strip() or "/nonexistent", clone):
        why = "is not the top of its own git tree"
    elif _git(clone, "config", "--local", "--get", MARK).stdout.strip() != sha:
        why = f"was not made by reproduce.sh at {sha[:7]} (no {MARK} mark for that commit)"
    elif _git(clone, "remote").stdout.strip():
        why = "has a git remote"
    elif _git(clone, "rev-parse", "HEAD").stdout.strip() != sha:
        why = f"is not at {sha[:7]}"
    elif _git(clone, "status", "--porcelain", "--", "code").stdout.strip():
        why = "has changes in code/"
    if why:
        raise Refused(f"{clone} exists but {why}: use a fresh --work")
    return "reused"


def step_outputs(ev: str) -> dict[str, list[str]]:
    """Every file each step writes into the clone, relative to it (ev: the evidence folder, ending in '/'). A host
    test keeps this equal to the write sites of code/scripts/."""
    splits = ("val", "test")
    return {
        "refs": [f"eval/cache/ref_{role}_{split}.pt" for split in splits for role in ("fp32", "bf16")]
        + [f"{ev}refs/reference_manifest.v2.json"],
        "m1": [f"{ev}m1/m1_per.json"],
        "device": [f"eval/cache/device_accurate_{split}.pt" for split in splits]
        + [f"{ev}m3/device_accurate_{split}.json" for split in splits],
        "gate": [f"{ev}m3/m3_gate_accurate.json"],
    }


def outputs(clone: Path, ev: str, steps) -> str:
    """No file a step writes may exist from an earlier call, and none may be written through a link: every existing
    folder on the way is a plain folder, every existing file a plain file with one link."""
    table = step_outputs(ev)
    for rel in [r for step in steps for r in table[step]]:
        p = clone / rel
        for parent in reversed([clone / q for q in Path(rel).parents if str(q) != "."]):
            if os.path.islink(parent):
                raise Refused(f"{parent} is a symbolic link: a step would write through it; use a fresh --work")
            if os.path.lexists(parent) and not parent.is_dir():
                raise Refused(f"{parent} is not a folder; use a fresh --work")
        if not os.path.lexists(p):
            continue
        if os.path.islink(p) or not p.is_file():
            raise Refused(f"{p} is not a plain file: a step would write through it; use a fresh --work")
        if p.stat().st_nlink > 1:
            raise Refused(f"{p} has another hard link: a step would change that file too; use a fresh --work")
        tracked = _git(clone, "ls-files", "--error-unmatch", "--", rel).returncode == 0
        if not tracked or _git(clone, "status", "--porcelain", "--", rel).stdout.strip():
            raise Refused(f"{clone} already holds {rel} from an earlier call; use a fresh --work")
    return "ok"


def _members(zpath):
    try:
        members = [i for i in zipfile.ZipFile(zpath).infolist() if MEMBER.fullmatch(i.filename)]
    except (OSError, zipfile.BadZipFile) as e:
        raise Refused(f"cannot list {zpath}: {e}") from None
    if not members:
        raise Refused(f"{zpath} lists no hdf5_data_final/<session>/data_val.hdf5 or data_test.hdf5")
    return members


def data(folder: Path, zpath, kind: str) -> str:
    """kind 'extracted': the script's own <work>/hdf5_data_final (absent, or complete and reused); 'given': --hdf5."""
    if not os.path.lexists(folder):
        if kind == "given":
            raise Refused(f"--hdf5 {folder} does not exist")
        return "absent"
    if kind == "extracted" and (os.path.islink(folder) or not folder.is_dir()):
        raise Refused(f"{folder} is a symbolic link or not a folder: remove it, or use a fresh --work")
    members = _members(zpath)
    bad = [p for i in members
           if not (p := folder / i.filename.split("/", 1)[1]).is_file() or p.stat().st_size != i.file_size]
    if bad:
        tail = ("remove that folder (it is a partial extraction) and run again" if kind == "extracted" else
                "the loader would skip a missing session file without an error")
        raise Refused(f"{folder}: {len(bad)} of the zip's {len(members)} val and test files are missing or have "
                      f"another size, for example {bad[0]}; {tail}")
    return "reused" if kind == "extracted" else f"ok: all {len(members)} val and test files of the zip, with its sizes"


def extract(zpath, work: Path) -> str:
    root = work / "hdf5_data_final"
    if os.path.lexists(root):
        raise Refused(f"{root} exists: never extracted over")
    z = zipfile.ZipFile(zpath)
    members = _members(zpath)
    for i in members:
        out = work / i.filename
        out.parent.mkdir(parents=True, exist_ok=True)
        with z.open(i) as src, open(out, "xb") as dst:  # x: never over an existing file
            shutil.copyfileobj(src, dst, 1 << 24)
    return f"extracted {len(members)} files"


def main(argv) -> int:
    cmd, *args = argv
    try:
        if cmd == "real":
            print(_real(args[0]))
        elif cmd == "work":
            print(work(Path(args[0]), Path(args[1])))
        elif cmd == "clone":
            print(clone(Path(args[0]), Path(args[1]), args[2]))
        elif cmd == "outputs":
            print(outputs(Path(args[0]), args[1], args[2:]))
        elif cmd == "data":
            print(data(Path(args[0]), args[1], args[2]))
        elif cmd == "extract":
            print(extract(args[0], Path(args[1])))
        else:
            raise Refused(f"unknown check {cmd}")
    except Refused as e:
        print(f"  {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
