# Provenance: the input files and the timing of the gate

Written 2026-12-24, after the measured run. It records facts and changes no gate, bound or verdict. The
`gate_commit.txt` and `data_zip_members.json` rows were added 2026-12-28.

| file | what | from |
|---|---|---|
| `dl.log` | the download job's log, verbatim: the full sha256 of each zip, computed right after its download | the test PC |
| `file_times.txt` | filesystem times of the two zips | the test PC, read 2026-12-24 15:06 KST |
| `dryad_listing.json` | Dryad's published size and sha-256 of the two files (metadata only) | Dryad public API, 2026-12-24 |
| `gate_commit.txt` | the gate commit's id, dates, subject and the blob ids of the two gate files | the development repository, read 2026-12-28 |
| `data_zip_members.json` | name and size of each `data_val.hdf5` and `data_test.hdf5` in the data zip (no file content) | the zip's central directory on the test PC, read 2026-12-28 |

## The files are the Dryad files
Both zips came from the Hugging Face dataset repository `yw784/brain-to-text-25-competition`
(`hf download --repo-type dataset <repo> <file>`), not from Dryad's own download, which did not accept scripted
clients here. The sha256 lines of `dl.log` equal the digests of `dryad_listing.json`:

| file | bytes | sha256 |
|---|---|---|
| `t15_pretrained_rnn_baseline.zip` | 484,944,889 | `04ab2275eeb48abad9b4011dde6f7c9e5dd9f643b8a677c1ba5e06dc53bb4111` |
| `t15_copyTask_neuralData.zip` | 11,051,034,483 | `fb828fa7ef937aca405d6912addc876f6747f75a8a1711f6d2052aacf34ec5b5` |

`dl.log` shows `rc=1` for both `hf download` calls. Their output was discarded, so the reason is not recorded. The
check that counts is the sha256 of the finished files, which matches.

## Correction: "before the checkpoint was downloaded"
`docs/GATES.md` says: "registered 2026-12-24, before the checkpoint was downloaded". **This is wrong.** The checkpoint
was downloaded about 4 minutes before the gate was committed. The message of the same commit ("The checkpoint and data
are not downloaded yet") is wrong for the same reason.

| time, 2026-12-24 KST | event | record |
|---|---|---|
| 02:30:57 to 02:31:08 | checkpoint zip written on the test PC | `file_times.txt`, `dl.log` |
| 02:31:09 to 02:32:49 | data zip written | `file_times.txt`, `dl.log` |
| 02:35:26 | `docs/GATES.md` and `code/tt_brain2text/gate.py` committed (development commit `10f174b`) | `gate_commit.txt` |
| 02:44:36 | first recorded run that computed anything with the real weights | `../p150/wavefive-r7-9700x/m3/m1m3_run.log` |

A public repository is built with a fresh history, so the commit itself is only in the development repository;
`gate_commit.txt` records its time and the two files' blob ids.

What still holds:
- The logs record no output of the real weights before the gate commit.
- The gate's constants are not fitted to this model: K = 1.5 and the floors 2e-3, 1e-5 and 1e-3 are those of the
  shared v2 rule (`code/tt_brain2text/_vendor/tt_med_common/gates_v2.py`), which a host test compares with `gate.py`.
- `docs/GATES.md` is frozen. It has not been edited.

What this does not show: that nobody opened the zip between 02:31:08 and 02:35:26. No log records it either way.

## One reported item that is missing
`docs/GATES.md` section 5 lists the eager per-step time among the figures that are reported and not gated. The M3 run
did not record it on the gate data. M2 records the eager time of one 120-step trial on random features
(`../p150/wavefive-r7-9700x/m2_real/m2_step.json`, `eager_trial_s`). No gate row depends on it.

## Upstream code licence
`Neuroprosthetics-Lab/nejm-brain-to-text` had no `LICENSE`, `LICENSE.md`, `LICENSE.txt`, `COPYING` or `license` file
at its root and no `model_training/LICENSE` on 2026-12-24 (HTTP 404 for each). Its `model_training/README.md` states
the 10.1 % val phoneme error rate that `docs/GATES.md` quotes. None of its code is used here.
