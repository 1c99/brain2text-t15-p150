# Contributing to brain2text-t15-p150

Thank you for helping. Issues and pull requests are welcome.

## Before you start

- **Research use only.** This project is not a medical device. Do not add features that present output as a
  diagnosis, a treatment recommendation or the words of a person.
- **No participant or patient data.** Never attach neural recordings or identifiers to an issue, a pull request or a
  test. Host tests use synthetic data.
- **No weights, no data.** Both come from Dryad doi:10.5061/dryad.dncjsxm85. Never commit them.

## Set up

```bash
git clone https://github.com/1c99/brain2text-t15-p150
cd brain2text-t15-p150
python -m venv .venv && . .venv/bin/activate
pip install -e ".[test]"
pip install ruff
```

## Check your change

```bash
ruff check .
python -m pytest -q -m "not device"     # host tests: no Tenstorrent card needed
```

CI runs the same two commands on every pull request. Device tests (`-m device`) need a Tenstorrent p150 and
tt-metal at the pinned commit; run them if you change device code, and say in the pull request which ran.

## Rules for accuracy and speed

- **Never loosen or edit the frozen gate** (`docs/GATES.md` and the constants in `code/tt_brain2text/gate.py`). A
  gate that fails on your change is a result to report, not a bound to move.
- **Every number needs its evidence.** A speed or accuracy number in the README or a doc must come from a committed
  log or JSON file. Say which host and date it was measured on.
- **Keep the fp32 reference honest.** `code/tt_brain2text/reference.py` is what the gate compares against. Change it
  only to fix a bug, with a test that shows the bug.

## Pull requests

- One change per pull request, with a short description of what changes for a user.
- Add a line under `## [Unreleased]` in `CHANGELOG.md`.
- Keep the README short; detail goes in `docs/`.
