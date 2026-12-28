"""Keep the GC frozen while a decoder holds a captured trace: a full (gen-2) pass over the setup objects stalls one
streaming step by 50-90 ms.

Contract: while any decoder is captured, this port owns the GC permanent generation. Every capture freezes, and the last
release unfreezes everything in it. A caller that uses gc.freeze() itself must not hold a captured decoder at the same
time, or its freeze is undone. (CPython 3.12 keeps its immortal startup objects there too; the next full collection
puts them back.)"""

import gc

_holders: set = set()


def hold(owner) -> None:
    gc.collect()
    gc.freeze()
    _holders.add(owner)


def drop(owner) -> None:
    """Idempotent. Unfreezing matters: frozen objects are never finalised, and nanobind reports them as leaks."""
    if owner not in _holders:
        return
    _holders.remove(owner)
    if not _holders:
        gc.unfreeze()
