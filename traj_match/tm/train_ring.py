"""X7b entry point: train_tm.py with the ring-contracted decomposer bound in. Additive wrapper.

Why a wrapper and not an edit to train_tm.py or a new `--space`: `--space compogrow` carries the code paths
X7b needs -- `--lib_json` loading (train_tm.py:257), the checkpoint library restore, the composite head
sizing and the mask machinery -- all of which are keyed on that exact string. Patching the method keeps
every one of them working and leaves both existing files untouched, so nothing here can conflict with work
anyone else is doing in them.

MAX_CAND is raised because §6x measured `_subtrees` to be depth-first under a 64-set budget: at `max_size 6`
the budget is spent on large sets and the small matching ones are displaced rather than supplemented, which
also makes the decomposition 93x slower (145 s/1000 against 1.57). At a non-binding cap the enumeration is
complete, `max_size 6` reduces to `max_size 4` exactly on a size-2-4 library (800/800 identical), and the
cost falls back to ~26 s/1000.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import compogrow
import ring_contract

CAP = int(os.environ.get("TM_MAX_CAND", "4096"))
compogrow.MAX_CAND = CAP
print(f"train_ring: MAX_CAND = {CAP}; {ring_contract.patch()}", flush=True)

import train_tm  # noqa: E402  -- imported after the patch so no stale reference is held

if __name__ == "__main__":
    train_tm.main()
