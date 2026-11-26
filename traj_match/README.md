# Trajectory Matching — molecular graph baselines (ZINC250K)

Molecular-graph half of CIS 6270 Project 2, *Learning Action Vocabularies for Discrete Flow Matching*.

This directory is **self-contained and additive**: it does not import from `src/project2/`, and it does not
use the repository's `pyproject.toml` / `uv.lock`. It runs in its own environment (see
[Environment](#environment)). Nothing outside this directory was modified except the top-level `README.md`,
which was empty.

**Status:** all baselines complete (15 training runs + 24 sampling-budget configurations). Action-vocabulary
*discovery* — the proposal's actual contribution — is not implemented yet; see [Phase 2](#phase-2-planned).

---

## What is implemented

The Trajectory Matching paper (Kemper et al., 2026) released no code, so all three of its action spaces are
reimplemented here from the paper description, on a shared DiGress graph-transformer backbone
(12 layers, hidden 256, ~16.3M parameters) with DeFoG RRWP positional encodings.

| action space | file | what one action does | mean actions/molecule |
|---|---|---|---|
| **AtomGrow** (primitive-only control) | `tm/actions.py` | append one atom bonded to an existing atom, or close one ring bond | 25.0 |
| **BondEdit** | `tm/actions.py` | set one bond or atom type on a fixed-size state | 55.9 |
| **FragGrow** | `tm/fraggrow.py` | AtomGrow plus "attach a whole ring system" from a mined fragment library | 10.2 |

External baselines are forks of the published repositories, patched only as far as needed to run on our
hardware and to emit comparable samples. The patches are in `patches/` (`git apply` onto a clean checkout of
each upstream repo); each is small and documented in `docs/baseline_decisions.md` §4c.

Everything is evaluated by one pipeline (`eval/eval_mol.py`) so that no metric difference comes from a
difference in metric implementation.

---

## Results

Full write-up with findings and limitations: **`docs/results.md`**. Every design decision and runtime
incident: **`docs/baseline_decisions.md`**. Raw per-run numbers: `results/`.

Mean ± std over 3 seeds, 10,000 samples at 200 sampling steps, ZINC250K test split (24,887 molecules):

| Method | Validity % ↑ | FCD ↓ | NSPDK ×10³ ↓ |
|---|---|---|---|
| **TM: FragGrow** | **93.9 ± 0.3** | **2.51 ± 0.08** | **2.5 ± 0.2** |
| DeFoG | 93.0 ± 2.9 | 2.79 ± 0.09 | 2.8 ± 0.5 |
| TM: AtomGrow (primitive control) | 93.1 ± 0.3 | 3.51 ± 0.36 | 3.7 ± 0.2 |
| DiGress | 90.7 ± 1.0 | 4.05 ± 0.20 | 2.6 ± 0.4 |
| TM: BondEdit | 80.6 ± 1.2 | 3.95 ± 0.08 | 4.2 ± 0.6 |

Quality vs sampling budget (seed 0, 2,000 samples/point, validity % / FCD). One step is one network
evaluation for every method, so steps are directly comparable as NFE:

| steps (NFE) | FragGrow | AtomGrow | BondEdit | DeFoG |
|---|---|---|---|---|
| 25 | **94.95 / 2.79** | 96.05 / 4.60 | 11.40 / 19.80 | 59.20 / 10.78 |
| 50 | 94.95 / 2.86 | 94.40 / 3.83 | 32.45 / 9.11 | 83.30 / 5.67 |
| 100 | 94.80 / 3.00 | 93.45 / 3.86 | 64.85 / 5.25 | 92.45 / 3.86 |
| 200 | 94.25 / 3.00 | 92.80 / 4.06 | 79.85 / 4.42 | 92.20 / 3.19 |
| 400 | 94.00 / 3.04 | 93.95 / 4.08 | 85.70 / 4.23 | 92.55 / 3.12 |
| 800 | 93.15 / 3.09 | 91.95 / 4.22 | 88.10 / 3.94 | 92.60 / 2.93 |

**The main result is on the compute axis.** At a fixed 200 steps FragGrow and DeFoG are near parity, which is
all the first table can show. The sweep shows where that parity comes from: FragGrow is already saturated at
**25 NFE** while DeFoG is barely functional there (59.2%) and only plateaus at 100–200. Saturation points:
FragGrow 25, AtomGrow 50, DeFoG 100–200, BondEdit never within range. The three vocabularies separate in the
order of their trajectory lengths.

### Read these before quoting any number

- **Reduced budget.** 47,500 training molecules (~21% of the train split), 3.5M molecules seen per run (~27%
  of the paper's budget), 200 sampling steps (40%), one RTX A5000 per run. Internal comparisons are matched;
  absolute values are **not** comparable to published numbers, which appear in `docs/results.md` only as a
  full-data upper bound.
- **BondEdit is budget-limited, not a faithful BondEdit** (80.6% vs 98.8% published). Its correctness checks
  pass and the deficit is consistent across seeds, but it needs the most actions per molecule and is the most
  starved. Do not use it as the vocabulary to beat.
- **The scaffold-similarity column is not comparable to the published one.** Real molecules score 0.962 under
  our `Scaf/Test` cosine while published models report 0.42–0.59, and real data cannot score worse than a
  generator on a similarity-to-test metric — so the published column is measuring something else (most likely
  a scaffold-split variant). It is omitted from the tables above for that reason.
- **The FragGrow-vs-AtomGrow gap is a finding of ours, not a reproduction.** The paper's own ZINC table has
  them effectively tied (FCD 1.22 vs 1.24); our gap is 1.0. The advantage appears at a reduced budget and
  disappears at a generous one.

---

## Layout

```
tm/actions.py        AtomGrow, BondEdit, conditional path, frontier sampling, vectorized masks
tm/fraggrow.py       ring-system mining, fragment canonicalization, FragGrow action space
tm/data.py           ZINC splits, subset + 5% iteration set, SMILES -> graph cache
tm/train_tm.py       rate network, TM loss, training loop, sampler
tm/test_actions.py   correctness checks: exact target reconstruction per action space
eval/eval_mol.py     one evaluator for all methods: validity, uniqueness, novelty, FCD, NSPDK, scaffold
eval/make_table.py   generates docs/table1.md from results/
scripts/             kai pod submission, env setup, run matrix driver, sampling-budget sweep
patches/             diffs against upstream DeFoG and DiGress
docs/                results write-up and the full decision/incident log
results/             per-run metrics.json and latency JSONs (main runs and sweep)
```

## Environment

Runs in a throwaway virtualenv built inside each cluster pod by `scripts/podenv.sh`, not via the repo's `uv`
project. Needs `torch`, `rdkit`, `networkx`, `numpy`, `pandas`, `scipy`, `fcd_torch`, `eden-kernel`.
Deliberately kept out of the top-level `pyproject.toml` so this directory cannot break the DNA pipeline's
dependency resolution.

Data and checkpoints live outside git under `/shared_data0/edonson/traj_match/` (~4.3 GB); only metrics JSONs
are committed.

## Reproducing

```bash
# one-off: build the 50k subset (47.5k train + 2.5k iteration set) and the graph cache
python -I tm/data.py --data /shared_data0/edonson/traj_match/data/zinc --n 50000

# correctness checks for the action spaces (no GPU needed beyond a small sample)
python -I tm/test_actions.py

# full matrix: 5 methods x 3 seeds, <=5 concurrent A5000 pods, resumable
./scripts/run_all.sh

# quality vs sampling budget from finished seed-0 checkpoints
STEPS="25 50 100 200 400 800" ./scripts/sweep_steps.sh

python -I eval/make_table.py     # regenerate docs/table1.md
```

`run_all.sh` and `sweep_steps.sh` are resumable: a run whose `metrics.json` exists is skipped, so re-running
the driver continues where it stopped. Both respect the lab's GPU etiquette (leave ≥4 A5000s free, start a new
job only when ≥5 are free) and keep each job under the 8 h limit.

## Phase 2 (planned)

Baselines cover every hand-designed row of the proposal's Table 1. What remains is learning the vocabulary:
§4.4 online discovery of composite actions from primitives, and §4.3 LLM-proposed action specifications
optimized with GRPO. The experiment registry (E0–E6), the GPU budget, the pre-registered outcomes, and the
proxy-reward fidelity gate that decides whether the GRPO arm runs at all are in
`docs/baseline_decisions.md` §6–6a. No phase-2 code is in this commit.
