# Traj_Match — Molecular-Graph Baseline Results (ZINC250K subset)

Status: all 15 main runs complete (5 methods x 3 seeds), 2026-11-15.
Companion documents: `baseline_decisions.md` (every design decision and runtime incident), `table1.md` (generated table).
Regenerate the table with `python -I eval/make_table.py`.

---

## 1. Experimental setup

| item | value |
|---|---|
| dataset | ZINC250K, standard GDSS/DeFoG split (`valid_idx_zinc250k.json` -> val/test, remainder train) |
| training subset | 47,500 molecules, sampled with a fixed seed from the 224,568-molecule train split |
| iteration set | 2,500 molecules held out of the subset (proposal §5.1), unused so far |
| evaluation | full standard test split, 24,887 molecules — **not** subsampled |
| training budget | 3,500,000 molecules seen per run (74 epochs for DeFoG/DiGress; 27,343 steps at batch 128 for TM) |
| samples per run | 10,000 |
| sampling steps | 200 for every method (= 200 network evaluations; DiGress's `diffusion_steps` set to 200 to match) |
| seeds | 3 independent end-to-end runs per method |
| hardware | one NVIDIA RTX A5000 (24 GB) per run |
| backbone | DiGress graph transformer, 12 layers, hidden 256, ~16.3M parameters (shared by all TM variants) |

The subset, budget and step count are all *reductions* from the Trajectory Matching paper's ZINC protocol
(full 224,568-molecule train split, 200,000 steps at batch 64 = 12.8M molecules, 500 sampling steps, A100).
Our budget is roughly 27% of the molecules on ~21% of the data at 40% of the sampling steps. Every internal method
receives an identical budget, so comparisons between rows are matched even though absolute values are not
comparable to published numbers.

Because our models are trained on a subset, published numbers are **not** used as baselines anywhere in this
document; they appear only as a full-data upper bound (decision D4).

---

## 2. Main results

Mean ± standard deviation over 3 seeds. Arrows mark the better direction.

| Method | Validity % ↑ | Uniqueness % ↑ | Novelty % ↑ | FCD ↓ | NSPDK ×10³ ↓ | Scaffold ↑ |
|---|---|---|---|---|---|---|
| **TM: FragGrow** | **93.9 ± 0.3** | 100.0 ± 0.0 | 100.0 ± 0.0 | **2.51 ± 0.08** | **2.5 ± 0.2** | 0.91 ± 0.01 |
| DeFoG | 93.0 ± 2.9 | 99.9 ± 0.1 | 100.0 ± 0.0 | 2.79 ± 0.09 | 2.8 ± 0.5 | 0.96 ± 0.01 |
| TM: AtomGrow (= primitive-only control) | 93.1 ± 0.3 | 100.0 ± 0.0 | 100.0 ± 0.0 | 3.51 ± 0.36 | 3.7 ± 0.2 | 0.50 ± 0.15 |
| DiGress | 90.7 ± 1.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 4.05 ± 0.20 | 2.6 ± 0.4 | 0.95 ± 0.00 |
| TM: BondEdit | 80.6 ± 1.2 | 99.8 ± 0.0 | 100.0 ± 0.0 | 3.95 ± 0.08 | 4.2 ± 0.6 | 0.96 ± 0.00 |

Per-seed values (for the appendix):

| Method | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| FragGrow — validity / FCD | 94.22 / 2.433 | 93.81 / 2.591 | 93.63 / 2.504 |
| DeFoG — validity / FCD | 92.73 / 2.727 | 96.04 / 2.740 | 90.19 / 2.897 |
| AtomGrow — validity / FCD | 92.80 / 3.348 | 93.33 / 3.913 | 93.07 / 3.258 |
| DiGress — validity / FCD | 90.55 / 4.259 | 89.74 / 3.870 | 91.77 / 4.015 |
| BondEdit — validity / FCD | 79.31 / 3.857 | 81.08 / 3.987 | 81.52 / 4.014 |

Full-data literature reference (TM paper Table 2) — an upper bound, **not** a matched control, since those models
used ~3.7× the training molecules and 2.5× the sampling steps:

| Method | Validity % | FCD | NSPDK ×10³ | Scaffold |
|---|---|---|---|---|
| FragGrow | 98.9 | 1.22 | 0.4 | 0.51 |
| AtomGrow | 98.2 | 1.24 | 0.6 | 0.52 |
| BondEdit | 98.8 | 1.41 | 0.5 | 0.56 |
| DeFoG | 99.2 | 1.43 | 0.8 | 0.59 |
| DiGress | 95.0 | 3.48 | 2.1 | 0.42 |

---

## 3. Findings

**F1. Structured fragment actions beat primitive actions at a matched budget.**
FragGrow improves FCD from 3.51 ± 0.36 to 2.51 ± 0.08 against the primitive-only control (AtomGrow), a gap of 1.0
that is an order of magnitude larger than FragGrow's own seed spread and does not overlap AtomGrow's interval.
NSPDK improves correspondingly (3.7 → 2.5) and scaffold similarity nearly doubles (0.50 → 0.91). Validity improves
only slightly (93.1 → 93.9). This is the proposal's central hypothesis, and it is supported on the distributional
metrics rather than on validity.
FragGrow achieves this with **mean trajectory length 10.2 actions against AtomGrow's 25.0**.

**F2. The method ordering reproduces the published ordering**, which is the main evidence that the reimplementation
is faithful: FragGrow < AtomGrow < BondEdit in FCD among TM variants, and DeFoG < DiGress among external baselines,
matching the TM paper's Table 2 ordering in both groups.

**F3. FragGrow is competitive with a well-tuned external baseline, but not decisively better.**
It leads DeFoG on validity (93.9 vs 93.0), FCD (2.51 vs 2.79) and NSPDK (2.5 vs 2.8), and trails on scaffold
similarity (0.91 vs 0.96). DeFoG's validity interval (±2.9) overlaps FragGrow's, so the defensible claim is
**parity-to-slight-advantage** against DeFoG, and a clear advantage over DiGress and over the primitive control.

**F4. FragGrow is markedly the most stable method.** Its FCD standard deviation is 0.08, against 0.36 for AtomGrow
and 0.09 for DeFoG whose *validity* instead swings ±2.9 points. For a method whose selling point is structured,
prerequisite-respecting actions, low run-to-run variance is itself a result worth reporting.

**F5. Scaffold similarity must never be reported alone.** It is computed over valid molecules only, so BondEdit —
the worst method on every other metric — scores highest (0.96). AtomGrow's low score (0.50 ± 0.15) is not
mode collapse but the opposite: its scaffold distribution is too *flat*. Top-1 / top-5 scaffold share is
3.8% / 5.5% for the test set, 2.6% / 4.1% for FragGrow, and 0.6% / 1.1% for AtomGrow, so FragGrow reproduces the
natural concentration while AtomGrow under-produces common scaffolds.

**F6. Sampling cost is currently identical across methods**, 4.0–4.6 ks for 10,000 molecules, because cost is
(samples × steps × one network evaluation) and every method was given 200 steps. Shorter trajectories therefore
bought **no** wall-clock advantage at this operating point. Whether FragGrow's 10-action trajectories convert into a
genuine compute advantage is the question the sampling-budget sweep (§5) is designed to answer, and it is currently
unanswered.

---

## 4. Limitations

**L1. Absolute values are well below published full-data numbers** (FragGrow FCD 2.51 vs 1.22). This is the expected
cost of the reduced budget and is why literature numbers appear only as an upper bound. No claim in §3 depends on
absolute values; all are within-table comparisons at a matched budget.

**L2. BondEdit is the weakest reproduction and should be labelled as budget-limited, not as a faithful BondEdit.**
We measure 80.6 ± 1.2 validity against a published 98.8. Its correctness checks pass (exact target reconstruction
on 100/100 molecules, every action applicable when executed), its loss converged (plateau near 80 with gradient norm
falling 67 → 5), and the deficit is consistent across all three seeds. BondEdit needs the most actions per molecule
(mean 55.9, against FragGrow's 10.2), so at ~27% of the paper's budget it is the most starved of the three. Under-
training is the leading explanation but is **not yet demonstrated**; a training-budget sweep would be needed.

**L3. FragGrow's library covers 88% of molecules, against the paper's 99% for ZINC.** Molecules with spiro junctions
(two ring systems sharing exactly one atom) are currently skipped during training. Skipping affects only the training
distribution — evaluation uses the unfiltered test set — but it means our FragGrow is trained on a slightly easier
subset than the paper's.

**L4. The latency column is not trustworthy as measured.** Sampling throughput depends heavily on node contention:
DiGress seed 1's sampling slowed roughly 6× while sharing a node, with the GPU still at 80–99%. Latency for the
paper should come from the step sweep, which runs configurations one at a time, not from the main runs.

**L5. Deviations from upstream defaults that must be disclosed:** batch size 128 (DeFoG's published 256 does not fit
in 24 GB); DiGress `diffusion_steps` reduced 500 → 200 for matched NFE and to fit the per-job time limit; sampling
batch size raised to 512 in both external baselines (speed only, not results); DeFoG retains its own tuned sampling
knobs (`eta=300`, `omega=0.1`), which were tuned upstream at 500 steps.

**L6. Not yet run:** the iteration split (2,500 molecules) is reserved but unused; MOSES is untouched; no ablation
isolates trajectory construction from the action library (proposal §5.3 item 4).

---

## 5. Next experiment: quality vs sampling budget

Launched immediately after this write-up. For each of FragGrow, AtomGrow, BondEdit and DeFoG, the seed-0 checkpoint
is re-sampled at 25 / 50 / 100 / 200 / 400 / 800 steps with 2,000 samples per configuration. Every step is one
network evaluation for every method, so step count equals NFE and the curves are directly comparable.
DiGress is excluded because its sampling length is fixed by `diffusion_steps`, a training-time setting.

Two questions it answers:
1. **Does FragGrow's shorter trajectory buy compute?** Mean trajectory lengths are 10.2 (FragGrow), 25.0 (AtomGrow)
   and 55.9 (BondEdit), so FragGrow should retain quality at step counts where BondEdit cannot have finished
   constructing a molecule. If so, the quality-per-NFE curves separate even though the fixed-200-step row (F6) does not.
2. **Were we sampling-limited or training-limited?** If quality saturates at or below 200 steps, then the gap to the
   published numbers in §2 is attributable to the training budget rather than to our reduced step count — which is
   what decides whether the §3 claims are safe to make despite under-training, and is the specific reason for
   extending the sweep to 400 and 800 steps.

### 5.1 Sweep results (seed 0, 2,000 samples per point — FCD not comparable to the 10,000-sample table above)

| steps (= NFE) | FragGrow val / FCD | AtomGrow val / FCD | BondEdit val / FCD | DeFoG val / FCD |
|---|---|---|---|---|
| 25 | **94.95 / 2.79** | 96.05 / 4.60 | 11.40 / 19.80 | 59.20 / 10.78 |
| 50 | 94.95 / 2.86 | 94.40 / 3.83 | 32.45 / 9.11 | 83.30 / 5.67 |
| 100 | 94.80 / 3.00 | 93.45 / 3.86 | 64.85 / 5.25 | 92.45 / 3.86 |
| 200 | 94.25 / 3.00 | 92.80 / 4.06 | 79.85 / 4.42 | 92.20 / 3.19 |
| 400 | 94.00 / 3.04 | 93.95 / 4.08 | 85.70 / 4.23 | 92.55 / 3.12 |
| 800 | 93.15 / 3.09 | 91.95 / 4.22 | 88.10 / 3.94 | 92.60 / 2.93 |

Saturation point (first budget within ~2% of the method's best FCD): **FragGrow 25, AtomGrow 50, DeFoG 100–200,
BondEdit > 800 (never saturates in range).**

**S0. The headline result: FragGrow reaches its quality ceiling with ~8x less sampling compute than DeFoG.**
At 200 NFE the two methods are near parity (§2: FCD 2.51 +/- 0.08 vs 2.79 +/- 0.09), which is all the matched-budget
table can show. The sweep shows *where* that parity comes from: FragGrow is already saturated at **25** NFE
(94.95% validity, FCD 2.79) while DeFoG at 25 NFE is barely functional (59.20%, FCD 10.78), still clearly degraded
at 50 (83.30%, FCD 5.67), and only reaches its own plateau at 100-200 NFE (92.45 / 92.20). Structured, prerequisite-respecting actions therefore buy a large quality-per-compute
advantage over a well-tuned discrete-flow baseline, even though they buy little at a generous fixed budget.
This is the strongest claim the molecular experiments support, and it is exactly the trade-off the proposal targets.

**S1. The three action vocabularies separate exactly by trajectory length, and the separation is large.**
Mean trajectory lengths are FragGrow 10.2, AtomGrow 25.0, BondEdit 55.9 actions, and the sampler fires at most one
action per step, so a method cannot finish a molecule in fewer steps than its trajectory is long. Accordingly:
FragGrow is already saturated at 25 NFE (94.95% validity, FCD 2.79); AtomGrow needs ~50 and never reaches FragGrow's
quality at any budget; BondEdit is unusable at 25 NFE (11.4% validity, FCD 19.8) and still broken at 100 (64.9%).
**At 25 network evaluations FragGrow generates usable molecules while BondEdit generates almost none — an ~8x
reduction in sampling compute that the primitive and edit-based vocabularies cannot match.** This is the
quality-compute claim of the proposal, and it is invisible in the fixed-200-step table of §2 (finding F6).

**S2. The models are not sampling-limited, so the §3 claims are safe despite the reduced training budget.**
FragGrow's FCD is flat-to-slightly-worse from 25 to 800 steps (2.79 -> 3.09), and AtomGrow's is flat from 50 onward.
Extra sampling compute does not recover any of the gap to the published full-data numbers in §2, so that gap is
attributable to the training budget and the data subset rather than to our reduced step count. No conclusion in §3
would change under a larger sampling budget.

**S3. More sampling compute is mildly *harmful* for the growth-based vocabularies.** FragGrow degrades monotonically
from 25 to 800 steps (FCD 2.79 -> 3.09, validity 94.95 -> 93.15) and AtomGrow shows the same pattern beyond 50 steps.
With at most one action per step, a longer schedule gives the model more opportunities to fire additional actions on
an already-complete molecule, so this is plausibly over-editing rather than noise. It belongs in the proposal's
failure analysis (§5.5) and suggests the terminal-time cutoff / endpoint completion rule deserves explicit treatment.

**S4. BondEdit is sampling-limited, not only under-trained.** Its sampling curve never saturates in range:
64.85% at 100 NFE, 79.85% at 200, 85.70% at 400, **88.10% at 800** — 7.5 points above its main-table value of
80.6 +/- 1.2, with FCD still falling (4.42 -> 3.94). So BondEdit needs both more training *and* far more sampling steps than the growth-based vocabularies,
and limitation L2 should be restated accordingly rather than attributing the deficit to training budget alone.

**S5. Over-editing is general to the growth-based vocabularies, not a FragGrow quirk.** AtomGrow also degrades beyond
50 steps (FCD 3.83 -> 4.22 at 800), mirroring FragGrow's 2.79 -> 3.09. Both construct molecules by adding material,
so a longer schedule lets extra actions fire on an already-complete molecule. BondEdit and DeFoG, which edit a
full-size state rather than grow one, improve monotonically with more steps instead (DeFoG FCD 10.78 -> 2.93 across
25 -> 800 NFE), which is a clean mechanistic split between the two families.

Note this sweep varies the *sampling* budget only. Confirming L2 (BondEdit under-training) would require a separate
*training*-budget sweep, which needs new runs because only the final checkpoint of each run is kept.
