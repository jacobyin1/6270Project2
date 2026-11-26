# Traj_Match — Molecular-Graph Baseline Decisions

Project: CIS 6270 Project 2, "Learning Action Vocabularies for Discrete Flow Matching" (proposal PDF).
Scope of this doc: baselines for the molecular-graph portion (proposal §5.1, §5.2, Table 1).
Decisions recorded 2026-11-14 (Sat) from user Q&A. Update this file as decisions change; it feeds the final write-up.

## 1. Baselines required by the proposal

| Row (Table 1) | Source | Notes |
|---|---|---|
| DiGress (Vignac et al. 2023) | public code | discrete diffusion; backbone shared by DeFoG/TM |
| DeFoG (Qin et al. 2025) | public code | discrete flow matching; splits and eval used by the TM paper |
| TM: BondEdit | reimplement (no official code) | atoms fixed; AddBond/DelBond; marginal-graph source; size-matched coupling |
| TM: AtomGrow | reimplement | single-seed source; AddAtom_i (atom plus bond) and AddBond_ij (ring closure); BFS spanning-tree trajectory |
| TM: FragGrow | reimplement | AtomGrow plus AddFragment over fewer than 300 ring systems mined from train (SSSR, merge fused rings) |
| Primitive-only control | our code | **= TM: AtomGrow** (see D1) |

TM paper reference: Kemper, Lienen, Lüdke, Günnemann, arXiv 2610.32602 (Oct 2026). Code not released ("upon publication").
Implementation details are in its Appendix E. Features use Strategy B: insert with a random type, then ChangeAtomFeature/ChangeBondFeature.
TM training config: DiGress transformer + DeFoG positional encoding + RBF node-count input; Adam lr 2e-4, EMA 0.9999, grad clip 1.0;
bs 64 for ZINC; 200k steps (about 24 h on one A100); 500 Euler sampling steps; 10k samples for ZINC, 25k for MOSES.

## 2. Decisions (user answers, 2026-11-14)

- **D1. Primitive-only control = TM-AtomGrow.**
  - The primitive set A0 is the AtomGrow actions: AddAtom bonded to an existing atom, AddBond ring closure, and Change{Atom,Bond}Feature.
  - The primitive-only control is our Idea-2 pipeline with the library frozen at A0.
  - It is reported as one row that also serves as TM-AtomGrow.
- **D2. External baselines (DiGress, DeFoG): train on our subset, no cited numbers in comparisons.**
  - Initially: copy literature numbers if the splits can be recreated, else use checkpoints plus our own evaluation. This was superseded by D3/D4.
  - Final: since we train on dataset subsets, literature numbers are not comparable. DiGress and DeFoG are therefore trained on the same subset with our eval.
  - Published full-data numbers appear only as an **"upper bound" reference**, never as matched controls.
- **D3. Datasets: use subsets for speed.**
  - Train on a subset of ZINC250K (and MOSES if reached). Keep the standard test split and reference set for evaluation.
  - Reserve 5% of the training subset as the iteration set (proposal §5.1). Document subset size, seed and selection rule.
  - ZINC250K comes first. FragGrow ring-system coverage is 99% on ZINC vs 90% on MOSES.
- **D4. Literature numbers are an upper bound only.** They appear in a separate block or row group labeled "full-data reference (literature)".
- **D5. Model and training scale: pilot first, then decide.**
  - Run a short throughput pilot on A5000 with the TM config.
  - Then pick backbone size and steps, identical across all internal baselines and our method, and disclosed in the write-up.
- **D6. Independent runs: 3 end-to-end training runs for ALL baselines**, as the proposal requires. Report mean ± std.
  Repeated sampling from one checkpoint is reported separately.
- **D7. Codebase: fork DeFoG.** It has the same backbone, splits and evaluation as the TM paper. Add a TM action-space interface (BondEdit, AtomGrow, FragGrow) on top.
  DiGress is run from its own public repo, or from DeFoG's DiGress-compatible code path if available.
- **D8. Compute approval.**
  - Blanket OK for resumable, checkpointed training chunks under 8 h each, chained without asking.
  - Ask before going beyond 1–2 A5000s / 1 A6000.
  - Lab etiquette still applies: leave at least 4 A5000s free; start a new A5000 job only if at least 5 are free; pin node1 (node2 has a bad GPU); job names `edonson-tm-*`.

- **D9. Weekend GPU budget: 6 A5000s** (user, 2026-11-14), raised from 1–2. Review any issues after the first training run before continuing.
  - At decision time 11 A5000s were free, but only 2 were on node1. About 4 jobs must therefore run on node2.
  - Mitigation: at pod start, read the GPU's PCI bus ID. If it is 00000000:D6:00.0 (the bad node2 GPU), exit immediately with a distinct code and resubmit.
  - Etiquette check: 11 − 6 = 5 left free, which satisfies "at least 4 free".

- **D10. Common training budget measured in molecules seen, not steps.** Measured throughput on one A5000 is about the
  same for every method (DeFoG 221 mol/s at bs 128; TM rate network 214 mol/s at bs 128, 1.67 it/s, 18 GB, ~97% GPU),
  so one molecule budget is both fair and schedulable. Default `MOLS=5,000,000` (~105 epochs of the 47.5k subset,
  ~39k TM steps at bs 128, ~6.5 h per run). This is well below the TM paper's ZINC budget (200k steps x bs 64 =
  12.8M molecules, ~24 h on an A100), which must be stated in the write-up.
- **D11. One evaluation pipeline for all methods** (`eval/eval_mol.py`): every method writes a pickle of
  (atom_types, edge_types) graphs, and the same code computes validity, uniqueness, novelty, FCD, NSPDK and scaffold
  similarity. Validity follows DeFoG (sanitize, then take the largest fragment). DeFoG and DiGress already save
  `generated_samples_rank0.pkl` in exactly that format.

## 3. Run matrix (ZINC subset)

5 methods × 3 seeds = **15 training runs**:
- DiGress
- DeFoG
- BondEdit
- AtomGrow (= primitive-only control)
- FragGrow

Each run is evaluated on validity, uniqueness, FCD, NSPDK, scaffold similarity and latency. Latency uses a fixed sample count, batch size and hardware (A5000).

## 4. Compute estimate for "good progress by end of weekend" (see §5 for status)

Window: Sat 14:30 to Sun ~23:59 ET, about 33 h wall-clock. Part of Saturday goes to the DeFoG fork plus TM action spaces (CPU/dev work).
The estimate is preliminary until the D5 pilot measures real throughput.

- **Throughput assumption.** TM ZINC ran 200k steps in about 24 h on an A100, about 2.3 it/s. An A5000 is roughly 2–3× slower, about 0.8–1.2 it/s at bs 64.
- **Scaled config (to confirm in pilot).** A ZINC subset of about 50k molecules, 30k–50k steps. That is about 8–14 h per run on one A5000, plus about 0.5 h to sample and evaluate 10k molecules.
- **Total.** 15 runs × about 10 h is roughly **150 A5000 GPU-hours**.
- **GPUs needed.** Training can realistically start about Sun 02:00, giving about 22 h of training time. That needs **about 6–7 A5000s** in parallel to finish all 15 runs.
- **Within the approved 2 A5000s.** About 44 GPU-h fits roughly 4–5 full runs: e.g. all 5 methods × 1 seed, with seeds 2–3 completing early next week.
- **Fallback that keeps 3 seeds by Sunday on 2 GPUs.** Shrink to about 15k steps per run (about 4 h). Report it as a "short-budget" table and extend later.

## 4b. Pilot findings (2026-11-14)

- **DeFoG's published ZINC config does not fit on an A5000.** batch_size 256 (its `configs/experiment/zinc.yaml`) OOMs in the
  *training step* on a 24 GB A5000 (23.57 GiB capacity, needed >23.3 GiB). The TM paper and DeFoG both used 80 GB A100s.
  Consequence for the write-up: our batch size differs from the published config out of hardware necessity, and the same
  batch size is used for every internal method.
- Repo/infra set up: DeFoG forked at 365bda9 (branch `traj_match`), with patches:
  graph_tool import made optional (molecular path does not need it); ZINC raw-file list reduced to the two files
  `process()` actually reads; `raw_dir` = root; O(1) val-index lookup (was an O(n^2) scan over 250k rows);
  `idx=i` -> `idx=idx` (stale loop variable meant every graph recorded the same dataset index);
  `torch.load(..., weights_only=False)`; shared training subset loaded from `subset_N{n}_seed{s}.json`.
- Shared subset file written: `/shared_data0/edonson/traj_match/data/zinc/subset_N50000_seed0.json`
  (47,500 train rows + 2,500 iteration rows, drawn from the 224,568 non-valid_idx rows of zinc250k.csv).

- **D12. Sampling budget.** Sampling is a real cost on an A5000: the sampler runs one network evaluation per step for
  the whole batch, and all methods cost one evaluation per step, so matching steps matches NFE. Plan: 10,000 samples at
  200 steps for every method in the main table (standard ZINC sample count, disclosed non-standard step count),
  plus a step sweep {50, 100, 200, 500} on one seed per method for the quality-vs-compute curves (proposal sec 6.3).
  **DiGress's sampling length is tied to its `diffusion_steps`** (it denoises for exactly that many steps), so for
  matched NFE and to keep DiGress inside the 8 h job budget its ZINC config is set to `diffusion_steps: 200`
  (upstream default 500). This changes DiGress's noise schedule as well as its sampling, and must be disclosed.
  DeFoG keeps its own tuned sampling knobs from its ZINC config (`eta=300`, `omega=0.1`, `polydec` distortion), which
  were tuned at 500 steps upstream; we do not re-tune another method's sampler.
  Note the TM conditional path fires one action per step, and mean trajectory lengths measured on our subset are
  FragGrow 10.2, AtomGrow 25.0, BondEdit 55.9 actions, so 200 steps is comfortably above every method's minimum.

## 4c. Reimplementation notes and upstream fixes (for the write-up's reproducibility section)

DiGress ships no ZINC support, so ZINC was ported in from DeFoG. Four upstream incompatibilities had to be fixed; all are
recorded here because they change what "DiGress" means in our table:
1. `graph_tool` import made optional (needed only for non-molecular datasets).
2. `ChargeFeature` / `ValencyFeature` hardcode 5 bond orders `[0,1,2,3,1.5]`; kekulized ZINC has 4. Now sliced to the
   actual edge dimension, matching how DeFoG handles it.
3. `BondMetricsCE` includes an aromatic class that does not exist for kekulized ZINC; dropped, as DeFoG does.
4. DiGress saves generated molecules only as `.txt`; added the same `generated_samples_rank0.pkl` dump DeFoG writes,
   so one evaluator scores every method's samples. Its internal sampling metrics also index a fifth (aromatic) bond
   class; fixed, and additionally wrapped in try/except so a metrics failure cannot kill a multi-hour training job
   (the samples are already on disk and are scored by `eval/eval_mol.py`).
5. `linalg.eigh` on the masked graph Laplacian fails to converge on ZINC batches (padded rows make L singular with many
   repeated eigenvalues). Wrapped in a retry: float64, then CPU, then diagonal jitter. DeFoG sidesteps this entirely by
   using RRWP positional encodings instead of eigenfeatures.
Also fixed in DeFoG's ZINC loader (inherited by our DiGress port): a stale loop variable gave every graph the same
dataset index, and the train-split construction was an O(n^2) scan.

Trajectory Matching models are our own implementation (no official code released). Backbone: DeFoG's GraphTransformer
(12 layers, hidden 256) on the same RRWP + molecular extra features, ~16.3M parameters. Rates are
u = lambda(t) * softplus(f), with kappa(t) = t and lambda = 1/(1-t); the conditional path is a uniform-frontier
counting process in which each of the M trajectory actions fires once, so the conditional rate is
lambda(t) * (M-k)/|frontier|. Correctness checks on real ZINC molecules (appendix A.1): every trajectory reconstructs
its target exactly, every action is applicable when executed, and every frontier target lies inside the applicable mask.
Measured on 100-200 molecules of the training subset:

| Action space | Coverage | Exact reconstruction | Mean trajectory length |
|---|---|---|---|
| AtomGrow | 100% | 100/100 | 25.0 |
| BondEdit | 100% | 100/100 | 55.9 |
| FragGrow | 88% | 176/176 | 10.2 |

FragGrow library: 283 ring systems (SSSR rings merged when sharing more than one atom), 2,459 attachment variants.
Coverage is below the paper's 99% for ZINC because molecules with spiro junctions (two ring systems sharing exactly one
atom) are currently skipped; raising coverage is an open item.

## 4d. Evaluation-pipeline calibration

`eval/eval_mol.py --selftest 2000` scores 2,000 real TRAINING molecules against the ZINC test set, giving the ceiling
any generator could reach under our metric implementations (saved at `runs/eval_selftest.json`):

| validity | uniqueness | NSPDK x1e3 | scaffold similarity | metric time |
|---|---|---|---|---|
| 100.0 | 100.0 | 0.72 | 0.86 | 31 s |

The NSPDK value sits in the same range as published models (TM paper ZINC: 0.4-0.8), so our NSPDK implementation is on
the right scale rather than off by orders of magnitude. Scaffold similarity 0.86 is the ceiling (published models reach
0.42-0.59). NSPDK subsamples both sides to 2,000 molecules with a fixed seed, so the kernel stays bounded; the same
reference subsample is used for every method.

## 4e. Seed-0 results, Trajectory Matching baselines (2026-11-15)

ZINC subset (47.5k train), 3.5M training molecules (~27% of the TM paper's ZINC budget), 10,000 samples at
200 sampling steps, one A5000 per run, seed 0 only (mean +/- std once seeds 1-2 land).

| method | validity | uniq | novelty | FCD | NSPDK x1e3 | scaffold | sampling s/10k |
|---|---|---|---|---|---|---|---|
| TM FragGrow | **94.2** | 100.0 | 100.0 | **2.43** | **2.2** | 0.92 | 4216 |
| TM AtomGrow (= primitive control) | 92.8 | 100.0 | 100.0 | 3.35 | 3.6 | 0.52 | 4002 |
| TM BondEdit | 79.3 | 99.8 | 99.9 | 3.86 | 3.6 | 0.96 | 4090 |
| real molecules (ceiling, 10k train vs test) | 100 | 100 | - | - | 0.8 | 0.96 | - |

Findings:
- **FragGrow beats the primitive-only control on every quality metric at a matched molecule budget**, with mean
  trajectory length 10.2 vs 25.0 actions. This is the paper's central claim, reproduced at our reduced scale.
- Sampling cost is effectively tied (4.0-4.2 ks for 10k molecules at 200 steps) because cost is
  samples x steps x one network evaluation, not trajectory length. Whether FragGrow's shorter trajectories convert
  into a *compute* advantage is what the step sweep (`scripts/sweep_steps.sh`) is for: FragGrow should hold quality at
  far fewer steps than BondEdit, whose trajectories average 55.9 actions.
- **BondEdit at 79.3 vs the paper's 98.8 is the weakest reproduction** and should not yet be presented as a faithful
  BondEdit number. Its loss plateaued near 80 from step ~1k (gradient norm fell 67 -> 5, so it converged rather than
  diverged), and it needs the most actions per molecule, so it is the most budget-starved of the three. Under-training
  is the leading explanation; its correctness checks pass (exact reconstruction on 100/100 molecules).
- Caution for the write-up: scaffold similarity is computed over valid molecules only, so BondEdit scores highest (0.96)
  despite the worst validity. Report it alongside validity, never alone.

### Metric-reference correction
An earlier calibration scored 2,000 real molecules against the test set and reported scaffold similarity 0.86, which
was mistakenly treated as a ceiling. Cosine similarity between scaffold-count vectors is sample-size dependent, so a
2,000-molecule reference is not comparable to a 10,000-molecule generated set. Recomputed at matched size (10,000),
real molecules score **0.962** (saved at `runs/eval_selftest_10k.json`); FragGrow's 0.916 sits below it, as it must.
Scaffold-concentration check (top-1 / top-5 share of scaffolds): test set 3.8% / 5.5%, FragGrow 2.6% / 4.1%,
AtomGrow 0.6% / 1.1% -- FragGrow reproduces the natural concentration, AtomGrow is too flat. FragGrow's high score is
coverage, not mode collapse (8,128 distinct scaffolds among 9,422 valid molecules).

## 4f. Runtime incidents (2026-11-15)

1. **DeFoG trains but never samples.** `DeFoG/src/main.py` calls `trainer.fit()` and then stops; `trainer.test()` runs
   only in the `general.test_only` branch (its README documents sampling as a separate step). DiGress does call test
   after fit, so only DeFoG was affected. Seeds 0 and 1 trained all 74 epochs and failed at the sample-copy step.
   No training was lost: the driver now runs DeFoG as train-then-sample and skips training when the checkpoint exists,
   so the two affected seeds need only their ~1 h sampling step.
2. **Both external baselines sample with a training-sized batch.** DiGress uses `bs = 2 * train.batch_size` (=128)
   and DeFoG the same (=256). Sampling is inference-only, so this wastes most of the GPU: 10,000 ZINC samples took
   ~3 h (DiGress) and an extrapolated ~6.5 h (DeFoG) on an A5000, against ~1.1 h for the TM sampler at batch 1024.
   DeFoG's sampling alone would have exceeded the 8 h per-job limit. Both now expose `general.sample_batch_size`
   (set to 512); the validation-sampling paths are left untouched. Batch size changes speed, not results, but it
   does change Table 1's latency column, so the setting must be stated.
2b. **DiGress sampling batch (original note).** DiGress samples with `bs = 2 * train.batch_size` (=128 here), making 10,000 samples take
   about 3 h on an A5000, against ~1 h for the TM sampler at batch 1024. Combined with 5.3 h of training this pushed
   DiGress seed 0 to roughly 8 h, at the user's per-job limit. Test-time sampling batch is now configurable
   (`general.sample_batch_size`, default 512); the validation-sampling path is left untouched. Batch size changes
   speed, not results.
3. **Checkpoint loading under torch >= 2.6.** `torch.load` now defaults to `weights_only=True`, which cannot restore
   Lightning checkpoints (they embed the omegaconf config), so every DeFoG `test_only` sampling job failed with
   `UnpicklingError`. Both repos now wrap `torch.load` to load our own checkpoints fully. Note the wrapper must
   *force* `weights_only=False`: Lightning passes the argument explicitly, so a `setdefault` wrapper is a silent no-op
   (the first attempt failed this way and was only caught because the wrapper appeared in the traceback). All three DeFoG seeds kept
   their trained checkpoints, so only the ~1 h sampling step had to be repeated.
4. **Node contention degrades sampling.** DiGress seed 1's sampling slowed from ~2.3 min to ~15 min per 128-molecule
   batch while other jobs shared node2 (GPU still at 80-99%, so the bottleneck is shared CPU/IO, not the GPU).
   It was stopped at 78% and re-sampled from its checkpoint with the larger batch rather than run past the 8 h job
   limit. Both external baselines' driver branches are now resumable: if a checkpoint exists, the job samples from it
   instead of retraining. Practical consequence for the latency column: sampling timings are only comparable when
   measured under similar node load, so the step sweep (one method at a time) is the better source for Table 1 latency.
5. **Duplicate launches.** The driver re-attempted seed-0 runs that were launched by hand; kai rejected them on pod-name
   conflict, so no run was corrupted by two jobs writing one checkpoint (verified: one container start per run).
   Completed pods must be deleted before a name can be reused.

## 4g. All five methods have seed-0 results (2026-11-15)

| method | validity | FCD | NSPDK x1e3 | scaffold | sampling s/10k |
|---|---|---|---|---|---|
| TM FragGrow | 94.0 +/- 0.3 (2 seeds) | **2.51 +/- 0.11** | 2.4 +/- 0.2 | 0.90 | 4216 |
| DeFoG | 92.7 | 2.73 | 2.28 | 0.95 | 4491 |
| TM AtomGrow (primitive control) | 93.1 +/- 0.4 (2 seeds) | 3.63 +/- 0.40 | 3.8 +/- 0.2 | 0.43 | 4005 |
| DiGress | 90.5 | 4.26 | 3.0 | 0.95 | (contended, not comparable) |
| TM BondEdit | 80.2 (2 seeds) | 3.86 | 3.6 | 0.96 | 4090 |

**Revised reading, important for what the paper may claim.** FragGrow clearly beats the primitive-only control
(FCD 2.51 vs 3.63, outside the seed spread) and clearly beats DiGress. Against **DeFoG** it is a narrow FCD edge
(2.51 vs 2.73) and a tie or slight loss on NSPDK (2.4 vs 2.28). So at the matched 200-step operating point, learned
structured actions do **not** dominate a well-tuned discrete-flow baseline; the defensible claim is about the
action-vocabulary comparison (FragGrow vs AtomGrow vs BondEdit), not about beating DeFoG outright.
This raises the value of the quality-vs-sampling-budget sweep: FragGrow's trajectories average 10.2 actions against
BondEdit's 55.9 and DeFoG's full-graph denoising, so any genuine advantage should show up at *low* step counts.
Run `scripts/sweep_steps.sh` once seed-0 checkpoints are free.

## 5. Open items / to revisit

- [ ] Pilot throughput (D5) → fix steps, subset size and backbone size; update §4.
- [x] Weekend GPU count → D9: 6 A5000s, reassess after the first training run.
- [ ] Choose the subset rule: uniform random with a fixed seed is the default; consider stratifying by size.
- [ ] Confirm the DeFoG ZINC/MOSES split files and evaluation code (fcd_torch, NSPDK, scaffold).
- [ ] FragGrow coverage 88% vs the paper's 99%: handle spiro junctions, and check whether the skipped molecules bias
      the training distribution (they are skipped only in training; evaluation uses the full test set).
- [ ] FragGrow's loss starts near 2e4 vs ~1e2 for AtomGrow, because the sum-of-rates term runs over ~9.9k node
      channels (2,459 variants x 3 bond orders + atom actions). Watch that it converges; if not, shrink the library.
- [ ] MOSES: only if time allows (same 3-seed protocol).

---

# Phase 2: learning the action vocabulary (2026-11-26)

Baselines are complete (§4g, `results.md`), which covers every hand-designed row of the proposal's Table 1.
Phase 2 implements the proposal's actual contribution: §4.3 Idea 1 (LLM-proposed action specifications optimized
with GRPO) and §4.4 Idea 2 (online discovery of composite actions from supplied primitives).

## 6. Decisions (user answers, 2026-11-26)

- **D13. Idea 2 first, Idea 1 scoped.** Lead with online composite-action discovery (E1); run the LLM proposal +
  feedback-refinement rungs of Table 2 alongside (E2, inference only); defer GRPO (E3) behind the E0 gate.
  Rationale: Idea 2 is self-contained, needs no external model, and yields an interpretable result either way
  (whether discovery rediscovers FragGrow's hand-designed ring-system library).
- **D14. GPU envelope expanded** to the A5000 pool **plus an A100/A6000**. Lab etiquette unchanged: leave >=4
  A5000s free, start a new A5000 job only when >=5 are free, resumable chunks under 8 h, never touch the DMS pods.
  At the time of the decision A6000s were fully subscribed (8/8 on both nodes) and A100s had 5 free, so the A100
  is the second GPU type in practice.
- **D15. GRPO is gated on E0 (proxy-reward fidelity), with E1 running concurrently** rather than waiting.
  Pre-registered thresholds on Spearman rho between proxy-budget and reference-budget vocabulary rankings:
  **rho >= 0.7** run GRPO; **0.4 <= rho < 0.7** coarse filtering only, feedback refinement without policy updates;
  **rho < 0.4** drop the RL arm and report it as a finding (the proposal's §5.5 asks for exactly this test).
- **D16. Policy model: Qwen2.5-Coder-7B-Instruct, downloaded to `/shared_data0/edonson/models`.**
  Nothing code-capable was present on locust (HF cache held only ModernBERT-base; the `edonson-qwen27b-*` serving
  pods were gone; `/shared_data0/edonson/serving` holds benchmark configs, not weights). PARCC's
  `deepseek-v4.1-flash` is an inference-only gateway and cannot serve as a GRPO policy, which needs token
  log-probs and a trainable model. Weights go to `/shared_data0` (14T free), not `/home` (97% full).
  The same model serves E2 proposals and E3 policy updates so the two Idea-1 rungs stay comparable.

### Framing change that follows from the completed sweep

The primary endpoint for phase 2 is **NFE-to-saturation and quality at matched low NFE (25/50)**, with FCD at 200
steps secondary. Reason: the TM paper's full-budget ZINC numbers have the three hand-designed vocabularies
essentially tied (FCD 1.22 / 1.24 / 1.41), so at a generous sampling budget the vocabulary barely matters; our
sweep located the real separation on the compute axis (saturation at FragGrow 25, AtomGrow 50, DeFoG 100-200,
BondEdit never within range). Evaluating learned actions only at 200 steps would most likely measure a tie, which
is what happened to finding F6. The hand-designed reference to beat is **FragGrow**, not BondEdit: our BondEdit is
budget-limited (80.6 vs 98.8 published, limitation L2), so a win over it would prove little.

## 6a. Experiment registry

| id | experiment | proposal ref | cost | status |
|---|---|---|---|---|
| E0 | Proxy-reward fidelity gate: Spearman rho(proxy 100k, reference 1M) over ~10 vocabulary variants | §4.3, §5.5 | ~40 GPU-h | planned |
| E1 | Idea 2 online composite discovery; random / frequency-only / frequency+dependence x 3 seeds | §4.4, ablation 2 | ~90 GPU-h | planned |
| E2 | Idea 1 rungs 2-3: initial LLM proposals, then feedback refinement without policy updates | §4.3, ablation 3 | ~54 GPU-h | planned |
| E3 | Idea 1 rung 4: GRPO-optimized proposals | §4.3, ablation 3 | ~65 GPU-h | **gated on E0 (D15)** |
| E4 | Quality-compute curves on learned libraries (NFE 25-800) + discovery-cost accounting and break-even volume | §6.3, ablation 5 | ~5 GPU-h | planned |
| E5 | Actions vs trajectories: hold library fixed, swap trajectory selection (uniform-frontier vs Eq. 16 omega-weighted) | ablation 4 | ~20 GPU-h | planned |
| E6 | Learned-action inspection: primitive lengths, usage frequency, coverage, overlap with FragGrow's library | §6.4 | ~0 | planned |

### Pre-registered outcomes for E1 (per §6.6)

Committed before the runs, so the reading is not chosen after the fact:
- **E1 beats FragGrow on NFE-to-saturation** -> the strong claim: discovered actions improve the quality-compute
  trade-off over a hand-designed vocabulary.
- **E1 matches FragGrow** -> reported as "discovery recovers a hand-designed vocabulary without domain knowledge",
  which is a legitimate result and not written up as a win.
- **E1 loses to FragGrow** -> leading hypothesis is library growth destabilising the training distribution (§4.4
  acknowledges this); the frozen-library final stage is the diagnostic that separates the two.

### Known limitation of the E0 gate

The reference budget (1M molecules) is 29% of the full budget (3.5M), so E0 strictly measures whether 3% predicts
29%, a lower bound on the extrapolation Idea 1 actually needs. Mitigation: the three hand-designed vocabularies are
included as anchors, since their 3.5M results are already known from §4g.

### Carried over from phase 1, to fix before the write-up

- **Scaffold metric is not comparable to published numbers.** Real molecules score 0.962 under our Scaf/Test cosine
  while published models report 0.42-0.59, and real data cannot score worse than a generator on a
  similarity-to-test metric. The published column is almost certainly a scaffold-split variant (MOSES
  `Scaf/TestSF`). Either relabel ours or add the split variant; AtomGrow's 0.50 "agreeing" with the published 0.52
  is a coincidence, not validation.
- **`baseline_decisions.md` §4e overstates one claim.** The line "This is the paper's central claim, reproduced at
  our reduced scale" is wrong: the paper's own ZINC table has FragGrow and AtomGrow tied (1.22 vs 1.24), so our
  1.0-FCD gap is a budget-dependent finding of ours, not a reproduction. Restate as such.
- **MOSES** deferred until E1 lands, then run only the winning configuration under the same 3-seed protocol.
