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
  trajectory length 10.2 vs 25.0 actions. This is **our** finding at a reduced budget, **not** a reproduction of
  the paper's: the TM paper's own ZINC table (transcribed in `results.md` §2) has the two essentially tied --
  FragGrow FCD 1.22 / validity 98.9 against AtomGrow 1.24 / 98.2. A ~1.0-FCD gap where the paper reports ~0.02
  is budget-dependent, so this row is **not** the paper's evidence for structured actions and must not be
  presented as reproducing it. The step sweep and the NFE-to-saturation endpoint are what carry the argument.
  - Do **not** extend this into "the advantage disappears at convergence". A web search for the paper
    (2026-11-26) returned a summary stating it reports MOSES validity rising from 92.8% to 99.2% with
    domain-aligned actions -- a large gap, not a tie -- which suggests the paper's advantage appears on a
    different dataset and metric than the ZINC FCD column we compared against. That figure comes from a
    search summary, not from reading the paper, so it is recorded as a lead, not a fact.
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
| E0 | Proxy-reward fidelity gate: Spearman rho(proxy 100k, reference 1M) over ~10 vocabulary variants | §4.3, §5.5 | ~40 GPU-h | **done 2026-11-26: rho = 0.491, see §6f** |
| E1 | Idea 2 online composite discovery; random / frequency-only / frequency+dependence x 3 seeds | §4.4, ablation 2 | ~90 GPU-h | **done 2026-11-27: 9/9; random > freq > freqdep, but the ordering is schedule damage, see §6m** |
| E2 | Idea 1 rungs 2-3: initial LLM proposals, then feedback refinement without policy updates | §4.3, ablation 3 | ~54 GPU-h | **done 2026-11-27: rounds 0-2, 33 libraries scored; feedback raises the floor, not the ceiling, see §6l** |
| E3 | Idea 1 rung 4: GRPO-optimized proposals | §4.3, ablation 3 | ~65 GPU-h | **NOT RUN -- three independent pre-registered gates failed: E0 proxy fidelity (D23), static library statistics (§6p, §6s), and the proxy's own noise floor and its null discrimination (§6t, §6u). Reported as a three-gate negative, D31** |
| E12 | the proxy seed-noise gate: one library re-scored at 4 seeds | gate for E2/E3 | ~1 GPU-h | **done 2026-11-28: FAIL. Seed sd 2.92 exceeds the across-library sd 1.58; the 781-step reward cannot resolve libraries. See §6t** |
| X7 | FragGrow ring systems in CompoGrow's fixed library, library-only (no decomposition change) | §6h/§6s capability gap | 0 GPU-h | **NOT RUN -- pre-flight killed it: rings reach 1.22% of actions at the hard omega ceiling, so its null would be uninterpretable (§6x). Superseded by X7b** |
| X7b | the same 111 cyclic templates WITH ring-contracted decomposition (`tm/ring_contract.py`), `--max_size 6 --temperature 3 --MAX_CAND 4096`, 3 seeds | §6x follow-up (D34) | ~14 GPU-h | **DONE 2026-11-29: SPLIT -- NULL vs CompoGrow (FCD d/s +1.08, NSPDK +0.29), WIN vs FragGrow (+3.54, +2.26). Not void: rings 10.4% of actions, act/mol 17.22->13.29. Secondary, not pre-registered: scaf +0.026 at d/s +2.28, 3/3 seeds = 13% of the FragGrow scaffold gap. 25% slower sampling. Attribution arm declined (D35). See §6z** |
| E13 | the proxy discrimination gate: 2 libraries (13 vs 1 template) x 3 seeds at 3000 steps, `--ema 0.999` | gate for E2/E3, X6 of §6t | ~3 GPU-h | **done 2026-11-28: FAIL (5/6 run, verdict provably final). Noise fell 9.6x and FCD improved 2.4x, but d/s = 0.019 -- at a precise budget the libraries are indistinguishable. See §6u, D32** |
| E4 | Quality-compute curves on learned libraries (NFE 25-800) + discovery-cost accounting and break-even volume | §6.3, ablation 5 | ~5 GPU-h | **done 2026-11-28: 36/36. All methods DEGRADE past their optimum; FCD favours FragGrow on wall-clock, NSPDK favours CompoGrow; two-stage costs 6.86 GPU-h vs ~3.3 (§6r)** |
| E5 | Actions vs trajectories: hold library fixed, sweep the Eq. 16 omega temperature T = 1/2/3/5 plus uniform-frontier | ablation 4 | ~23 GPU-h | **done 2026-11-27: 5/5. Interior optimum at T=3; T>=3 beats every baseline on FCD and NSPDK. Main Idea-2 result, see §6j/§6n** |
| E7 | max_size = 6 online discovery, three rules, seed 0 | §6h follow-up | ~14 GPU-h | **NOT RUN -- gate declined twice (D26); see §6i/§6k. Budget uncommitted** |
| E6 | Learned-action inspection: primitive lengths, usage frequency, coverage, overlap with FragGrow's library | §6.4 | ~0 | **largely answered by `docs/e1_ablation.json` (§6m): sizes 2-4, FragGrow overlap 0-1 of 80** |
| E8 | Ablation 2 re-run at the measured omega temperature T=3; 3 rules x 3 seeds | §6n follow-up (D28) | ~90 GPU-h | **done 2026-11-28: 9/9. T=3 makes online growth 1.98x WORSE on freq/freqdep and has no effect on random, the opposite of D28's expectation (§6o/§6r)** |
| E9 | Two-stage protocol completed: freqdep and random libraries held fixed at T=3 | §6j follow-up (D28) | ~14 GPU-h | **done 2026-11-27: 2/2. Rule ordering REVERSES when the library is fixed -- freq > freqdep > random (§6o). Main positive result** |
| E10 | Fixed-library rule comparison replicated at seeds 1-2, each arm on its own seed's library | §6o follow-up (D30) | ~25-40 GPU-h | **done 2026-11-28: 6/6. freq best at all 3 seeds on both metrics; rule effect 1.20x against the schedule's 16x (§6r)** |
| E11 | Exposure vs nonstationarity: 10 growth rounds compressed into the first 10% of training, bit-identical library sequence | §6j/§6o follow-up (D30) | ~4-7 GPU-h | **done 2026-11-28: 1/1. NSPDK 0.03248, inside E8's range despite 3.6x the exposure -- the damage is NONSTATIONARITY and is permanent (§6q)** |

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
- ~~**`baseline_decisions.md` §4e overstates one claim.**~~ **DONE 2026-11-26.** The line "This is the paper's
  central claim, reproduced at our reduced scale" has been replaced in §4e with an explicit statement that the
  gap is our own budget-dependent finding, since the paper's ZINC table has the two tied (1.22 vs 1.24).
  Source for the published pair is our own transcription of the paper's Table 2 in `results.md` §2.
  **Still unverified against the primary source.** A search on 2026-11-26 confirmed the paper exists
  ("Trajectory Matching: Discrete Flow Matching with Structured Actions", Kemper, Lienen, Ludke, Gunnemann)
  but surfaced no arXiv ID or arXiv page -- only a deeplearn.org mirror -- so the 1.22 / 1.24 pair could not
  be re-read. Before the write-up quotes any published number, get the PDF and check Table 2 directly; the
  same search reported a MOSES validity claim of 92.8% -> 99.2%, which is not obviously consistent with a
  ZINC FCD tie and makes direct verification more important, not less.
- **MOSES** deferred until E1 lands, then run only the winning configuration under the same 3-seed protocol.

## 6b. Phase-2 implementation notes (2026-11-26)

- **D17. CompoGrow's node head is sized for `lib_capacity` from the start**, with unused template slots masked
  inapplicable. Growing the library would otherwise change the output shape mid-training and invalidate both
  the optimizer state and the checkpoint. Capacity is therefore a declared hyperparameter, not an emergent one,
  and it is held equal across the three discovery rules so that ablation 2 cannot be confounded by head size.
- **D18. Library growth happens between training segments, not continuously.** DataLoader workers hold a
  pickled copy of the action space, so a grown library only reaches them when the loader is rebuilt. Training
  runs in segments between growth rounds, and the final `freeze_frac` of steps is one segment with the library
  fixed (proposal §4.4, "a final training stage with the selected library fixed").
- **D19. E2/E3 scope deviation, must be disclosed.** §4.3 has the policy emit a full executable specification
  `y = (A_y, T_y, dec_y)`. We have it emit **only the vocabulary** -- a list of composite templates in
  CompoGrow's declarative language -- executed by the fixed, verified CompoGrow machinery. Reasons: (i) it
  isolates the quantity §2 calls the contribution, since the executor is identical across proposals, so a
  reward difference cannot come from one proposal happening to contain a better decomposition routine;
  (ii) it never executes model-generated code in a shared cluster pod. The cost is a real ceiling: proposals
  can invent new multi-atom attachment patterns but not new *kinds* of transformation. Any E2/E3 claim must
  state this.
- **D20. Admissibility includes a support test.** Beyond parsing, connectivity, size and legality, a proposed
  template is admitted only if it actually occurs in at least `min_support` of sampled training molecules. An
  unmatchable template is worse than useless: it occupies a head channel and is never applicable. Proposals
  with no supported template receive the fixed low reward of §4.3.
- **D21. Reward (Eq. 10) made concrete.** `Q = -(FCD + 10 * invalid_fraction)` read on the **iteration
  split**, `C = mean actions per molecule / 25` (normalized by AtomGrow, so `C = 1` means no cheaper than the
  primitive vocabulary), `R = Q - lambda*C` with `lambda = 0.5`. Quality and cost are also reported
  separately, since §4.3 is explicit that the reward is a search objective rather than a claim that quality
  can be normalized by compute.
- **Correctness gate for E1.** `tm/test_compogrow.py` repeats the checks the hand-designed spaces passed:
  exact target reconstruction under composite actions, applicability at execution time, non-empty frontier,
  frontier heads inside the applicable mask, and `masks_torch == applicable_masks`. E1's nine runs are not
  launched until it passes, because a canonicalization bug would silently corrupt every trajectory.

## 6c. Phase-2 launch incidents and fixes (2026-11-26)

- **Incident 6: `AttributeError: 'Net' object has no attribute 'nmax'`.** `compogrow.dependence` sampled
  intermediate states with `net.nmax`, which does not exist -- `Net` holds no node budget, the budget is the
  module-level `NMAX = 38` in `train_tm.py`. The crash hit `e1-freqdep-s0` at its first growth round
  (step 2000), after ~11 min of otherwise healthy training, and would have killed all three `freqdep` seeds;
  `freq` and `random` were unaffected because they never call `dependence`. **Fix:** `nmax` is now an explicit
  argument threaded `train_tm (NMAX) -> grow_library -> dependence`. The function had also computed an unused
  local `nmax = graphs[0][1].shape[0]`, which would have been wrong anyway -- training graphs are stored
  unpadded, so that is the first molecule's own size, not the state budget. The run was resumed from its
  step-2000 checkpoint rather than restarted.
- **Incident 7 (more serious, caught while fixing 6): the dependence score was degenerate.** The original
  implementation computed **one** state-level KL per sampled state -- from a random anchor and a random
  primitive, neither tied to the candidate being scored -- and then added that same number to every
  candidate's total (`for key in keys: out[key] += kl`). Every candidate therefore received an identical
  `Dep`, so `Score = Freq * Dep` (Eq. 17) ranked candidates **exactly** as frequency alone did, and
  `--discovery freqdep` would have reduced to `--discovery freq`. Ablation 2 of §5.3 would have reported "the
  dependence term does not help" as a finding when in fact it had never been computed. This is the kind of
  bug that produces a publishable-looking null result, so it is recorded prominently.
  **Fix:** `mine_candidates` now also returns, per candidate, the node-head channel of a representative
  *first* action -- the action whose created atom hosts the second. `dependence` replays that specific first
  action against the model on a batch of sampled intermediate states and scores the candidate by
  `KL(q || p~)`, where `q` is the node-head distribution at an atom the first action just created (where the
  candidate's second action would be chosen) and `p~` is the mean node-head distribution over the atoms
  already present in the same state. The score is now candidate-specific by construction.
  - **Known limitation, to disclose.** `p~` is a reference point, not a true "before" distribution: the second
    action's anchor does not exist until the first action is applied, so no exact pre-action distribution over
    it exists, and Eq. 18 cannot be evaluated literally. A high score means the first action creates a site
    whose continuation the model considers far more determined than a typical site of the same state. This is
    a heuristic, which is why `freq` and `random` exist as controls.
  - Implementation note: the estimate is batched -- one forward pass for the base states plus one per
    candidate (`top_dep = 32`), each at batch size <= 64 -- so a growth round costs 33 forward passes rather
    than the ~6k single-graph passes a naive per-candidate loop would need.
  - `growth_log.json` now records `dep: {min, med, max}` per round, so a future reader can verify from the
    logs alone that the term was non-degenerate.
- **Incident 8: empty proposal libraries.** `llm_propose.py` wrote `lib<i>.json` whenever a proposal had any
  template that passed *validation*, even if none passed the *support* test of D20. Proposal 0 of round 0
  produced `lib0.json` with zero templates, which would have trained a CompoGrow model with an empty library
  -- i.e. plain AtomGrow -- and then scored it as a legitimate proposal. **Fix:** no library is written unless
  at least one template is supported, so `e2_reward.py` finds no run for that proposal and assigns `R_FAIL`,
  which is what §4.3 prescribes for an inadmissible proposal.

### 6d. First phase-2 observations (recorded as they land, before any conclusion)

- **E0 proxy, 6 of 10 variants** (100k molecules, 2000 samples at 200 steps, scored against the iteration
  split): `v03_frag300` val 76.3 / FCD 5.25 / 9.9 actions; `v06_frag20` 72.2 / 5.92 / 10.7;
  `v05_frag50` 67.1 / 7.19 / 10.4; `v01_atomgrow` 66.2 / 13.40 / 24.4; `v04_frag150` 63.7 / 5.92 / 10.1;
  `v02_bondedit` 39.6 / 19.96 / 55.8. The directional confound D15 was designed around is visible: at this
  budget the ranking tracks trajectory length closely, with every FragGrow variant ahead of both primitive
  vocabularies. Whether that ordering survives the reference budget is precisely what the gate measures, so
  **no vocabulary-quality claim may be drawn from these six numbers.**
- **E1 growth works, and templates do exceed pairs.** `compogrow_freq_s0` at step 8000 holds 32 templates of
  sizes {2: 9, 3: 11, 4: 12}; `compogrow_random_s0` holds {2: 14, 3: 13, 4: 5}. This answers the open question
  left by the correctness gate, where all 40 one-shot-mined templates were size 2 and FragGrow overlap was
  therefore necessarily 0: composition of composites does reach ring-sized patterns, so the §6.4
  interpretability comparison is measurable after all.
- **Early signal for ablation 2 (not yet a result).** The frequency rule surfaces far more merge candidates per
  round than the random rule (243 vs 130 at step 8000), i.e. frequency-selected composites create more
  mergeable structure for the next round. This is a property of the search, not of sample quality, and says
  nothing yet about FCD or validity.
- **E2 round 0 proposals.** 16 sampled, 11 admissible, mean 8.4 templates admitted by validation but mean 3.0
  surviving the D20 support test -- the LLM proposes chemically well-formed attachment patterns that often do
  not occur in ZINC. Common rejection reasons were illegal bond orders (4-8), patterns disconnected from the
  anchor, and patterns exceeding `max_size`.
- **Incident 9: two more defects in the same function, and a process change.** The fix for incident 6 crashed
  on its first growth round with `ValueError: too many values to unpack (expected 2)`: `Net.forward` returns
  **three** values `(g_X, g_E, mask)`, and `dependence` unpacked two. The original code made the same mistake,
  so the function had never once executed successfully -- incident 7's degenerate scoring was a second,
  independent defect sitting behind a hard crash. Reading the fix also exposed a third: the states were
  normalized with `torch.softmax` over the raw head output, but the net emits unnormalized CTMC **rates**
  (softplus), and the sampler fires an action with probability proportional to those rates over the
  **applicable** channels only. A softmax over all channels would have put mass on channels that can never
  fire, so the KL would not have been a KL between the distributions the sampler actually uses. Both are now
  fixed: three-value unpack, and a shared `node_dist()` helper that masks with `masks_torch` and divides by
  the row sum, exactly as the sampler does.
- **Process change (the real lesson of 6, 7 and 9).** `dependence` is the only part of CompoGrow that touches
  the network, and it was the only part with no test -- `test_compogrow.py` deliberately avoids the model so
  it can run anywhere. Three defects therefore reached a 3-hour training run, where each cost a pod launch and
  11 minutes to surface one error at a time. **`tm/test_dependence.py` now tests it directly** with a 2-layer
  net in about a minute, and asserts (1) it runs, (2) its scores are finite, (3) **the scores are not constant
  across candidates** -- a constant score is an explicit FAILURE, since that is precisely what made
  `freqdep` a copy of `freq` -- (4) the induced ranking can differ from frequency alone, and (5) the
  distributions sum to 1 over applicable channels with exactly zero mass on inapplicable ones. The E1
  launch loop now holds the three `freqdep` seeds back until this test writes its pass marker, so a GPU slot
  is never occupied by a rule that cannot complete while `freq` and `random` seeds are still waiting for one.

- **E0 proxy half complete, all 10 vocabularies** (100k molecules, 2000 samples at 200 steps, iteration
  split; `Q = -(FCD + 10*invalid)` as in D21):

  | variant | val % | FCD | actions/mol | Q |
  |---|---|---|---|---|
  | v03_frag300 | 76.3 | 5.247 | 9.9 | -7.62 |
  | v07_frag600 | 69.9 | 5.194 | 9.8 | -8.20 |
  | v06_frag20 | 72.2 | 5.921 | 10.7 | -8.70 |
  | v09_frag_small | 68.0 | 5.586 | 10.5 | -8.79 |
  | v08_frag_mc50 | 68.2 | 6.081 | 10.1 | -9.26 |
  | v04_frag150 | 63.7 | 5.920 | 10.1 | -9.55 |
  | v10_frag_1ring | 59.8 | 6.050 | 10.4 | -10.08 |
  | v05_frag50 | 67.1 | 7.193 | 10.4 | -10.48 |
  | v01_atomgrow | 66.2 | 13.401 | 24.4 | -16.78 |
  | v02_bondedit | 39.6 | 19.962 | 55.8 | -26.00 |

  The length confound is **concentrated across families, not within them**: Spearman(Q_proxy, shortness) is
  **+0.661** over all ten, but only **+0.333** over the eight FragGrow variants, whose trajectory lengths are
  nearly identical (9.8-10.7 actions). So at proxy budget the ordering of *same-length* vocabularies is driven
  by something other than length -- which is the case that matters, since both discovery ideas search over
  composite vocabularies of roughly this length. `eval/e0_rho.py` therefore reports rho both overall and
  restricted to the FragGrow variants, and the D15 thresholds should be read against the restricted figure as
  well as the overall one. The reference half is running; no gate verdict until it lands.

- **Dependence test passed (2026-11-26), with one limitation it measured rather than hid.**
  `tm/test_dependence.py` on CPU: 12/12 candidates received distinct finite scores, the induced ranking
  differed from frequency alone, every distribution summed to 1 over applicable channels with exactly zero
  mass on inapplicable ones, and a full `freqdep` growth round added 4 of 293 candidates and logged its own
  diagnostics. Incident 7's degeneracy is gone.
  - **The magnitudes are small.** With an untrained 0.4M-param net the scores spanned 2.6e-4 to 1.6e-3 nats,
    a max/min ratio of 7.5. Eq. 17 is `Score = Freq * Dep`, and candidate frequency across the scored head
    varies by one to two orders of magnitude, so if `Dep` only ever varies by ~7x the product is close to
    frequency in disguise. In this round the term did change one of four selections (`freq_overlap = 0.75`),
    so it has some leverage even untrained -- but a random net is the weakest possible test of this, and the
    question stays open until the trained runs report.
  - **This is now measured per round, not inferred afterwards.** `growth_log.json` records
    `dep: {min, med, max, ratio}` and `freq_overlap`, the fraction of the top-m selection shared with
    frequency-only. If the real runs log `freq_overlap = 1.0` every round, then `freqdep` made exactly the
    same choices as `freq`, and the correct ablation-2 finding is **"the dependence heuristic has no effect at
    our scale"** -- which is a different claim from "dependence does not improve sample quality", and must be
    written as the former. A quality table alone cannot distinguish them, which is why the diagnostic exists.
  - A CPU-only pod path (`scripts/podenv_cpu.sh`, `scripts/sub_cpu.sh`) was added for this test: it needs no
    GPU, and on a full cluster a 1-minute correctness test should not queue 30 minutes behind training jobs.
    `wandb` is in its install list because DeFoG's `src/utils.py` imports it unconditionally.

## 6e. Incident 10 and decision D22: the trajectory-weight scale (2026-11-26)

**What omega is.** Eq. 16 defines a distribution over the admissible decompositions of a target molecule,
`q_r(tau) ~ 1{admissible} * prod_j omega_r(a_j)^(1/T)`. A CompoGrow target can be built many ways -- a
3-atom chunk as one size-3 composite, or a size-2 composite plus a primitive, or three primitives -- and all
of them reconstruct it exactly. `omega_r(a)` is the preference for *explaining* the molecule with action `a`
when `a` is applicable; it decides which admissible build order becomes a training example. It is not
learned, is not a rate, and never reaches the network. `T` tempers it: `T -> 0` always takes the
highest-weight decomposition, `T -> inf` samples uniformly over admissible ones.

**Incident 10.** `grow_library` stored `weights[k] = float(cnt[k])`, the number of times a pattern was mined
from 400 sampled molecules, while primitives were given `omega = 1`. A mining count is not a preference on
the primitive's scale: counts reached 2318, so `decompose` chose composites over primitives at up to 2318:1
and 36:1 at the median. `q_r(tau)` collapsed onto "always take the largest available composite", the model
almost never saw a primitive used where a composite applied, and at sampling time it emitted the same few
chunks. First E1 results, at the full phase-1 budget:

| run | omega med | omega max | val % | uniqueness | FCD | NSPDK | actions/mol |
|---|---|---|---|---|---|---|---|
| compogrow_freq_s0 | 36 | 2318 | 93.7 | **63.7** | **24.75** | 0.149 | 15.2 |
| compogrow_random_s0 | 6 | 1161 | 94.9 | 98.0 | 15.56 | 0.048 | 16.5 |
| FragGrow (phase 1) | - | - | 93.9 | 100.0 | 2.51 | 0.002 | 10.2 |
| AtomGrow (phase 1) | - | - | 93.1 | 100.0 | 3.51 | 0.004 | 25.0 |

The dose-response across rules is the evidence that this is the weight scale and not the idea: `random`
selects lower-count templates, has milder weights, and is correspondingly less damaged on every
distributional metric. Coverage was 1.0 and exact reconstruction was verified by `test_compogrow.py`, so the
machinery was sound while the data-generating distribution was not. Validity stayed at 93-95% throughout,
which is why this could not have been caught by a validity check -- it is a *distributional* failure.

**E2 had the same defect with the opposite sign.** `llm_propose.py` wrote weights as support *fractions*
(0-1) against primitives at 1, so composites were under-used: proposal 10 reported cost 0.96, i.e. ~24
actions per molecule against AtomGrow's 25, from a library it was supposed to be exploiting.

- **D22 (user-approved 2026-11-26). Normalize omega per library: `omega_composite = count / max_count`,
  giving `(0, 1]` with the most common template at 1.0, equal to a primitive.** Chosen over normalizing the
  *mean* to 1 (which leaves high-count composites favoured ~40x) and over keeping raw counts with a raised
  temperature (most literal to Eq. 16, but the max/primitive ratio then depends on each library's own
  maximum, which would confound ablation 2 by making the rules operate at different effective temperatures).
  Normalizing per library puts every discovery rule on one scale, so ablation 2 compares *rules* rather than
  weight magnitudes, and `T = 1` keeps Eq. 16 literal.
  - Implemented at *use* time in `_w()`, not at storage time: `grow_library` needs raw counts to prune
    consistently across rounds, and normalizing on write would mix scales when a later round adds new raw
    counts to an already-normalized dict.
  - It applies identically to a grown library and to a fixed `--lib_json` library, so it fixes E2's
    under-use in the same change.
- **Cost of the fix, stated plainly.** The three completed E1 runs and the two scored E2 proxy runs are
  invalid and are being re-run. Their outputs are archived under `runs/_omega_raw_incident10/` and
  `runs/e2/_omega_raw_round0/` -- metrics, growth logs and final libraries only, with checkpoints and sample
  pickles deleted (shared-drive hygiene). They are kept deliberately: the table above is the cleanest
  demonstration in this project that a correct executor plus a badly scaled trajectory distribution yields
  high validity and ruined distributional metrics, and it belongs in the write-up.
- **Test added.** `test_dependence.py` check 6 asserts `_w(None) == 1`, that no composite exceeds a
  primitive, that the most common template sits exactly at 1.0, and that a library whose weights are already
  fractions (E2's support values) normalizes the same way.

## 6f. E0 gate result: the proxy reward does not rank vocabularies (2026-11-26)

All 10 variants completed at both budgets (proxy 100k molecules, reference 1M), 2000 samples at 200 steps,
`Q = -(FCD + 10 * invalid_fraction)` on the iteration split (D21). `docs/e0_gate.json`.

| variant | Q_proxy | Q_ref | actions/mol |
| --- | --- | --- | --- |
| v07_frag600 | -8.204 | **-5.825** | 9.8 |
| v04_frag150 | -9.550 | -5.859 | 10.1 |
| v08_frag_mc50 | -9.261 | -5.889 | 10.1 |
| v03_frag300 | **-7.617** | -6.112 | 9.9 |
| v05_frag50 | -10.483 | -6.362 | 10.4 |
| v09_frag_small | -8.791 | -6.496 | 10.5 |
| v01_atomgrow | -16.776 | -7.163 | 24.4 |
| v10_frag_1ring | -10.075 | -7.193 | 10.4 |
| v06_frag20 | -8.701 | -7.918 | 10.7 |
| v02_bondedit | -26.002 | -17.874 | 55.8 |

- rho(proxy, ref), all 10 = **0.491**; exact two-sided permutation p = 0.155 (3628800 permutations)
- rho(proxy, ref), 8 FragGrow variants only = **0.190**; exact two-sided p = 0.665 (40320 permutations)
- rho(proxy, trajectory shortness), all 10 = **0.661**
- top-1 agreement: no (proxy picks frag300, reference picks frag600); top-3 overlap: 1 of 3

**Verdict under D15: coarse filtering only (0.4 <= rho < 0.7), so E3 (GRPO) does not run.** E2 -- feedback
refinement without policy updates -- is the sanctioned arm, and it is already running.

The three diagnostics added for exactly this case (§6a, "Known limitation of the E0 gate") say the headline
0.491 overstates the proxy even for coarse filtering:

- The proxy correlates more strongly with **trajectory shortness (0.661)** than with reference quality
  (0.491). Its ranking is largely "prefer fewer actions per molecule", which both budgets reward, so the
  agreement is not evidence that the proxy detects *vocabulary* quality.
- Restricted to the 8 FragGrow variants -- the subpopulation that differs in vocabulary and not in
  trajectory length, and the subpopulation a discovery search actually moves through -- rho falls to 0.190
  with p = 0.665. That is indistinguishable from zero at n = 8.
- Neither rho clears significance: 0.491 at n = 10 has p = 0.155. The gate's own headline number cannot be
  distinguished from chance, which is a stronger statement than "it falls in the middle band".

So the defensible reading is narrower than the threshold table suggests: at a 3%-of-budget proxy, the reward
separates *action families* (fragment-based beats atom-by-atom beats bond-editing, which is §4e's result and
needs no search) and carries no measurable signal about which fragment vocabulary is better. A search whose
reward is this proxy is searching on noise within the family it would actually explore.

- **D23 (user-approved 2026-11-26). E3 (GRPO) is not run. The gate result is reported as the phase-2
  negative result for proposal §5.5, and E2's feedback refinement stands as the Idea-1 arm.** Chosen over
  (b) re-running the 10 reference variants at a larger budget to re-gate -- the more generous test of Idea 1,
  but ~10 long runs competing with E1 for preemptible slots, delaying E4-E6, with no reason to expect the
  within-family rho of 0.19 to clear 0.7 -- and over (c) running GRPO anyway with the gate failure flagged,
  which would optimize against a reward the gate says is uninformative within the family GRPO would search.
  The pre-registered gate is honoured as written; overriding it after seeing the number would make D15
  decorative.
  - Consequence for the write-up: the RL arm's absence is a *result*, not a gap. The claim it supports is
    that LLM-proposed vocabularies cannot be optimized by RL against a cheap quality proxy at this scale,
    because at 3% of budget the proxy reward cannot distinguish vocabularies within an action family. That
    is a concrete, falsifiable limitation of Idea 1 as proposed, and it is cheaper to establish than the
    positive result would have been.
  - It does *not* claim that GRPO on action vocabularies cannot work -- only that it cannot be driven by this
    reward at this budget. The 0.661 shortness correlation names the specific confound a future proxy would
    have to beat.

- **D24 (user-approved 2026-11-26). Keep all 21 E0 run directories intact, checkpoints included (~5.4 GB).**
  No disk pressure (13 TB free), and the checkpoints are the only route to re-sampling or to a metric we
  skipped (NSPDK) without retraining. The shared-drive hygiene rule is satisfied by the 12 GB total footprint
  and by pruning the *invalidated* incident-10 runs, which was already done.

**Caveat on the reference itself.** Reference validity is 85-89% against the proxy's 59-76% and FCD roughly
halves, so the 1M reference is itself far from converged. It is a better ranking than the proxy, not ground
truth, and the gate measures agreement between two unconverged rankings (already noted as the known
limitation: 3% predicting 29%).

## 6g. The omega scale measured, not chosen (2026-11-26)

D22 was presented as putting every discovery rule "on one scale". True, but the scale it picks is near-zero
composite use, and I did not check that before shipping it. `decompose` samples at each frontier node from
{applicable composites at omega(k)} union {one primitive per pending child at omega = 1}. Under D22 every
omega <= 1 with only the single most frequent template reaching 1.0, so a composite loses at every step to
both the pending-child count and the weight. Incident 10 pinned this knob to "always composite"; D22 pinned
it near "rarely composite". Neither is neutral.

`tm/omega_sweep.py` measures it directly: pure CPU, no training, no network, 400 molecules per setting with
the same molecules and the same rng seed throughout. omega(k) = s * (count_k / max_count)^(1/T), where `s`
is the exploitation knob (composite vs primitive) and `T` tempers the frequency prior. `1/T` is Eq. 16's own
exponent; `s` has no counterpart in the equation.

E1 freqdep_s0 library, 80 templates, raw counts 6-2318:

| setting | s | T | med omega | actions/mol | comp/mol | templates used | vs primitive |
| --- | --- | --- | --- | --- | --- | --- | --- |
| primitives only | - | - | - | 24.86 | 0.00 | 0 | 0.0% |
| **D22 as shipped** | 1 | 1 | 0.014 | **20.23** | 4.09 | **45** | -18.6% |
| s2 T1 | 2 | 1 | 0.028 | 19.02 | 5.11 | 53 | -23.5% |
| s5 T1 | 5 | 1 | 0.071 | 17.66 | 6.29 | 60 | -29.0% |
| s10 T1 | 10 | 1 | 0.142 | 16.96 | 6.92 | 57 | -31.8% |
| s25 T1 | 25 | 1 | 0.356 | 16.30 | 7.58 | 57 | -34.4% |
| raw counts (incident 10) | 2318 | 1 | 33.0 | 15.56 | 8.34 | 59 | -37.4% |
| s1 T2 | 1 | 2 | 0.119 | 18.48 | 4.82 | 73 | -25.7% |
| **s1 T3** | 1 | 3 | 0.242 | **17.52** | 5.22 | **78** | -29.5% |
| s1 T5 | 1 | 5 | 0.427 | 16.94 | 5.30 | 80 | -31.9% |
| s2 T3 | 2 | 3 | 0.485 | 16.43 | 6.01 | 80 | -33.9% |
| s2 T5 | 2 | 5 | 0.854 | 15.96 | 6.01 | 80 | -35.8% |
| uniform omega = 1 | 1 | inf | 1.000 | 15.86 | 5.58 | 80 | -36.2% |

Three things follow.

- **Tempering dominates scaling.** `s5 T1` and `s1 T3` buy the same trajectory shortening (17.66 vs 17.52),
  but T=3 uses 78 of 80 templates against s=5's 60, and keeps every omega <= 1 so no composite outweighs a
  primitive. T is also the knob Eq. 16 actually has. There is no reason to introduce `s`.
- **Only 9 of 80 templates have omega >= 0.1 under D22**, so 71 of the templates discovery worked to find
  are effectively dead in the trajectory distribution. T=3 revives 78 of them.
- **Incident 10 got its shortness the wrong way.** Raw counts reach 15.56 actions/mol with 8.34 composite
  firings over 59 templates; `s2 T5` reaches 15.96 with 6.01 firings over all 80. Same trajectory length,
  far more diverse construction paths -- which is exactly the property whose absence collapsed uniqueness to
  63.7%.

**This axis is irrelevant to E2.** Proposal 11's 4-template library moves only from -2.2% (D22) to -5.0%
(s25), and uniform omega gives -3.0%. With 4 admissible templates no weighting can shorten a 25-action
trajectory. E2's binding constraint is library size and applicability (16 proposals -> 11 admissible -> 1-8
templates each, FragGrow ring-system overlap 0.00 for every one), not omega. The earlier note tying E2's
`cost 0.95` to the omega scale was wrong on that point.

- **D25 (user-approved 2026-11-26). Do not re-run E1 on a guessed T. Measure T first with E5, then decide.**
  E5 was already specified as "hold the library fixed, swap trajectory selection", and §6g showed its two
  pre-registered arms are the endpoints of a single knob, so the sweep costs nothing extra conceptually: five
  arms (T = 1, 2, 3, 5 and uniform-frontier) on one fixed library from `compogrow_freq_s0`, seed 0, at the
  full 3.5M budget so every arm's FCD drops straight into the main table. ~23 GPU-h, well inside the ~65
  GPU-h freed by E3 not running (D23). `scripts/e5_omega.sh`, outputs under `runs/e5/`.
  - Chosen over switching to T=3 immediately and restarting E1's nine runs: T=3 is the best setting *by
    trajectory length*, and its effect on FCD is exactly what is unmeasured. Spending 27 GPU-h to adopt a
    constant picked on the wrong axis is the same mistake as D22, one step further along.
  - Chosen over leaving T=1 and reporting the sweep as a limitation: that would put the headline Idea-2
    number at the setting least favourable to it (18.6% shorter trajectories when the same library supports
    29.5%), which understates the method for a reason that has nothing to do with discovery.
  - E1 continues on T=1 meanwhile. Ablation 2 (freq / freqdep / random) is internally valid at any single T
    because all three rules share it, so those nine runs are not wasted whatever E5 returns. What E5 decides
    is whether the *cross-method* comparison against FragGrow and AtomGrow, and E4's NFE curves, are
    reported at T=1 or at a measured T.
  - `--temperature` already existed in `train_tm.py` and was already threaded into `CompoGrow`, so this
    needed no code change -- only a new script. Nothing in the repo was modified.

## 6h. CompoGrow's vocabulary is tree-shaped, and that is the FragGrow gap (2026-11-26)

First three E1 runs at the full 3.5M budget, one seed each, against the phase-1 baselines:

| method | n | FCD | validity | NSPDK | scaf | act/mol |
| --- | --- | --- | --- | --- | --- | --- |
| fraggrow | 3 | 2.509 +- 0.079 | 93.9 +- 0.3 | 0.0022 | 0.907 | - |
| defog | 3 | 2.788 +- 0.095 | 93.0 +- 2.9 | 0.0030 | 0.956 | - |
| atomgrow | 3 | 3.506 +- 0.355 | 93.1 +- 0.3 | 0.0036 | 0.495 | - |
| compogrow_random | 1 | 3.389 | 91.3 | 0.0092 | - | 21.16 |
| compogrow_freq | 1 | 3.667 | 92.3 | 0.0164 | 0.957 | 19.92 |
| compogrow_freqdep | 1 | 3.770 | 92.4 | 0.0198 | 0.957 | 19.91 |
| bondedit | 3 | 3.952 +- 0.084 | 80.6 +- 1.2 | 0.0040 | 0.957 | - |
| digress | 3 | 4.048 +- 0.196 | 90.7 +- 1.0 | 0.0030 | 0.946 | - |

**NSPDK is 5-9x worse for CompoGrow than for every other method**, including BondEdit at 12 points less
validity, while FCD sits inside AtomGrow's seed spread. Same 2000/2000 subsample and the same reference
split throughout (the baselines' `ref: null` predates that field being recorded; `--ref` has always
defaulted to `test`), so the comparison is sound.

### What it is not

Not a size failure. `eval/gen_shape.py` (new, CPU):

| set | atoms | rings | 5-ring | 6-ring | deg-1 | deg-2 |
| --- | --- | --- | --- | --- | --- | --- |
| test | 23.03 | 2.73 | 0.305 | 0.651 | 0.179 | 0.506 |
| compogrow_freq | 20.25 | 2.03 | 0.414 | 0.539 | 0.240 | 0.442 |
| compogrow_freqdep | 20.13 | 2.05 | 0.411 | 0.543 | 0.236 | 0.447 |
| fraggrow | 26.09 | 2.84 | 0.328 | 0.630 | 0.197 | 0.482 |
| atomgrow | 29.55 | 3.55 | 0.284 | 0.667 | 0.170 | 0.504 |

AtomGrow's molecules are 6.5 atoms *larger* than the test set's and its NSPDK is fine (0.0036);
CompoGrow's are 2.8 smaller and its NSPDK is 5x worse. Gross size is not what NSPDK is punishing. The
CompoGrow deviations are local: rings 2.03 against 2.73, terminal atoms 24% against 18%, 5-rings enriched
and 6-rings depleted.

### What it is

**Every template in all three libraries is a tree.** Checked two ways -- brute-force simple-cycle
enumeration, and the Euler characteristic: the (atoms, edges) histogram for `compogrow_freq_s0` is
`{(2,2): 26, (3,3): 38, (4,4): 16}`, i.e. E = V - 1 on V = atoms + 1 nodes, so `E - V + 1 = 0` independent
cycles for all 80. Same for freqdep (80) and random (72).

This is not a mining bug: `pattern_key` iterates every pair in the candidate set and *does* record ring
bonds. It is `max_size = 4`. A benzene attached at one point needs anchor + 5 atoms, so the single most
common motif in ZINC cannot be one composite action; only 3-, 4- and 5-rings could fit at all, and
tree-shaped patterns are frequent enough to fill the entire top-80 by count.

So every ring bond is deferred to a separate `bond` ring-closure primitive, and the generated-shape numbers
are what systematically unclosed rings look like: too few rings, too many terminal atoms. It also explains
the rule ordering without appealing to discovery quality -- more composite firing means more deferred
closures, and the three rules order exactly that way (freqdep/freq 4.1 composites per molecule and worst
NSPDK, random fewer composites and best).

**And it is the FragGrow gap.** FragGrow's vocabulary is ring systems by construction; CompoGrow's is
tree-shaped attachments. The 2.51 vs 3.67 FCD comparison has been ring-fragments vs tree-fragments all
along, which is a better account of it than any omega constant. Consistent with
`traj_stats.fraggrow_overlap.fraction = 0.00` for every E2 proposal as well.

### Corrections to earlier readings in this document

- §6g's concentration story predicted NSPDK would *improve* with the omega temperature T. Under the
  tree-vocabulary mechanism, higher T means more composite firings and therefore *more* deferred ring
  closures, so it predicts the opposite sign. E5 is already running the arms that separate these, and the
  prediction stated when E5 was launched (D25) had the sign wrong.
- An intermediate hypothesis that `max_size = 4` biases ring *closure* toward 5-rings by completing them in
  one action was wrong in its mechanism: no template closes any ring. The 5-ring enrichment is a property
  of which deferred closures the model does fire, not of the composites.
- The ablation-2 ordering (random > freq > freqdep on both FCD and NSPDK at seed 0) is confounded by
  composite firing rate and must not be reported as "random discovery beats frequency+dependence" until
  that is separated. `tm/ring_capacity.py` and E5 are the instruments.

### The max_size cap binds on Idea 1 too (2026-11-26)

`scores.json`'s `reject_counts`, aggregated over all 16 round-0 proposals (246 templates proposed, 134
admitted):

| count | rejection reason |
| --- | --- |
| 37 | exceeds max_size 4 |
| 34 | pattern is disconnected from the anchor |
| 3 | fewer than 2 atoms (already a primitive) |
| 9 | bond order out of 1..3, or edge endpoint out of range |

Size-rejected templates by atom count: `{5: 15, 6: 11, 7: 2, 8: 2, 9: 2, 10: 1, 11: 1, 12: 1, 13: 1, 14: 1}`.
**44% of all rejections are the max_size cap, and the modal rejected sizes are 5 and 6 atoms** -- exactly
ring-sized. The LLM proposes ring systems and the cap throws them away, which is the same constraint that
makes every mined CompoGrow template a tree (§6h). One cap is limiting both ideas, from opposite directions:
Idea 2 cannot mine a ring, Idea 1 cannot keep one when it is offered.

This does **not** change how E2 rounds 1-2 are run (D26). They stay at max_size 4 so the feedback-refinement
effect is measured against round 0 rather than confounded with a configuration change, and `reject_counts`
is part of the feedback, so whether the LLM learns to stop proposing oversized templates is itself one of
the things the rounds measure. A larger-max_size E2 is a separate experiment, not a repair to this one.

- **D26 (user-approved 2026-11-26, overnight authorization).** Two runs approved to proceed unattended:
  - **E7** (`scripts/e7_maxsize.sh`, new): max_size = 6, three discovery rules, seed 0, otherwise identical
    to `e1_discover.sh` so the only difference from E1 is ring expressibility. ~14 GPU-h from the ~65
    freed by E3 (D23). Gated on `tm/ring_capacity.py`: it launches only if some max_size > 4 puts at least
    5 ring-bearing templates in the top-80 *and* they carry >= 2% of its frequency mass, since a handful of
    rare ring patterns would not move the trajectory distribution and would waste the budget.
  - **E2 rounds 1 and 2** (`scripts/e2_rounds.sh`, new): propose -> score -> reward per round, refusing to
    propose from a round with any pending proposal and refusing to reward a round with any unscored library.

### 6i. Overnight 2026-11-27: the E7 gate was measuring the wrong thing, and two script races

**The E7 gate's first answer was an artifact of my own harness and must not be used.** It reported
`0/80 ring templates, 0.0% ring mass` at *every* `max_size` in {4, 5, 6, 7}, with the candidate count
pinned at exactly 44 in all four rows, and concluded "the tree-only vocabulary is a property of the
candidate miner, not of max_size". That conclusion is unsupported. The invariance was the tell: a cap that
binds cannot produce identical output at 4 and at 7.

Cause: `tm/ring_capacity.py` called `mine_candidates` **once**, on a freshly constructed
`CompoGrow(max_size=ms)` whose library is *empty*. With no composites, `decompose` emits only `atom`
primitives, so in the pair-merge loop every `made[aid]` is a single atom and every candidate is
`len(merged) == 2`. Two is `<= max_size` for all four settings, so the cap was never reached, and a 2-atom
attachment pattern cannot contain a cycle. The 44 is just the number of distinct 2-atom attachment patterns
in ZINC, which is why it did not move.

What the first version missed is that templates reach size 4 only because growth is **iterative**:
`grow_library` adopts the top `m` candidates, the next round's `decompose` fires those composites, and
merging a composite with its neighbour yields a larger candidate. So expressing a ring needs *both* a
`max_size` admitting the node set *and* a growth path whose intermediate templates are themselves adopted
-- a strictly stronger condition than the one-shot test checked. `ring_capacity.py` was rewritten to run
the real loop (`grow_library`, freq rule, `grow_m = 8`, 10 rounds = 80 templates, matching the E1
libraries; freq needs no network, so still pure CPU). The docstring now records the bug so the discarded
number is not mistaken for evidence later. **E7 remains un-launched pending the corrected probe** -- the
D26 gate is unchanged, only the instrument was repaired.

Note this does not disturb §6h's *evidence*: that all 232 templates in the three E1 libraries are trees was
established directly from the shipped libraries by two independent methods, not from this probe. What was
unsupported was only the claim about *which* component makes them trees.

**E2 round 1: propose/score race (fixed).** `e2_rounds.sh` waited for proposals with
`ls $R/e2/round$RD/lib*.json && break`, but `tm/llm_propose.py` writes `lib<i>.json` inside its
per-proposal loop (:276) and `proposals.json` only after that loop ends (:278). The wait therefore returned
as soon as the *first* library appeared, and the `ids` list was frozen from that partial listing: round 1
was being scored on 5 of the 12 libraries it eventually produced, chosen by nothing but write order. The 7
unscored ones would then have made the round-2 propose refuse on its own completeness guard. Both the wait
and the already-proposed check now key on `proposals.json`. Driver relaunched; the 4 libraries already
scored keep their metrics, since `score` skips on `metrics.json` rather than on directory existence.

**E2 round 1 interim (4 of 12 scored, unconfounded by the above since all 12 are now queued).**
Quality is `-(FCD + 10*(1 - validity/100))`, as `tm/e2_reward.py:21`:

| round | best | FCD | validity | quality |
|---|---|---|---|---|
| 0 | p11 | 9.789 | 78.45% | **-11.944** |
| 1 (partial) | p0 | 10.361 | 66.85% | **-13.676** |

Round 1 has **not** yet improved on round 0; its best so far is 1.73 quality worse, driven by validity
(-11.6 points) rather than FCD. Two caveats before this is read as a negative result for Idea 1: only 4 of
12 round-1 libraries are scored, and the selection of those 4 was the write-order artifact above.

Where feedback *did* work is format compliance, which is the part of the loop that actually sees
`reject_counts`: disconnected patterns 34 -> 17, malformed bond orders 9 -> 0, admitted templates 134 ->
156, supported 48 -> 58 (per 16 proposals, ~250 proposed templates each round). But `max_size` rejections
went the other way, from 44% of all rejections to **52%** (31 of 60; sizes `{5: 20, 6: 4, 7: 4, 8: 1,
9: 1, 10: 1}`). The LLM learns the syntax from feedback and keeps proposing ring-sized templates, which
strengthens the §6h reading: the cap, not the proposer, is what Idea 1 is fighting.

A correction to my own earlier reading in this session: I first compared round 1's FCDs against round 0's
`best_quality` of -11.944 and reported that feedback refinement was improving. That was wrong -- -11.944 is
the quality, not the FCD, and round 0's best FCD is 9.789. The table above is the correct comparison.

### 6j. E5 arm T=1 overturns 6h's mechanism: the vocabulary was never the problem, the schedule was

E5's first arm finished and it is the most important result of Idea 2 so far. `t1` loads
`compogrow_freq_s0`'s **final 80-template library** and holds it fixed for the whole run. The vocabulary is
therefore *identical* to the one §6h indicted -- same 80 templates, all trees, `max_size 4`, zero ring
closures expressible. A diff of the two launch argument sets differs in exactly three entries:

    grow_every   0     vs  2000
    lib_json     freq_s0/final_library.json  vs  None
    out          runs/e5/t1  vs  runs/compogrow_freq_s0

Same seed (0), same 27343 steps, same batch 128, same `max_size 4`, same omega temperature 1.0. So this is
a controlled comparison of *library stationarity* and nothing else:

| run | FCD | NSPDK | validity | act/mol |
|---|---|---|---|---|
| `compogrow_freq_s0` (grown online) | 3.667 | 0.01644 | 92.25 | 19.92 |
| **`t1` (same library, fixed)** | **2.692** | **0.00282** | 92.97 | 19.92 |
| fraggrow (3 seeds) | 2.509 | 0.00245 | - | 9.9 |
| defog (3 seeds) | 2.788 | 0.00284 | - | - |
| atomgrow (3 seeds) | 3.506 | 0.00367 | - | 24.4 |

**NSPDK improves 5.8x and FCD by 0.98 with the vocabulary held constant.** `t1` is within noise of DeFoG on
both metrics (2.692 vs 2.788, 0.00282 vs 0.00284), beats AtomGrow on both, and trails FragGrow only
modestly -- at the same 19.92 actions/molecule as the run it is compared against, so this is not bought
with longer trajectories.

This **refutes §6h's mechanism as an explanation of the NSPDK deficit.** §6h argued that `max_size = 4`
makes rings inexpressible, forcing every ring bond into a separate closure primitive, and that this is what
produced the 5-9x NSPDK gap. The same inexpressible-ring vocabulary, merely held fixed, gives NSPDK 0.00282.
Expressibility cannot be the cause of a gap that disappears without changing expressibility. §6h's
*measurements* stand (all 232 templates are trees; generated rings 2.03 vs 2.73; terminal atoms 24% vs 18%)
and were established independently of the broken probe in §6i, but their attribution was wrong.

The actual cause is the growth schedule. `freeze_frac = 0.25` does **not** mean growth finishes in the
first quarter -- the log reads `freeze_step: 20507`, which is 0.75 x 27343, so growth runs across the first
*three quarters* and the library only reaches 80 templates at step 20000:

    step  2000 -> library  8      step 12000 -> library 48
    step  4000 -> library 16      step 14000 -> library 56
    step  6000 -> library 24      step 16000 -> library 64
    step  8000 -> library 32      step 18000 -> library 72
    step 10000 -> library 40      step 20000 -> library 80

So `compogrow_freq_s0` trained with the action space it is finally *evaluated* under for only 6843 of 27343
steps (25%), against `t1`'s 27343 (100%). Two readings remain, and this experiment does not separate them:

1. **Nonstationarity** -- interleaving growth with training leaves the model fit to a vocabulary that keeps
   being replaced, and the damage persists past the freeze.
2. **Exposure** -- nothing is wrong with interleaving; the final vocabulary simply got only a quarter of the
   training steps.

Both are properties of the schedule rather than of the discovered actions, so the headline conclusion is
the same either way and does not depend on choosing between them. Separating them needs an arm that holds
the library fixed but varies post-freeze steps (or varies `freeze_frac` at fixed total steps); logged as a
candidate **E8**, not launched, no budget committed.

**Consequence for the Idea-2 claim.** The result flips from negative to positive, with a precise and
reportable caveat. Discovered action vocabularies reach hand-designed quality (DeFoG-level NSPDK and FCD,
better than AtomGrow) *when used the way hand-designed vocabularies are used -- fixed from the start of
training*. What underperforms is not the discovery but the online schedule in which §4.4 embeds it. The
natural protocol to report is two-stage: discover a library, then retrain against it frozen. E4's
quality-compute curves must then carry the discovery run's cost as part of stage one's accounting, since
`t1` inherits a library produced by a full 27343-step run it does not pay for.

Note E5's remaining four arms (t2, t3, t5, uniform) are all fixed-library by construction, so the omega
temperature sweep is measured entirely inside the fixed-library regime, which is the regime worth
characterizing. E5 keeps its original purpose and now also supplies four more fixed-library runs.

Also: the ablation-2 confound flagged earlier (seed-0 ordering random > freq > freqdep tracking composite
firing rate) is unaffected -- all three of those runs grew their libraries online, so they share this
schedule penalty and remain comparable to each other.

**Shape confirmation (`eval/gen_shape.py`, 2026-11-27).** The decisive test of §6h's attribution: if
inexpressible rings caused the motif deficits, `t1` must still show them, since `t1` uses the identical
tree-only `max_size 4` library. It does not.

| set | atoms | rings | 5-rings | 6-rings | deg 1 (terminal) | deg 2 | deg 3 |
|---|---|---|---|---|---|---|---|
| test | 23.03 | 2.729 | 0.305 | 0.651 | 0.179 | 0.506 | 0.300 |
| `t1` (fixed library) | 28.24 | **3.442** | **0.307** | **0.645** | **0.169** | 0.504 | 0.313 |
| `compogrow_freq_s0` (online) | 20.25 | 2.029 | 0.414 | 0.539 | 0.240 | 0.442 | 0.295 |
| `fraggrow_s0` | 26.09 | 2.835 | 0.328 | 0.630 | 0.197 | 0.482 | 0.304 |

Every motif deficit §6h attributed to expressibility is gone at unchanged `max_size`:

- **ring-size distribution**: the 5-ring excess and 6-ring deficit (0.414 / 0.539 against the test set's
  0.305 / 0.651) collapse to 0.307 / 0.645, which is *closer to the test set than FragGrow's* 0.328 / 0.630.
- **terminal atoms**: 24.0% -> 16.9% against the test set's 17.9%. This was §6h's primary evidence for
  "systematically unclosed rings". It is a schedule artifact.
- **degree distribution** as a whole: `t1` is 0.169/0.504/0.313/0.014 against the test set's
  0.179/0.506/0.300/0.014 -- a near-exact match, again better than FragGrow.

This is also the mechanism behind the NSPDK number. NSPDK is a neighbourhood-subgraph kernel and keys on
local motifs rather than global composition, so a vocabulary whose ring-size and degree histograms match the
reference scores well almost by construction. §6h had the right diagnosis of *what* was wrong with the
generated graphs and the wrong cause.

The residual error moves to **size**, and in the opposite direction: `t1` overshoots at 28.24 atoms (+5.2
over test, rings 3.442 vs 2.729) where the online run undershot at 20.25 (-2.8). Same vocabulary, opposite
size bias, which is further evidence that what the schedule perturbs is the trajectory-length distribution
rather than the action set. The overshoot is the benign failure mode established earlier in §6h: AtomGrow is
+6.5 atoms off the test set and still has good NSPDK (0.00367), because size error does not disturb local
neighbourhoods while motif error does. It is nonetheless the obvious next thing to fix in the fixed-library
regime, and it is what keeps `t1` (FCD 2.692) behind FragGrow (2.509).

### 6k. Corrected ring-capacity probe: right answer, and the cap is not binding on the miner at all

The repaired `tm/ring_capacity.py` (§6i) ran the real iterative loop -- `grow_library`, freq rule,
`grow_m = 8`, 10 rounds, 47500 graphs -- at `max_size` 4, 5 and 6. Unlike the broken one-shot version it now
shows genuine `max_size` dependence (candidate counts diverge per setting, 258-324 against the one-shot
version's frozen 44), so the instrument works. The answer is unchanged:

| max_size | library after 10 rounds | ring templates | ring mass | size histogram at round 10 |
|---|---|---|---|---|
| 4 | 80 | **0** | 0.0% | `{2: 27, 3: 36, 4: 17}` |
| 5 | 80 | **0** | 0.0% | `{2: 27, 3: 35, 4: 17, 5: 1}` |
| 6 | 80 | **0** | 0.0% | `{2: 27, 3: 38, 4: 15}` |

So the original gate's *conclusion* -- "the tree-only vocabulary is a property of the candidate miner, not
of max_size" -- was correct, even though the reasoning that produced it was invalid (§6i). It is worth being
explicit that the first run was not evidence for this; it is confirmed here for the first time.

The size histograms say something stronger than the gate asked. At `max_size = 6`, **no adopted template
even reaches size 5 or 6** -- the largest is 4, exactly as at `max_size = 4`. Raising the cap does not
produce larger templates at all, so the cap was never the binding constraint on the miner. What binds is the
selection rule: `grow_library` adopts the top `m = 8` candidates by frequency each round, and frequency
overwhelmingly favours small patterns (2- and 3-atom templates are 65 of 80 at every setting). A benzene
needs 5 new atoms *plus* its closing bond, and a pattern that specific is far too rare to enter a top-8
frequency cut. Expressing rings would need a selection rule with a size or ring-closure term, not a larger
cap -- a design change to §4.4, not a flag.

**This corrects my earlier claim that "one cap is limiting both ideas, from opposite directions."** That is
half wrong. The cap genuinely binds **Idea 1**: the LLM proposes ring-sized templates and `max_size 4`
throws away 44% (round 0) and 52% (round 1) of them. It does **not** bind **Idea 2**, whose miner never
proposes anything that large in the first place. The asymmetry is real and is the more interesting statement.

**D27 (2026-11-27). E7 is not run, and its ~14 GPU-h stay uncommitted pending user direction.** Two
independent reasons, either sufficient:

1. It would produce a near-identical library. At `max_size = 6` the adopted vocabulary is still all trees
   with a maximum template size of 4, so an E7 run would differ from its E1 counterpart by almost nothing
   and would answer no question.
2. The premise is void. E7 existed to test whether ring expressibility closes the NSPDK gap, but §6j and
   the shape confirmation show the gap is not caused by the vocabulary -- the identical tree-only library
   held fixed reaches DeFoG-level NSPDK and matches the test set's ring-size and degree histograms.

The D26 gate therefore declined correctly, twice, for different reasons. The budget's better use is fixed
library runs on the `freqdep` and `random` libraries, which would complete the two-stage protocol of §6j
across all three discovery rules and cost roughly the same; that is a user decision, not taken here.

### 6l. E2 complete (rounds 0-2): feedback refinement raises the floor, not the ceiling

All three rounds finished after the race fix in §6i, with 11, 12 and 10 libraries scored out of 16
proposals each (the remainder produced no admissible library and take `R_FAIL`). Quality is
`-(FCD + 10*(1 - validity/100))` per `tm/e2_reward.py:21`; higher is better.

| round | n scored | best | median | mean | worst | best FCD | best validity |
|---|---|---|---|---|---|---|---|
| 0 | 11 | **-11.944** | -16.259 | -15.758 | -19.778 | 9.789 | 78.45% |
| 1 | 12 | -13.471 | -15.123 | -15.465 | -19.449 | 10.071 | - |
| 2 | 10 | -12.351 | **-14.016** | **-14.164** | **-16.787** | **9.381** | - |

**The best-of-round and the distribution disagree, and the distribution is the more trustworthy of the
two.** Best-of-round is non-monotonic and peaks at round 0, but it is a max over ~11 noisy draws whose
within-round spread is 8 quality units, so it carries little information. Mean, median *and* worst all
improve monotonically with every round:

    mean    -15.758 -> -15.465 -> -14.164      (+1.59 over two rounds)
    median  -16.259 -> -15.123 -> -14.016      (+2.24)
    worst   -19.778 -> -19.449 -> -16.787      (+2.99)

Monte-Carlo permutation test on the difference in means, 200000 random splits: round 0 vs round 1
`+0.292, p = 0.754`; round 0 vs round 2 `+1.594, p = 0.100`. So the two-round effect is **suggestive but
not significant at 0.05**, and must be reported as such rather than as a demonstrated improvement.

The shape of the effect is consistent and interpretable: **feedback raises the floor without raising the
ceiling.** That is what the feedback channel can actually teach. Proposals see `reject_counts`, so they
learn format and admissibility -- disconnected patterns 34 -> 17, malformed bond orders 9 -> 0, admitted
templates 134 -> 156, supported 48 -> 58 -- which eliminates the catastrophically bad proposals and lifts
the mean, median and worst. Nothing in the feedback conveys *what makes a vocabulary good*, so the best
proposal does not improve: the ceiling is set by the LLM's chemical prior, which does not change between
rounds. Round 2's best FCD (9.381) is in fact the best of all 33 libraries, so the ceiling is flat rather
than falling; it is the validity-penalized quality that puts round 0 nominally on top.

Correction to my own interim read earlier in this session: I reported mid-round-1 that "round 1 has not yet
improved on round 0", comparing best-of-round only, on 4 of 12 libraries selected by the write-order
artifact of §6i. With all 33 libraries scored, the distributional statistics improve every round and the
best-of-round comparison is the one that does not. The honest summary is the floor/ceiling split above, not
either single-number claim.

**Status of Idea 1 as a whole.** Rung 1 (E0 proxy gate) failed, so rung 4 (E3/GRPO) was never run (D23).
Rung 2 is round 0, rung 3 is the refinement above. The reportable result for §5.5 is therefore: LLM-proposed
action vocabularies are admissible and trainable, feedback refinement reliably improves the *distribution*
of proposals by teaching admissibility, no round produced a library competitive with the hand-designed
baselines, though the comparison is not like-for-like: E2's proxy runs train for `MOLS/128 = 781` steps
against the full runs' 27343, 35x shorter, so best E2 FCD 9.381 against FragGrow's 2.509 and AtomGrow's
3.506 measures the proxy regime and not a trained model. Whether any E2 library survives a full-length run
is untested; the cheapest version of that test is one 27343-step run on round 2's best library, which would
also slot into the two-stage protocol of §6j), and the one structural constraint the LLM keeps hitting is `max_size`,
which rejects 44% then 52% of its proposals (§6k: this cap binds Idea 1 but not Idea 2).

### 6m. E1 complete (9/9): ablation 2's ordering is schedule damage, not vocabulary quality

All nine E1 runs have metrics (`e1_loop.sh` pass 4, 2026-11-27 10:38Z). E7 never launched, so the glob
collision patched in the overnight session never had the chance to inflate this count.

| rule | n | validity % | FCD | NSPDK | actions/mol | \|lib\| |
|---|---|---|---|---|---|---|
| freq | 3 | 92.0 ± 0.2 | 3.615 ± 0.062 | 0.01668 ± 0.00031 | 19.85 | 80 |
| freqdep | 3 | 92.3 ± 0.6 | 3.660 ± 0.096 | 0.01823 ± 0.00136 | 19.84 | 80 |
| **random** | 3 | 92.8 ± 1.5 | **3.121 ± 0.294** | **0.00799 ± 0.00336** | 20.93 | 75 |

**Random selection beats both frequency and Eq. 17's Freq x Dep, on both metrics, with fully separated
ranges** -- random's worst FCD (3.389) is better than freq's best (3.546), and random's worst NSPDK
(0.01061) is better than freq's best (0.01644). With 3 seeds per arm the smallest attainable two-sided
rank-sum p is 0.10, which is what full separation gives, so this is as strong as the pre-registered design
can report: consistent in direction across every seed, not significant at 0.05.

**But the ordering must not be read as "random discovery finds better vocabularies."** It measures how
little each rule perturbs training. Placing the completed runs against composite usage:

| run | actions/mol | NSPDK |
|---|---|---|
| `compogrow_freqdep` online | 19.84 | 0.01823 |
| `compogrow_freq` online | 19.85 | 0.01668 |
| `compogrow_random` online | 20.93 | 0.00799 |
| `atomgrow` primitives only | 24.40 | 0.00363 |
| **`e5/t1` fixed library** | **19.92** | **0.00282** |

Among the online runs NSPDK is **monotone in actions/molecule**: the more a run leans on its discovered
composites, the worse it scores, and the limit of that trend is AtomGrow, which uses none at all and beats
every online CompoGrow run. The mechanism is concrete: `grow_library` sets `weights[k] = cnt[k]`, so the
random rule adopts low-count candidates whose omega weights are correspondingly small, their composites fire
rarely, trajectories stay close to primitive-only AtomGrow, and the action space is perturbed least.
Random wins by doing the least damage.

**`t1` breaks the trend and settles the interpretation.** It fires composites as heavily as `freq` (19.92
vs 19.85 actions/molecule) and has the best NSPDK of all 14 runs considered here. Composite usage is
therefore not harmful in itself -- only changing the library while the model trains against it is. This
closes the confound flagged before E1 finished ("the seed-0 ordering tracks composite firing rate and weight
concentration exactly, so it must not be reported as random beating frequency+dependence until E5/E7
separate them"). E5's T=1 arm separated them, and the resolution is that **both** readings were partly
right: the ordering is real and reproducible across seeds, and it is caused by firing rate rather than by
vocabulary quality.

**The dependence term does nothing, and `e1_analyze.py`'s built-in guard says why.** Jaccard overlap on
final template sets:

    within freq    (3 seeds): 0.883        freq vs freqdep: 0.761
    within freqdep (3 seeds): 0.798        freq vs random : 0.249
    within random  (3 seeds): 0.193        freqdep vs random: 0.244

Cross-rule `freq vs freqdep` (0.761) is essentially as high as within-`freqdep` (0.798): the dependence term
barely changes *what is found*, so the freq/freqdep null is **search insensitivity, not evidence that Eq. 18
is worthless** -- exactly the distinction the script was written to force. The logged dependence spread
confirms it directly: Dep ranges over 0.41-3.08 across rounds (a factor of 2-7) while Freq ranges over
orders of magnitude, so `Score = Freq * Dep` is frequency in disguise. The pre-registered concern about
Eq. 17's leverage is confirmed empirically rather than inferred from the quality table.

**Random's libraries are nearly disjoint yet best.** Within-rule Jaccard for random is 0.193 -- three
essentially different libraries -- and all three beat freq's highly reproducible ones (0.883). The *identity*
of the discovered composites barely matters to final quality; what matters is how much they are used. This
is the strongest single piece of evidence that §4.4's selection rules are not doing the work they are
designed to do.

**E6 material (§6.4), from the same analysis.** Template sizes are `{2: ~25, 3: ~36, 4: ~17}` across all
nine libraries, maximum size 4 everywhere, consistent with §6k. Overlap with FragGrow's vocabulary is
**0.0 to 0.0125 (0 or 1 template of 80)** for every run: the discovered composites share essentially nothing
with hand-designed ring systems, which follows from §6k -- FragGrow's vocabulary is ring systems and no
discovered template contains a cycle. Written to `docs/e1_ablation.json`.

### 6n. E5 omega-temperature sweep (3 of 5 arms): T = 3 beats every baseline, and D25 is answered

The sweep is exactly controlled: all arms load the *same* 80-template library from `compogrow_freq_s0`,
confirmed from `traj_stats.json` (`template_sizes {2: 26, 3: 38, 4: 16}`, `coverage 1.0`,
`fraggrow_overlap 0 of 87` -- identical in all three), and differ only in Eq. 16's temperature `T`.

| arm | T | FCD | NSPDK | validity | uniqueness | actions/mol |
|---|---|---|---|---|---|---|
| t1 | 1 | 2.692 | 0.00282 | 92.97 | 100.00 | 19.92 |
| t2 | 2 | 2.581 | 0.00254 | 92.87 | 100.00 | 18.03 |
| **t3** | **3** | 2.253 | **0.00201** | 93.23 | 100.00 | 17.15 |
| t5 | 5 | **2.250** | 0.00216 | 92.80 | 100.00 | 16.60 |
| uniform | inf | 2.276 | 0.00223 | 93.36 | 100.00 | **15.64** |

For reference: fraggrow 2.509 / 0.00245, defog 2.788 / 0.00284, digress 4.048 / 0.00262, atomgrow
3.506 / 0.00367, bondedit 3.952 / 0.00416.

**There is an interior optimum at T = 3, and trajectories shorten monotonically throughout:**

    T         1        2        3        5      uniform
    FCD      2.692    2.581    2.253    2.250    2.276     improves, plateaus at T >= 3
    NSPDK  0.00282  0.00254  0.00201  0.00216  0.00223     best at T = 3, worsens monotonically after
    act/mol  19.92    18.03    17.15    16.60    15.64     monotone down, no turn

From T = 1 to T = 3 this is a strict Pareto improvement -- better on both metrics *and* shorter -- which
makes `T` the most valuable knob found in the project so far. **At T = 3 the discovered vocabulary beats
every hand-designed baseline on both FCD (2.253 vs FragGrow's 2.509) and NSPDK (0.00201 vs 0.00245)**,
while still using more actions per molecule than FragGrow's 9.9. T = 5 then buys a further 0.55 actions per
molecule at statistically indistinguishable FCD (2.250 vs 2.253) and a 7% worse NSPDK, so T = 3 is the
quality choice and T = 5 the shortness choice; both beat FragGrow on both metrics.

That NSPDK has an **interior** optimum is itself the informative part: it means Eq. 16's temperature is a
real tuning parameter with a trade-off, not a monotone "flatter is better" artifact that would reduce to
"always use a uniform frontier". This was recorded as a falsifiable prediction before the last arm landed --
the interior optimum requires `uniform` (T -> infinity) to be worse than T = 3 -- and **it held**: NSPDK
worsens monotonically past T = 3 (0.00201 -> 0.00216 -> 0.00223) and uniform's FCD (2.276) is worse than
both T = 3 and T = 5. A uniform frontier is *not* the right answer; the frequency prior carries real signal
and merely needs tempering.

**The sweep traces a quality-cost frontier parameterized by T, which is E4's input.** Three settings are
non-dominated: T = 3 (best NSPDK 0.00201, 17.15 actions), T = 5 (best FCD 2.250, 16.60 actions) and uniform
(shortest trajectories 15.64, both metrics slightly worse). T = 1 and T = 2 are dominated outright. So
`T` buys trajectory shortness against motif fidelity along a smooth curve, and **every setting with T >= 3
beats FragGrow -- the strongest hand-designed baseline -- on both FCD and NSPDK simultaneously**
(FragGrow 2.509 / 0.00245), while FragGrow remains far shorter at 9.9 actions per molecule.

**D25 is answered.** The decision was "do not re-run E1 on a guessed T; measure with E5 first." Measured:
T = 1, the value all nine E1 runs used, is the *worst* of the four settings tried, on both metrics and on
trajectory length. The measured choice is T = 3.

**On my own predictions, which went wrong and then right for the wrong reason.** At E5's launch I predicted
higher T would improve NSPDK through decomposition diversity. After §6h I reversed that, arguing the
tree-vocabulary mechanism implied higher T -> more composite firings -> more deferred ring closures ->
*worse* NSPDK, and recorded that I had had the sign wrong. The data now shows the original prediction was
correct and the §6h-based reversal was the error -- consistent with §6j and §6k, which independently
established that §6h's mechanism was not what drives NSPDK. The lesson for the write-up is that the
reversal was reasoning from a mechanism that had not been tested, which is why §6j's controlled comparison
and this sweep were worth running rather than arguing from.

**The sign of the firing-rate effect inverts between regimes, which is the cleanest statement of the whole
Idea-2 result.** Under the *online* schedule (§6m), NSPDK is monotone in actions/molecule the other way:
the more a run leans on its composites, the worse it does, with AtomGrow's primitives-only limit beating
every online CompoGrow run. Under a *fixed* library (here), leaning harder on the same composites makes
quality strictly better. Same action vocabulary, opposite sign, with library stationarity the only
difference -- discovered composite actions are good for the model and the discovery schedule is what spoils
them.

- **D28 (user-approved 2026-11-27).** Both follow-ups from §6n and §6j authorized and launched:
  - **E8** (`scripts/e8_t3.sh`, new): E1's full ablation 2 re-run at the measured omega temperature
    **T = 3** -- three rules x three seeds, identical to `e1_discover.sh` in every other respect. Rationale:
    all nine E1 runs used T = 1, which §6n measured as the worst of five settings on FCD, NSPDK *and*
    trajectory length at once, so ablation 2's conclusion was drawn entirely at the worst setting of a knob
    that matters more than the discovery rule does. ~90 GPU-h. Outputs `runs/e8_t3_{rule}_s{seed}`,
    deliberately NOT under `compogrow_*` so neither `e1_loop.sh`'s completion glob nor
    `eval/e1_analyze.py` can confuse an E8 run with the T = 1 table it is to be compared against.
  - **E9** (`scripts/e9_fixed.sh`, new): the two missing arms of §6j's two-stage protocol -- the `freqdep`
    and `random` final libraries held fixed at T = 3, seed 0. The third arm already exists and is not
    re-run: E5's `t3` *is* the freq library fixed at T = 3. Together the three give a discovery-rule
    comparison **inside** the fixed-library regime, which is the comparison ablation 2 was attempting and
    could not make, because online growth confounds the rule with how much the library perturbs training
    (§6m). ~14 GPU-h, the budget freed by declining E7 (D27). Outputs `runs/e9_fix_{rule}_s0`.

  Both run on `jacobrg-preemptible` with `GPUTYPE=a100`, which is the hardware E1 and E5 actually ran on
  (verified from the logs: every E1 and E5 run reports `NVIDIA A100 80GB PCIe`), so the T = 1 vs T = 3
  comparison does not cross hardware. Requesting A100 also keeps these off the A5000 and A6000 nodes
  entirely, so the DMS pods cannot be touched. At launch the cluster was full (A100 0/16 free, A6000 0/16,
  A5000 4 free = exactly the floor that must stay free), so the jobs queue as Pending and start as slots
  free. Driver `e89_loop.sh` clears terminal-state pod names and re-runs both launchers each pass, since
  each launcher exits once its runs are placed.

**Selection protocol fix (D29, 2026-11-27): T is chosen on the iteration split, not on test.**

T = 3 was initially picked by reading FCD and NSPDK off the **test** split, which violates the proposal's
own protocol. `eval/eval_mol.py:172` documents `--ref iter` as "the 5% iteration split carved out of the
training subset (proposal sec 4.3: action-space search is rewarded on the iteration set, never on
validation or test)". The omega temperature is an action-space hyperparameter, so §4.3 puts its selection on
the iteration set. Selecting on test would have made the headline a fitted number rather than a held-out
one.

All five arms were therefore re-scored against `--ref iter` on their existing samples -- no retraining, the
metric takes about 95 s per run -- written to `metrics_iter.json` so the test metrics are untouched:

| arm | T | iter FCD | iter NSPDK | test FCD | test NSPDK |
|---|---|---|---|---|---|
| t1 | 1 | 3.142 | 0.00291 | 2.692 | 0.00282 |
| t2 | 2 | 3.021 | 0.00259 | 2.581 | 0.00254 |
| **t3** | **3** | **2.689** | **0.00204** | 2.253 | 0.00201 |
| t5 | 5 | 2.712 | 0.00217 | 2.250 | 0.00216 |
| uniform | inf | 2.720 | 0.00221 | 2.276 | 0.00223 |

**The iteration split selects T = 3 independently, on both metrics, and does so more decisively than test
did.** On test the FCD pick was ambiguous (T = 5's 2.250 against T = 3's 2.253, a 0.003 gap); on the
iteration split T = 3 wins FCD outright (2.689 vs 2.712) as well as NSPDK. The NSPDK ordering is identical
under both references (T3 < T5 < uniform < T2 < T1), so the interior optimum is a property of the method and
not of the reference set. Absolute iteration-split values are uniformly worse (FCD about +0.45) because that
reference holds 2500 molecules against the test split's larger set and FCD is sensitive to reference size;
only the ranking is used.

Consequence: **T = 3 is a protocol-compliant, iteration-split selection, and the test numbers reported in
§6n (FCD 2.253, NSPDK 0.00201) are a genuine held-out result.** D28's E8 re-run therefore uses a T that was
not chosen on the data it will be evaluated against.

**The remaining asymmetry is not fixable this way and must be stated in the write-up.** The baselines
received no equivalent hyperparameter sweep: FragGrow's phase-1 runs use `lib_max_frags=None` defaults at
27343 steps, and E0's FragGrow library sweep (variants frag20 through frag600) ran only at proxy length,
781 steps with 2000 samples, so **no tuned FragGrow exists at full budget**. "T >= 3 beats every baseline on
both metrics" is thus a best-of-five CompoGrow against untuned baselines. Reporting the whole T curve guards
against cherry-picking but does not close that gap. Two honest mitigations: E0's sweep trended toward
*larger* fragment libraries, i.e. toward the uncapped default the baseline already uses, so there is no
indication a tuned FragGrow would gain much (an argument, not a measurement); and FragGrow still wins
decisively on trajectory length, 9.9 actions per molecule against T = 3's 17.15, which no setting of T
affects.

## 6o. E9 and E8: the discovery-rule ordering reverses, and omega temperature interacts with the schedule

Both E8 (ablation 2 re-run at T = 3) and E9 (the two missing fixed-library arms) reported at seed 0 on
2026-11-27. Together they overturn ablation 2's conclusion a second time, and this time in the direction
that makes Idea 2 work.

### E9: with the library held fixed, freq > freqdep > random

All nine cells below come from the same libraries. Only the training schedule differs: "fixed" loads the
library from a completed E1 run and holds it constant for all 27343 steps (`--lib_json ... --grow_every 0`);
"online" is E1/E8's growth schedule. Fixed arms are at T = 3, online at the T shown. Seed 0 throughout.
(The freq/fixed/T=3 cell is `runs/e5/t3`, which E9 deliberately did not re-run.)

| rule | regime | T | act/mol | FCD | NSPDK |
|---|---|---|---|---|---|
| freq | fixed | 3 | 17.15 | **2.253** | **0.00201** |
| freqdep | fixed | 3 | 17.17 | 2.373 | 0.00231 |
| random | fixed | 3 | 19.62 | 2.638 | 0.00281 |
| freq | fixed | 1 | 19.92 | 2.692 | 0.00282 |
| random | online | 1 | 21.16 | 3.389 | 0.00916 |
| freq | online | 1 | 19.92 | 3.667 | 0.01644 |
| freqdep | online | 1 | 19.91 | 3.770 | 0.01977 |
| random | online | 3 | 19.22 | 5.057 | 0.01531 |
| freq | online | 3 | 17.23 | 7.497 | 0.03438 |
| freqdep | online | 3 | 17.18 | 7.354 | 0.03555 |
| FragGrow | baseline | - | 9.9 | 2.433 | 0.00220 |

**Fixed: freq > freqdep > random. Online: random > freq > freqdep. A complete reversal.** Ablation 2's
headline -- that the random merge rule beats both designed rules -- was an artifact of online growth, as
§6m suspected but could not demonstrate. With the confound removed, frequency-based discovery is the best
rule, not the worst.

Three consequences, in order of importance.

1. **The positive claim is rule-dependent, which means the discovery rule does real work.** freq-fixed beats
   FragGrow on both FCD (2.253 vs 2.433) and NSPDK (0.00201 vs 0.00220); random-fixed beats it on neither
   (2.638, 0.00281). Under the online schedule every arm lost to FragGrow and the rule looked irrelevant.
   The rule was never irrelevant; the schedule was destroying the signal.
2. **The act/mol-to-quality relation inverts between regimes.** Online, quality tracked how *little* the
   composites fired (§6m: NSPDK monotone in act/mol, so the arm using its composites least did best).
   Fixed, the arm with the *shortest* trajectories is the best one (freq, 17.15 act/mol, best FCD and
   NSPDK). The sign flip is independent evidence that the online runs were measuring schedule damage and
   not vocabulary quality: a vocabulary cannot be both better and worse for being used more.
3. **freqdep still tracks freq closely** (0.00231 vs 0.00201, a 15% gap against random's 40%), consistent
   with §6k's finding that Eq. 17's dependence term is frequency in disguise (cross-rule Jaccard 0.761,
   Dep spread 0.41-3.08 against Freq's orders of magnitude). The rule comparison that *does* separate is
   frequency-informed versus random, not Freq versus Freq x Dep.

### E8: raising T makes online growth much worse, so T interacts with the schedule

| rule | online, T = 1 | online, T = 3 | fixed, T = 1 | fixed, T = 3 |
|---|---|---|---|---|
| freq | 0.01644 | 0.03438 | 0.00282 | **0.00201** |
| freqdep | 0.01977 | 0.03555 | - | 0.00231 |
| random | 0.00916 | 0.01531 | - | 0.00281 |

Uniformly about 2x worse on every rule, and FCD moves the same way (3.667 -> 7.497 for freq). **T = 3 is
the best omega temperature with a fixed library and the worst with an online one.** This is a real
interaction, not noise: it replicates across all three rules at seed 0, in the same direction, at a
magnitude far above the between-seed spread E1 showed (freq NSPDK 0.01644/0.01656/0.01702 across seeds).

E8 was authorized under D28 to rescue ablation 2 by re-running it at the better T. It did the opposite: it
produced a sharper version of the same negative, and the rescue came from E9 instead. Recording this because
D28's stated expectation was explicitly the other way round.

**Mechanism.** T is a gain knob on how strongly a library change propagates into the training data. At
T = 1, omega = (count/max) concentrates the decomposition distribution on frequent actions, which are mostly
primitives, so a newly added composite is rarely selected and each growth round barely perturbs the data.
At T = 3 the frontier draw is nearer uniform, so new composites are selected much more often -- visible
directly in act/mol, which drops 19.92 -> 17.23 for freq, i.e. composites firing harder -- and every growth
round shifts the training distribution further. More composite usage is good when the library is fixed and
bad when it is still moving. Consistent with this, the within-E8 ordering is again random best (0.01531),
the rule whose composites fire least.

### A minor factual correction

`eval/lib_stat_gate.py` reports `e8_t3_random_s0` as the first library containing **2 ring-bearing
templates** (edges - size > 0 on the canonical key). Every other library measured, in E1, E5, E8 and E9,
has zero. §6k's statement that CompoGrow's miner cannot reach rings because `_subtrees` grows only along
tree children is therefore slightly too strong: it reaches them very rarely, 2 of 80 in one run of twelve.
The conclusion is unaffected -- ring mass remains ~0% and D27 (declining E7) stands -- but "never" should
read "in 1 of 12 libraries, 2 of 80 templates".

## 6p. The GRPO question, revisited; and D30

User asked on 2026-11-27 whether E3/GRPO can now be attempted, and what else can progress the project.

### Why D23 still holds, now with two independent corroborations

D15 gated GRPO on E0's proxy-reward fidelity at Spearman rho >= 0.7; E0 measured **0.19 within the
fragment family**, the family GRPO would actually search, so D23 declined to run it rather than optimize
against a reward the gate calls uninformative. Nothing since has weakened that, and two things strengthen it:

1. **E2's refinement trajectory.** ~~Best reward across three rounds: -12.4197 -> -13.9477 -> -12.8378.
   Non-monotone, no progress in three rounds of LLM feedback (§6l). That is independent evidence the proxy
   surface is not searchable by *anything*, not merely that GRPO would search it badly.~~
   **Withdrawn 2026-11-28 (see §6s).** This argument quotes best-of-round, which §6l had already measured
   and explicitly called uninformative ("a max over ~11 noisy draws whose within-round spread is 8 quality
   units, so it carries little information"), and it ignores §6l's actual finding that the mean, median and
   worst all improve monotonically every round (mean FCD 12.105 -> 11.757 -> 10.808, permutation p = 0.100).
   Citing the one statistic §6l rejected, as corroboration for a conclusion §6l does not support, was an
   error on my part. The distributional trend is weak evidence *for* searchability, not against it.
   **D23 is unaffected**, because corroboration 2 below and the second gate are independent of this point
   and both stand on their own.
2. **§6o's schedule effect.** Final quality varies 5x to 17x between regimes using *identical libraries*.
   A 781-step proxy run cannot observe a schedule-interaction effect at all. So the gate's failure is not a
   tuning problem to be fixed with a longer proxy; the reward is measuring the wrong object.

### The second gate attempt, pre-registered and failed: `eval/lib_stat_gate.py`

GRPO is not blocked by compute, it is blocked by the absence of a cheap reward correlating with full-length
quality. The one candidate costing essentially nothing is a **static statistic of the library itself**. The
script correlates nine of them (template count, mean size, size fractions, ring-bearing templates, weight
entropy, weight top-1 mass, and mean actions/molecule from a 300-molecule CPU decomposition pass) against
full-length NSPDK and FCD. Pre-registered bar, written into the script's docstring before reading output:
|rho| >= 0.7 on NSPDK (D15's bar) **and** >= 8 distinct libraries, computed on the fixed-library runs only,
since that is the one regime where library contents are what varies.

**VERDICT: FAIL, and informatively so.**

| set | runs | distinct libraries | best \|rho\| on NSPDK |
|---|---|---|---|
| fixed-library (the gate set) | 7 | 4 | 0.857 on `mean_actions` |
| online | 12 | 12 | 0.755 on `mean_actions` |
| pooled | 19 | 13 | 0.505 on `mean_size` |

Three reasons the 0.857 is not a pass, beyond failing the pre-registered library count of 8:

- **It is fitted on 4 distinct libraries.** Five of the seven fixed runs share one identical library
  (`compogrow_freq_s0`'s), differing only in T. So the statistic is varying mostly with omega temperature,
  not with library contents, and a rho on 4 points cannot gate a policy search.
- **`mean_actions` is not static.** It requires a decomposition pass and depends on T, so as a reward it
  would not discriminate libraries at fixed T anyway -- it would mostly re-measure the knob E5 already swept.
- **Decisively: its sign flips between regimes.** rho(NSPDK) is **+0.857 fixed and -0.755 online**. Shorter
  trajectories mean better quality with a fixed library and worse quality under online growth. A reward whose
  gradient points in opposite directions depending on a schedule choice the policy does not control is not a
  reward. No single statistic here can serve as a regime-independent objective.

Every purely static statistic is weaker still: the strongest is `n_templates` at -0.408 and library size is
nearly constant (80, or 72 for random) because capacity 256 never binds. The script is written to be re-run
when E10 lands, which brings the fixed-regime count to 9 distinct libraries and makes the power condition
satisfiable; the sign-flip objection would survive that, so a pass is not expected.

**Reportable form for ablation 3:** rung 1 (E0) failed its gate at rho = 0.19; rung 4 (GRPO) is therefore not
run; a second, cheaper gate was pre-registered and also failed, for an independent and stronger reason. That
is a measured negative with two gates, which is a better ablation-3 result than a GRPO run that chased noise.
It does **not** claim GRPO on action vocabularies cannot work -- only that it cannot be driven by any reward
available at this budget.

### D30 (user-approved 2026-11-27). Four follow-ups authorized; E8 runs all three seeds.

Offered a reallocation -- cancel E8 seed 2, since a 2x effect replicating across three rules at seed 0 does
not need a third seed while §6o's reversal rests on n = 1 per arm -- and the user chose **"let 3 seeds run
then report back."** E8 therefore completes as designed, 9/9. Authorized alongside it:

- **E10, `scripts/e10_fixed_seeds.sh`** -- 6 runs, ~25-40 GPU-h. Seeds 1 and 2 of the fixed-library rule
  comparison at T = 3, each arm loading the library *its own seed* discovered (`compogrow_<rule>_s<seed>`,
  all nine of which exist) and training with that seed. A replication of the whole two-stage pipeline, not
  three retrainings of one seed-0 library. Takes §6o's reversal, currently n = 1 per arm, to n = 3.
- **E11, `scripts/e11_early.sh`** -- 1 run, ~4-7 GPU-h. Separates the two readings §6j left tangled:
  exposure (freeze_step 20507 of 27343 leaves only 6843 steps under the evaluation vocabulary) versus
  nonstationarity (the library shifts do lasting damage). **This is an exact discriminator, not an
  approximate one.** `train_tm.py:330` seeds a dedicated growth RNG `random.Random(a.seed + 999)` and
  line 348 passes `net=net if a.discovery == "freqdep" else None`, so for `--discovery freq` the miner reads
  only (library state, graphs, that RNG): it never sees the network or the step counter. With the same seed,
  rule, grow_m and number of rounds, the entire sequence of libraries is **bit-identical however the rounds
  are spaced in time**. So `--grow_every 250 --freeze_frac 0.9` gives freeze_step 2734 and
  grow_at = 250..2500, exactly 10 rounds matching E1's 10, the same 80 templates, and the same intermediate
  libraries -- changing only exposure, 24609 steps instead of 6843. Three points on one axis:
  e8_t3_freq_s0 (0.03438, 6843 steps) -> E11 -> e5/t3 (0.00201, 27343 steps). Near e5/t3 means the damage was
  exposure and online discovery needs only a schedule change; near e8_t3_freq_s0 means the shifts themselves
  do lasting harm and online growth is the wrong protocol. Run at T = 3 because the contrast there is 17x
  versus 5.8x at T = 1, resolving the landing point far better. Must be `freq`, not `freqdep`, or the
  bit-identical-library argument fails.
- **E4, `scripts/e4_nfe.sh`** -- ~3-5 GPU-h, the last committed experiment outstanding. No retraining:
  `--sample_only` from existing `ckpt.pt` at NFE 25/50/100/200/400/800, n = 2000 samples. The baselines
  (atomgrow_s0, bondedit_s0, fraggrow_s0) already have those sample files from `scripts/sweep_steps.sh` and
  need only evaluation, so each arm does just its missing half. **`--traj_stats 0` is mandatory, not
  optional:** with traj_stats > 0, `train_tm.py:403` rewrites `final_library.json` and `:405` rewrites
  `traj_stats.json` in the run directory. Passing 0 skips that block, leaving the pass strictly additive
  (`samples_2000_s<N>.pkl`, `latency_2000_s<N>.json`, `metrics_2000_s<N>.json` only; n = 2000 keeps every
  filename disjoint from the 10000-sample headline run). Curve FCDs are at n = 2000 and so are not
  interchangeable with table FCDs at n = 10000; only within-curve comparisons are used. Reference split is
  `test`: E4 reports a curve for an already-selected configuration and selects nothing, so D29's
  iteration-split rule does not bind.
- **The gate retry above**, `eval/lib_stat_gate.py`, CPU-only. Done; failed as recorded.

Driver: `scratchpad/e_all_loop.sh`, launching in value-per-GPU-h order (E11 -> E10 -> E4 -> E8) so the open
questions get slots before E8's confirmation of a known negative. Each launcher runs under `timeout` because
`wait_for_slot` blocks on its own pod-name prefix -- the starvation bug from the E8/E9 driver. Preemptible
queue and A100 only, per the standing instruction. Concurrency caps: E11 1, E10 3, E4 1, E8 2.

## 6q. E11, E10 and E4: the mechanism is nonstationarity, and the rule effect is an order of magnitude smaller than the schedule effect

State at 2026-11-28 05:10Z: E8 8/9, E10 3/6 (seed 1 complete, seed 2 running), E11 1/1, E4 15/36 curve
points. Grouped means with between-seed standard deviations, so the rule comparison is read against its
own noise rather than off single runs:

| group | n | FCD mean | sd | NSPDK mean | sd | act/mol |
|---|---|---|---|---|---|---|
| fixed T=3 freq | 2 | **2.217** | 0.051 | **0.00209** | 0.00011 | 17.23 |
| fixed T=3 freqdep | 2 | 2.383 | 0.014 | 0.00225 | 0.00008 | 17.26 |
| fixed T=3 random | 2 | 2.461 | 0.250 | 0.00251 | 0.00043 | 19.21 |
| FragGrow | 3 | 2.509 | 0.079 | 0.00245 | 0.00023 | 9.9 |
| AtomGrow | 3 | 3.506 | 0.355 | 0.00367 | 0.00024 | 24.4 |
| online T=1 freq | 3 | 3.615 | 0.062 | 0.01668 | 0.00031 | 19.85 |
| online T=1 freqdep | 3 | 3.660 | 0.096 | 0.01823 | 0.00136 | 19.84 |
| online T=1 random | 3 | 3.121 | 0.294 | 0.00799 | 0.00336 | 20.93 |
| online T=3 freq | 3 | 7.354 | 0.276 | 0.03305 | 0.00115 | 17.26 |
| online T=3 freqdep | 3 | 7.248 | 0.094 | 0.03390 | 0.00143 | 17.22 |
| online T=3 random | 2 | 4.532 | 0.743 | 0.01106 | 0.00602 | 19.75 |
| **E11 early-growth** | 1 | 7.818 | - | **0.03248** | - | 17.23 |

### E11: the damage is nonstationarity, not exposure. The discriminator fired cleanly.

E11 moved all 10 growth rounds into the first 10% of training, giving **24609 steps of exposure under the
final vocabulary instead of 6843**, with a bit-identical library sequence (D30's RNG argument). If exposure
were the mechanism it should have recovered toward the fixed arm's 0.00209.

It did not move at all. **E11's NSPDK of 0.03248 sits inside the three E8 freq runs' range of
0.03238-0.03438, within half a standard deviation of their 0.03305 mean**, and its FCD of 7.818 is at the
top of their 7.035-7.528 spread. A 3.6x increase in exposure bought nothing.

**Conclusion: the 16x online-versus-fixed penalty is caused by the library changing during training, and
the damage is permanent.** It is not undertraining on the final vocabulary, so it cannot be fixed by
adjusting `freeze_frac`. §6j listed exposure first as the more likely of the two readings; that was wrong,
and this is the measurement that settles it. Consistency check: act/mol is 17.23 for E11, 17.23 for fixed
freq and 17.26 for online freq, so trajectory length is set by (library, T) alone and the schedule changed
only what the run was trained on, exactly as intended.

One honest limit on the scope of the claim. E11 compresses growth into the *earliest, most plastic* phase
of training, so strictly it shows that shifts occurring early do lasting damage. It does not separate that
from a general "shifts anywhere do lasting damage", and separating those would need a late-compressed arm,
which necessarily also has near-zero exposure and so cannot be read cleanly. The practical conclusion is
unaffected: no placement of the growth schedule that was actually tried, at either end of the training run,
avoids the penalty.

### E10: the rule ordering survives in direction, but it is far weaker than seed 0 suggested

Seed 1 nearly ties all three rules on NSPDK (freq 0.00217, freqdep 0.00219, random 0.00220) where seed 0
spread them over 0.00201-0.00281. So the clean separation reported in §6o was substantially a seed-0 effect
and that section overstates it.

What does survive, and should be stated this way instead: **freq is the best rule at both seeds on both
metrics, 4 comparisons out of 4** (NSPDK 0.00201 < 0.00231, 0.00217 < 0.00219; FCD 2.253 < 2.373,
2.181 < 2.393), but the margin is seed-dependent and is only large at seed 0. The freqdep-versus-random
ordering is unstable: random is third on both metrics at seed 0 and second on FCD at seed 1. And random is
the high-variance arm everywhere -- between-seed sd/mean is 42% for online T=1 (0.00336 on 0.00799) and 54%
for online T=3 (0.00602 on 0.01106), against freq's 2% and 3%. That variance is itself a finding: ablation
2's original "random wins" rested on an arm whose seed spread is an order of magnitude wider than the
designed rules', so §6m's monotone-in-act/mol story was partly riding that noise.

**The effect sizes are what matter here, and they are not close:**

| contrast | ratio |
|---|---|
| schedule (online T=3 freq / fixed T=3 freq) | **15.8x** |
| omega temperature, online (T=3 / T=1, freq) | 1.98x |
| discovery rule, fixed (random / freq) | 1.20x |

The schedule effect is an order of magnitude larger than the temperature effect and nearly two orders
larger than the rule effect. **The project's result is about the protocol, not the vocabulary.** Idea 2's
contribution should be stated as: composite action discovery works, but only as a two-stage procedure --
discover, then retrain with the library frozen -- and §4.4's interleaved online formulation is actively
harmful. The choice of discovery rule is a second-order detail, and Eq. 17's dependence term remains
undetectable (§6k, and freqdep within 0.00016 of freq at n=2 here).

### Against the baselines, the win is real but narrow

freq-fixed beats FragGrow on FCD by 2.217 vs 2.509, about four pooled standard deviations, and on NSPDK by
0.00209 vs 0.00245, about two. random-fixed (0.00251) does not beat FragGrow at all. So the headline needs
the rule qualifier: *frequency-discovered* composites held fixed beat FragGrow on both distribution metrics;
randomly merged ones do not. Both lose decisively on trajectory length, 17.2-19.2 actions per molecule
against FragGrow's 9.9.

### E4 so far: the learned vocabulary saturates by NFE 50, and the two-stage protocol costs 2x

Partial -- baseline arms are still queued -- but the learned-library curves are complete
(`docs/e4_curves.json`, n=2000 samples per point, so not interchangeable with the n=10000 table values):

| arm | NFE 25 | 50 | 100 | 200 | 400 | 800 |
|---|---|---|---|---|---|---|
| freq fixed T=3, FCD | 3.147 | 2.817 | **2.786** | 2.809 | 2.760 | 3.050 |
| freq fixed T=3, NSPDK | 0.00187 | 0.00181 | **0.00168** | 0.00186 | 0.00191 | 0.00226 |
| random fixed T=3, FCD | 3.738 | 3.166 | 3.167 | 3.196 | 3.235 | 3.300 |
| freq online T=3, FCD | 8.233 | 8.538 | 8.240 | - | - | - |

Quality is flat from NFE 50 onward and **degrades at 800** on both metrics, so the useful operating point is
NFE 50-100, matching the early saturation the phase-1 FragGrow runs showed. The NFE-to-target line in the
collector is currently degenerate because the online arm's best FCD (8.233) is so poor that every arm clears
it at NFE 25; it needs re-running with an explicit `--target_fcd` once the baselines land.

**Cost accounting is the honest negative.** Charging stage one properly:

| arm | stage 1 (discovery) | stage 2 (retrain) | total |
|---|---|---|---|
| CompoGrow freq fixed | 3.51 GPU-h | 3.35 GPU-h | **6.86 GPU-h** |
| CompoGrow random fixed | 2.50 | 3.36 | 5.86 |
| CompoGrow freq online | 0 | 3.31 | 3.31 |
| FragGrow | 0 (CPU library build) | ~3.3 | ~3.3 |

The two-stage protocol costs about **2.1x FragGrow's training** for a roughly 10-15% FCD improvement, while
sampling 1.7-1.9x longer trajectories. On the compute axis FragGrow dominates; CompoGrow's case rests on
distribution quality alone, and the write-up must say so. (Preemption overhead is real and separate: the
freq two-stage consumed 10.38 h of wall-clock GPU time for those 6.86 effective hours.)

## 6r. Final numbers: E8, E10, E11 and E4 all complete

Driver finished 2026-11-28 09:45Z. E8 9/9, E10 6/6, E11 1/1, E4 36/36 curve points. All figures below are
at n=10000 samples, 200 sampling steps, 3 seeds, mean +- between-seed sd, except the E4 curves (n=2000).

| group | n | FCD | NSPDK | act/mol | per-seed NSPDK |
|---|---|---|---|---|---|
| **fixed T=3 freq** | 3 | **2.269 +- 0.097** | **0.00204 +- 0.00012** | 17.26 | 0.00201 0.00217 0.00193 |
| fixed T=3 freqdep | 3 | 2.339 +- 0.078 | 0.00225 +- 0.00006 | 17.28 | 0.00231 0.00219 0.00224 |
| fixed T=3 random | 3 | 2.531 +- 0.215 | 0.00246 +- 0.00032 | 19.32 | 0.00281 0.00220 0.00236 |
| FragGrow | 3 | 2.509 +- 0.079 | 0.00245 +- 0.00023 | 9.9 | 0.00220 0.00250 0.00265 |
| DeFoG | 3 | 2.788 +- 0.095 | 0.00284 +- 0.00050 | - | 0.00228 0.00300 0.00323 |
| AtomGrow | 3 | 3.506 +- 0.355 | 0.00367 +- 0.00024 | 24.4 | |
| BondEdit | 3 | 3.952 +- 0.084 | 0.00416 +- 0.00057 | 55.9 | |
| online T=1 freq | 3 | 3.615 +- 0.062 | 0.01668 +- 0.00031 | 19.85 | |
| online T=1 freqdep | 3 | 3.660 +- 0.096 | 0.01823 +- 0.00136 | 19.84 | |
| online T=1 random | 3 | 3.121 +- 0.294 | 0.00799 +- 0.00336 | 20.93 | 0.00916 0.01061 0.00421 |
| online T=3 freq | 3 | 7.354 +- 0.276 | 0.03305 +- 0.00115 | 17.26 | 0.03438 0.03238 0.03239 |
| online T=3 freqdep | 3 | 7.248 +- 0.094 | 0.03390 +- 0.00143 | 17.22 | |
| online T=3 random | 3 | 3.909 +- 1.199 | 0.00851 +- 0.00612 | 20.24 | 0.01531 0.00680 0.00343 |
| E11 early-growth | 1 | 7.818 | 0.03248 | 17.23 | |

### What the third seed changed

**The rule ordering is monotone and consistent, though small.** NSPDK freq 0.00204 < freqdep 0.00225 <
random 0.00246, and freq is best at **all three seeds** on both metrics. §6q read seed 1's near-tie as
evidence the ordering was mostly a seed-0 artifact; with seed 2 in (freq 0.00193, its best run) the
direction is consistent 3/3 and freq-vs-freqdep is about 2 sd. So the correction in §6q over-corrected: the
ordering is real, it is simply *small* -- 1.20x random-over-freq against the schedule's 16x. The substantive
point stands unchanged, that the protocol matters far more than the rule.

**E11 is confirmed against the full n=3 comparison.** Its 0.03248 sits inside online T=3 freq's
0.03238-0.03438 and within half a sd of the 0.03305 mean, with 3.6x the exposure and a bit-identical
library. Nonstationarity, permanently.

**Online random is the noisiest cell measured anywhere in this project**: T=3 random spans 0.00343-0.01531
across seeds, sd/mean = 72%, so its mean of 0.00851 is nearly meaningless. It is also now indistinguishable
from online T=1 random (0.00799 +- 0.00336). So the omega temperature has a strong effect on freq and
freqdep online (1.98x and 1.86x) and no detectable effect on random -- consistent with §6o's mechanism,
since random's composites fire least and T is a gain knob on composite usage.

**Headline against the baselines, final.** freq-fixed beats FragGrow on FCD 2.269 vs 2.509 (about 2.7
pooled sd) and NSPDK 0.00204 vs 0.00245 (about 2.2 sd), and beats DeFoG on both. random-fixed (2.531,
0.00246) is statistically indistinguishable from FragGrow. The win therefore requires the frequency rule,
and it is a win on distribution quality at 17.3 actions per molecule against FragGrow's 9.9.

### E4 complete: the two metrics disagree about the compute frontier

| arm | NFE 25 | 50 | 100 | 200 | 400 | 800 |
|---|---|---|---|---|---|---|
| freq fixed T=3, FCD | 3.147 | 2.817 | 2.786 | 2.809 | **2.760** | 3.050 |
| FragGrow, FCD | **2.791** | 2.864 | 2.995 | 2.996 | 3.039 | 3.090 |
| AtomGrow, FCD | 4.600 | 3.833 | 3.858 | 4.058 | 4.080 | 4.219 |
| BondEdit, FCD | 19.800 | 9.109 | 5.245 | 4.422 | 4.227 | 3.938 |
| freq fixed T=3, NSPDK | 0.00187 | 0.00181 | **0.00168** | 0.00186 | 0.00191 | 0.00226 |
| FragGrow, NSPDK | **0.00180** | 0.00206 | 0.00194 | 0.00233 | 0.00218 | 0.00287 |
| freq online T=3, FCD | 8.233 | 8.538 | 8.240 | 8.673 | 9.141 | 9.273 |
| ms per molecule, CompoGrow | 27.9 | 55.8 | 111.5 | 223.0 | 445.6 | 891.4 |
| ms per molecule, FragGrow | 52.5 | 105.2 | 210.0 | 418.5 | 841.7 | 1680.7 |

Three readings, and they do not all favour us.

1. **Every method degrades past its optimum**, CompoGrow past NFE 400 and FragGrow past 25. More sampling
   compute makes quality *worse*, which is a result in its own right and the opposite of the monotone
   quality-compute curve the proposal assumed in §6.3. BondEdit is the exception and needs NFE 800 to become
   usable at all, consistent with its 55.9 actions per molecule.
2. **At matched NFE, FragGrow wins at 25 and CompoGrow wins at 50 and above**, on both metrics. CompoGrow's
   floor is lower (FCD 2.760 vs 2.791; NSPDK 0.00168 vs 0.00180) but it needs 4-16x the NFE to reach it.
3. **On wall-clock the two metrics disagree.** FragGrow reaches FCD 2.791 at 52.5 ms/molecule; CompoGrow
   needs 111.5 ms/molecule to match it (2.786). So **FCD favours FragGrow on the wall-clock frontier.** But
   NSPDK at NFE 25 is 0.00187 for CompoGrow at 27.9 ms against FragGrow's 0.00180 at 52.5 ms -- near-equal
   quality at half the wall-clock, so **NSPDK favours CompoGrow.** The write-up must report both and cannot
   claim a compute win.

**A measured effect I cannot yet attribute, and it is load-bearing.** CompoGrow's sampling is ~1.9x cheaper
per molecule than all three baselines at every one of the six NFE values. Two candidate causes examined:
*molecule size is ruled out* -- `train_tm.py:150` pads every arm to NMAX = 38, so per-step cost does not
depend on how large the generated molecule is; and *the batch cap is only a partial explanation* --
`train_tm.py:146` sets bs = min(1024, 1.5e8/(NMAX x DX_OUT)), which gives CompoGrow 1024 (DX_OUT = DXA +
capacity, about 292) against FragGrow's ~393 (DX_OUT about 10036), but AtomGrow's DX_OUT is 9 so it also runs
at 1024 and is slow (49.6 ms) anyway. So the cause most likely sits in the per-step mask/apply path and needs
a profile. **Until profiled, the 1.9x should not be used as a claim**, because reading 3 above depends on it.

### Carry-over, unchanged

Still open from earlier sections: the `Scaf/TestSF` scaffold variant relabel; verification of the published
FragGrow 1.22 / AtomGrow 1.24 pair against the primary PDF (no arXiv ID located; needs a local copy); MOSES
deferred. New: the 1.9x sampling profile above, and a shape measurement (`eval/gen_shape.py`) on `e5/t3`,
since the only fixed-arm shape measured is t1 at 28.24 atoms against the test set's 23.03 -- a 23% oversizing
that, if it also holds at T = 3, is a distribution defect the FCD and NSPDK figures are not surfacing.

## 6s. Does the reward gate fail because the primitives are human-designed? Re-running the gate in the LLM space

User asked on 2026-11-28 whether experiments using LLM-suggested primitives could be run, and specifically
whether the absence of GRPO utility is an artifact of searching a *human-designed* primitive family
(frequency-ranked composites of AtomGrow actions) rather than a property of action-space search itself.

This is a sharp and testable question, and most of it is answerable from data already on disk: E2 scored 33
LLM-proposed libraries, four times the 8 the §6p gate had, in a design space the LLM wrote rather than the
miner. Analysis is zero-GPU (`e2/round*/scores.json`). The hypothesis splits into three separable claims.

### Claim A: the human-designed family is flatter. SUPPORTED.

| space | what varies | quality spread |
|---|---|---|
| CompoGrow discovery rules, fixed schedule (§6r) | freq / freqdep / random | 1.20x NSPDK, ~1.11x FCD |
| LLM-proposed libraries, fixed schedule (E2, n = 33) | the whole library | **1.59x FCD** (9.381 - 14.918) |

FCD across the 33: mean 11.586, sd 1.582, CV 13.7%, range 3.5 sd. So the landscape over LLM-written
vocabularies carries roughly an order of magnitude more usable variance than the landscape CompoGrow
searches. If a policy-gradient method needs a gradient, the LLM space is where one exists. The user's
intuition is correct on this point.

### Claim B: that flatness is why the cheap-reward gate failed. REFUTED.

The §6p gate was re-run unchanged in the LLM space, same pre-registered bar (|rho| >= 0.7), n = 33 instead
of 8, against **FCD alone** rather than reward (see the circularity note below). Spearman rho, LLM space:

| statistic | kind | rho vs -FCD |
|---|---|---|
| mean template size | static | **+0.252** (best static) |
| max support | static | -0.179 |
| n_admitted | static | -0.103 |
| mean support | static | -0.075 |
| n_templates / n_supported | static | +0.018 |
| frac supported | static | +0.003 |
| actions/molecule | cheap, no training | -0.062 |
| validity (781-step proxy) | needs the run | +0.594 |
| scaffold diversity (781-step proxy) | needs the run | **+0.682** |

Every static statistic is **weaker in the LLM space than in CompoGrow's** (whose best was n_templates at
0.408), despite 4x the sample size and 1.3x the quality spread, and **all 8 flip sign across rounds**. So "no
cheap static statistic of a library predicts the quality it yields" is not an artifact of the human-designed
primitive family: it survives, and worsens, in a wider space the LLM generated. The failure is a property of
the library -> quality map.

Two further readings of that table:

- **actions/molecule vs FCD is rho = -0.062.** The reward's two terms, `Q` and `C` (Eq. 10), are
  statistically independent across 33 libraries. The cost penalty is therefore not trading off against
  quality at all; `lam` is tuning a term that carries no quality information.
- **A circularity in my own earlier number.** Correlating against E2's `quality` gave validity rho = +0.779
  and scaffold rho = +0.725, both nominally passing the bar. But `Q = -(FCD + 10*(1 - validity/100))`
  (`tm/e2_reward.py:21`) has validity *inside* it, so that correlation is partly definitional. Against FCD
  alone validity drops to +0.594. The decomposition is sd(FCD) 1.582 against sd(10*invalid) 0.603, so
  validity contributes about a third of sd(Q) by construction. Only the FCD-alone column should be quoted.

### Claim C: the reward is unlearnable. NOT ESTABLISHED, and one measurement is missing.

The gate tests for a *cheap static* reward. GRPO does not need one: it needs the reward it actually receives
(a proxy run) to have spread exceeding that reward's own noise. **Every one of the 33 libraries was scored at
`--seed 0`** (`scripts/e2_llm.sh:55`), so the proxy's seed noise has never been measured, and the sd 1.582
FCD spread cannot presently be separated into library signal and seed noise. This is the one number that
decides the user's question, and it costs ~1 GPU-h.

Also newly relevant: **scaffold diversity at the 781-step proxy predicts FCD rank at rho = +0.682**,
non-circularly, just under the bar. It is the only mid-cost correlate found anywhere in this project.

### A defect in E2's measurement, found while doing this

`scripts/e2_llm.sh` never passes `--temperature`, and `tm/train_tm.py:229` defaults it to **1.0**. So all 33
LLM libraries were ranked at T = 1 -- the setting §6n measured as worst of five on FCD, on NSPDK and on
trajectory length simultaneously, with an interior optimum at T = 3. This is the identical defect D28
identified in E1's ablation and E8 corrected. E2's ranking is therefore measured at the worst available
setting of the knob that §6r shows matters more than the discovery rule does, and no E2 ranking should be
treated as final until it is re-scored at T = 3.

### Candidate experiments (none launched; awaiting authorization)

A proxy run is 781 steps = 100k molecules, measured at 978-1615 s wall on a preemptible A100 (~0.33 GPU-h).

| id | what | runs | cost | decides |
|---|---|---|---|---|
| X1 | re-score one mid-ranked library at seeds 1, 2, 3 | 3 | ~1 GPU-h | **gate.** seed sd vs the 1.582 library sd. If comparable, the 33-library ranking is noise and GRPO is dead independent of primitives; if ~0.3, signal is 5x noise and GRPO is viable |
| X2 | re-score the 3 best and 3 worst at T = 3 | 6 | ~2 GPU-h | whether the ranking is stable under the omega knob at all, and whether the T = 1 defect above changes the Idea 1 story |
| X3 | full-length (27343-step) fixed-library runs on round-0 id 11 and round-2 id 1 | 2 | ~12 GPU-h | whether proxy rank survives 35x more training, and the reportable Idea 1 question: does any LLM vocabulary beat a frequency-discovered one (vs freq-fixed 2.269) |
| X4 | does scaffold diversity at 200 steps rank libraries as well as FCD at 781 | ~4 | ~2 GPU-h | a 4x cheaper GRPO reward. Conditional on X1 passing |

X1 is a gate and should run alone and first; X4 is meaningless if X1 fails.

### Revision to Claim A, same day: the LLM is not proposing a different space at all

Claim A above was checked a second way, by comparing the *template sets* rather than the quality spreads,
and the result undercuts the interpretation I gave it. Templates are compared on the canonical key
(`json.dumps([[atom_types],[edges]])`), so the comparison is exact.

| | distinct templates | libraries | mean \|lib\| |
|---|---|---|---|
| miner-discovered (E1 `compogrow_*`, the "human-designed" family) | **199** | 9 | ~78 |
| LLM-proposed (all E2 rounds) | **54** | 33 | 1-13 supported |

- **55.6%** of every template the LLM ever proposed (30 of 54) is one the miner also discovers.
- Per library the figure is far higher: **mean 88.0%, median 100.0%** of an LLM library's templates are
  templates the miner also finds. The typical LLM-proposed vocabulary is a *strict subset* of the mined one.
- The LLM covers only **15.1%** of the mined vocabulary (30 of 199).
- Template size profiles are nearly identical: miner `{2: 0.216, 3: 0.442, 4: 0.342}` against LLM
  `{2: 0.278, 3: 0.389, 4: 0.333}`.
- Ring-bearing templates: miner **1/199 (0.5%)**, LLM **0/54 (0.0%)**. Neither space reaches rings (§6o).

**So "LLM-suggested primitives" do not presently exist as a distinct design space.** They are a 3.7x
smaller, 55%-overlapping, same-size-profile, equally ring-free subset of the space the frequency miner
already searches. Claim A's *fact* stands -- the observed quality spread is wider in E2 (1.59x vs 1.20x) --
but the interpretation I attached to it ("roughly an order of magnitude more usable variance in the
landscape") does not: a strictly narrower design space cannot be a richer landscape. Taken together with
Claim B's finding that every static library statistic correlates at |rho| <= 0.252, the leading remaining
explanation for the 1.59x spread is seed noise, which is exactly what gate X1 measures. X1's result should
be read against this.

**What is forcing the two spaces together is the admissibility filter, and principally `max_size`.** Across
the three rounds the LLM proposed 725 templates, of which 226 were rejected, and the single largest cause in
every round is the size cap:

| round | proposed | admitted | rejected | `max_size` cap | disconnected | bad bond order |
|---|---|---|---|---|---|---|
| 0 | 246 | 134 | 84 (34%) | **37 (44% of rejections)** | 34 (40%) | 9 (11%) |
| 1 | 250 | 156 | 60 (24%) | **31 (52%)** | 17 (28%) | - |
| 2 | 229 | 96 | 82 (36%) | **30 (37%)** | 20 (24%) | 25 (30%) |

98 templates were discarded for exceeding `max_size = 4`. The LLM keeps trying to propose larger structures
and is cut every time; §6k already noted this cap "binds Idea 1 but not Idea 2", because the miner's
frequency criterion naturally selects small composites and so never presses against it. The consequence
is that E2 **has not tested the user's hypothesis at all.** The hypothesis is that human-designed primitives
are why no reward signal appears; but the LLM was never allowed to leave the human-designed space.

### X5, the experiment the hypothesis actually requires (not launched)

| id | what | runs | cost | decides |
|---|---|---|---|---|
| X5 | one E2 propose+score round at `max_size` 6-8, with a matched CompoGrow control at the same cap | ~12 + 1 | ~5 GPU-h | whether, once the cap is relaxed, the LLM proposes templates the miner cannot reach (larger, and the first ring-bearing ones), and whether a genuinely distinct primitive space shows the quality spread and reward correlation that the subset space does not |

This is the only candidate that constructs a primitive space the frequency miner does not already cover,
and so the only one that can answer the question as asked. It is cheap because the proposer is local and
scoring is the same 781-step proxy. It should nonetheless run **after** X1, because if X1 fails then the
781-step proxy cannot rank libraries at all and X5 would be scored on an instrument known to be blind.

## 6t. Gate X1 result: the 781-step proxy cannot rank libraries. D23 becomes a three-gate negative; D31

Launched 2026-11-28 15:02Z, three runs on `node8` A100s, all `EXIT 0` in ~32 min
(`scripts/e12_noise.sh`, verdict by `eval/e12_gate.py`). The library, its trajectory construction and T
were held bit-identical -- `mean_actions` is 21.85333333 to eight decimals in all three runs, matching E2's
own seed-0 value -- so the only thing that varied is the network training seed.

| seed | FCD | validity % | scaffold div | source |
|---|---|---|---|---|
| 0 | 10.3607 | 66.85 | 0.4851 | E2 `round1` id 0, its original scoring |
| 1 | 9.9674 | 69.60 | 0.5852 | `runs/e12_noise/s1` |
| 2 | **16.0222** | 58.75 | 0.6949 | `runs/e12_noise/s2` |
| 3 | 10.2443 | 64.65 | 0.6416 | `runs/e12_noise/s3` |

    seed sd (n = 4)                 2.9204
    across-library sd (E2, n = 33)  1.5820
    signal-to-noise  sd_lib/sd_seed 0.54
    f = 1 - var_seed/var_obs       -2.408        pre-registered FAIL threshold: f <= 0.25
    95% CI on seed sd  [1.654, 10.884]  =>  f in [-46.329, -0.094]

**VERDICT: FAIL, and robustly so** -- the entire 95% interval lies below the FAIL threshold, so unlike a
borderline point estimate this verdict does not depend on n = 4. **Repeating one library at four seeds
produces more spread than E2 observed across all thirty-three libraries.**

### The shape of the noise matters more than the sd, and it is not Gaussian

Three of the four repeats agree closely -- 9.9674, 10.2443, 10.3607, sd **0.197** -- and the fourth sits
5.66 FCD away. A single sd is the wrong summary of that. The accurate statement is: **the proxy usually
reproduces a library's FCD to about +/-0.2, and roughly one run in four lands catastrophically off.** (1 of
4 is a very wide rate estimate; the point is the existence of the tail, not its frequency.) For a reward
signal the heavy tail is worse than uniform noise would be: group-relative advantage normalisation divides
by the group's own spread, so one contaminated member corrupts the baseline for the entire group.

### Where the instability is, and where it is not

Not in optimisation. The loss curves are nearly superimposed and the final losses agree to 1%:

| seed | step 100 | 400 | 700 | final gnorm | FCD |
|---|---|---|---|---|---|
| 1 | 110.86 | 16.57 | **13.502** | 25.49 | 9.967 |
| 2 | 126.49 | 17.14 | **13.735** | 32.84 | **16.022** |
| 3 | 114.10 | 16.95 | **13.790** | 39.36 | 10.244 |

Seed 3 has the *highest* final loss and a good FCD; seed 2 has a middling loss and the catastrophic FCD. So
**training loss is reproducible to 1% while FCD is reproducible only to ~29%, and the two do not even rank
together.** The proxy's instability lives in the map from a partially-trained model to its samples, not in
the training. Two consequences: a loss-based reward would be no cheaper to trust than an FCD-based one, and
the instability cannot be tuned away with a learning rate or a seed-averaging trick on the optimiser.

Not an EMA artifact either, which was the first thing checked: `--ema` defaults to 0.9999 and at 781 steps
an EMA would retain 0.9999^781 = 92.5% of its initialisation, but `train_tm.py:408` reads
`model = ema.module if step >= 1000 else net`, so the proxy samples raw weights and the guard does its job.
The honest reading is simply that at 781 steps the model sits in the steep part of its loss curve, where
sample quality has not yet stabilised -- final-step loss 13.5 and still falling by ~0.4 per 100 steps.

### D31: D23 is reported as a three-gate negative

**Decision D31 (2026-11-28, user-authorised in advance of the result).** Idea 1's GRPO rung is declined on
three independent, separately pre-registered gates, not one:

1. **E0, proxy-reward fidelity.** Spearman 0.19 within the fragment family GRPO would search, against a
   required 0.7 (D15, D23).
2. **Static library statistics.** Best |rho| 0.408 over CompoGrow libraries (§6p), and **worse** in the
   LLM-proposed space -- 0.252 over 33 libraries, all 8 statistics flipping sign between rounds (§6s).
3. **The proxy's own noise floor, this section.** The reward instrument's seed noise (sd 2.92) exceeds the
   entire spread it was being used to rank (sd 1.58). There is no reward to optimise because the
   measurement does not resolve the thing being optimised.

Gate 3 is the strongest of the three and the cleanest to report: it is not a claim that action-space search
is hopeless, but a measurement that **the instrument E2 and E3 were specified to use cannot resolve library
differences at the budget the proposal allocates to them.**

### Withdrawals this forces

- **§6l's round-over-round *quality* trend is withdrawn.** Mean FCD 12.105 -> 11.757 -> 10.808 was reported
  with a permutation p = 0.100 computed from within-round spread. With per-run sd 2.92 the standard error on
  a round mean of n ~ 11 is 0.88, so the 1.297 two-round shift is ~1.5 sigma and carries no information. The
  permutation test was not wrong, it was computed against the wrong null: it permuted library labels while
  treating each run's FCD as a fixed property of its library, which this section shows it is not.
- **§6l's admissibility mechanism survives intact**, because it is measured on proposal *text* and never
  touches a training run: disconnected patterns 34 -> 17, malformed bond orders 9 -> 0, admitted templates
  134 -> 156 (§6s has the full table). "Feedback teaches format and admissibility" stands. "...and thereby
  raises the quality floor" does not.
- **§6s Claim A is now explained rather than merely qualified.** The 1.59x LLM-space quality spread is
  noise-dominated (sd_lib/sd_seed = 0.54), which also explains why no static statistic correlated with it.

### What this does to the candidate experiments

- **X2 (T = 3 re-score) and X4 (cheap scaffold reward) are dropped.** Both score libraries on the
  instrument just shown to be blind. X2's underlying point -- that E2's whole ranking was taken at the worst
  omega temperature (§6s) -- remains a legitimate *defect report* for the write-up and needs no runs.
- **X5 (relax `max_size`, the experiment the user's hypothesis actually requires) is not viable as costed.**
  Its ~5 GPU-h assumed 781-step proxy scoring. It inherits the blind instrument, so the figure was wrong.
- **X3 (full-length runs on the best LLM libraries) is the only candidate still standing**, because 27343
  steps is the regime where §6r's numbers are reproducible to ~0.1 FCD across seeds.
- **New prerequisite, X6.** Any further proxy-scored search needs a budget at which the reward is
  reproducible, and that budget is unknown. Repeating this measurement at 3000 steps (3 runs, ~3 GPU-h)
  would find out, and would convert "the proxy is blind" into "the proxy is blind below N steps", which is
  a far more useful sentence for §5.5. **Not launched.**

## 6u. Gate X6 result: the proxy is not blind at 3000 steps -- it is *correct*, and the libraries are identical. D32

X6 (E13, `scripts/e13_noise3k.sh`, `eval/e13_gate.py`) was the prerequisite §6t left open: find a budget at
which the proxy reward is reproducible, so that "the proxy is blind" could be sharpened into "the proxy is
blind below N steps". It answered the question, and the answer is not the one the section predicted.

### Design, and the two corrections made before launching

E12 scored **one** library at several seeds, so it measured the instrument's noise but never its
*discrimination*. Low noise is necessary and not sufficient: an instrument can be perfectly reproducible and
still assign every library the same score. X6 therefore scores **two** libraries x 3 seeds and forms the
signal-to-noise ratio directly, instead of dividing E12's seed noise by E2's across-library spread (a
denominator E12 had just shown to be noise-contaminated).

- **Library A** = `e2/round1/lib0.json`, 13 templates -- the largest admitted library in E2.
- **Library B** = `e2/round2/lib1.json`, 1 template -- the smallest. A 13x contrast in vocabulary size, the
  widest available inside E2, and therefore the right positive control: if the instrument cannot separate
  *these*, it separates nothing E2 proposed.

Second correction, caught in design review. `train_tm.py:408` samples `ema.module` once `step >= 1000` and
the raw network below it, and the default `--ema 0.9999` retains `0.9999^3000 = 74.1%` of initialisation at
3000 steps. A naive 3000-step run would have sampled a three-quarters-initialised model and reported "3000
steps is worse than 781" as an artifact of crossing that threshold. The 27343-step runs retain 6.5%, so X6
uses `--ema 0.999` (5.0% retained) -- the correctly scaled analogue rather than a differently broken one.

Pre-registered in the script's docstring before any output existed: `s` = pooled within-library sd,
`d` = |mean_A - mean_B|; **PASS d >= 2s, FAIL d <= 1s, AMBIGUOUS otherwise.**

### Result

| lib | which | seed | FCD | validity % |
|---|---|---|---|---|
| A | round1/lib0, 13 templates | 1 | 5.0226 | 87.20 |
| A | round1/lib0, 13 templates | 2 | 5.1607 | 87.25 |
| A | round1/lib0, 13 templates | 3 | 4.5596 | 87.05 |
| B | round2/lib1, 1 template | 1 | 4.7212 | 88.90 |
| B | round2/lib1, 1 template | 2 | 5.1187 | 88.50 |

- library A: n = 3, mean **4.9143**, sd 0.3148
- library B: n = 2, mean **4.9200**, sd 0.2811
- pooled within-library sd **s = 0.3040**
- between-library separation **d = 0.0057**
- **d / s = 0.019. VERDICT: FAIL**, by a factor of 50 below the FAIL threshold, not marginally.

Sampling settings are byte-identical to E12 (`--sample_n 2000 --sample_steps 200`, `--ref iter`, same
subset), so the two gates are directly comparable.

### The sixth run cannot change the verdict, and this is provable rather than asserted

`B_s3` was still queued when the driver ran out of passes (5/6). Treating its FCD as a free parameter x and
maximising `d/s` over all of it: the ratio is 0 near x = 4.91, rises monotonically away from it, and has
supremum `sqrt(6)/3 = 0.8165` as `|x| -> infinity` -- because any x extreme enough to move `mean_B`
also inflates `s` faster. Numerically scanned over x in [-50, 60]: max `d/s` = 0.8168 at x = 29.4. **No
possible value of the sixth run reaches the FAIL boundary of 1.0, let alone PASS at 2.0.** The verdict is
final at n = 3/2. The sixth run is left to finish for completeness and will be folded into the table, but
nothing downstream waits on it.

### What changed in the interpretation -- this is the substantive part

§6t expected X6 to find a noise floor that shrinks with budget, converting a blanket negative into a
budget-dependent one. Half of that happened and it made things *worse* for Idea 1:

| | 781 steps (E12) | 3000 steps (E13) |
|---|---|---|
| within-library seed sd | 2.9204 | 0.3040 |
| mean FCD | 11.6486 | 4.9143 |
| between-library separation | (not measured) | 0.0057 |

The instrument became **9.6x quieter** and the model became **2.4x better** in absolute FCD. And the
libraries still cannot be told apart -- because there is now almost nothing to tell apart. The separation is
0.006 FCD between a 13-template and a 1-template vocabulary.

So gate 3's sentence is not "the proxy is blind below N steps". It is:

> **At a budget where the proxy reward is precise, the libraries E2 proposed are genuinely
> indistinguishable. The earlier failure was not an instrument fault alone; the effect being searched for is
> approximately zero over the space the LLM actually explored.**

This also closes §6s's loop cleanly. §6s found that an LLM library is 88% mean / 100% median a *subset* of
the mined library, 15.1% coverage, near-identical size profiles, zero ring templates on either side --
i.e. the LLM never left the human-designed space. X6 is the behavioural confirmation of that structural
finding: libraries that are near-subsets of one another produce near-identical models. The two measurements
were made independently and agree.

### Honest limits on the scope of this claim

1. **It is a claim about E2's space, not about action vocabularies in general.** E5's omega-temperature
   sweep moved FCD 16x and E4 separated FragGrow from CompoGrow; vocabulary *construction* demonstrably
   matters. What X6 shows is that the particular axis E2 varied -- which 1 to 13 `max_size <= 4` acyclic
   templates sit on top of AtomGrow -- does not move the model at 3000 steps.
2. **The 9.6x noise reduction is confounded with the EMA change.** E12 sampled raw weights (781 < the
   step-1000 guard at `train_tm.py:408`); E13 sampled an EMA, and weight averaging reduces sample variance
   on its own. The length-vs-smoothing split is not separated here. The FAIL verdict does not depend on it,
   being a within-E13 comparison where both libraries were sampled identically, but the "9.6x quieter"
   figure should be quoted as length-and-EMA together, never as length alone.
3. **n = 3 and n = 2 give a wide interval on s.** At d/s = 0.019 this changes nothing; it would matter for
   an AMBIGUOUS verdict and does not arise here.
4. **One contrast, not a sweep.** A single pair of libraries at the extremes of E2's size range. It is the
   widest contrast available, which is the strongest single pair, but a null on one pair is weaker evidence
   than a null across a sweep.

### D32: the Idea 1 negative is budget-independent, and X5 is withdrawn rather than deferred

**Decision D32 (2026-11-28).** The three-gate negative of D31 stands and is strengthened, not qualified:

- Gate 3 is now reported as a **two-budget** measurement: the reward is unusable at 781 steps because it is
  noisy (sd 2.92 > the 1.58 spread it ranked), and unusable at 3000 steps because the thing it measures does
  not depend on the library (d/s = 0.019). No affordable proxy budget resolves E2's libraries.
- **X5 is withdrawn, not deferred.** §6t had it waiting on X6 so its scoring would not inherit a blind
  instrument. X6 removes the premise rather than clearing the blockage: relaxing `max_size` to 6-8 would
  have to be scored on *something*, and the only cheap scorer available has now been shown blind at one
  budget and null at the other. Testing the user's human-designed-primitives hypothesis properly needs
  full-length (27343-step) runs, which is X3's budget, not X5's.
- **X3 remains the only standing candidate** and is still not launched. Its cost stands at ~12 GPU-h for
  two libraries at one seed, and on §6r's evidence 27343-step runs reproduce to ~0.1 FCD -- the one regime
  where a library difference of the size X6 measured (0.006) would still be invisible, which is itself an
  argument for not spending the 12 GPU-h. Recorded for the write-up as a costed, declined option.

For §5.5 of the write-up the useful framing is that Idea 1 failed for a reason worth reporting: not "the LLM
proposed bad vocabularies" but **"the LLM proposed vocabularies inside the space the miner already covers,
and vocabularies that near-coincide produce models that near-coincide."** The `max_size = 4` admissibility
cap (37-52% of all rejections, 98 templates, §6s) is the single mechanism holding the two spaces together,
and it is *our harness*'s constraint, not an LLM limitation. That is a concrete, actionable negative.

## 6v. Attribution: how much of the Idea 2 win is the vocabulary and how much is the trajectory weighting

User asked on 2026-11-28 whether combining hand-designed vocabularies yields anything positive relative to
"just leaning on trajectory matching". This is answerable from arms already on disk and needs no GPU. Two
separable questions: (a) how the measured win splits between the action vocabulary and Eq. 16's trajectory
weighting, and (b) whether any run has ever *combined* hand-designed vocabularies -- it has not.

### The split, from E5's fixed-library sweep and §6r's baselines

All rows: 27343 steps, fixed library (`--grow_every 0`), 10000 samples, 200 sampling steps, `--ref iter`.
The composite arms all load the *same* 80-template library from `compogrow_freq_s0`.

| configuration | n | FCD | NSPDK |
|---|---|---|---|
| AtomGrow -- the primitives the composites are built from, no composites | 3 | 3.506 +- 0.355 | 0.00367 +- 0.00024 |
| composites + **uniform** omega (T -> inf): vocabulary, no trajectory preference | 1 | 2.276 | 0.00223 |
| composites + omega at **T = 3** | 3 | 2.269 +- 0.097 | 0.00204 +- 0.00012 |
| composites + omega at **T = 1** (raw frequency, the naive setting) | 1 | 2.692 | 0.00282 |

Decomposing the AtomGrow -> T=3 improvement:

- **Vocabulary alone** (AtomGrow -> composites at uniform omega): FCD 3.506 -> 2.276 (1.54x),
  NSPDK 0.00367 -> 0.00223 (1.65x).
- **Trajectory weighting on top** (uniform -> T = 3): FCD 2.276 -> 2.269, a tie well inside the +-0.097
  seed sd; NSPDK 0.00223 -> 0.00204 (1.09x).
- As a share of the total: the vocabulary accounts for **88% of the NSPDK gain and ~99% of the FCD gain**;
  the omega temperature accounts for 12% and ~1%.
- **The naive setting of the trajectory knob is net harmful.** T = 1 (0.00282 / 2.692) is *worse than
  uniform* on both metrics, giving back 41% of the vocabulary's NSPDK gain. Only the tempered setting beats
  uniform, and only on NSPDK.

So §6n's "T is the most valuable knob found in the project" needs this qualifier attached whenever it is
quoted: **valuable relative to its own default, not relative to having the vocabulary at all.** The T = 1 ->
T = 3 Pareto improvement (1.40x NSPDK) is real and is the largest single-knob movement measured, but it is
mostly *repair of a bad default*, and the knob's whole range (T = 1 to uniform, 0.00282 to 0.00223) is
smaller than what the vocabulary itself buys (0.00367 to 0.00223).

Caveat on strength: the uniform and T = 1 arms are n = 1 (seed 0), so the 12% omega share is about 1.6 seed
sd and is suggestive rather than confirmed. The 88% vocabulary share rests on n = 3 at both ends and is not
in doubt.

### Why these are not two independent levers

`train_tm.py:36` `make_space` passes `temperature` **only** to CompoGrow; AtomGrow, BondEdit and FragGrow
receive no temperature argument, and `compogrow.py:189` returns omega = 1 for primitives. There is no omega
to temper in a vocabulary that has no composites. "Just leaning on trajectory matching" with a hand-designed
space therefore *is* the uniform case, by construction and not by choice -- the knob does not exist there.
Eq. 16's temperature is a lever the learned vocabulary creates, which is the correct way to describe the
relationship in the write-up: not vocabulary *versus* trajectory construction, but a trajectory knob that
only comes into being once a composite library does.

### The positive result, stated with its conditions

`freq` + fixed library + T = 3 beats every hand-designed baseline on both metrics at full length: FCD 2.269
vs FragGrow 2.509 (about 2.7 pooled sd), DeFoG 2.788, DiGress 4.048, AtomGrow 3.506, BondEdit 3.952; NSPDK
0.00204 vs FragGrow 0.00245 (about 2.2 sd). Three conditions must travel with it:

1. **It requires the frequency rule.** `random` + fixed library (2.531, 0.00246) is statistically
   indistinguishable from FragGrow (§6r). The discovery rule contributes only 1.20x, but the win does not
   survive without it.
2. **It requires the two-stage protocol.** Online growth at the same T is 16x worse on NSPDK and the damage
   is permanent nonstationarity, not insufficient exposure (E11, §6q).
3. **It is a quality win, not a compute win.** E4: FCD favours FragGrow on the wall-clock frontier and
   NSPDK favours CompoGrow; the write-up cannot claim a compute advantage (§6r reading 3).

### (b) No run has ever combined hand-designed vocabularies, and that is the cheapest open experiment

`--space` takes exactly one of `{atomgrow, bondedit, fraggrow, compogrow}`; there is no union arm anywhere
in E1-E13. The interesting union is specifically **FragGrow's ring systems inside CompoGrow's library**,
because that is the one capability CompoGrow provably lacks: §6h measured its vocabulary as tree-shaped with
FragGrow overlap 0-1 of 80, and §6s found **0 of 54** ring-bearing templates on the LLM side either.

The mechanism is `max_size = 4`, for the third time in this project. `decompose` builds candidate keys with
`pattern_key(atom, bond, u, s)` off the **induced** subgraph (`compogrow.py:219`), so a cyclic template is
matchable and would receive supervision -- and `apply` writes an arbitrary edge list, so it is generable.
Rings in ZINC are 5-6 atoms, and every 4-atom induced subgraph of a benzene ring is a path. The miner finds
no rings because the cap forbids them, not because the machinery cannot represent them. The same cap is what
held the LLM inside the mined space (§6s, 37-52% of all rejections).

**Candidate X7 (not launched).** Fixed library = CompoGrow's `freq` library plus FragGrow's ring systems
transcribed into the canonical template key format, `--grow_every 0 --max_size 6 --temperature 3`, 3 seeds at
27343 steps, ~14 GPU-h. `--max_size 6` is needed so `_subtrees` will enumerate the 5-6 atom sets at all;
this is a flag change, not a code change. Distinct from the declined E7 (D26) in the way that matters: E7 was
*online discovery* at max_size 6 and so inherited the nonstationarity damage, whereas this is a fixed
hand-supplied library under the protocol §6r shows to be the winning one. It also requires no LLM, no reward
model and no proxy scoring, so it is unaffected by all three gates that killed Idea 1 (D31, D32).

Honest prior: FragGrow alone reaches 2.509 and CompoGrow alone 2.269, so the union is not obviously additive
-- it could just as easily dilute the frequency prior across a larger head. The reason to run it is that it
is the only remaining experiment that tests a *capability* gap rather than a tuning question, and the gap was
measured three independent ways.

## 6w. X7 launched: FragGrow's ring systems spliced into CompoGrow's library. D33, and a pre-flight that earned its keep

User authorised X7 on 2026-11-28 ("try fraggrow vocab inside composition library"), the experiment §6v
costed. Construction, decisions and pre-flight below; result in a later section.

### Construction: the keys are generated, never transcribed

CompoGrow addresses a template by `_canon`'s canonical string -- the lexicographically smallest
serialization over all permutations of the non-anchor atoms (`compogrow.py:43`). FragGrow canonicalises
differently (rdkit `CanonicalRankAtoms`, and no anchor edge), so its library keys are **not** CompoGrow keys.
A key outside `_canon`'s form is never matched by `decompose` (`k in self.tid` simply fails), so the action
would occupy a head channel, receive zero supervision and never fire. **That failure is silent and would be
indistinguishable from a genuine null after 14 GPU-h.** Every key is therefore produced by calling the
project's own `pattern_key` on ZINC training graphs, with the attachment orbit carried by the `(-1, j, o)`
anchor edge -- which is exactly FragGrow's own (ring system, attachment) variant distinction, so the
translation is faithful rather than approximate.

`tm/build_ring_lib.py`, per seed, on 6000 training molecules:

| | value |
|---|---|
| ring templates added | **111** (242 distinct seen, 111 at count >= 5) |
| template sizes | 5 atoms: 65, 6 atoms: 41, 4 atoms: 4, 3 atoms: 1 |
| cycles per template | **1 for all 111** -- every one is genuinely cyclic |
| library total | 191, under the 256 capacity, so the node head keeps the control's shape |
| ring-bearing templates in the mined library, all three seeds | **0** -- confirms §6h and §6s independently |

**Scope limit, measured rather than assumed.** Of the ring systems encountered: 9009 enumerable, 2845 (24%)
contained the BFS root and so cannot be a composite at all, and **2314 (20%) exceed 6 atoms** -- the fused
systems. `max_size = 6` is already near the practical ceiling, since `_subtrees` enumeration grows
combinatorially. **X7 therefore tests single rings, not FragGrow's full ring-system vocabulary.** Naphthalene
and the other fused systems remain out of reach, and the write-up must say so.

### The omega scale, and why the clamp is load-bearing

`set_library` recomputes `_wmax` from the library on every call (`compogrow.py:160`), and omega is
`(w / wmax)^(1/T)`. A spliced template heavier than the current maximum would therefore **silently rescale
omega for every pre-existing template**, and the control would stop being a control -- X7 would differ from
it in the weighting of all 80 mined templates as well as in the 111 new ones. Ring weights are consequently
always clamped so `wmax` cannot move, with an assertion on it, and the clamp is reported.

For commensurability the builder measures candidate-*occurrence* counts for both families identically -- how
often each pattern is available as a composite candidate over random BFS trees, which is omega's own stated
semantics (`compogrow.py:175`, "the preference for explaining a target molecule with action a when a is
applicable"). Against the mined library's stored weights this gives a least-squares scale alpha = 0.0546 at
**Spearman +0.720 over 80 of 80 templates**, so the two scales are related well enough for the transfer to
be defensible, and the fit is reported rather than assumed.

### D33: ring templates enter at parity with primitives (user decision, 2026-11-29)

Pre-flight CHECK B at the *fitted* frequency weighting found the rings nearly dead: **0.3% of all actions,
0.05 ring actions per molecule, 19 of 111 templates ever used.** The mechanism is availability competing
with weight -- a ring is only a candidate while its whole atom set is uncovered, and at omega ~ 0.19 against
a primitive's 1.0 it loses to the first single-atom action almost every time it is offered.

A null from that setting would be uninterpretable: *available-but-unchosen* is a different finding from
*chosen-but-useless*, and only the second is about rings. Offered as a choice with both options costed:

- **Chosen: parity.** Scale ring weights so the most frequent ring reaches the library's existing maximum,
  giving it omega = 1 -- the same preference a single-atom action always carries -- with relative frequency
  preserved among rings. Measured scale 0.6246, top ring count 3711, top ring weight exactly 2318 = `wmax`,
  nothing clamped. **This is what FragGrow itself does:** there a ring system is one atomic action with no
  frequency discount at all, so parity is the faithful analogue rather than a thumb on the scale.
- Rejected: the fitted prior, as a near-certain null for a mechanical reason.
- Rejected: both arms, at ~28 GPU-h.

What D33 costs in claim strength, stated plainly: X7 now tests **"does the capability help when the
decomposer is encouraged to use it"**, not "does the frequency prior discover that rings are worth using".
The second question is answered, negatively and cheaply, by CHECK B itself, and that is worth reporting on
its own -- the frequency rule does **not** find rings valuable even when handed them.

### CHECK A, and an error in my own check

CHECK A asks whether `--max_size 6` changes the decomposition on its own. It must not: the mined library
holds only sizes 2-4, so larger candidate sets are enumerated, keyed and discarded, leaving the candidate
list and the rng draws identical. If that holds, the existing fixed-T=3-freq runs are a valid control and
X7 needs no fresh control arm, saving 14 GPU-h.

**The first version reported 20/1500 identical -- FAIL -- and the check was wrong, not the code.** It passed
one shared rng to both spaces while also drawing molecules from it, so a single divergent decomposition
desynchronised the stream and every later molecule differed for that reason alone. Had the result been
believed it would have bought three unnecessary control runs. Fixed to seed one fresh rng per molecule,
identically across spaces, and re-running. The lesson is recorded because it is the second time in two days
that a comparison was contaminated by the measurement rather than the thing measured (§6t's seed noise being
the first).

### Pre-registered rule, fixed before any run exists

In `scripts/x7_rings.sh` and applied mechanically by `eval/x7_gate.py`, both committed (`636179f`) before any
X7 number existed. **Paired design:** seed s loads the ring-spliced version of the same `compogrow_freq_s$s`
library that control seed s used, same T = 3, same fixed-library protocol, 27343 steps, 10000 samples at 200
sampling steps, `ref test`.

Control (fixed T = 3 freq, §6r): seed 0 `e5/t3` 2.2532 / 0.0020134; seed 1 `e10_fix_freq_s1` 2.1809 /
0.0021712; seed 2 `e10_fix_freq_s2` 2.3734 / 0.0019259. Mean FCD 2.2692 +- 0.0972, NSPDK 0.0020368 +-
0.0001233.

Per metric M in {FCD, NSPDK}, both lower-is-better: `d = mean_control - mean_X7`, `s` = pooled within-group
sd (df 4). **WIN d >= 2s; NULL |d| < 2s; LOSS d <= -2s.** A split verdict across the two metrics is
reported as a split and not resolved by choosing the favourable metric. **VOID** unless `traj_stats.json`
shows size-5/6 template usage, since the mined library contains only sizes 2-4 and any such usage is a ring.

**Honest prior, recorded in advance: NULL.** FragGrow alone reaches 2.509 and CompoGrow alone 2.269, so the
union is not obviously additive and may dilute the frequency prior across a larger head. The reason to run
it is that it is the only open experiment testing a capability gap rather than a knob setting, and the gap
was measured three independent ways.

## 6x. Why CompoGrow cannot use rings however they are weighted: the FragGrow gap is the decomposition, not the library

X7's pre-flight and two CPU diagnostics (`tm/x7_diag.py`, `tm/x7_omega_probe.py`) answered a question the
planned 14 GPU-h training run would have answered worse. No GPU training was spent.

### Finding 1: `max_size` is not additive under the enumeration budget, and the fix is free

`_subtrees` is depth-first (`frontier.pop()`, `compogrow.py:121`) under `MAX_CAND = 64` enumerated sets per
anchor. At `max_size 6` the search dives deeper before exhausting, so the budget is spent on large sets and
**the small matching ones a `max_size 4` run would have seen are displaced, not supplemented.**

| setting | cap binds | seconds per 1000 decompositions |
|---|---|---|
| `max_size 4`, cap 64 -- the control's setting | 0.2% of 12466 anchors | **1.57** |
| `max_size 6`, cap 64 | 6.5% | 145.43 |
| `max_size 6`, cap 4096 | **0.0%** (max pool 415) | 26.25 |
| `max_size 4`, cap 4096 | 0.0% | 0.80 |

- Mined library, `max_size` 4 vs 6 **at cap 64: 513/800 identical**. At **cap 4096: 800/800 identical.**
- So raising the cap until it stops binding makes `max_size 6` a genuine no-op on the mined library, the
  existing fixed-T=3-freq runs stay a valid control, and X7 costs 14 GPU-h rather than 28. CHECK A's failure
  was a property of the code, not of the check -- unlike the first version of it (§6w).
- `max_size 6` at the **default** cap is infeasible at full length regardless: 145 s/1000 over 3.5M
  decompositions is ~141 CPU-hours, far past the 8 h job limit. Any future `max_size > 4` work must raise
  `MAX_CAND`, and that is worth recording as a reusable fact about this codebase.

### Finding 2: rings are available and still never chosen, and omega cannot change it

| ring weighting | ring omega (min / median / max) | ring actions/mol | share of actions | templates used |
|---|---|---|---|---|
| fitted frequency | 0.110 / 0.169 / 1.000 | 0.098 | **0.6%** | 35 of 111 |
| parity, D33 (top ring at `wmax`) | 0.110 / 0.169 / 1.000 | 0.129 | **0.75%** | 30 of 111 |
| **ceiling: every ring at omega = 1** | 1.000 / 1.000 / 1.000 | 0.205 | **1.22%** | 53 of 111 |

omega is `(w / wmax)^(1/T)` and no weight exceeds `wmax`, so **omega = 1 is a hard ceiling** -- the same
preference a primitive always carries. Pushing the median ring from 0.169 to 1.000, a ~6x increase, bought
**1.6x** more usage and stopped at 1.22% of actions. Rings are available in **93% of molecules**, so this is
not an availability problem either, in the sense of the template being absent from the candidate list.

### The mechanism, and why it is the answer to §6h

Three measured constraints compose, and none is a weighting:

1. **20% of ring systems exceed 6 atoms** -- the fused systems. Reaching them needs `max_size >= 10`, and at
   `max_size 6` enumeration already costs 26 s/1000 with a non-binding cap; the cost is combinatorial.
2. **24% of ring systems contain the BFS root** and so cannot be a composite at all: `_subtrees` only yields
   sets whose every member's tree parent lies in the set or at the anchor.
3. Of what remains, a ring is **one competing explanation among several**. At an anchor offering a ring, the
   candidate list also holds the mined templates that match plus a primitive at omega = 1 for every pending
   child. One candidate at omega = 1 against a sum of 3-5 gives P ~ 0.27 per opportunity, and there are
   ~0.8 expressible ring opportunities per molecule -- predicting ~0.2 ring actions/mol, which is exactly
   what the ceiling row measures.

**Even at P = 1 per opportunity the ceiling would be ~0.8 ring actions per molecule, about 5% of actions.
FragGrow uses ~2.5 of its 9.9 actions per molecule as ring systems, 25%.** The 20x gap is not closable by
any weight.

The reason is structural and visible in FragGrow's own design: it **contracts every ring system into a
super-node before building its tree** (`fraggrow.py` docstring), so a ring there is the *only* possible
explanation of those atoms. CompoGrow builds a BFS tree over atoms and offers a ring as one subtree
explanation competing with every other, which the decomposition distribution rarely selects.

**This revises §6h.** The FragGrow gap was recorded there as a *vocabulary* gap -- CompoGrow's templates are
tree-shaped, overlap FragGrow 0-1 of 80 -- and §6s and §6v attributed the absence of ring templates to
`max_size = 4`. That attribution is correct for why rings are **missing from the library** and incomplete as
an explanation of the gap: supplying 111 cyclic templates and weighting them at the ceiling still yields
1.22% ring usage. **The gap is in the decomposition algorithm, not in the library, and `max_size` is only
the reason the miner never surfaces the templates.** A hand-supplied library cannot repair it.

### Consequence for X7 as authorised

X7 as specified -- rings in the fixed library, parity omega, 3 seeds, 14 GPU-h -- would run at 0.75% ring
usage, or 1.22% at the ceiling. Its null is predictable in advance and, worse, uninterpretable as a
statement about ring actions: it would measure a vocabulary whose new actions are almost never used. The
three options, costed, are put to the user rather than chosen unilaterally, since one wastes GPU time and
another expands scope into a code change that was not authorised.

## 6y. X7b launched: ring-contracted decomposition. D34, and what this run can and cannot attribute

User decision 2026-11-29, offered the three options §6x costed: **implement ring contraction.** §6x had shown
that no weighting makes CompoGrow use ring templates -- 1.22% of actions at the hard omega ceiling against
FragGrow's ~25% -- because the gap is in the decomposition algorithm, not the library.

### D34: the decomposition is changed, additively, in exactly three places

`tm/ring_contract.py` (new) gives CompoGrow the property FragGrow gets from contracting ring systems into
super-nodes, through the three changes that produce it and no others. Each one removes a constraint §6x
measured:

1. **Root outside rings.** `decompose` starts from one atom and a ring containing it can never be a
   composite, since `_subtrees` only yields sets whose every member's tree parent lies in the set or at the
   anchor. §6x measured this excluding **24%** of ring systems. The root is now drawn from atoms in no ring
   system, falling back to any atom when a molecule has none.
2. **Single entry per ring.** A ring reached from two different outside atoms has members whose tree parent
   lies outside, which again makes the whole-ring set unenumerable. The BFS refuses to enter a ring system
   from outside once any of its atoms is in the tree; the refused bond becomes an ordinary ring-closure
   primitive, exactly as it would have. This is what contraction does to the tree, without building a
   contracted graph.
3. **Ring actions are mandatory, not offered.** When a full ring system's template is in the library and its
   atoms are all uncovered, it is taken. Several ring candidates at one anchor are still resolved by omega;
   the choice removed is ring-versus-not, which is the choice FragGrow does not have.

`creator`, `covered`, `consumed`, `prereq` and the trailing ring-closure pass are reused **unchanged**,
because the training code depends on their exact semantics and a divergence there would be invisible in the
metrics. `compogrow.py` and `train_tm.py` are **not modified**: `tm/train_ring.py` binds the method and then
calls `train_tm.main()`, which keeps `--space compogrow`'s library loading, checkpoint restore, head sizing
and mask machinery working as they are.

Ring detection is 2-edge-connected components via an O(V+E) bridge search, not FragGrow's rdkit SSSR plus
merge, which is far too slow for 3.5M decompositions. **Measured disagreement: exact agreement on 194 of 200
molecules, 461 ring systems against rdkit's 467.** It merges spiro pairs into one component, which at
`max_size 6` is too large and skipped, so the error is always *fewer* ring opportunities than FragGrow has,
never more.

### Validation: the trajectory contract, checked rather than assumed

`tm/ring_validate.py` replays every action through the space's own `init_state`/`apply` and requires exact
reconstruction of the target -- atom types, every bond, and no extra atoms -- on both decomposers so a
failure can be attributed. A decomposer that silently produced wrong trajectories would train a model on
corrupted targets and surface only as poor metrics 14 GPU-h later, indistinguishable from a real negative.

| | original decompose | ring-contracted |
|---|---|---|
| round-trip failures | **0 / 600** | **0 / 600** |
| molecules refused | 0 | 0 |
| ring actions per molecule | 0.132 | **1.330** |
| ring share of all actions | 0.76% | **10.39%** |
| distinct ring templates used | 27 of 111 | **79 of 111** |
| actions per molecule | 17.22 | **12.80** |

A 13.7x increase in ring usage, and act/mol falls from 17.22 toward FragGrow's 9.9 exactly as predicted,
since each ring action replaces five or six atom actions. The launcher refuses to submit unless round-trip
failures are zero and the ring share exceeds 5%, so neither failure mode can reach a GPU silently.

10.39% is short of FragGrow's ~25%, and the remaining gap is accounted for: ~20% of ring systems are fused
and exceed `max_size 6`, the library holds 111 of 242 distinct ring templates seen (the `count >= 5` filter),
and `canon_order` falls back to a primitive when canonicalisation disagrees.

### What this run can and cannot attribute

**X7b differs from the control in four ways, not one:** the 111 ring templates, the contracted
decomposition, `max_size 6`, and `MAX_CAND 4096`. The last two are not free choices -- at `max_size 4` a
ring cannot be a template at all, and at cap 64 the enumeration displaces small matching sets and costs 93x
more (§6x). **This group therefore cannot attribute a result to the ring templates alone, and must not be
written up as if it could.**

What it does answer, which is the question worth 14 GPU-h: **does the union beat its parents**, both already
measured at n = 3 (§6r):

- CompoGrow fixed T=3 freq: FCD 2.2692 +- 0.0972, NSPDK 0.0020368 +- 0.0001233
- FragGrow: FCD 2.509 +- 0.079, NSPDK 0.00245 +- 0.00023

Pre-registered, per metric M in {FCD, NSPDK}, both lower-is-better: `d = mean_parent - mean_X7b`, `s` =
pooled within-group sd (df 4). **WIN d >= 2s; NULL |d| < 2s; LOSS d <= -2s**, reported against both parents,
a split across metrics reported as a split. **VOID** unless `traj_stats.json` shows size-5/6 template usage
in training, since the mined library holds only sizes 2-4.

**Sequential design, pre-registered.** The attribution arm -- mined library only, contracted decomposition,
same `max_size` and cap, isolating the ring templates from the contraction -- is a further 14 GPU-h and runs
**only** if this group is a WIN or an interesting NULL. Committing it up front would spend it on an outcome
that cannot be predicted.

**Honest prior, unchanged from §6w: NULL.** FragGrow alone reaches 2.509 and CompoGrow alone 2.269; the union
may simply dilute the frequency prior across a larger head. What changed is that a null is now
*interpretable*, because the new actions are actually used -- which is precisely what the three pre-flight
measurements bought.

### A reusable fact about this codebase

`MAX_CAND = 64` with a depth-first `_subtrees` means **`max_size` is not additive**: raising it displaces
small candidate sets rather than supplementing them (513/800 identical at cap 64, 800/800 at cap 4096) and
costs 93x more time (145 s/1000 against 1.57). Any future work above `max_size 4` must raise the cap, and
E7's twice-declined `max_size 6` discovery (D26) was therefore more expensive than its estimate assumed.

## 6z. X7b result: a NULL on the headline metrics, a WIN on scaffolds, and 13% of the FragGrow gap closed (2026-11-29)

All three seeds completed on preemptible A100s (5h05m, 4h34m, 5h04m, no preemption). The verdict below comes
from `eval/x7_gate.py`, which applies the rule pre-registered in §6y before any X7b number existed.

### The VOID condition was checked first, and is not triggered

The pre-registered rule voids the run if the ring templates never fire, because a dead library produces a null
that says nothing about rings. All three seeds decompose at **13.11 / 13.30 / 13.47 actions per molecule**
against the original decomposer's 17.22 on the identical 191-template library. A 23% drop in action count is
producible only by whole ring systems being consumed in single actions, and the direct pre-launch measurement
on this exact decomposer and library put ring usage at 10.39% of all actions across 79 of 111 templates. The
mask check on seed 0 also passed -- `masks_torch == applicable_masks on 200 states` with all 191 templates
loaded -- so the size-5/6 actions were supervised, not silently inadmissible. The run is live, not void.

### The pre-registered verdict: SPLIT across parents

| metric | parent | X7b | d | pooled sd | d/s | verdict |
|---|---|---|---|---|---|---|
| FCD | CompoGrow T=3 2.26914 +- 0.09722 | 2.15114 +- 0.11929 | +0.11800 | 0.10881 | **+1.08** | NULL |
| NSPDK | CompoGrow T=3 0.0020369 +- 0.00012 | 0.0019930 +- 0.00018 | +0.0000439 | 0.00015 | **+0.29** | NULL |
| FCD | FragGrow 2.50902 +- 0.07907 | 2.15114 +- 0.11929 | +0.35788 | 0.10120 | **+3.54** | WIN |
| NSPDK | FragGrow 0.0024520 +- 0.00023 | 0.0019930 +- 0.00018 | +0.00046 | 0.00020 | **+2.26** | WIN |

Per the rule, this is reported as a split and not resolved by choosing a parent. The FragGrow arm is the
uninformative half: CompoGrow already beat FragGrow by a wide margin in 6r, so beating FragGrow is what any
CompoGrow variant does. **The informative half is the CompoGrow arm, and it is a NULL.**

Per-seed FCD, paired (seed s of X7b loads the ring-spliced version of seed s's own control library):

| seed | control FCD | X7b FCD | control - X7b |
|---|---|---|---|
| 0 | 2.2532 | 2.2871 | -0.0339 |
| 1 | 2.1809 | 2.0639 | +0.1170 |
| 2 | 2.3734 | 2.1025 | +0.2709 |

Paired mean +0.118, paired sd 0.152, t(2) = +1.34, 2 of 3 seeds favouring X7b. The paired test is the design's
own test and it agrees: NULL. Note the paired sd (0.152) is *larger* than either group's unpaired sd, so
sharing a library between the arms bought no variance reduction -- seed-to-seed variation in this setup is not
driven by which library the seed mined.

**An honest note on the rule I wrote.** The threshold is `d >= 2s` against the pooled *within-group sd*, not
against a standard error. That is an effect-size criterion, not a significance test, so it does not become
easier to pass by adding seeds. X7b failing it means "the effect is smaller than the seed-to-seed spread," not
"we lack the seeds to see it." A 5.2% mean FCD improvement is real in direction and 2 of 3 seeds show it, but
it is inside the noise of the thing it is being compared against, and I am not going to relabel that a win.

### The secondary finding, which is the one with a mechanism

Scaffold similarity was **not** in the pre-registered rule, so what follows is a secondary observation and not
a gate pass. Applying the same statistic to it anyway:

| | scaf (higher better) | per seed |
|---|---|---|
| CompoGrow T=3 | 0.7073 +- 0.0161 | 0.6955, 0.7006, 0.7257 |
| **X7b** | **0.7335 +- 0.0025** | 0.7321, 0.7321, 0.7364 |
| FragGrow | 0.9075 +- 0.0149 | 0.9155, 0.8903, 0.9166 |

X7b over CompoGrow: d = +0.0263, pooled sd 0.0115, **d/s = +2.28**, 3 of 3 seeds, paired t(2) = 3.34. By the
same threshold that returned NULL on FCD, this clears the bar. It is also the one place a mechanism predicts an
effect: a scaffold *is* a ring system, so giving the decomposer whole ring systems should move the scaffold
metric and nothing else in particular. It did.

And then the number that matters more:

> X7b closes **13%** of the CompoGrow-to-FragGrow scaffold gap (0.0263 of 0.2002). The remaining 0.174 is
> d/s = **-16.3** against FragGrow.

So the §6h/§6x diagnosis is now itself narrowed. Rings-as-vocabulary plus rings-as-decomposition-unit --
FragGrow's two distinguishing mechanisms, both transplanted, ring usage raised from 0.76% to 10.4% -- recover
an eighth of FragGrow's scaffold advantage. **Whatever gives FragGrow its scaffolds is mostly not the fact that
it has a ring vocabulary and contracts rings.** Candidates not tested here: FragGrow's 87-entry library is
rdkit-canonical whole ring *systems* including substituent attachment patterns, whereas the 111 spliced
templates are induced subgraphs keyed by `pattern_key`; and FragGrow contracts *every* ring system, including
the ~2314 that exceeded `max_size 6` and the 2845 where the ring held the BFS root, which the contracted
CompoGrow decomposer leaves to primitives.

Caveat on this metric specifically: the scaffold reference set is the one evaluation detail still unpinned
(carry-over item "relabel or add a `Scaf/TestSF` scaffold variant"). The *comparison* is internally consistent
-- all three groups are scored by the same code against the same reference -- but the absolute values should not
be quoted against published scaffold numbers until that is settled.

### What it cost

| | sampling, 10000 mols at 200 steps | act/mol | validity |
|---|---|---|---|
| CompoGrow T=3 | 1788 s | 17.26 | 93.39% |
| X7b | 2244 s | 13.29 | 93.70% |
| FragGrow | 3929 s | 9.9 | 93.89% |

X7b samples **25% slower** than its control while taking 23% fewer actions per molecule. The action count fell
and the wall clock rose, which locates the cost in per-step candidate enumeration: `MAX_CAND 4096` and
`max_size 6` are what make the ring templates expressible at all (§6w), and they are not free at sampling time.
Any version of this that claimed the FCD improvement as a win would also have to carry a 25% sampling tax for
it.

### D35: the attribution arm does not run

The §6y plan was that the attribution arm -- mined library only, contracted decomposition, same `max_size` and
cap, isolating rings-as-vocabulary from rings-as-decomposition -- would run **only if X7b came back a WIN or an
interesting NULL**. It came back a NULL on both pre-registered metrics with the effect inside the seed spread.

Decomposing a null into two nulls costs 14 GPU-h and cannot produce a finding: whichever component the
attribution arm credited, the total is still not distinguishable from the control. The arm is therefore
**declined**, not deferred. It would become worth running only if the scaffold effect were promoted to a
primary metric, which would require pinning the scaffold reference first, and even then it would be attributing
a 13% recovery.

### Where this leaves the project's claim

The combined picture after X1, X6 and X7b is specific and defensible: **CompoGrow's advantage comes from having
composite actions at all, not from which composites it has.** 88% of the NSPDK gain is the vocabulary rather
than omega (§6v); a 13-template library and a 1-template library are behaviourally indistinguishable at a
budget where the proxy is precise (§6u); LLM-proposed vocabularies are a three-gate negative (§6t); and now
hand-transplanting the best competing vocabulary *together with* its decomposition strategy moves the headline
metrics inside the noise band, buying only a mechanistically-predicted scaffold gain that recovers an eighth of
the gap it was aimed at. Four independent attempts to make vocabulary *content* matter have returned nothing
above noise. That is a result, and it is the honest form of the answer to "do hand-driven vocabularies beat
leaning on the trajectory-matching machinery": no, and we now know several specific ways in which they do not.

---

# 7. Text transfer: does Idea 2 make sentence generation more efficient? (opened 2026-11-29)

## 7a. The question, the user's decisions, and what is carried over from the molecule work

**User request (2026-11-29, verbatim):** "Does building out a sentence instead of a molecule perform as well? Can
an LLM create better rules (like condition for certian phrases like "if" etc) than hand written rules? Can we make
longer sentence writing more efficient by combining actions in idea 2? I essentially want you to transfer Idea 2
and parts of Idea 1 (although we should probably only provide iterative feedback in the prompt to dictate what we
want to merge/what performed well)".

**D36 -- datasets: both TinyStories and LM1B.** Proposed: TinyStories (reusable structure, so discovery has something
to find; small models train in hours) with LM1B as the alternative (published diffusion-LM numbers, less reusable
structure). User: **"Can you do both?"** -- both, sentence-level, same pipeline.

**D37 -- the primary claim is efficiency.** Steps (forward passes) and wall-clock to reach a given quality; rule
quality from the LLM is the secondary question. User: **"I also agree with the efficiency story."**

**D38 -- Idea 1 on text uses in-prompt iterative feedback, not GRPO.** From the user's request. Gated: the LLM loop
runs only if a proxy-discrimination check (the X6 design, on the two most different rule sets) separates rule sets.
That is the lesson of §6t/§6u, where the proxy could not tell vocabularies apart and so feedback would have been
noise. In-prompt feedback is also the regime most prone to anchoring, which §6s showed even without feedback.

### Action spaces (the mapping)

| molecule | text | what an action does |
|---|---|---|
| AtomGrow | **TokenInsert** | insert one token into one gap |
| FragGrow (hand ring systems) | **RuleInsert-hand** | insert a hand-written unit: a contiguous phrase or a *frame* such as `if … ,` or `" … "` |
| CompoGrow (discovered) | **CompoInsert** | insert a unit mined from trajectories, same schema as the hand rules |
| Idea 1 | **RuleInsert-LLM** | same schema, rules written by Qwen2.5-Coder-7B with in-prompt feedback |

**One schema for all rule sources** is deliberate: a hand rule, a mined template and an LLM rule are all a list of
token pieces with holes between them, so the three are compared on identical machinery and the only variable is who
wrote the list.

### Design commitments carried over from Part 6, stated before any text number exists

1. **Non-contiguous composites are the point, not an option.** A contiguous-only CompoInsert is close to BPE, which is
   already frequency-based merging of adjacent units; a reviewer would call it a tokenizer with extra steps. Frames
   (`if … then`, paired quotes) are what a tokenizer cannot express. This is also the text image of §6x/§6z: the
   non-tree structure (rings) was only used once the decomposer *committed* to it, so frame occurrences in a target
   are taken by the decomposer, not merely offered.
2. **The efficiency control is parallel single-token insertion, not one-token-per-step.** The Edit Flows sampler
   already fires every gap independently each step. The hypothesis under test is specific: at low step counts,
   independent per-gap insertion makes uncoordinated simultaneous choices, and a composite action makes one joint
   choice. A win must be shown against TokenInsert *with* that parallel sampler.
3. **Wall-clock is reported beside step count.** §6z: X7b took 23% fewer actions and sampled 25% slower.
4. **Round-trip validation before any GPU time.** Every trajectory is replayed and must rebuild its sentence exactly
   (the `ring_validate.py` contract).
5. **The prior.** The molecule result predicts that *having* composites matters more than *which* composites. The
   design must make that null informative: the hand/mined/LLM comparison is a within-composite comparison, and its
   null is reportable.

## 7b. Baseline fidelity: Edit Flows has no official code (2026-11-29)

TokenInsert is the insertion-only case of Edit Flows (Havasi, Karrer, Gat, Chen; arXiv 2506.09018, NeurIPS 2025).
**No official code release was found**; the only implementation located is an unofficial educational repository,
which per the baseline-fidelity rule is not used as the reference. TokenInsert is therefore a **paper
reimplementation**, matching the paper on the method:

- rate per gap factorised as `u(ins(x,i,a)|x) = lambda_i(x) Q_i(a|x)` (Eq. 13), softplus lambda, softmax Q;
- loss Eq. 23: all output rates minus `kappa_dot/(1-kappa)`-weighted log-rates of the missing target tokens;
- scheduler `kappa_t = t^3` ("We use a cubic scheduler kappa_t = t^3 for Edit Flows and Mask DFM");
- source `X0 = empty` (insert-only), each target token revealed independently with probability kappa_t;
- sampler: every gap fires independently with probability `h * lambda_i`, all edits applied simultaneously.

**What cannot be matched, and why it changes nothing about fidelity of the method:** the paper's text experiments are a
1.3B Llama-architecture model on DCLM at 1024 tokens, scored by zero-shot benchmark accuracy (HellaSwag, ARC, PIQA,
OBQA, WinoGrande). That is a likelihood benchmark at a scale three orders above ours and measures nothing about
generation. **The evaluation protocol is therefore taken from the diffusion-LM generation literature instead:**
generative perplexity under GPT-2 large, with unigram entropy reported beside it (perplexity alone rewards
repetitive, low-entropy text), plus distinct-n, and steps/wall-clock for the efficiency axis.

**How the shared trainer reduces to Edit Flows exactly.** The molecule trainer's target is: draw
`k ~ Binomial(M, kappa_t)` actions in random admissible order, and give each frontier action rate
`(kappa_dot/(1-kappa)) * (M-k)/|F|`. For TokenInsert there are no prerequisites, so the admissible order is a
uniform random subset, the frontier is every missing token, `(M-k)/|F| = 1`, and the target is exactly Eq. 23's
per-token weight. Composite spaces then differ from it **only** in the action set, which is the comparison D37 needs.

## 7c. Build, three pipeline defects caught by the smoke tests, and the pre-registered gate (2026-11-29)

### What was built (all under `text/`, additive; nothing in `tm/`, `eval/` or `scripts/` is modified)

| file | role |
|---|---|
| `space.py` | action spaces: TokenInsert (empty library) and template spaces (phrases + frames), laminar commit-mode decomposer, prerequisite DAG |
| `traj.py` | intermediate-state sampler, kappa = t^3, the port of `tm/actions.py:sample_intermediate` |
| `test_space.py` | round-trip contract, port of `tm/ring_validate.py` |
| `build_lib.py` | one builder for hand / mined / LLM libraries (one JSON schema) |
| `rules_hand.txt` | 61 hand-written rules, written once before any result, both datasets, never tuned |
| `train_text.py`, `eval_text.py` | model, Eq. 23 loss, Edit Flows parallel sampler; GPT-2-large judge |
| `data_prep.py`, `podenv_text.sh`, `sub_text.sh` | data; pod env; submitter (always `jacobrg-preemptible`, unlike `scripts/sub.sh`'s default) |

**Round trip: 0 failures over 3000 synthetic sentences x 2 spaces**, deliberately dense in nested and crossing
frames. **The test was mutation-checked**: disabling the laminar check fails immediately; dropping the prerequisite
DAG fails 546/1500 sentences. The zero is evidence, not a test that cannot fail.

**Data.** GPT-2 BPE, 4..64 tokens. TinyStories: 6,818,152 sentences kept from the first 300 MB of the train file,
mean 10.9 tokens (p95 19); test = the official valid file (486,744). LM1B: 3,300,284 kept from shard 0 of 9, mean
27.4 (p95 50); test 300,563. `iter` = 50,000 held out of each pool for search/proxy scoring. **Train = the whole rest
of the pool** (changed from 1M after the smoke tests showed 200k steps x 256 would otherwise be 51 passes over the
same sentences); the split is a prefix, so libraries mined from the first 300k train sentences stay exactly valid.
**LM1B is the dataset that tests "longer sentences"**; TinyStories sentences are short.

**Libraries** (score = count x (ntok-1), frames need PMI >= 1 nat, min count 20, capacity 256):

| library | templates | frames | decomposition on 500 train sentences |
|---|---|---|---|
| ts_mined | 256 | 105 | 11.03 -> 9.22 actions/sentence (-16%); 15.7% template actions, 5.9% frames |
| ts_hand | 41 | 21 | 11.03 -> 10.50 (-5%); 1.8% template actions, 0.4% frames |
| lm1b_mined | 256 | 65 | 27.31 -> 24.83 actions/sentence (-9%); 9.7% template actions, 1.8% frames |
| lm1b_hand | 82 | 49 | 27.41 -> 27.03 (-1.4%); 1.3% template actions, 1.0% frames |

The library sizes differ (41/82 hand vs 256 mined), as FragGrow's and CompoGrow's did; reported, not equalised.

**A finding about hand rules, before any training: half of what a person writes from intuition does not occur.**
31 of 61 hand rules match nothing (>= 20 times in 100k sentences) on TinyStories and 15 of 61 on LM1B -- children's
prose has no `neither … nor` or `according to`, news has no `once upon a time`. One miss was my notation, not
linguistics: rules were written in LM1B's pre-tokenised style (`one day ,`) and TinyStories writes `One day,`. The
*expander* was fixed to try both punctuation-spacing conventions (identically for hand and LLM rules); the rule list
itself was not touched. This is the concrete opening for Idea 1: an LLM that is *shown the data* can avoid writing
rules that never fire.

### Three defects the smoke tests caught (none would have been visible in a training curve)

1. **The judge loaded nothing.** The `openai-community/gpt2-large` checkpoint stores transformer keys without the
   `transformer.` prefix. An assertion on missing keys fired instead of silently scoring with a random GPT-2.
2. **The EMA trap from §6u, again.** Smoke test 2 sampled `attendance attendance attendance ...` for every sentence:
   at decay 0.9999 and 6,000 steps, 0.9999^6000 = 55% of the averaged weights are still random init. Full runs are
   unaffected (2e-9 at 200k), but **any short run -- including Idea 1's proxy -- must match decay to length**. The
   trainer now prints the init fraction and refuses to sample an EMA holding > 5% init.
3. **Saturated initial softmax.** PyTorch's N(0,1) embedding, tied to the output head, gives initial logits with sd
   ~ sqrt(512) ~ 22. Fixed to the GPT-2 init (std 0.02).

After the fixes (6k steps, TokenInsert, TinyStories): sampled lengths 8.2 / 10.6 / 11.5 tokens at NFE 8 / 32 / 128
against 11.0 real; entropy 2.29 vs reference 2.26 nats (not degenerate); gen-PPL ~1300 vs 49 real (undertrained, as
expected at 6k steps). Throughput 27 it/s on an A100 at batch 256.

### D39 -- run protocol

200k steps, batch 256, AdamW 3e-4 (0.9, 0.95), warmup 2000, cosine, EMA 0.9999, d=512 x 8 layers (52.6M params),
3 seeds, spaces {TokenInsert, RuleInsert-hand, CompoInsert-mined}, both datasets: 18 runs. **Training jobs do not
sample.** One dedicated job per dataset samples every run at NFE {4, 8, 16, 32, 64, 128, 256}, 2000 sentences each,
on **one A100**, so wall-clock is comparable across spaces (training runs on mixed GPU types).

### Pre-registered gate (written before any full-length run, applied by `text/text_gate.py`)

**Primary (D37, efficiency): CompoInsert-mined vs TokenInsert, per dataset.**
Metric: log gen-PPL under GPT-2 large (lower better), mean over 3 seeds; `d = mean_token - mean_compo`,
`s` = pooled within-group sd (df 4). Per NFE: WIN d >= 2s, NULL |d| < 2s, LOSS d <= -2s -- the X6/X7b rule.
**Dataset verdict:** EFFICIENCY WIN iff WIN at >= 2 of NFE {8, 16, 32} *and* no LOSS at any NFE.
**Guards, checked first:** VOID if CompoInsert's sampling-time template share < 1% (the library does not fire);
DEGENERATE if its mean entropy is more than 0.15 nats below the reference test entropy (perplexity rewards
repetition). Wall-clock (ms/sentence, same A100) reported beside every NFE: §6z showed fewer actions can still be
slower.
**Secondary:** the same rule for RuleInsert-hand vs TokenInsert and CompoInsert-mined vs RuleInsert-hand; plus the
adjacent-repeat rate, the direct signature of uncoordinated parallel insertion that the hypothesis is about.
**The prior, stated now:** the molecule work predicts *having* composites matters more than *which*; so
hand-vs-mined is expected NULL and that null will be reported as a finding, not a failure.

### Launch notes (2026-11-29)

* **Loss speed-up, verified exact.** LM1B ran at 7.1 it/s on an A5000 (200k steps = 7.8 h, past the 440-minute job
  limit) because the loss built a 50k-vocabulary row per *target*, and LM1B states carry ~20 missing tokens per
  sample, many sharing a gap. The normaliser is now computed once per *distinct* target gap. `test_loss_equiv.py`
  compares the two on real batches for all six (dataset, space) pairs: **relative difference exactly 0**. LM1B now
  runs at 11.4-12.0 it/s (~4.7 h). The running LM1B TokenInsert job was restarted from its step-2000 checkpoint;
  the loss is mathematically unchanged, so the resume is valid. TinyStories runs kept the old (equal) code.
* **Preemption works as designed:** `ts-tok-s1` and `ts-mined-s1` were preempted on node8; kai recreated the pods,
  which resume from checkpoint when an A100 frees. No resubmission needed.
* **Scheduling:** node1 ran out of CPU cores (my own runs at 12 cores each), so LM1B runs were moved to node2 at 8
  cores / 32 Gi; neither landed on the bus-D6 GPU. LM1B seeds are staggered rather than all launched at once.
* **Hand rules barely fire on either dataset** (1.3-2.1% of actions) against the mined library's 9.7-15.7%. So the
  hand-vs-mined comparison is partly a comparison of how much composite action there is at all -- which is the
  molecule prior's variable, and will be read that way.
