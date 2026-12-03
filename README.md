# CIS 6270 Project 2 — Learning Action Vocabularies for Discrete Flow Matching

Code for the two experimental modalities of the project. The directories are independent: each has its own
environment and neither imports from the other.

## DNA promoter design — `src/project2/`, `configs/`, `scripts/`

Masked discrete flow matching on the DNA promoter design benchmark, built on Hydra + PyTorch Lightning and
installed as the `project2` package via `uv` (`pyproject.toml`, `uv.lock`).

```
src/project2/flow/method/discrete_flow.py   masked DFM path and loss
src/project2/flow/samplers.py               ancestral sampler
src/project2/model/promoter_cnn.py          promoter CNN
src/project2/model/sei.py                   SEI model used for evaluation
src/project2/data/dna/                      genome, promoter dataset and datamodule
configs/experiment/dfm_promo.yaml           training entry point
```

```bash
uv sync --extra dna
uv run python src/project2/train.py experiment=dfm_promo
```

To run CompoGrow, use experiment=dfm_lib_rb. For dependence only, use experiment=dfm_lib_rb_dep. To evaluate, run 
```bash
uv run python src/project2/eval.py experiment=<MY_EXPERIMENT> test_sampler.steps=<STEPS>
```

## Molecular graph generation — `traj_match/`

Trajectory Matching baselines on ZINC250K: reimplementations of the BondEdit, AtomGrow and FragGrow action
spaces on a shared backbone, plus DeFoG and DiGress as external baselines, all evaluated through one metric
pipeline. 15 training runs and a 24-point sampling-budget sweep are complete.

Headline result is on the compute axis: FragGrow saturates at 25 network evaluations where DeFoG needs 100–200
for the same quality. See **[`traj_match/README.md`](traj_match/README.md)** for results, caveats and
reproduction steps, and `traj_match/docs/` for the full write-up and decision log.

This directory does **not** use the repo's `pyproject.toml`; it builds its own environment inside each cluster
pod, so it cannot affect the DNA pipeline's dependency resolution.

## Reference

Kemper, N., Lienen, M., Lüdke, D., and Günnemann, S. *Trajectory matching: discrete flow matching with
structured actions*, 2026. Gat, I. et al. *Discrete flow matching*, NeurIPS 2024.
