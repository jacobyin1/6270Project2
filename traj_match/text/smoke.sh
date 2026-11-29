#!/bin/bash
# End-to-end smoke test: train 400 steps, sample, score. Every stage once, before anything long runs.
set -e
R=/shared_data0/edonson/traj_match/text/runs
for lib in none ts_mined ts_hand; do
  L=$([ $lib = none ] && echo none || echo /shared_data0/edonson/traj_match/text/libs/$lib.json)
  rm -rf $R/smoke_$lib
  python train_text.py --ds ts --lib $L --out $R/smoke_$lib --steps 400 --log_every 50 --warmup 100 \
     --sample_n 256 --nfe 8,32 --traj_stats 500 --workers 8
done
python eval_text.py --ds ts --runs $R/smoke_none,$R/smoke_ts_mined,$R/smoke_ts_hand --ref_n 500
