#!/bin/bash
set -e
R=/shared_data0/edonson/traj_match/text/runs
rm -rf $R/smoke2_none
python train_text.py --ds ts --lib none --out $R/smoke2_none --steps 6000 --log_every 1000 --warmup 500 --ema 0.999 \
   --sample_n 512 --nfe 8,32,128 --traj_stats 0 --workers 8
python eval_text.py --ds ts --runs $R/smoke2_none --ref_n 512 --show 6
