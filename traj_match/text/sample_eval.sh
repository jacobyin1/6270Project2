#!/bin/bash
# D39: one job per dataset samples and times EVERY run on the same A100, then scores with the GPT-2-large judge.
# Usage (inside a pod): sample_eval.sh <ds>
set -e
DS=$1; R=/shared_data0/edonson/traj_match/text/runs; LIBS=/shared_data0/edonson/traj_match/text/libs
RUNS=""
for sp in tok hand mined; do for s in 0 1 2; do
  case $sp in tok) L=none;; hand) L=$LIBS/${DS}_hand.json;; mined) L=$LIBS/${DS}_mined.json;; esac
  out=$R/${DS}_${sp}_s$s
  [ -f $out/ckpt.pt ] || { echo "MISSING $out"; continue; }
  python train_text.py --ds $DS --lib $L --out $out --seed $s --steps 200000 --sample_only --traj_stats 0 \
      --nfe 4,8,16,32,64,128,256 --sample_n 2000 --workers 1
  RUNS="$RUNS,$out"
done; done
python eval_text.py --ds $DS --runs ${RUNS#,} --ref_n 2000 --show 3
python text_gate.py $DS
