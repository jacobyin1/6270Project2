#!/bin/bash
# Launch the D39 training runs for one dataset: {tok, hand, mined} x seeds {0,1,2}. Training jobs do not sample
# (--nfe ""); sampling + timing happens in one dedicated job per dataset on one A100 (§7c, D39).
# Usage: launch_text.sh <ds> "<space:seed:gputype ...>"   e.g. "tok:0:a100 hand:0:a5000"
set -e
DS=$1; SPECS=$2
LIBS=/shared_data0/edonson/traj_match/text/libs; R=/shared_data0/edonson/traj_match/text/runs
for spec in $SPECS; do
  IFS=: read sp s g <<< "$spec"
  case $sp in tok) L=none;; hand) L=$LIBS/${DS}_hand.json;; mined) L=$LIBS/${DS}_mined.json;; esac
  NODEPIN=""; [ $g = a5000 ] && NODEPIN=${PIN:-node1.cl.upenn.edu}
  GPUTYPE=$g NODE=$NODEPIN ./sub_text.sh ${DS}-${sp}-s$s 1 \
    "python train_text.py --ds $DS --lib $L --out $R/${DS}_${sp}_s$s --seed $s --steps 200000 --bs 256 --ema 0.9999 --nfe '' --traj_stats 2000 --workers ${WORKERS:-10} --max_minutes 440" | tail -1
done
