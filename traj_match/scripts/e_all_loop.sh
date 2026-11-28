#!/bin/bash
# Combined driver for the authorized follow-ups (D30): E8 seeds 1-2 (user chose all three seeds), E10
# fixed-library replication, E11 exposure/nonstationarity discriminator, E4 NFE curves.
#
# Each launcher's wait_for_slot blocks on its OWN pod-name prefix, so a launcher given fewer slots than
# it has runs sits blocked until one of its own finishes. That is the starvation bug from the E8/E9 driver:
# every launcher therefore runs under `timeout`, and the loop re-enters them next pass. Launch order is
# by scientific value per GPU-h, so the open questions get slots before E8's confirmation of a known
# negative: E11 (1 run, decides the mechanism question) -> E10 (6 runs, error bars on the only positive
# result) -> E4 (cheap, uses existing checkpoints) -> E8 (6 runs, confirms a 2x effect already seen on
# all three rules at seed 0).
cd /home/edonson/traj_match || exit 1
R=/shared_data0/edonson/traj_match
P=0
while :; do
  P=$((P+1))
  d8=$(ls $R/runs/e8_t3_*_s*/metrics.json 2>/dev/null | wc -l)
  d10=$(ls $R/runs/e10_fix_*_s*/metrics.json 2>/dev/null | wc -l)
  d11=$(ls $R/runs/e11_early_*_s*/metrics.json 2>/dev/null | wc -l)
  d4=$(ls $R/runs/*/metrics_2000_s*.json $R/runs/e5/*/metrics_2000_s*.json 2>/dev/null | wc -l)
  echo "$(date -u +%FT%TZ) pass $P: E8 $d8/9, E10 $d10/6, E11 $d11/1, E4 $d4/36 per-NFE metrics"
  [ "$d11" -lt 1 ] && MAXGPU=1 timeout 300 ./scripts/e11_early.sh       2>&1 | sed 's/^/  E11 /'
  [ "$d10" -lt 6 ] && MAXGPU=3 timeout 900 ./scripts/e10_fixed_seeds.sh 2>&1 | sed 's/^/  E10 /'
  [ "$d4"  -lt 36 ] && MAXGPU=1 timeout 600 ./scripts/e4_nfe.sh          2>&1 | sed 's/^/  E4  /'
  [ "$d8"  -lt 9 ] && MAXGPU=2 timeout 900 ./scripts/e8_t3.sh           2>&1 | sed 's/^/  E8  /'
  if [ "$d8" -ge 9 ] && [ "$d10" -ge 6 ] && [ "$d11" -ge 1 ] && [ "$d4" -ge 36 ]; then
    echo "ALL COMPLETE: E8 $d8/9 E10 $d10/6 E11 $d11/1 E4 $d4"; exit 0
  fi
  sleep 900
done
