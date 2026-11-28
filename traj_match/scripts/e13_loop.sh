#!/bin/bash
# Re-invoke the E13 launcher until all six runs have metrics. Each pass runs under `timeout` because
# wait_for_slot blocks on its own pod prefix and would otherwise hold the driver open indefinitely.
R=/shared_data0/edonson/traj_match
cd /home/edonson/traj_match
for pass in 1 2 3 4 5 6 7 8 9 10 11 12; do
  n=$(ls $R/runs/e13_noise3k/*/metrics.json 2>/dev/null | wc -l)
  echo "$(date -u +%FT%TZ) pass $pass: $n/6 complete"
  [ "$n" -ge 6 ] && { echo "E13 COMPLETE"; exit 0; }
  MAXGPU=3 timeout 600 ./scripts/e13_noise3k.sh 2>&1 | grep -E "launched|FAILED|skip" | sed 's/^/    /'
  sleep 240
done
echo "driver out of passes: $(ls $R/runs/e13_noise3k/*/metrics.json 2>/dev/null | wc -l)/6"
