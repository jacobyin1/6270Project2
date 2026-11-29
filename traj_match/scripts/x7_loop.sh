#!/bin/bash
# X7 retry driver. Full-length runs (27343 steps, --max_minutes 440) can be preempted or hit the wall clock
# before finishing; train_tm.py resumes from ckpt.pt, so resubmitting the same tag continues rather than
# restarts. The launcher's own wait_for_slot blocks on its own pod prefix, so it is called with a timeout and
# driven from here instead of being left to block (the mistake that forced e13_loop.sh into existence).
R=/shared_data0/edonson/traj_match
cd /home/edonson/traj_match || exit 1
for pass in $(seq 1 40); do
  n=$(ls $R/runs/x7_rings_s*/metrics.json 2>/dev/null | wc -l)
  echo "$(date -u +%FT%TZ) pass $pass: $n/3 complete"
  [ "$n" -ge 3 ] && { echo "X7 COMPLETE"; exit 0; }
  MAXGPU=${MAXGPU:-3} timeout 900 ./scripts/x7_rings.sh 2>&1 | grep -E "launched|FAILED|skip|ABORT|preflight"
  sleep 900
done
echo "driver out of passes: $(ls $R/runs/x7_rings_s*/metrics.json 2>/dev/null | wc -l)/3"
