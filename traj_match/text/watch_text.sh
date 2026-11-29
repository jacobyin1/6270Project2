#!/bin/bash
# Pod-state watcher (kai only: sandboxed background shells cannot read /shared_data0/edonson/traj_match).
# Exits when every ts-* training pod has Completed, or as soon as any text pod is Error/Failed/BAD-GPU-refused.
KD=~/.kai/bin/kai
for i in $(seq 1 100); do
  P=$($KD pods 2>/dev/null | grep -E "^edonson-tm-tx-(ts|lm1b)-")
  ts_done=$(echo "$P" | grep "^edonson-tm-tx-ts-" | grep -c Completed)
  bad=$(echo "$P" | grep -E "Error|Failed|CrashLoop")
  echo "$(date -u +%FT%TZ) ts completed $ts_done/9 | running $(echo "$P" | grep -c Running) pending $(echo "$P" | grep -c Pending)"
  [ -n "$bad" ] && { echo "TEXT POD FAILURE:"; echo "$bad"; exit 1; }
  [ "$ts_done" -ge 9 ] && { echo "TS TRAINING COMPLETE"; exit 0; }
  sleep 300
done
