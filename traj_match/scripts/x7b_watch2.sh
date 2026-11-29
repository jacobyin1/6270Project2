#!/bin/bash
# X7b watcher v2. The v1 watcher counted metrics.json under /shared_data0/edonson/traj_match, which a
# sandboxed background shell cannot stat -- it reported 0/3 for five hours while s0 had in fact finished,
# and would have ended in a false "X7B STALLED" the moment the last pod exited. This version keys only on
# pod state, which kai reports from inside the sandbox. Still does NOT resubmit: the fixed pod name makes
# a resubmission while the old job object exists a scheduler error, so a preemption is surfaced, not retried.
KD=~/.kai/bin/kai
for i in $(seq 1 60); do
  p=$($KD pods 2>/dev/null | grep "^edonson-tm-x7-r-")
  live=$(echo "$p" | grep -c "Running\|Pending\|ContainerCreating")
  done_n=$(echo "$p" | grep -c "Completed")
  echo "$(date -u +%FT%TZ) completed $done_n/3, live $live"
  [ "$done_n" -ge 3 ] && { echo "X7B PODS COMPLETE"; exit 0; }
  if [ "$live" -eq 0 ]; then echo "X7B NO LIVE PODS, completed only $done_n/3:"; echo "$p"; exit 1; fi
  sleep 300
done
echo "watcher out of passes"
