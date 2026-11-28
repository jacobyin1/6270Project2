#!/bin/bash
# Drive E2 (Idea 1, feedback refinement without policy updates) through whole rounds unattended.
#
# Each round is propose -> score -> reward, and the chain must stop rather than refine on a partial round:
# scoring a merely-queued proposal as R_FAIL would teach the policy that a good proposal was rejected
# (docs/baseline_decisions.md §6c). `llm_propose.py` already refuses an incomplete feedback file; this
# refuses to call it in the first place.
#
# Usage: e2_rounds.sh <round> [<round> ...]      e.g.  e2_rounds.sh 1 2
set -u
R=/shared_data0/edonson/traj_match
KD=$HOME/.kai/bin/kai
cd /home/edonson/traj_match || exit 1
MAXGPU=${MAXGPU:-2}
PASSES=${PASSES:-14}
PROPOSE_WAIT=${PROPOSE_WAIT:-60}      # x30s = 30 min default ceiling on the proposal step

pod_state() { $KD list 2>/dev/null | awk -v n="$1" '$1==n{print $5}'; }

for RD in "$@"; do
  echo "=================== E2 round $RD ==================="
  prev=$R/e2/round$((RD-1))/scores.json
  [ -f "$prev" ] || { echo "STOP: round $((RD-1)) has no scores.json; nothing to refine from"; exit 1; }
  # scores.json is the LIST of proposal records; e2_reward.py prints its summary to stdout only.
  python3.12 -c "
import json,sys
props=json.load(open('$prev'))
pending=[p['id'] for p in props if p.get('pending')]
if pending:
    sys.exit('STOP: round $((RD-1)) is incomplete (pending=%s); refusing to propose from it' % pending)
scored=[p for p in props if p.get('reward') is not None and p.get('quality') is not None]
if not scored:
    sys.exit('STOP: round $((RD-1)) has no scored proposals')
best=max(scored, key=lambda p: p['reward'])
print('round $((RD-1)) complete: %d of %d scored, best id %s reward %.4f' % (len(scored), len(props), best['id'], best['reward']))" || exit 1

  # ---- propose
  if [ -f $R/e2/round$RD/proposals.json ]; then
    echo "round $RD proposals already present; skipping propose"
  else
    st=$(pod_state "edonson-tm-e2-propose-r$RD")
    case "$st" in ""|Running|Pending|ContainerCreating) ;; *) $KD delete "edonson-tm-e2-propose-r$RD" >/dev/null 2>&1 ;; esac
    ./scripts/e2_llm.sh propose "$RD" || exit 1
    for i in $(seq 1 $PROPOSE_WAIT); do
      [ -f $R/e2/round$RD/proposals.json ] && break
      s=$(pod_state "edonson-tm-e2-propose-r$RD")
      case "$s" in Fail*|Error*|Evicted*) echo "STOP: propose r$RD pod is $s"; exit 1 ;; esac
      sleep 30
    done
    [ -f $R/e2/round$RD/proposals.json ] || {
      echo "STOP: propose r$RD did not finish within PROPOSE_WAIT (no proposals.json)"; exit 1; }
    ls $R/e2/round$RD/lib*.json >/dev/null 2>&1 || {
      echo "STOP: propose r$RD produced no admissible libraries (every proposal failed validation)"; exit 1; }
  fi
  ids=$(ls $R/e2/round$RD/lib*.json | xargs -n1 basename | sed 's/^lib//;s/\.json$//' | sort -n)
  echo "round $RD admissible libraries: $(echo $ids | tr '\n' ' ')"

  # ---- score, retrying anything whose pod died without producing metrics
  left() { local n=0 i; for i in $ids; do [ -f "$R/runs/e2/round$RD/p$i/metrics.json" ] || n=$((n+1)); done; echo $n; }
  for pass in $(seq 1 $PASSES); do
    for i in $ids; do
      [ -f "$R/runs/e2/round$RD/p$i/metrics.json" ] && continue
      st=$(pod_state "edonson-tm-e2-r$RD-p$i")
      case "$st" in ""|Running|Pending|ContainerCreating) ;; *) $KD delete "edonson-tm-e2-r$RD-p$i" >/dev/null 2>&1 ;; esac
    done
    echo "$(date -u +%FT%TZ) round $RD score pass $pass: $(left)/$(echo $ids | wc -w) unscored"
    MAXGPU=$MAXGPU ./scripts/e2_llm.sh score "$RD" 2>&1 | grep -vE "^(skip|scoring)" | sed 's/^/  /'
    [ "$(left)" -eq 0 ] && break
    sleep 420
  done
  n=$(left)
  if [ "$n" -ne 0 ]; then
    echo "STOP: round $RD has $n unscored libraries; not rewarding an incomplete round"
    for i in $ids; do [ -f "$R/runs/e2/round$RD/p$i/metrics.json" ] || echo "  unscored: p$i"; done
    exit 1
  fi

  # ---- reward
  echo "--- round $RD rewards ---"
  ./scripts/e2_llm.sh reward "$RD" || exit 1
done
echo "E2 rounds $* complete"
