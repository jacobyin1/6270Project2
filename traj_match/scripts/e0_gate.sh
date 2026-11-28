#!/bin/bash
# E0: proxy-reward fidelity gate (decision D15 in docs/baseline_decisions.md).
#
# Both discovery ideas score a candidate action vocabulary by training a cheap PROXY flow model and reading its
# quality on the iteration split. This script measures whether that proxy ranking agrees with the ranking a
# longer REFERENCE run gives, over ~10 vocabularies spanning a known quality range. Spearman rho between the two
# rankings decides whether the GRPO arm (E3) runs at all:
#   rho >= 0.7  -> proxy reward usable, run GRPO
#   0.4-0.7     -> coarse filtering only, feedback refinement without policy updates
#   rho < 0.4   -> reward is noise, drop the RL arm and report it (proposal sec 5.5)
#
# Quality is read on the 5% ITERATION split (--ref iter), never on test: the test split is reserved for final
# reporting, and rewarding a search on it would leak (proposal sec 4.3, "Data separation and final selection").
#
# Usage:
#   ./e0_gate.sh prep            # build the untruncated base fragment library once, then exit
#   BUDGET=proxy ./e0_gate.sh    # 100k molecules per vocabulary
#   BUDGET=ref   ./e0_gate.sh    # 1M molecules per vocabulary
set -u
R=/shared_data0/edonson/traj_match
BUDGET=${BUDGET:-proxy}
case $BUDGET in
  proxy) MOLS=100000 ;;
  ref)   MOLS=1000000 ;;
  *) echo "BUDGET must be proxy or ref"; exit 2 ;;
esac
TMSTEPS=$(( MOLS / 128 ))
N=${N:-2000}                 # samples per vocabulary for the quality read
SSTEPS=${SSTEPS:-200}        # fixed sampling budget, matched across vocabularies
SUBSET=50000
KD=~/.kai/bin/kai
# A100s are borrowed through the preemptible queue: jacobrg has no a100-priority quota, and the A5000 pool is
# below the lab's start threshold. Jobs are resumable (checkpoint + metrics.json skip), so preemption only costs
# the current chunk. Override with QUEUE/GPUTYPE/NODE to move this onto A5000 priority when the pool frees up.
export QUEUE=${QUEUE:-jacobrg-preemptible}
export GPUTYPE=${GPUTYPE:-a100}
NODE=${NODE:-node8.cl.upenn.edu}
MAXGPU=${MAXGPU:-4}
EV="/tmp/tmv/bin/python -I /home/edonson/traj_match/eval/eval_mol.py --data $R/data/zinc --ref iter --subset $SUBSET"
BASELIB=$R/data/zinc/fraglib_base_N${SUBSET}_seed0.json

# tag | space | extra train_tm flags.  Ten vocabularies chosen to span a wide quality range: library size is the
# main axis (300 reproduces the phase-1 default exactly), plus two structural restrictions. single_ring drops
# fused ring systems, which ZINC is full of, so it should score badly -- a spread is what the correlation needs.
VARIANTS=(
  "v01_atomgrow|atomgrow|"
  "v02_bondedit|bondedit|"
  "v03_frag300|fraggrow|--lib_max_frags 300 --lib_min_count 5"
  "v04_frag150|fraggrow|--lib_max_frags 150 --lib_min_count 5"
  "v05_frag50|fraggrow|--lib_max_frags 50 --lib_min_count 5"
  "v06_frag20|fraggrow|--lib_max_frags 20 --lib_min_count 5"
  "v07_frag600|fraggrow|--lib_max_frags 600 --lib_min_count 2"
  "v08_frag_mc50|fraggrow|--lib_max_frags 300 --lib_min_count 50"
  "v09_frag_small|fraggrow|--lib_max_frags 300 --lib_min_count 5 --lib_max_atoms 6"
  "v10_frag_1ring|fraggrow|--lib_max_frags 300 --lib_min_count 5 --lib_single_ring"
)

running() { $KD pods 2>/dev/null | grep -c "^edonson-tm-e0-.*\(Running\|Pending\|ContainerCreating\)"; }
wait_for_slot() { while [ "$(running)" -ge "$MAXGPU" ]; do sleep 120; done; }

if [ "${1:-}" = prep ]; then
  # One job builds and caches the untruncated base library; every variant then filters it in-process, so the
  # ring-system scan over 47.5k molecules happens exactly once instead of ten times.
  [ -f "$BASELIB" ] && { echo "base library already built: $BASELIB"; exit 0; }
  cmd="cd /home/edonson/traj_match/tm && /tmp/tmv/bin/python -I train_tm.py --space fraggrow \
 --out $R/runs/e0_prep --steps 1 --bs 128 --lib_max_frags 300 --lib_min_count 5 && echo BASELIB_OK"
  QUEUE=$QUEUE GPUTYPE=$GPUTYPE /home/edonson/traj_match/scripts/sub.sh e0-prep "$NODE" "$cmd" \
    && echo "launched e0-prep (builds $BASELIB)"
  exit 0
fi

echo "E0 budget=$BUDGET: $MOLS molecules = $TMSTEPS steps at bs128; $N samples at $SSTEPS steps; ref=iter"
for row in "${VARIANTS[@]}"; do
  IFS='|' read -r tag space flags <<< "$row"
  out=$R/runs/e0_${BUDGET}_${tag}
  [ -f "$out/metrics.json" ] && { echo "skip $tag ($BUDGET done)"; continue; }
  if [ "$space" = fraggrow ] && [ ! -f "$BASELIB" ]; then
    echo "FAILED $tag: base library missing, run './e0_gate.sh prep' first"
    continue
  fi
  mkdir -p "$out"
  cmd="cd /home/edonson/traj_match/tm && /tmp/tmv/bin/pip -q install fcd_torch eden-kernel 2>&1|tail -1; \
/tmp/tmv/bin/python -I train_tm.py --space $space --out $out --seed 0 --bs 128 --steps $TMSTEPS \
 --workers 8 --max_minutes 420 --sample_n $N --sample_steps $SSTEPS $flags \
&& cp $out/samples_${N}_s${SSTEPS}.pkl $out/gen.pkl \
&& $EV --gen $out/gen.pkl --out $out/metrics.json --skip nspdk"
  wait_for_slot
  QUEUE=$QUEUE GPUTYPE=$GPUTYPE /home/edonson/traj_match/scripts/sub.sh e0-${BUDGET}-${tag//_/-} "$NODE" "$cmd" >/dev/null 2>&1 \
    && echo "launched $tag ($BUDGET)" || echo "FAILED to launch $tag"
  sleep 10
done
echo "E0 $BUDGET all launched"
