#!/bin/bash
# E2: Idea 1 without policy updates (proposal §4.3; rungs 2-3 of Table 2).
#
# Three phases per round, run explicitly so each can be inspected before the next:
#   ./e2_llm.sh propose <r>   sample G proposals from the local policy, validate, write one library per proposal
#   ./e2_llm.sh score   <r>   train a proxy flow model on each admissible library and evaluate on the ITERATION split
#   ./e2_llm.sh reward  <r>   combine quality and declared cost into R(y) (Eq. 10) and write scores.json
#
# Round 0 is "initial LLM proposals". Rounds 1+ pass the previous round's rewards and rejection reasons back
# in the context, which is "feedback refinement without policy updates" -- deliberately distinct from GRPO,
# which updates the policy parameters and is gated on E0 (decision D15).
set -u
R=/shared_data0/edonson/traj_match
E2=$R/e2
RUNS=$R/runs/e2
MOLS=${MOLS:-100000}                 # proxy budget, same as E0 proxy so rewards are on a calibrated scale
TMSTEPS=$(( MOLS / 128 ))
N=${N:-2000}; SSTEPS=${SSTEPS:-200}
G=${G:-16}; NTEMPL=${NTEMPL:-24}; MAXSIZE=${MAXSIZE:-4}
LAM=${LAM:-0.5}
SUBSET=50000
KD=~/.kai/bin/kai
export QUEUE=${QUEUE:-jacobrg-preemptible}
export GPUTYPE=${GPUTYPE:-a100}
NODE=${NODE:-node8.cl.upenn.edu}
MAXGPU=${MAXGPU:-4}
EV="/tmp/tmv/bin/python -I /home/edonson/traj_match/eval/eval_mol.py --data $R/data/zinc --ref iter --subset $SUBSET"
PHASE=${1:?usage: e2_llm.sh propose|score|reward <round>}
RD=${2:?round number}

running() { $KD pods 2>/dev/null | grep -c "^edonson-tm-e2-.*\(Running\|Pending\|ContainerCreating\)"; }
wait_for_slot() { while [ "$(running)" -ge "$MAXGPU" ]; do sleep 120; done; }

case $PHASE in
propose)
  mkdir -p $E2
  FB=""
  [ "$RD" -gt 0 ] && FB="--feedback $E2/round$((RD-1))/scores.json"
  cmd="cd /home/edonson/traj_match/tm && /tmp/tmv/bin/pip -q install transformers accelerate 2>&1|tail -1; \
/tmp/tmv/bin/python -I llm_propose.py --out $E2 --round $RD --g $G --n_templates $NTEMPL \
 --max_size $MAXSIZE --subset $SUBSET $FB"
  /home/edonson/traj_match/scripts/sub.sh e2-propose-r$RD "$NODE" "$cmd" >/dev/null 2>&1 \
    && echo "launched e2-propose-r$RD (G=$G proposals)" || echo "FAILED to launch propose"
  ;;
score)
  libs=$(ls $E2/round$RD/lib*.json 2>/dev/null)
  [ -z "$libs" ] && { echo "no admissible libraries in $E2/round$RD -- run propose first, or every proposal failed validation"; exit 1; }
  echo "scoring $(echo "$libs" | wc -l) libraries at $MOLS molecules"
  for lib in $libs; do
    i=$(basename "$lib" .json); i=${i#lib}
    out=$RUNS/round$RD/p$i
    [ -f "$out/metrics.json" ] && { echo "skip p$i (done)"; continue; }
    mkdir -p "$out"
    cmd="cd /home/edonson/traj_match/tm && /tmp/tmv/bin/pip -q install fcd_torch eden-kernel 2>&1|tail -1; \
/tmp/tmv/bin/python -I train_tm.py --space compogrow --out $out --seed 0 --bs 128 --steps $TMSTEPS \
 --workers 8 --max_minutes 180 --sample_n $N --sample_steps $SSTEPS \
 --lib_json $lib --grow_every 0 --max_size $MAXSIZE \
&& cp $out/samples_${N}_s${SSTEPS}.pkl $out/gen.pkl \
&& $EV --gen $out/gen.pkl --out $out/metrics.json --skip nspdk"
    wait_for_slot
    /home/edonson/traj_match/scripts/sub.sh e2-r$RD-p$i "$NODE" "$cmd" >/dev/null 2>&1 \
      && echo "launched e2-r$RD-p$i" || echo "FAILED to launch p$i"
    sleep 10
  done
  ;;
reward)
  python3.12 -I /home/edonson/traj_match/tm/e2_reward.py \
    --round_dir $E2/round$RD --runs $RUNS/round$RD --lam $LAM
  ;;
*) echo "unknown phase $PHASE"; exit 2 ;;
esac
