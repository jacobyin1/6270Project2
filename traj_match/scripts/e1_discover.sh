#!/bin/bash
# E1: Idea 2 -- online discovery of composite actions (proposal §4.4), and ablation 2 of §5.3:
# does the discovery rule matter? random / frequency-only / frequency+dependence, 3 seeds each.
#
# Library capacity and max composition size are held FIXED across the three rules, so a difference between
# them cannot be explained by one rule simply having more or larger actions available (§5.3 item 2).
#
# Budget is identical to the phase-1 baselines (3.5M training molecules, 10,000 samples at 200 steps), so
# these runs drop straight into the comparison table against FragGrow and AtomGrow.
set -u
R=/shared_data0/edonson/traj_match
KD=~/.kai/bin/kai
MOLS=${MOLS:-3500000}
TMSTEPS=$(( MOLS / 128 ))
SAMPLES=${SAMPLES:-10000}
SSTEPS=${SSTEPS:-200}
SEEDS=${SEEDS:-"0 1 2"}
RULES=${RULES:-"freq freqdep random"}
CAPACITY=${CAPACITY:-256}
MAXSIZE=${MAXSIZE:-4}
GROW_EVERY=${GROW_EVERY:-2000}
GROW_M=${GROW_M:-8}
FREEZE=${FREEZE:-0.25}
EV="/tmp/tmv/bin/python -I /home/edonson/traj_match/eval/eval_mol.py --data $R/data/zinc"

# Default to A5000 priority with the lab's etiquette; override QUEUE/GPUTYPE/NODE to borrow other hardware.
export QUEUE=${QUEUE:-jacobrg-a5000-priority}
export GPUTYPE=${GPUTYPE:-a5000}
NODE=${NODE:-node2.cl.upenn.edu}
MAXGPU=${MAXGPU:-4}
FREE_KEEP=${FREE_KEEP:-4}; FREE_START=${FREE_START:-5}

running() { $KD pods 2>/dev/null | grep -c "^edonson-tm-e1-.*\(Running\|Pending\|ContainerCreating\)"; }
free_gpu() { $KD gpus 2>/dev/null | awk -v t="${GPUTYPE^^}" 'toupper($0) ~ t {s+=$NF} END {print s+0}'; }
wait_for_slot() {
  while :; do
    local f r; f=$(free_gpu); r=$(running)
    if [ "$r" -lt "$MAXGPU" ]; then
      # On our own priority queue, still leave the pool above the lab's floor before starting anything new.
      [ "$GPUTYPE" != a5000 ] && return 0
      [ "$f" -ge "$FREE_START" ] && return 0
    fi
    sleep 180
  done
}

echo "E1: $MOLS molecules = $TMSTEPS steps at bs128; rules='$RULES'; seeds='$SEEDS'"
echo "    capacity=$CAPACITY max_size=$MAXSIZE grow_every=$GROW_EVERY grow_m=$GROW_M freeze_frac=$FREEZE"
for s in $SEEDS; do
  for rule in $RULES; do
    tag=e1-$rule-s$s
    out=$R/runs/compogrow_${rule}_s$s
    [ -f "$out/metrics.json" ] && { echo "skip $tag (done)"; continue; }
    mkdir -p "$out"
    cmd="cd /home/edonson/traj_match/tm && /tmp/tmv/bin/pip -q install fcd_torch eden-kernel 2>&1|tail -1; \
/tmp/tmv/bin/python -I train_tm.py --space compogrow --out $out --seed $s --bs 128 --steps $TMSTEPS \
 --workers 8 --max_minutes 400 --sample_n $SAMPLES --sample_steps $SSTEPS \
 --discovery $rule --lib_capacity $CAPACITY --max_size $MAXSIZE \
 --grow_every $GROW_EVERY --grow_m $GROW_M --freeze_frac $FREEZE \
&& cp $out/samples_${SAMPLES}_s${SSTEPS}.pkl $out/gen.pkl \
&& $EV --gen $out/gen.pkl --out $out/metrics.json"
    wait_for_slot
    /home/edonson/traj_match/scripts/sub.sh "$tag" "$NODE" "$cmd" >/dev/null 2>&1 \
      && echo "$(date -u +%FT%TZ) launched $tag" || echo "$(date -u +%FT%TZ) FAILED to launch $tag"
    sleep 20
  done
done
echo "E1 all launched"
