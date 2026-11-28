#!/bin/bash
# E8: E1 re-run at the MEASURED omega temperature (D28). Identical to e1_discover.sh in every respect
# except `--temperature $TEMP` (default 3) and the output prefix.
#
# Why this exists: every one of E1's nine runs used T = 1, and E5 (§6n) measured T = 1 to be the worst of
# five settings on FCD, on NSPDK and on trajectory length simultaneously, with an interior optimum at T = 3.
# Ablation 2's conclusion (random > freq > freqdep) was therefore drawn entirely at the worst available
# setting of a knob that turned out to matter more than the discovery rule does. This re-runs the ablation
# at T = 3 so the rule comparison is made where the action space is actually worth using.
#
# Output prefix is `e8_t3_*` and NOT `compogrow_*`: e1_loop.sh counts "$R/runs/compogrow_*_s*/metrics.json"
# to decide when E1's nine are done and eval/e1_analyze.py builds exact `compogrow_{rule}_s{seed}` paths.
# A run of this experiment living under that prefix would be miscounted as an E1 run and would silently
# corrupt the T = 1 ablation table it is meant to be compared against.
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
TEMP=${TEMP:-3}
EV="/tmp/tmv/bin/python -I /home/edonson/traj_match/eval/eval_mol.py --data $R/data/zinc"

# Preemptible only, per the standing instruction; A100 like E1 and E5 actually ran on, so the T = 1 vs
# T = 3 comparison does not cross hardware.
export QUEUE=${QUEUE:-jacobrg-preemptible}
export GPUTYPE=${GPUTYPE:-a100}
NODE=${NODE:-any}
MAXGPU=${MAXGPU:-3}

running() { $KD pods 2>/dev/null | grep -c "^edonson-tm-e8-.*\(Running\|Pending\|ContainerCreating\)"; }
wait_for_slot() { while [ "$(running)" -ge "$MAXGPU" ]; do sleep 180; done; }

echo "E8: $MOLS molecules = $TMSTEPS steps at bs128; rules='$RULES'; seeds='$SEEDS'; TEMPERATURE=$TEMP"
echo "    capacity=$CAPACITY max_size=$MAXSIZE grow_every=$GROW_EVERY grow_m=$GROW_M freeze_frac=$FREEZE"
for s in $SEEDS; do
  for rule in $RULES; do
    tag=e8-t3-$rule-s$s
    out=$R/runs/e8_t3_${rule}_s$s
    [ -f "$out/metrics.json" ] && { echo "skip $tag (done)"; continue; }
    mkdir -p "$out"
    cmd="cd /home/edonson/traj_match/tm && /tmp/tmv/bin/pip -q install fcd_torch eden-kernel 2>&1|tail -1; \
/tmp/tmv/bin/python -I train_tm.py --space compogrow --out $out --seed $s --bs 128 --steps $TMSTEPS \
 --workers 8 --max_minutes 400 --sample_n $SAMPLES --sample_steps $SSTEPS \
 --discovery $rule --lib_capacity $CAPACITY --max_size $MAXSIZE --temperature $TEMP \
 --grow_every $GROW_EVERY --grow_m $GROW_M --freeze_frac $FREEZE \
&& cp $out/samples_${SAMPLES}_s${SSTEPS}.pkl $out/gen.pkl \
&& $EV --gen $out/gen.pkl --out $out/metrics.json"
    wait_for_slot
    /home/edonson/traj_match/scripts/sub.sh "$tag" "$NODE" "$cmd" >/dev/null 2>&1 \
      && echo "$(date -u +%FT%TZ) launched $tag" || echo "$(date -u +%FT%TZ) FAILED to launch $tag"
    sleep 20
  done
done
echo "E8 all launched"
