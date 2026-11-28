#!/bin/bash
# E9: complete the two-stage protocol of §6j across all three discovery rules (D28).
#
# §6j established that a discovered library held FIXED for the whole run massively outperforms the same
# library grown online (NSPDK 0.01644 -> 0.00282 on the freq library), and §6n found the best omega
# temperature for that regime is T = 3. But both results come from ONE library, `compogrow_freq_s0`'s.
# This runs the missing two arms -- the `freqdep` and `random` final libraries, fixed, at T = 3, seed 0 --
# so the two-stage result is shown for every rule rather than for frequency alone.
#
# The third arm already exists and is NOT re-run: E5's `t3` IS the freq library fixed at T = 3
# (runs/e5/t3, FCD 2.253 / NSPDK 0.00201). Together the three form a rule comparison inside the
# fixed-library regime, which is the comparison ablation 2 was trying to make and could not, because
# online growth confounds the rule with how much the library perturbs training (§6m).
#
# This uses the ~14 GPU-h freed by E7 (D27), which was declined.
set -u
R=/shared_data0/edonson/traj_match
KD=~/.kai/bin/kai
MOLS=${MOLS:-3500000}
TMSTEPS=$(( MOLS / 128 ))
SAMPLES=${SAMPLES:-10000}
SSTEPS=${SSTEPS:-200}
SEED=${SEED:-0}
MAXSIZE=${MAXSIZE:-4}
TEMP=${TEMP:-3}
RULES=${RULES:-"freqdep random"}
EV="/tmp/tmv/bin/python -I /home/edonson/traj_match/eval/eval_mol.py --data $R/data/zinc"

export QUEUE=${QUEUE:-jacobrg-preemptible}
export GPUTYPE=${GPUTYPE:-a100}
NODE=${NODE:-any}
MAXGPU=${MAXGPU:-1}          # 1 so E8's nine runs keep the larger share of the preemptible slots

running() { $KD pods 2>/dev/null | grep -c "^edonson-tm-e9-.*\(Running\|Pending\|ContainerCreating\)"; }
wait_for_slot() { while [ "$(running)" -ge "$MAXGPU" ]; do sleep 180; done; }

echo "E9: fixed-library arms at T=$TEMP, seed $SEED, $MOLS molecules = $TMSTEPS steps at bs128"
for rule in $RULES; do
  LIB=$R/runs/compogrow_${rule}_s0/final_library.json
  [ -f "$LIB" ] || { echo "SKIP $rule: no library at $LIB"; continue; }
  tag=e9-fix-$rule-s$SEED
  out=$R/runs/e9_fix_${rule}_s$SEED
  [ -f "$out/metrics.json" ] && { echo "skip $tag (done)"; continue; }
  mkdir -p "$out"
  n=$(python3.12 -c "import json;L=json.load(open('$LIB'));print(len(L['templates'] if isinstance(L,dict) else L))")
  echo "    $rule: $n templates from $LIB"
  cmd="cd /home/edonson/traj_match/tm && /tmp/tmv/bin/pip -q install fcd_torch eden-kernel 2>&1|tail -1; \
/tmp/tmv/bin/python -I train_tm.py --space compogrow --out $out --seed $SEED --bs 128 --steps $TMSTEPS \
 --workers 8 --max_minutes 400 --sample_n $SAMPLES --sample_steps $SSTEPS \
 --lib_json $LIB --grow_every 0 --max_size $MAXSIZE --temperature $TEMP \
&& cp $out/samples_${SAMPLES}_s${SSTEPS}.pkl $out/gen.pkl \
&& $EV --gen $out/gen.pkl --out $out/metrics.json"
  wait_for_slot
  /home/edonson/traj_match/scripts/sub.sh "$tag" "$NODE" "$cmd" >/dev/null 2>&1 \
    && echo "$(date -u +%FT%TZ) launched $tag" || echo "$(date -u +%FT%TZ) FAILED to launch $tag"
  sleep 20
done
echo "E9 all launched"
