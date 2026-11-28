#!/bin/bash
# E10 (D30): replicate E9's fixed-library rule comparison at seeds 1 and 2.
#
# Why: the fixed-library regime REVERSES ablation 2's ordering. Online (E1, T=1) the ordering was
# random > freq > freqdep; with the same libraries held fixed at T=3 it is freq > freqdep > random
# (NSPDK 0.00201 / 0.00231 / 0.00281, docs/baseline_decisions.md section 6o). That reversal is the only
# positive result Idea 2 has, and at seed 0 it rests on n=1 per arm. This takes it to n=3.
#
# Design: each arm loads the library that ITS OWN seed discovered (compogrow_<rule>_s<seed>), and trains
# with that same seed. So it is a genuine replication of the whole two-stage pipeline -- discovery and
# retraining -- not three retrainings of one seed-0 library. All nine E1 libraries exist.
#
# T = 3 throughout: section 6n measured T=3 as the interior optimum with the library fixed, and D29
# confirmed that selection on the iteration split (never on test or validation, proposal section 4.3).
#
# Seed 0 is deliberately NOT re-run here: it is runs/e5/t3 (freq), runs/e9_fix_freqdep_s0 and
# runs/e9_fix_random_s0. The prefix e10_fix_* is distinct from e9_fix_* so neither experiment's
# completion count can swallow the other's runs.
set -u
R=/shared_data0/edonson/traj_match
KD=~/.kai/bin/kai
MOLS=${MOLS:-3500000}
TMSTEPS=$(( MOLS / 128 ))
SAMPLES=${SAMPLES:-10000}
SSTEPS=${SSTEPS:-200}
SEEDS=${SEEDS:-"1 2"}
RULES=${RULES:-"freq freqdep random"}
MAXSIZE=${MAXSIZE:-4}
TEMP=${TEMP:-3}
EV="/tmp/tmv/bin/python -I /home/edonson/traj_match/eval/eval_mol.py --data $R/data/zinc"

export QUEUE=${QUEUE:-jacobrg-preemptible}
export GPUTYPE=${GPUTYPE:-a100}
NODE=${NODE:-any}
MAXGPU=${MAXGPU:-2}

running() { $KD pods 2>/dev/null | grep -c "^edonson-tm-e10-.*\(Running\|Pending\|ContainerCreating\)"; }
wait_for_slot() { while [ "$(running)" -ge "$MAXGPU" ]; do sleep 180; done; }

echo "E10: $MOLS molecules = $TMSTEPS steps at bs128; rules='$RULES'; seeds='$SEEDS'; TEMPERATURE=$TEMP"
echo "     fixed libraries, grow_every=0, max_size=$MAXSIZE; each arm uses its own seed's library"
for s in $SEEDS; do
  for rule in $RULES; do
    tag=e10-fix-$rule-s$s
    out=$R/runs/e10_fix_${rule}_s$s
    LIB=$R/runs/compogrow_${rule}_s${s}/final_library.json
    [ -f "$out/metrics.json" ] && { echo "skip $tag (done)"; continue; }
    [ -f "$LIB" ] || { echo "SKIP $tag: no library at $LIB"; continue; }
    mkdir -p "$out"
    cmd="cd /home/edonson/traj_match/tm && /tmp/tmv/bin/pip -q install fcd_torch eden-kernel 2>&1|tail -1; \
/tmp/tmv/bin/python -I train_tm.py --space compogrow --out $out --seed $s --bs 128 --steps $TMSTEPS \
 --workers 8 --max_minutes 400 --sample_n $SAMPLES --sample_steps $SSTEPS \
 --lib_json $LIB --grow_every 0 --max_size $MAXSIZE --temperature $TEMP \
&& cp $out/samples_${SAMPLES}_s${SSTEPS}.pkl $out/gen.pkl \
&& $EV --gen $out/gen.pkl --out $out/metrics.json"
    wait_for_slot
    /home/edonson/traj_match/scripts/sub.sh "$tag" "$NODE" "$cmd" >/dev/null 2>&1 \
      && echo "$(date -u +%FT%TZ) launched $tag" || echo "$(date -u +%FT%TZ) FAILED to launch $tag"
    sleep 20
  done
done
echo "E10 all launched"
