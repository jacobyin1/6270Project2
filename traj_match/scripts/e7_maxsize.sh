#!/bin/bash
# E7: does raising `max_size` let CompoGrow express rings, and does that close the FragGrow gap?
#
# Every template in all three E1 libraries is a tree (docs/baseline_decisions.md §6h). At max_size = 4 a
# benzene attached at one point needs anchor + 5 atoms and so cannot be one composite, which leaves every
# ring bond to a separate closure primitive; the generated molecules have 2.03 rings against the test set's
# 2.73 and 24% terminal atoms against 18%, and NSPDK is 5-9x worse than every other method.
#
# Everything here is identical to e1_discover.sh except --max_size, so a difference between E1 and E7 is
# attributable to ring expressibility and nothing else. Output dirs are suffixed by max_size, so E1's runs
# are never touched.
set -u
R=/shared_data0/edonson/traj_match
KD=~/.kai/bin/kai
MS=${MS:-6}
MOLS=${MOLS:-3500000}
TMSTEPS=$(( MOLS / 128 ))
SAMPLES=${SAMPLES:-10000}
SSTEPS=${SSTEPS:-200}
SEEDS=${SEEDS:-0}
RULES=${RULES:-"freq freqdep random"}
CAPACITY=${CAPACITY:-256}
GROW_EVERY=${GROW_EVERY:-2000}
GROW_M=${GROW_M:-8}
FREEZE=${FREEZE:-0.25}
EV="/tmp/tmv/bin/python -I /home/edonson/traj_match/eval/eval_mol.py --data $R/data/zinc"

export QUEUE=${QUEUE:-jacobrg-preemptible}
export GPUTYPE=${GPUTYPE:-a100}
NODE=${NODE:-any}
MAXGPU=${MAXGPU:-2}

running() { $KD pods 2>/dev/null | grep -c "^edonson-tm-e7-.*\(Running\|Pending\|ContainerCreating\)"; }
wait_for_slot() { while [ "$(running)" -ge "$MAXGPU" ]; do sleep 180; done; }

echo "E7: max_size=$MS, $MOLS molecules = $TMSTEPS steps at bs128; rules='$RULES' seeds='$SEEDS'"
for s in $SEEDS; do
  for rule in $RULES; do
    tag=e7-ms$MS-$rule-s$s
    # NOT runs/compogrow_* : e1_loop.sh counts "$R/runs/compogrow_*_s*/metrics.json" to decide when E1's
    # nine runs are done, and eval/e1_analyze.py globs the same pattern for ablation 2. An E7 run living
    # under that prefix would be counted as an E1 run by both.
    out=$R/runs/e7_ms${MS}_${rule}_s$s
    [ -f "$out/metrics.json" ] && { echo "skip $tag (done)"; continue; }
    mkdir -p "$out"
    cmd="cd /home/edonson/traj_match/tm && /tmp/tmv/bin/pip -q install fcd_torch eden-kernel 2>&1|tail -1; \
/tmp/tmv/bin/python -I train_tm.py --space compogrow --out $out --seed $s --bs 128 --steps $TMSTEPS \
 --workers 8 --max_minutes 400 --sample_n $SAMPLES --sample_steps $SSTEPS \
 --discovery $rule --lib_capacity $CAPACITY --max_size $MS \
 --grow_every $GROW_EVERY --grow_m $GROW_M --freeze_frac $FREEZE \
&& cp $out/samples_${SAMPLES}_s${SSTEPS}.pkl $out/gen.pkl \
&& $EV --gen $out/gen.pkl --out $out/metrics.json"
    wait_for_slot
    /home/edonson/traj_match/scripts/sub.sh "$tag" "$NODE" "$cmd" >/dev/null 2>&1 \
      && echo "$(date -u +%FT%TZ) launched $tag" || echo "$(date -u +%FT%TZ) FAILED to launch $tag"
    sleep 20
  done
done
echo "E7 all launched"
