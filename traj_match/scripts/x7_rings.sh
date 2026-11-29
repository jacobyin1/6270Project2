#!/bin/bash
# X7: FragGrow's ring systems spliced into CompoGrow's fixed composite library.
#
# The question. Three independent measurements say CompoGrow's vocabulary cannot express rings: its mined
# templates are tree-shaped with FragGrow overlap 0-1 of 80 (6h), the LLM-proposed space contains 0 of 54
# ring-bearing templates (6s), and the cause in every case is `max_size = 4` -- every 4-atom induced subgraph
# of a benzene ring is a path, so the miner is forbidden from finding a ring rather than unable to represent
# one. `decompose` keys off the INDUCED subgraph (compogrow.py:219) and `apply` writes an arbitrary edge
# list, so a cyclic template is both matchable and generable. This supplies them by hand and asks whether the
# one capability gap in the vocabulary is worth anything.
#
# CONTROL -- no new control runs. The existing fixed-T=3-freq group is the control:
#   seed 0  e5/t3              FCD 2.2532  NSPDK 0.0020134
#   seed 1  e10_fix_freq_s1    FCD 2.1809  NSPDK 0.0021712
#   seed 2  e10_fix_freq_s2    FCD 2.3734  NSPDK 0.0019259
#   mean               FCD 2.2692 +- 0.0972      NSPDK 0.0020368 +- 0.0001233   (ref test, n=10000, 200 steps)
# This is a PAIRED design: seed s here loads the ring-spliced version of the same `compogrow_freq_s$s`
# library that control seed s used, so the only difference between the two groups is the ring templates.
# Validity of reusing the control rests on CHECK A of x7_preflight.py (raising max_size 4 -> 6 must leave the
# decomposition bit-identical, since the mined library holds no template larger than 4). If CHECK A fails the
# control is confounded and three matched max_size-6 control runs must be added before anything is concluded.
#
# PRE-REGISTERED RULE, fixed before any run exists. Per metric M in {FCD, NSPDK}, both lower-is-better:
#   d = mean_control(M) - mean_X7(M)        positive means X7 is better
#   s = pooled within-group sd (n = 3 and 3, df 4)
#   WIN   d >= 2s
#   NULL  |d| < 2s
#   LOSS  d <= -2s
# Reported per metric; a split verdict is reported as a split, not resolved by picking the favourable metric.
# VOID if the ring templates never fire: traj_stats.json must show a nonzero ring-template share, else the
# library is dead and the run measures nothing. Pre-flight CHECK B establishes this before launch.
#
# Honest prior, recorded in advance: FragGrow alone reaches 2.509 and CompoGrow alone 2.269, so the union is
# not obviously additive -- it may dilute the frequency prior across a larger head. NULL is the expected
# outcome; the reason to run it is that it is the only open experiment testing a capability gap rather than
# a knob setting.
set -u
R=/shared_data0/edonson/traj_match
KD=~/.kai/bin/kai
MOLS=${MOLS:-3500000}
TMSTEPS=$(( MOLS / 128 ))          # 27343, matching every full-length run in the project
SAMPLES=${SAMPLES:-10000}
SSTEPS=${SSTEPS:-200}
SEEDS=${SEEDS:-"0 1 2"}
MAXSIZE=${MAXSIZE:-6}              # needed so _subtrees enumerates the 5-6 atom sets a ring occupies
TEMP=${TEMP:-3}
CAPACITY=${CAPACITY:-256}          # unchanged, so the node head keeps the control's shape
EV="/tmp/tmv/bin/python -I /home/edonson/traj_match/eval/eval_mol.py --data $R/data/zinc"
export QUEUE=${QUEUE:-jacobrg-preemptible}
export GPUTYPE=${GPUTYPE:-a100}
NODE=${NODE:-any}
MAXGPU=${MAXGPU:-3}

running() { $KD pods 2>/dev/null | grep -c "^edonson-tm-x7-r-.*\(Running\|Pending\|ContainerCreating\)"; }
wait_for_slot() { while [ "$(running)" -ge "$MAXGPU" ]; do sleep 180; done; }

# Refuse to launch on an unvalidated library: both failure modes are silent after the fact.
PF=$R/x7/preflight.json
if [ ! -f "$PF" ]; then echo "ABORT: $PF missing -- run scripts/x7_build.sh first"; exit 1; fi
python3 -c "
import json,sys
p=json.load(open('$PF'))
if not p.get('check_a_pass'): sys.exit('ABORT: CHECK A failed -- max_size 6 changes the decomposition, the control is confounded')
if not p.get('check_b_pass'): sys.exit('ABORT: CHECK B failed -- ring templates never fire, the library is dead')
print('preflight ok: %d templates, %d ring-bearing, ring share %.1f%% of actions'
      % (p['n_templates'], p['n_ring_templates'], 100*p['ring_action_share']))
" || exit 1

echo "X7: $TMSTEPS steps at bs128; seeds='$SEEDS'; max_size=$MAXSIZE T=$TEMP capacity=$CAPACITY"
for s in $SEEDS; do
  LIB=$R/x7/lib_rings_s$s.json
  [ -f "$LIB" ] || { echo "skip seed $s: $LIB missing"; continue; }
  tag=x7-r-s$s
  out=$R/runs/x7_rings_s$s
  [ -f "$out/metrics.json" ] && { echo "skip $tag (done)"; continue; }
  mkdir -p "$out"
  cmd="cd /home/edonson/traj_match/tm && /tmp/tmv/bin/pip -q install fcd_torch eden-kernel 2>&1|tail -1; \
/tmp/tmv/bin/python -I train_tm.py --space compogrow --out $out --seed $s --bs 128 --steps $TMSTEPS \
 --workers 8 --max_minutes 440 --sample_n $SAMPLES --sample_steps $SSTEPS \
 --lib_json $LIB --grow_every 0 --max_size $MAXSIZE --temperature $TEMP --lib_capacity $CAPACITY \
&& cp $out/samples_${SAMPLES}_s${SSTEPS}.pkl $out/gen.pkl \
&& $EV --gen $out/gen.pkl --out $out/metrics.json \
&& $EV --gen $out/gen.pkl --ref iter --subset 50000 --out $out/metrics_iter.json"
  wait_for_slot
  /home/edonson/traj_match/scripts/sub.sh "$tag" "$NODE" "$cmd" >/dev/null 2>&1 \
    && echo "$(date -u +%FT%TZ) launched $tag" || echo "$(date -u +%FT%TZ) FAILED to launch $tag"
  sleep 20
done
echo "X7 all launched"
