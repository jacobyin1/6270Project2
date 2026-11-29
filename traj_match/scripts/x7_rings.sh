#!/bin/bash
# X7b: FragGrow's ring systems spliced into CompoGrow's fixed library, WITH ring-contracted decomposition.
#
# History of this script, because the design changed twice on measured evidence and the write-up needs it:
#   v1 put 111 cyclic templates in the library and left the decomposer alone. Pre-flight measured them firing
#      in 0.6% of actions. D33 raised their omega to parity; that bought 0.75%. The ceiling probe then set
#      every ring to omega = 1, the hard maximum, and reached only 1.22% (6x).
#   v2 (this) therefore changes the decomposition instead of the weights, per 6x: CompoGrow builds a BFS tree
#      over atoms and offers a ring as one competing explanation, while FragGrow contracts ring systems into
#      super-nodes so a ring is the only explanation of its atoms. tm/ring_contract.py gives CompoGrow that
#      property. Validated at 10.39% of actions as rings (from 0.76%), act/mol 17.22 -> 12.80 toward
#      FragGrow's 9.9, and 0/600 round-trip failures on both decomposers.
#
# WHAT DIFFERS FROM THE CONTROL, stated honestly: four things, not one -- the 111 ring templates, the
# contracted decomposition, max_size 6, and MAX_CAND 4096. The first two are the treatment; the last two are
# required to make the first two expressible (6x: at max_size 4 a ring cannot be a template at all, and at
# cap 64 the enumeration displaces small matching sets and costs 93x more). So this run CANNOT attribute a
# result to the ring templates alone.
#
# SEQUENTIAL DESIGN, pre-registered. This 3-seed group answers "does the union beat its parents", which is
# the question worth 14 GPU-h, against two already-measured arms:
#      CompoGrow fixed T=3 freq   FCD 2.2692 +- 0.0972   NSPDK 0.0020368 +- 0.0001233   (6r, n=3)
#      FragGrow                   FCD 2.509  +- 0.079    NSPDK 0.00245   +- 0.00023     (6r, n=3)
# Per metric M in {FCD, NSPDK}, both lower-is-better: d = mean_control - mean_X7b, s = pooled within-group
# sd (df 4).  WIN d >= 2s;  NULL |d| < 2s;  LOSS d <= -2s.  Reported against BOTH parents; a split across
# metrics is reported as a split and not resolved by choosing the favourable metric.
# The attribution arm -- mined library only, contracted decomposition, same max_size and cap, which would
# isolate the ring templates from the contraction -- is a further 14 GPU-h and is run ONLY if this group is
# a WIN or an interesting NULL. Spending it up front would be spending it on an outcome we cannot predict.
#
# VOID unless traj_stats.json shows the ring regime holding in training (size-5/6 template usage; the mined
# library holds only sizes 2-4, so any such usage is a ring).
#
# Honest prior, recorded in advance and unchanged from v1: NULL. FragGrow alone reaches 2.509 and CompoGrow
# alone 2.269; the union may simply dilute the frequency prior across a larger head. What changed is that a
# null is now interpretable, because the new actions are actually used.
set -u
R=/shared_data0/edonson/traj_match
KD=~/.kai/bin/kai
MOLS=${MOLS:-3500000}
TMSTEPS=$(( MOLS / 128 ))
SAMPLES=${SAMPLES:-10000}
SSTEPS=${SSTEPS:-200}
SEEDS=${SEEDS:-"0 1 2"}
MAXSIZE=${MAXSIZE:-6}
TEMP=${TEMP:-3}
CAPACITY=${CAPACITY:-256}
export TM_MAX_CAND=${TM_MAX_CAND:-4096}
EV="/tmp/tmv/bin/python -I /home/edonson/traj_match/eval/eval_mol.py --data $R/data/zinc"
export QUEUE=${QUEUE:-jacobrg-preemptible}
export GPUTYPE=${GPUTYPE:-a100}
NODE=${NODE:-any}
MAXGPU=${MAXGPU:-3}

running() { $KD pods 2>/dev/null | grep -c "^edonson-tm-x7-r-.*\(Running\|Pending\|ContainerCreating\)"; }
wait_for_slot() { while [ "$(running)" -ge "$MAXGPU" ]; do sleep 180; done; }

# Refuse to launch on an unvalidated decomposer. A decomposer that silently produces wrong trajectories
# would train on corrupted targets and look like a negative result 14 GPU-h later.
V=$R/x7/ring_validate.json
if [ ! -f "$V" ]; then echo "ABORT: $V missing -- run tm/ring_validate.py first"; exit 1; fi
python3 -c "
import json,sys
v=json.load(open('$V'))
c=v['contracted']; o=v['original']
if o['round_trip_failures'] or c['round_trip_failures']:
    sys.exit('ABORT: round-trip failures (original %d, contracted %d) -- trajectories are not exact'
             % (o['round_trip_failures'], c['round_trip_failures']))
if c['ring_action_share'] <= 0.05:
    sys.exit('ABORT: ring share %.3f%% -- contraction did not take effect' % (100*c['ring_action_share']))
print('validated: round-trip 0 failures, rings %.2f%% of actions, act/mol %.2f, %d/%d templates used'
      % (100*c['ring_action_share'], c['actions_per_mol'], c['distinct_ring_templates_used'], c['n_ring_templates']))
" || exit 1

echo "X7b: $TMSTEPS steps at bs128; seeds='$SEEDS'; max_size=$MAXSIZE T=$TEMP MAX_CAND=$TM_MAX_CAND"
for s in $SEEDS; do
  LIB=$R/x7/lib_rings_s$s.json
  [ -f "$LIB" ] || { echo "skip seed $s: $LIB missing"; continue; }
  tag=x7-r-s$s
  out=$R/runs/x7_rings_s$s
  [ -f "$out/metrics.json" ] && { echo "skip $tag (done)"; continue; }
  mkdir -p "$out"
  cmd="cd /home/edonson/traj_match/tm && /tmp/tmv/bin/pip -q install fcd_torch eden-kernel 2>&1|tail -1; \
TM_MAX_CAND=$TM_MAX_CAND /tmp/tmv/bin/python -I train_ring.py --space compogrow --out $out --seed $s \
 --bs 128 --steps $TMSTEPS --workers 8 --max_minutes 440 --sample_n $SAMPLES --sample_steps $SSTEPS \
 --check_masks 200 \
 --lib_json $LIB --grow_every 0 --max_size $MAXSIZE --temperature $TEMP --lib_capacity $CAPACITY \
&& cp $out/samples_${SAMPLES}_s${SSTEPS}.pkl $out/gen.pkl \
&& $EV --gen $out/gen.pkl --out $out/metrics.json \
&& $EV --gen $out/gen.pkl --ref iter --subset 50000 --out $out/metrics_iter.json"
  wait_for_slot
  /home/edonson/traj_match/scripts/sub.sh "$tag" "$NODE" "$cmd" >/dev/null 2>&1 \
    && echo "$(date -u +%FT%TZ) launched $tag" || echo "$(date -u +%FT%TZ) FAILED to launch $tag"
  sleep 20
done
echo "X7b all launched"
