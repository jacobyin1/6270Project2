#!/bin/bash
# E5 (ablation 4, proposal §5.3): hold the action library FIXED and vary only how trajectories are drawn
# from it, i.e. the omega weighting of Eq. 16. The library comes from a completed E1 run, so every arm has
# exactly the same actions available and differs only in q_r(tau).
#
# The pre-registered contrast was "uniform-frontier vs Eq. 16 omega-weighted". The omega sweep
# (tm/omega_sweep.py, docs/baseline_decisions.md §6g) showed those are the two ends of one knob --
# omega = (count/max)^(1/T), with T=1 the frequency-weighted end and T -> inf the uniform end -- so this
# runs the interior too. T is the only thing that varies; `s`-style rescaling is deliberately not used,
# since §6g showed tempering reaches the same trajectory length while keeping every omega <= 1 and the whole
# library live, and 1/T is the exponent Eq. 16 actually has.
#
# Budget is identical to E1 and to the phase-1 baselines (3.5M molecules, 10,000 samples at 200 steps), so
# each arm's FCD drops straight into the main comparison table rather than living on its own scale.
set -u
R=/shared_data0/edonson/traj_match
KD=~/.kai/bin/kai
LIB=${LIB:-$R/runs/compogrow_freq_s0/final_library.json}
MOLS=${MOLS:-3500000}
TMSTEPS=$(( MOLS / 128 ))
SAMPLES=${SAMPLES:-10000}
SSTEPS=${SSTEPS:-200}
SEED=${SEED:-0}
MAXSIZE=${MAXSIZE:-4}
TEMPS=${TEMPS:-"1 2 3 5"}
EV="/tmp/tmv/bin/python -I /home/edonson/traj_match/eval/eval_mol.py --data $R/data/zinc"

export QUEUE=${QUEUE:-jacobrg-preemptible}
export GPUTYPE=${GPUTYPE:-a100}
NODE=${NODE:-any}
MAXGPU=${MAXGPU:-2}          # default 2 so E1's remaining runs keep the larger share of the slots

[ -f "$LIB" ] || { echo "no library at $LIB -- E5 needs a completed E1 run"; exit 1; }

# The uniform arm: same templates, every weight equal, so _w() returns 1 for every composite and the
# frontier draw is uniform over applicable actions. This is the pre-registered "uniform-frontier" baseline.
mkdir -p $R/runs/e5
UNIF=$R/runs/e5/lib_uniform.json
python3.12 -I - "$LIB" "$UNIF" <<'PY'
import json, sys
src, dst = sys.argv[1], sys.argv[2]
L = json.load(open(src))
keys = L["templates"] if isinstance(L, dict) else list(L)
json.dump({"templates": keys, "weights": {k: 1.0 for k in keys}}, open(dst, "w"))
print(f"wrote {dst}: {len(keys)} templates, all weights 1.0")
PY

running() { $KD pods 2>/dev/null | grep -c "^edonson-tm-e5-.*\(Running\|Pending\|ContainerCreating\)"; }
wait_for_slot() { while [ "$(running)" -ge "$MAXGPU" ]; do sleep 180; done; }

echo "E5: library $LIB ($(python3.12 -c "import json;print(len(json.load(open('$LIB'))['templates']))") templates)"
echo "    $MOLS molecules = $TMSTEPS steps at bs128; arms: T=$TEMPS plus uniform; seed $SEED"

launch() {
  local tag=$1 out=$2 lib=$3 temp=$4
  [ -f "$out/metrics.json" ] && { echo "skip $tag (done)"; return; }
  mkdir -p "$out"
  local cmd="cd /home/edonson/traj_match/tm && /tmp/tmv/bin/pip -q install fcd_torch eden-kernel 2>&1|tail -1; \
/tmp/tmv/bin/python -I train_tm.py --space compogrow --out $out --seed $SEED --bs 128 --steps $TMSTEPS \
 --workers 8 --max_minutes 400 --sample_n $SAMPLES --sample_steps $SSTEPS \
 --lib_json $lib --grow_every 0 --max_size $MAXSIZE --temperature $temp \
&& cp $out/samples_${SAMPLES}_s${SSTEPS}.pkl $out/gen.pkl \
&& $EV --gen $out/gen.pkl --out $out/metrics.json"
  wait_for_slot
  /home/edonson/traj_match/scripts/sub.sh "$tag" "$NODE" "$cmd" >/dev/null 2>&1 \
    && echo "$(date -u +%FT%TZ) launched $tag" || echo "$(date -u +%FT%TZ) FAILED to launch $tag"
  sleep 20
}

for t in $TEMPS; do
  launch "e5-t$t" "$R/runs/e5/t$t" "$LIB" "$t"
done
launch "e5-uniform" "$R/runs/e5/uniform" "$UNIF" 1
echo "E5 all launched"
