#!/bin/bash
# E4 (registry row: "Quality-compute curves on learned libraries (NFE 25-800) + discovery-cost accounting",
# proposal section 6.3 / ablation 5). The last committed experiment still unrun.
#
# What it measures: quality as a function of sampling compute. Trajectory Matching's claim is that a
# structured action space reaches a given quality in fewer network evaluations, so the deliverable is a
# curve per action space, not a single number. NFE here is --sample_steps.
#
# No retraining. Every arm already has ckpt.pt, so this is `--sample_only` at six NFE values.
# The baselines (atomgrow_s0, bondedit_s0, fraggrow_s0) ALREADY have samples_2000_s{25,50,100,200,400,800}
# from scripts/sweep_steps.sh; what they lack is per-NFE metrics. So each arm below does only the missing
# half: sample if the pkl is absent, then evaluate if the metrics are absent.
#
# STRICTLY ADDITIVE. `--traj_stats 0` is mandatory and not optional: with traj_stats > 0, train_tm.py:403
# rewrites final_library.json and :405 rewrites traj_stats.json in the run directory. Passing 0 skips that
# whole block, so the only new files are samples_2000_s<N>.pkl, latency_2000_s<N>.json and
# metrics_2000_s<N>.json. The existing samples_10000_s200.pkl, gen.pkl and metrics.json are never touched
# -- sample_n=2000 keeps every filename disjoint from the 10000-sample headline run.
#
# Sample count is 2000, not 10000, so one pod covers all six NFE values inside the 8 h job limit:
# (25+50+100+200+400+800)/200 * 2243 s * 0.2 = ~57 min of sampling. FCD at n=2000 is noisier in absolute
# terms than the headline n=10000 figure, but every arm on the curve shares the n, so the COMPARISON is
# sound. Curve FCDs are therefore not interchangeable with table FCDs, and eval/e4_curves.py labels them.
#
# Reference split is `test`: E4 reports a curve for an already-selected configuration, it does not select
# anything, so proposal section 4.3's "search on the iteration set" rule (D29) does not bind here.
set -u
R=/shared_data0/edonson/traj_match
KD=~/.kai/bin/kai
NFES=${NFES:-"25 50 100 200 400 800"}
SAMPLES=${SAMPLES:-2000}
REF=${REF:-test}
EVPY=/home/edonson/traj_match/eval/eval_mol.py

export QUEUE=${QUEUE:-jacobrg-preemptible}
export GPUTYPE=${GPUTYPE:-a100}
NODE=${NODE:-any}
MAXGPU=${MAXGPU:-2}

running() { $KD pods 2>/dev/null | grep -c "^edonson-tm-e4-.*\(Running\|Pending\|ContainerCreating\)"; }
wait_for_slot() { while [ "$(running)" -ge "$MAXGPU" ]; do sleep 180; done; }

# arm | run dir | space args for --sample_only (library must match the checkpoint's action head)
ARMS=${ARMS:-"t3freq rndfix onlinefreq fraggrow atomgrow bondedit"}
argsfor() {
  case $1 in
    t3freq)     echo "e5/t3|--space compogrow --lib_json $R/runs/compogrow_freq_s0/final_library.json --grow_every 0 --max_size 4 --temperature 3" ;;
    rndfix)     echo "e9_fix_random_s0|--space compogrow --lib_json $R/runs/compogrow_random_s0/final_library.json --grow_every 0 --max_size 4 --temperature 3" ;;
    # The online arm's library is whatever growth ended on, so it loads its OWN final_library.json and
    # samples with growth off. That reproduces the vocabulary the checkpoint was last trained under.
    onlinefreq) echo "e8_t3_freq_s0|--space compogrow --lib_json $R/runs/e8_t3_freq_s0/final_library.json --grow_every 0 --max_size 4 --temperature 3" ;;
    fraggrow)   echo "fraggrow_s0|--space fraggrow" ;;
    atomgrow)   echo "atomgrow_s0|--space atomgrow" ;;
    bondedit)   echo "bondedit_s0|--space bondedit" ;;
    *) echo "" ;;
  esac
}

echo "E4: NFE='$NFES' at n=$SAMPLES samples, ref=$REF; arms='$ARMS'"
for arm in $ARMS; do
  spec=$(argsfor "$arm"); [ -n "$spec" ] || { echo "SKIP $arm: unknown arm"; continue; }
  dir=${spec%%|*}; sargs=${spec#*|}
  out=$R/runs/$dir
  [ -f "$out/ckpt.pt" ] || { echo "SKIP $arm: no checkpoint at $out/ckpt.pt"; continue; }

  need_s=""; need_e=""
  for n in $NFES; do
    [ -f "$out/samples_${SAMPLES}_s${n}.pkl" ]  || need_s="$need_s $n"
    [ -f "$out/metrics_${SAMPLES}_s${n}.json" ] || need_e="$need_e $n"
  done
  [ -z "$need_s$need_e" ] && { echo "skip $arm (curve complete)"; continue; }

  body=""
  for n in $need_s; do
    body="$body /tmp/tmv/bin/python -I train_tm.py $sargs --out $out --seed 0 --sample_only \
 --sample_n $SAMPLES --sample_steps $n --traj_stats 0; "
  done
  for n in $need_e; do
    body="$body /tmp/tmv/bin/python -I $EVPY --data $R/data/zinc --ref $REF \
 --gen $out/samples_${SAMPLES}_s${n}.pkl --out $out/metrics_${SAMPLES}_s${n}.json; "
  done

  cmd="cd /home/edonson/traj_match/tm && /tmp/tmv/bin/pip -q install fcd_torch eden-kernel 2>&1|tail -1; $body echo E4_ARM_DONE"
  wait_for_slot
  /home/edonson/traj_match/scripts/sub.sh "e4-nfe-$arm" "$NODE" "$cmd" >/dev/null 2>&1 \
    && echo "$(date -u +%FT%TZ) launched e4-nfe-$arm (sample:$need_s | eval:$need_e)" \
    || echo "$(date -u +%FT%TZ) FAILED to launch e4-nfe-$arm"
  sleep 20
done
echo "E4 all launched"
