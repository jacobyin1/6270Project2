#!/bin/bash
# E13 (X6): at what training budget does the library-ranking reward become usable?
#
# WHY. E12 (Section 6t) showed the 781-step proxy cannot rank libraries: re-scoring ONE library at four
# seeds gave sd 2.92 FCD, larger than the sd 1.58 observed across all 33 scored libraries. That kills the
# reward as specified but leaves the useful question unanswered -- "the proxy is blind" is a much weaker
# sentence for the write-up than "the proxy is blind below N steps". This measures the next budget up.
#
# WHAT E12 COULD NOT MEASURE, AND THIS CAN. E12 used one library, so it measured noise but not
# discrimination. Low noise is necessary and not sufficient: an instrument can be perfectly reproducible
# and still useless if it assigns every library the same score. So this runs TWO libraries at three seeds
# each, which yields the signal-to-noise ratio of the 3000-step instrument *directly*, instead of comparing
# its noise against E2's across-library spread -- a spread E12 showed to be noise-contaminated and
# therefore not a legitimate denominator.
#
#   LIB_A = e2/round1/lib0   13 templates, the richest of the 33 (21 admitted, 13 supported)
#   LIB_B = e2/round2/lib1    1 template   (4 admitted, 1 supported) -- trajectories fall back to
#                             primitives almost everywhere, so this is close to the AtomGrow baseline
#
# A 13x vocabulary-size difference is the largest structural contrast available inside E2 and is the right
# positive control: an instrument that cannot separate these two cannot separate anything the search would
# ever propose. Worth noting that LIB_B scored the BEST FCD of all 33 libraries at 781 steps (9.3807),
# which on its own is a hint that the E2 ranking was noise.
#
# THE EMA CORRECTION, AND WHY IT IS NOT CHEATING. train_tm.py:408 reads
#     model = ema.module if step >= 1000 else net
# so 781 steps samples raw weights but 3000 steps samples the EMA. With the default --ema 0.9999 an EMA at
# 3000 steps still retains 0.9999^3000 = 74.1% of its random initialisation, so a naive 3000-step run would
# measure a half-initialised model and would report "3000 steps is worse than 781" as an artifact of
# crossing that threshold rather than a fact about training length. The full-length runs retain
# 0.9999^27343 = 6.5%. Setting --ema 0.999 gives 0.999^3000 = 5.0%, which makes this proxy the correctly
# *scaled* analogue of the full runs rather than a differently-broken one. Both the E12 measurement (raw
# weights) and this one (warm EMA) therefore sample a model that is not initialisation-contaminated, which
# is what makes the two budgets comparable at all.
#
# PRE-REGISTERED DECISION RULE, written before any output exists. Let s = pooled within-library sd of FCD
# over the three seeds, and d = |mean_A - mean_B| the between-library separation.
#
#     PASS       d >= 2*s    the 3000-step instrument resolves a 13x vocabulary difference. A proxy-scored
#                            search becomes defensible at this budget, and X5 (relaxing max_size, the
#                            experiment the LLM-primitive hypothesis actually needs) can be scored here.
#     FAIL       d <= 1*s    still blind. Then no proxy-scored action-space search is defensible at any
#                            budget we can afford, and Idea 1's negative is budget-independent.
#     AMBIGUOUS  otherwise -- reported as such, not rounded.
#
# Also reported, as context rather than as part of the rule: pooled s against E12's 2.92 at 781 steps, and
# whether mean FCD improved at all, since 3.84x the training should help and if it does not something else
# is wrong. n = 3 per library is a weak variance estimate; the rule is coarse on purpose.
set -u
R=/shared_data0/edonson/traj_match
KD=~/.kai/bin/kai
STEPS=${STEPS:-3000}
EMA=${EMA:-0.999}
SEEDS=${SEEDS:-"1 2 3"}
N=${N:-2000}; SSTEPS=${SSTEPS:-200}
MAXSIZE=${MAXSIZE:-4}
SUBSET=50000
EV="/tmp/tmv/bin/python -I /home/edonson/traj_match/eval/eval_mol.py --data $R/data/zinc --ref iter --subset $SUBSET"

export QUEUE=${QUEUE:-jacobrg-preemptible}
export GPUTYPE=${GPUTYPE:-a100}
NODE=${NODE:-any}
MAXGPU=${MAXGPU:-3}

libpath() { case $1 in A) echo "$R/e2/round1/lib0.json";; B) echo "$R/e2/round2/lib1.json";; esac; }

running() { $KD pods 2>/dev/null | grep -c "^edonson-tm-e13-.*\(Running\|Pending\|ContainerCreating\)"; }
wait_for_slot() { while [ "$(running)" -ge "$MAXGPU" ]; do sleep 120; done; }

echo "E13: steps=$STEPS ema=$EMA seeds='$SEEDS' libs=A(13 tmpl) B(1 tmpl)  T=1.0 (default, as in E2)"
for L in A B; do
  LIB=$(libpath $L)
  [ -f "$LIB" ] || { echo "missing library $LIB"; exit 1; }
  for s in $SEEDS; do
    tag=e13-3k-$(echo $L | tr A-Z a-z)-s$s
    out=$R/runs/e13_noise3k/${L}_s$s
    [ -f "$out/metrics.json" ] && { echo "skip $tag (done)"; continue; }
    mkdir -p "$out"
    cmd="cd /home/edonson/traj_match/tm && /tmp/tmv/bin/pip -q install fcd_torch eden-kernel 2>&1|tail -1; \
/tmp/tmv/bin/python -I train_tm.py --space compogrow --out $out --seed $s --bs 128 --steps $STEPS \
 --ema $EMA --workers 8 --max_minutes 180 --sample_n $N --sample_steps $SSTEPS \
 --lib_json $LIB --grow_every 0 --max_size $MAXSIZE \
&& cp $out/samples_${N}_s${SSTEPS}.pkl $out/gen.pkl \
&& $EV --gen $out/gen.pkl --out $out/metrics.json --skip nspdk"
    wait_for_slot
    /home/edonson/traj_match/scripts/sub.sh "$tag" "$NODE" "$cmd" >/dev/null 2>&1 \
      && echo "$(date -u +%FT%TZ) launched $tag" || echo "$(date -u +%FT%TZ) FAILED to launch $tag"
    sleep 15
  done
done
echo "E13 all launched"
