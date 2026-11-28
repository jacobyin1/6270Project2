#!/bin/bash
# E12 (the proxy seed-noise gate): how much of E2's 33-library quality spread is the library,
# and how much is the seed?
#
# WHY THIS EXISTS. Every one of E2's 33 scored libraries was trained at `--seed 0`
# (scripts/e2_llm.sh:55). The observed spread across those libraries is sd(FCD) = 1.582 on a mean of
# 11.586. That spread is the sum of two things that have never been separated:
#
#     var(observed across libraries) = var(library effect) + var(seed noise)
#
# Nothing in the project measures the second term. Until it is measured, the E2 ranking, the
# round-over-round trend in Section 6l, and the whole question of whether GRPO has a gradient to climb
# in the LLM-proposed space are all unresolved -- not because the effect is small, but because its
# error bar is unknown. This runs the *identical* scoring command at three further seeds on one library
# and estimates the second term directly.
#
# WHAT IS HELD FIXED. Everything except `--seed`. In particular `--temperature` is NOT passed, so T
# stays at train_tm.py's default of 1.0, exactly as in E2. Section 6s notes that T = 1 is the worst of the
# five settings measured in Section 6n and that E2's ranking is therefore defective -- but the purpose here
# is to measure the noise floor OF THE MEASUREMENT THAT PRODUCED THE 33 NUMBERS. Changing T would
# measure the noise floor of a different measurement and would not license any statement about E2.
# Re-scoring at T = 3 is a separate experiment (X2 in Section 6s) and is not authorized.
#
# WHICH LIBRARY. round1/lib0: 21 admitted templates of which 13 are supported, the most of any of the
# 33, so the trajectory construction is actually exercised rather than falling back to primitives. Its
# seed-0 result is FCD 10.3607, quality -13.6757, mid-ranked (9th of 33). A mid-ranked library is the
# right choice: an extreme one would confound seed noise with regression to the mean.
#
# PRE-REGISTERED DECISION RULE, written before any output exists. Let s = sd(FCD) over the four seeds
# {0, 1, 2, 3} for this library. The fraction of E2's across-library variance attributable to the
# library is  f = 1 - s^2 / 1.582^2 = 1 - s^2 / 2.503.
#
#     PASS   f >= 0.75   (s <= 0.79)  library signal is at least 3x the noise variance; the E2 ranking
#                                     carries real information, GRPO has a gradient in this space, and
#                                     X2/X3/X4 become worth running.
#     FAIL   f <= 0.25   (s >= 1.37)  the 33-library ranking is mostly seed noise. Then the GRPO
#                                     negative (D23) is confirmed from a third independent direction
#                                     and is independent of who designed the primitives, and Section 6l's
#                                     round-over-round trend must be withdrawn as well.
#     AMBIGUOUS otherwise -- report as such and do not round it to either verdict.
#
# n = 4 is a weak estimate of a variance and the rule is deliberately coarse for that reason; it
# distinguishes "mostly signal" from "mostly noise" and nothing finer. No intermediate claim will be made.
set -u
R=/shared_data0/edonson/traj_match
KD=~/.kai/bin/kai
LIB=${LIB:-$R/e2/round1/lib0.json}
SEEDS=${SEEDS:-"1 2 3"}
MOLS=${MOLS:-100000}            # identical to E2
TMSTEPS=$(( MOLS / 128 ))       # 781
N=${N:-2000}; SSTEPS=${SSTEPS:-200}
MAXSIZE=${MAXSIZE:-4}
SUBSET=50000
EV="/tmp/tmv/bin/python -I /home/edonson/traj_match/eval/eval_mol.py --data $R/data/zinc --ref iter --subset $SUBSET"

export QUEUE=${QUEUE:-jacobrg-preemptible}
export GPUTYPE=${GPUTYPE:-a100}
NODE=${NODE:-any}
MAXGPU=${MAXGPU:-3}

[ -f "$LIB" ] || { echo "library not found: $LIB"; exit 1; }
running() { $KD pods 2>/dev/null | grep -c "^edonson-tm-e12-.*\(Running\|Pending\|ContainerCreating\)"; }
wait_for_slot() { while [ "$(running)" -ge "$MAXGPU" ]; do sleep 120; done; }

echo "E12 seed-noise gate: lib=$LIB  steps=$TMSTEPS  seeds='$SEEDS'  T=1.0 (default, as in E2)"
for s in $SEEDS; do
  tag=e12-noise-s$s
  out=$R/runs/e12_noise/s$s          # NOT under runs/e2/, so e2_reward.py's round globs cannot see it
  [ -f "$out/metrics.json" ] && { echo "skip $tag (done)"; continue; }
  mkdir -p "$out"
  cmd="cd /home/edonson/traj_match/tm && /tmp/tmv/bin/pip -q install fcd_torch eden-kernel 2>&1|tail -1; \
/tmp/tmv/bin/python -I train_tm.py --space compogrow --out $out --seed $s --bs 128 --steps $TMSTEPS \
 --workers 8 --max_minutes 180 --sample_n $N --sample_steps $SSTEPS \
 --lib_json $LIB --grow_every 0 --max_size $MAXSIZE \
&& cp $out/samples_${N}_s${SSTEPS}.pkl $out/gen.pkl \
&& $EV --gen $out/gen.pkl --out $out/metrics.json --skip nspdk"
  wait_for_slot
  /home/edonson/traj_match/scripts/sub.sh "$tag" "$NODE" "$cmd" >/dev/null 2>&1 \
    && echo "$(date -u +%FT%TZ) launched $tag" || echo "$(date -u +%FT%TZ) FAILED to launch $tag"
  sleep 15
done
echo "E12 all launched"
