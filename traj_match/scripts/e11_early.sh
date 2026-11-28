#!/bin/bash
# E11 (D30): separate NONSTATIONARITY from EXPOSURE as the cause of online growth's damage.
#
# The problem (section 6j, section 6m): online CompoGrow is far worse than the same library held fixed
# (NSPDK 0.03438 vs 0.00201 at T=3, freq, seed 0 -- a 17x gap). Two readings were left tangled:
#   (a) EXPOSURE: freeze_frac=0.25 puts freeze_step at 20507 of 27343, so the model trains under its
#       evaluation vocabulary for only 6843 steps. It is simply undertrained on the actions it is scored on.
#   (b) NONSTATIONARITY: each library change shifts the training distribution, and that damage persists
#       however long training continues afterwards.
# Both predict "online is worse", so neither E1 nor E8 can tell them apart.
#
# Why this run separates them EXACTLY, not approximately. train_tm.py:330 seeds a dedicated growth RNG
# `random.Random(a.seed + 999)`, and line 348 passes `net=net if a.discovery == "freqdep" else None`.
# For --discovery freq, grow_library() therefore reads only (library state, graphs, that RNG): it does not
# see the network or the step counter. With the same seed, rule, grow_m and NUMBER of rounds, the whole
# sequence of libraries is bit-identical no matter WHEN the rounds fire. (This is why the run must be freq
# and not freqdep -- freqdep's miner does consult the net, so its library would be schedule-dependent and
# the comparison would be confounded.)
#
# So this arm holds constant: rule, seed, 10 growth rounds, grow_m=8, the identical intermediate and final
# libraries, and the total step budget. The ONLY thing that changes is when the growth happens:
#   E1/E8 freq s0 : grow at steps 2000,4000,...,20000; freeze_step 20507; exposure 6843 steps
#   E11 (this)    : grow at steps  250, 500,..., 2500; freeze_step  2734; exposure 24609 steps
#   e5/t3         : no growth, final library from step 0;                 exposure 27343 steps
# grow_every=250 with freeze_frac=0.9 gives freeze_step = int(27343*0.1) = 2734 and
# grow_at = range(250, 2735, 250) = 250..2500, which is exactly 10 rounds -- matching E1's 10.
#
# Reading the result: E11 near e5/t3 (~0.002) => the damage was EXPOSURE, and the fix is a schedule change,
# not an abandonment of online discovery. E11 near e8_t3_freq_s0 (~0.034) => the library shifts themselves
# do lasting damage and online growth is the wrong protocol regardless of schedule. Anything in between
# apportions the two.
#
# T = 3 (not E1's T = 1) because the contrast is far wider there -- 17x between online and fixed versus
# 5.8x at T=1 -- so E11's landing point is resolved much better. A T=1 twin is a cheap follow-up if the
# result lands mid-range.
set -u
R=/shared_data0/edonson/traj_match
KD=~/.kai/bin/kai
MOLS=${MOLS:-3500000}
TMSTEPS=$(( MOLS / 128 ))
SAMPLES=${SAMPLES:-10000}
SSTEPS=${SSTEPS:-200}
SEED=${SEED:-0}
RULE=${RULE:-freq}
CAPACITY=${CAPACITY:-256}
MAXSIZE=${MAXSIZE:-4}
GROW_EVERY=${GROW_EVERY:-250}
GROW_M=${GROW_M:-8}
FREEZE=${FREEZE:-0.9}
TEMP=${TEMP:-3}
EV="/tmp/tmv/bin/python -I /home/edonson/traj_match/eval/eval_mol.py --data $R/data/zinc"

export QUEUE=${QUEUE:-jacobrg-preemptible}
export GPUTYPE=${GPUTYPE:-a100}
NODE=${NODE:-any}
MAXGPU=${MAXGPU:-1}

[ "$RULE" = freq ] || echo "WARNING: rule '$RULE' is not freq; the identical-library argument above only \
holds for freq (and random), since freqdep's miner consults the network."

running() { $KD pods 2>/dev/null | grep -c "^edonson-tm-e11-.*\(Running\|Pending\|ContainerCreating\)"; }
wait_for_slot() { while [ "$(running)" -ge "$MAXGPU" ]; do sleep 180; done; }

ROUNDS=$(( (TMSTEPS * 10 / 100) / GROW_EVERY ))
echo "E11: $MOLS molecules = $TMSTEPS steps at bs128; rule=$RULE seed=$SEED TEMPERATURE=$TEMP"
echo "     grow_every=$GROW_EVERY freeze_frac=$FREEZE => freeze_step ~$(( TMSTEPS * 10 / 100 )), ~$ROUNDS rounds, \
exposure ~$(( TMSTEPS - TMSTEPS * 10 / 100 )) steps (E1/E8 schedule gives 6843)"

tag=e11-early-$RULE-s$SEED
out=$R/runs/e11_early_${RULE}_s$SEED
if [ -f "$out/metrics.json" ]; then
  echo "skip $tag (done)"
else
  mkdir -p "$out"
  cmd="cd /home/edonson/traj_match/tm && /tmp/tmv/bin/pip -q install fcd_torch eden-kernel 2>&1|tail -1; \
/tmp/tmv/bin/python -I train_tm.py --space compogrow --out $out --seed $SEED --bs 128 --steps $TMSTEPS \
 --workers 8 --max_minutes 400 --sample_n $SAMPLES --sample_steps $SSTEPS \
 --discovery $RULE --lib_capacity $CAPACITY --max_size $MAXSIZE --temperature $TEMP \
 --grow_every $GROW_EVERY --grow_m $GROW_M --freeze_frac $FREEZE \
&& cp $out/samples_${SAMPLES}_s${SSTEPS}.pkl $out/gen.pkl \
&& $EV --gen $out/gen.pkl --out $out/metrics.json"
  wait_for_slot
  /home/edonson/traj_match/scripts/sub.sh "$tag" "$NODE" "$cmd" >/dev/null 2>&1 \
    && echo "$(date -u +%FT%TZ) launched $tag" || echo "$(date -u +%FT%TZ) FAILED to launch $tag"
fi
echo "E11 launched"
