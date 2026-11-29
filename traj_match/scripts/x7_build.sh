#!/bin/bash
# X7 step 1 of 2: build the spliced library and run the two pre-flight checks. One short pod, no training.
#
# This runs before the training launcher on purpose. Both failure modes it checks for are silent: a
# non-canonical template key never matches and would produce a dead action that looks like a null result
# after 14 GPU-h, and a max_size cap that changes the decomposition on its own would invalidate the existing
# fixed-T=3-freq runs as a control. Neither is detectable from the training metrics afterwards.
set -u
R=/shared_data0/edonson/traj_match
export QUEUE=${QUEUE:-jacobrg-preemptible}
export GPUTYPE=${GPUTYPE:-a100}
mkdir -p $R/x7
SEEDS=${SEEDS:-"0 1 2"}
# One library per seed, spliced into that seed's own mined library, so X7 pairs seed-for-seed with the
# existing fixed-T=3-freq control (e5/t3, e10_fix_freq_s1, e10_fix_freq_s2) and the ring templates are the
# only difference between the two groups.
b=""
for s in $SEEDS; do
  b="$b && /tmp/tmv/bin/python -I build_ring_lib.py \
 --freq_lib $R/runs/compogrow_freq_s$s/final_library.json \
 --out $R/x7/lib_rings_s$s.json --report $R/x7/build_report_s$s.json"
done
cmd="cd /home/edonson/traj_match/tm ${b} \
&& /tmp/tmv/bin/python -I x7_preflight.py --x7_lib $R/x7/lib_rings_s0.json --report $R/x7/preflight.json"
/home/edonson/traj_match/scripts/sub.sh ${TAG:-x7-build} any "$cmd" && echo "$(date -u +%FT%TZ) launched ${TAG:-x7-build}"
echo "watch: tail -f $R/logs/${TAG:-x7-build}.log"
