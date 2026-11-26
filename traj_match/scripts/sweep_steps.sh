#!/bin/bash
# Quality vs sampling-compute curve (proposal sec 6.3): re-sample a finished seed-0 checkpoint at several step counts.
# Every step is one network evaluation per method, so step count == NFE and the curves are directly comparable.
# DiGress is excluded: its sampling length is fixed by diffusion_steps, which is a training-time setting.
#
# Usage: STEPS="25 50 100 200 400" ./sweep_steps.sh [method ...]
set -u
R=/shared_data0/edonson/traj_match
STEPS=${STEPS:-"25 50 100 200 400"}
N=${N:-2000}          # fewer samples than the main table: curves need trend, not 4-digit precision
METHODS=${*:-"atomgrow fraggrow bondedit defog"}
EV="/tmp/tmv/bin/python -I /home/edonson/traj_match/eval/eval_mol.py --data $R/data/zinc"
KD=~/.kai/bin/kai
MAXGPU=${MAXGPU:-4}; FREE_START=${FREE_START:-5}
running() { $KD pods 2>/dev/null | grep -c "^edonson-tm-sw-.*Running\|^edonson-tm-sw-.*Pending\|^edonson-tm-sw-.*ContainerCreating"; }
free_a5000() { $KD gpus 2>/dev/null | awk '/A5000/ {s+=$NF} END {print s+0}'; }
wait_for_slot() { while :; do [ "$(running)" -lt "$MAXGPU" ] && [ "$(free_a5000)" -ge "$FREE_START" ] && return 0; sleep 180; done; }

for m in $METHODS; do
  ck=$R/runs/${m}_s0
  for st in $STEPS; do
    out=$R/runs/sweep_${m}_st${st}
    [ -f "$out/metrics.json" ] && { echo "skip $m $st"; continue; }
    mkdir -p $out
    case $m in
      defog)
        best=$(ls -t $ck/checkpoints/*/last*.ckpt 2>/dev/null | head -1)
        [ -z "$best" ] && { echo "no checkpoint for $m"; continue; }
        cmd="cd /home/edonson/traj_match/DeFoG/src && /tmp/tmv/bin/pip -q install fcd_torch eden-kernel 2>&1|tail -1; \
PYTHONPATH=/home/edonson/traj_match/DeFoG /tmp/tmv/bin/python main.py +experiment=zinc dataset=zinc \
 dataset.datadir=$R/data/zinc/ dataset.train_subset=50000 general.test_only=$best general.name=sw-$m-$st \
 general.wandb=disabled general.final_model_samples_to_generate=$N general.final_model_samples_to_save=0 \
 general.final_model_chains_to_save=0 sample.sample_steps=$st hydra.run.dir=$out \
&& $EV --gen $out/generated_samples_rank0.pkl --out $out/metrics.json --skip nspdk" 
        cmd="t0=\$(date +%s); $cmd; rc=\$?; echo '{\"n\": '$N', \"steps\": '$st', \"seconds\": '\$((\$(date +%s)-t0))'}' > $out/latency_${N}_s${st}.json; exit \$rc" ;;
      *)
        cmd="cd /home/edonson/traj_match/tm && /tmp/tmv/bin/pip -q install fcd_torch eden-kernel 2>&1|tail -1; \
/tmp/tmv/bin/python -I train_tm.py --space $m --out $ck --sample_only --sample_n $N --sample_steps $st \
&& cp $ck/samples_${N}_s${st}.pkl $out/gen.pkl \
&& cp $ck/latency_${N}_s${st}.json $out/ \
&& $EV --gen $out/gen.pkl --out $out/metrics.json --skip nspdk" ;;
    esac
    wait_for_slot
    /home/edonson/traj_match/scripts/sub.sh sw-$m-$st "${NODE:-node2.cl.upenn.edu}" "$cmd" >/dev/null 2>&1 \
      && echo "launched sweep $m steps=$st" || echo "FAILED sweep $m $st"
    sleep 15
  done
done
