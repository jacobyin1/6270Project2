#!/bin/bash
# Usage: sub.sh <tag> <node|any> "<command run inside pod after podenv>"
# Logs to /shared_data0/edonson/traj_match/logs/<tag>.{log,start,end,gpu.csv}
set -e
TAG=$1; NODE=$2; CMD=$3
LG=/shared_data0/edonson/traj_match/logs; L=$LG/$TAG
NAME=edonson-tm-$(echo $TAG | tr _ - | tr A-Z a-z)
NODEARG=""; [ "$NODE" != any ] && NODEARG="--node $NODE"
~/.kai/bin/kai submit --name $NAME --image vllm/vllm-openai:v0.29.0-cu129 --image-pull-policy IfNotPresent --gpu 1 \
  --queue ${QUEUE:-jacobrg-a5000-priority} --gpu-type ${GPUTYPE:-a5000} $NODEARG --mount-home -v /shared_data0/edonson:/shared_data0/edonson --large-shm --ttl 3d \
  -e PIP_NO_CACHE_DIR=1 -e TRITON_CACHE_DIR=/tmp/triton -e XDG_CACHE_HOME=/tmp/xdg -e WANDB_MODE=disabled -e PYTHONUNBUFFERED=1 -- \
  bash -c "date -u +%s >> $L.start; A=\$(wc -l < $L.start); nvidia-smi --query-gpu=timestamp,index,power.draw,utilization.gpu,memory.used --format=csv -l 5 > ${L}_gpu_a\$A.csv 2>/dev/null & SP=\$!; (source /home/edonson/traj_match/scripts/podenv.sh && cd /home/edonson/traj_match/DeFoG/src && $CMD) >> $L.log 2>&1; e=\$?; kill \$SP; echo EXIT \$e >> $L.log; date -u +%s >> $L.end"
echo "submitted $NAME"
