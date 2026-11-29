#!/bin/bash
# Usage: sub_text.sh <tag> <gpu 0|1> "<command run in text/ after podenv_text>"
# Additive sibling of scripts/sub.sh. Differences: always the PREEMPTIBLE queue (standing rule; sub.sh defaults to
# the a5000 priority queue), A100 by default, CPU-only when gpu=0, cwd = text/. Logs: logs/text_<tag>.log
set -e
TAG=$1; G=$2; CMD=$3
LG=/shared_data0/edonson/traj_match/logs; L=$LG/text_$TAG
NAME=edonson-tm-tx-$(echo $TAG | tr _ - | tr A-Z a-z)
if [ "$G" = 0 ]; then RES="--gpu 0 --cpu ${CPU:-16} --memory ${MEM:-96Gi}"; else RES="--gpu 1 --gpu-type ${GPUTYPE:-a100} --cpu ${CPU:-12} --memory ${MEM:-96Gi}"; fi
[ -n "$NODE" ] && RES="$RES --node $NODE"   # pin A5000 jobs to node1 (node2 bus-D6 is bad)
~/.kai/bin/kai submit --name $NAME --image vllm/vllm-openai:v0.29.0-cu129 --image-pull-policy IfNotPresent $RES \
  --queue jacobrg-preemptible --mount-home -v /shared_data0/edonson:/shared_data0/edonson --large-shm --ttl 3d \
  -e PIP_NO_CACHE_DIR=1 -e TRITON_CACHE_DIR=/tmp/triton -e XDG_CACHE_HOME=/tmp/xdg -e PYTHONUNBUFFERED=1 -e HF_HUB_OFFLINE=1 -- \
  bash -c "date -u +%s >> $L.start; (source /home/edonson/traj_match/text/podenv_text.sh && cd /home/edonson/traj_match/text && $CMD) >> $L.log 2>&1; echo EXIT \$? >> $L.log; date -u +%s >> $L.end"
echo "submitted $NAME"
