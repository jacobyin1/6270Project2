#!/bin/bash
# Usage: sub_cpu.sh <tag> "<command>"   -- CPU-only variant of sub.sh for short correctness tests.
set -e
TAG=$1; CMD=$2
LG=/shared_data0/edonson/traj_match/logs; L=$LG/$TAG
NAME=edonson-tm-$(echo $TAG | tr _ - | tr A-Z a-z)
~/.kai/bin/kai submit --name $NAME --image vllm/vllm-openai:v0.29.0-cu129 --image-pull-policy IfNotPresent \
  --gpu 0 --cpu 8 --memory 32Gi --queue ${QUEUE:-jacobrg-preemptible} --mount-home \
  -v /shared_data0/edonson:/shared_data0/edonson --large-shm --ttl 1d \
  -e PIP_NO_CACHE_DIR=1 -e XDG_CACHE_HOME=/tmp/xdg -e PYTHONUNBUFFERED=1 -- \
  bash -c "(source /home/edonson/traj_match/scripts/podenv_cpu.sh && $CMD) > $L.log 2>&1; echo EXIT \$? >> $L.log"
echo "submitted $NAME (cpu only)"
