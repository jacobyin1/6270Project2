#!/bin/bash
# Traj_Match ZINC baseline matrix driver: 5 methods x 3 seeds, <= MAXGPU concurrent A5000 pods.
# Each pod does train -> sample 10k -> evaluate, all within one chunk (budget is sized to stay under 7.75 h).
# Resumable: a run whose metrics.json exists is skipped, so rerunning the driver continues where it stopped.
#
# Common budget (decision D5/D10): every method sees the same number of training molecules, MOLS.
set -u
R=/shared_data0/edonson/traj_match
LG=$R/logs; ST=$R/state; mkdir -p $LG $ST
KD=~/.kai/bin/kai
MOLS=${MOLS:-3500000}
SUBSET=50000; NTRAIN=47500
MAXGPU=${MAXGPU:-5}   # lab rule: leave >=4 A5000s free; raise to 6 when node1 frees up
SAMPLES=${SAMPLES:-10000}
SSTEPS=${SSTEPS:-200}
SEEDS=${SEEDS:-"0 1 2"}
METHODS=${METHODS:-"atomgrow bondedit fraggrow defog digress"}
EPOCHS=$(( (MOLS + NTRAIN - 1) / NTRAIN ))
TMSTEPS=$(( MOLS / 128 ))
EV="/tmp/tmv/bin/python -I /home/edonson/traj_match/eval/eval_mol.py --data $R/data/zinc"

running() { $KD pods 2>/dev/null | grep -c "^edonson-tm-r-.*Running\|^edonson-tm-r-.*Pending\|^edonson-tm-r-.*ContainerCreating"; }

# Lab etiquette (memory: shared-drive/GPU rules): leave >=FREE_KEEP A5000s free cluster-wide, and only start a new
# job when >=FREE_START are free. The cluster is shared, so capacity is checked before every launch, not just once.
FREE_KEEP=${FREE_KEEP:-4}; FREE_START=${FREE_START:-5}
free_a5000() { $KD gpus 2>/dev/null | awk '/A5000/ {s+=$NF} END {print s+0}'; }
wait_for_slot() {
  while :; do
    local f=$(free_a5000) r=$(running)
    [ "$r" -lt "$MAXGPU" ] && [ "$f" -ge "$FREE_START" ] && return 0
    sleep 180
  done
}

launch() { # launch <method> <seed>
  local m=$1 s=$2 tag=r-$1-s$2 out=$R/runs/$1_s$2
  local gen=$out/gen.pkl met=$out/metrics.json
  [ -f "$met" ] && { echo "skip $tag (done)"; return 0; }
  mkdir -p $out
  local cmd
  case $m in
    atomgrow|bondedit|fraggrow)
      cmd="cd /home/edonson/traj_match/tm && /tmp/tmv/bin/pip -q install fcd_torch eden-kernel 2>&1|tail -1; \
/tmp/tmv/bin/python -I train_tm.py --space $m --out $out --seed $s --bs 128 --steps $TMSTEPS \
 --workers 8 --max_minutes 400 --sample_n $SAMPLES --sample_steps $SSTEPS \
&& cp $out/samples_${SAMPLES}_s${SSTEPS}.pkl $gen \
&& $EV --gen $gen --out $met" ;;
    defog)
      # DeFoG's main.py does NOT call trainer.test() after fit (unlike DiGress): sampling is a separate
      # `general.test_only=<ckpt>` invocation, as its README describes. So: train (skipped if the checkpoint
      # already exists, which makes a re-run resumable), then sample from that checkpoint, then evaluate.
      ck=$out/checkpoints/$tag/last.ckpt
      cmd="cd /home/edonson/traj_match/DeFoG/src && /tmp/tmv/bin/pip -q install fcd_torch eden-kernel 2>&1|tail -1; \
export PYTHONPATH=/home/edonson/traj_match/DeFoG; \
if [ ! -f $ck ]; then /tmp/tmv/bin/python main.py +experiment=zinc dataset=zinc \
 dataset.datadir=$R/data/zinc/ dataset.train_subset=$SUBSET train.batch_size=128 train.n_epochs=$EPOCHS train.seed=$s \
 general.name=$tag general.wandb=disabled general.check_val_every_n_epochs=100000 general.samples_to_generate=0 \
 general.final_model_samples_to_generate=0 hydra.run.dir=$out || exit 1; fi; \
t0=\$(date +%s); /tmp/tmv/bin/python main.py +experiment=zinc dataset=zinc \
 dataset.datadir=$R/data/zinc/ dataset.train_subset=$SUBSET train.batch_size=128 train.seed=$s \
 general.name=$tag general.wandb=disabled general.test_only=$ck \
 general.final_model_samples_to_generate=$SAMPLES general.final_model_samples_to_save=0 \
 general.final_model_chains_to_save=0 sample.sample_steps=$SSTEPS hydra.run.dir=$out || exit 1; \
echo '{\"n\": '$SAMPLES', \"steps\": '$SSTEPS', \"seconds\": '\$((\$(date +%s)-t0))'}' > $out/latency_${SAMPLES}_s${SSTEPS}.json; \
cp $out/generated_samples_rank0.pkl $gen && $EV --gen $gen --out $met" ;;
    digress)
      # Same resumable shape as DeFoG: skip training when the checkpoint exists, then sample from it.
      # DiGress does call trainer.test() after fit, so a fresh run trains and samples in one go; the
      # test_only path is what lets an interrupted or slow-sampling run be finished without retraining.
      ck=$out/checkpoints/$tag/last.ckpt
      cmd="cd /home/edonson/traj_match/DiGress/src && /tmp/tmv/bin/pip -q install fcd_torch eden-kernel 2>&1|tail -1; \
export PYTHONPATH=/home/edonson/traj_match/DiGress; \
t0=\$(date +%s); \
if [ ! -f $ck ]; then /tmp/tmv/bin/python main.py +experiment=zinc dataset=zinc \
 dataset.datadir=$R/data/zinc/ dataset.train_subset=$SUBSET train.batch_size=64 train.n_epochs=$EPOCHS train.seed=$s \
 general.name=$tag general.wandb=disabled general.check_val_every_n_epochs=100000 general.samples_to_generate=0 \
 general.final_model_samples_to_generate=$SAMPLES general.final_model_samples_to_save=0 \
 general.final_model_chains_to_save=0 hydra.run.dir=$out || exit 1; \
else /tmp/tmv/bin/python main.py +experiment=zinc dataset=zinc \
 dataset.datadir=$R/data/zinc/ dataset.train_subset=$SUBSET train.batch_size=64 train.seed=$s \
 general.name=$tag general.wandb=disabled general.test_only=$ck \
 general.final_model_samples_to_generate=$SAMPLES general.final_model_samples_to_save=0 \
 general.final_model_chains_to_save=0 hydra.run.dir=$out || exit 1; fi; \
echo '{\"n\": '$SAMPLES', \"steps\": 200, \"seconds\": '\$((\$(date +%s)-t0))'}' > $out/latency_${SAMPLES}_s${SSTEPS}.json; \
cp $out/generated_samples_rank0.pkl $gen && $EV --gen $gen --out $met" ;;
  esac
  /home/edonson/traj_match/scripts/sub.sh $tag "$NODE" "$cmd" >/dev/null 2>&1 \
    && echo "$(date -u +%FT%TZ) launched $tag" || echo "$(date -u +%FT%TZ) FAILED to launch $tag"
}

echo "budget: $MOLS molecules = $EPOCHS epochs (defog/digress) = $TMSTEPS steps at bs128 (tm)"
for s in $SEEDS; do for m in $METHODS; do
  wait_for_slot
  NODE=${NODE:-node2.cl.upenn.edu}   # node1 is usually full; podenv.sh refuses the bad node2 D6 GPU (exit 97)
  launch $m $s
  sleep 20
done; done
echo "all launched"
