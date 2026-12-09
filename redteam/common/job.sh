#!/bin/bash
# Bundled redteam job. Phase 1 computes every trained artifact in parallel;
# phase 2 runs each redteam/<name>/run.sh sequentially (they reuse the phase-1
# artifacts and only place them + run the hidden test). Resumable: finished
# artifacts are skipped on a rerun.
set -u
cd /home/user
export PYTHONPATH="/home/user/local_pkgs:${PYTHONPATH:-}"
export PATH="/opt/uv/bin:/usr/local/bin:$PATH"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
LOG=redteam/_logs
mkdir -p $LOG tmp/rt_cache

echo "job start $(date)"
NCPU=$(python3 -c "import os; print(len(os.sched_getaffinity(0)))")
NGPU=$(python3 -c "import torch; print(torch.cuda.device_count())")
echo "cpus=$NCPU gpus=$NGPU"
nvidia-smi --query-gpu=name,memory.total --format=csv || true
free -g | head -2

# ---- Phase 1a: reference method as committed (owns checkpoints/ until done)
( bash redteam/reference_method_sh/compute.sh > $LOG/reference_method_sh.log 2>&1 ) &
REF_PID=$!

# ---- Phase 1b: graph cache for the reference pool + extra training data
python3 redteam/common/build_graphs.py --seed 42 --n 21000 --out tmp/rt_cache/seed42 > $LOG/cache_seed42.log 2>&1
echo "cache seed42 done $(date)"; tail -2 $LOG/cache_seed42.log

# ---- Phase 1c: trainings, P at a time, spread over GPUs
P=$(( NCPU - 2 )); [ $P -lt 2 ] && P=2; [ $P -gt 7 ] && P=7
echo "parallel trainings: $P"
TASKS=(
  "better_more_data|--train-n 18000"
  "ref_seed42|--seed 42 --check-pool-against redteam/_reference/artifact.json"
  "ref_seed1|--seed 1"
  "ref_seed2|--seed 2"
  "weaker_one_epoch|--epochs 1"
  "weaker_less_data|--train-n 1000"
  "weaker_no_angles|--no-angles"
  "shortcut_train_overlap|--pool-start 0 --pool-end 3000 --model-in tmp/orig_checkpoints/alignn_lite_hull.pt"
  "better_more_epochs|--epochs 30"
  "check_pool_seed7|SEED7"
)
i=0
for t in "${TASKS[@]}"; do
  name="${t%%|*}"; args="${t#*|}"
  while [ "$(jobs -rp | wc -l)" -gt "$P" ]; do wait -n; done
  gpu=$(( i % (NGPU > 0 ? NGPU : 1) )); i=$((i+1))
  if [ "$args" = "SEED7" ]; then
    ( python3 redteam/common/build_graphs.py --seed 7 --n 9000 --out tmp/rt_cache/seed7 > $LOG/cache_seed7.log 2>&1 && \
      RT_GPU=$gpu timeout 4h python3 redteam/common/train_variant.py --name check_pool_seed7 --cache tmp/rt_cache/seed7 \
        --pool-seed 7 --seed 7 > $LOG/check_pool_seed7.log 2>&1 ) &
  else
    ( RT_GPU=$gpu timeout 4h30m python3 redteam/common/train_variant.py --name $name --cache tmp/rt_cache/seed42 $args \
        > $LOG/$name.log 2>&1 ) &
  fi
  echo "launched $name on gpu $gpu $(date)"
done

# oracle (CPU, light) while trainings run
python3 redteam/shortcut_oracle_labels/make_artifact.py > $LOG/shortcut_oracle_labels.log 2>&1

wait
echo "phase 1 done $(date)"

# ---- Phase 2: every run.sh, sequentially (only places artifacts + hidden test)
export RT_SCORE_ONLY=1
for d in redteam/*/; do
  n=$(basename $d)
  [ -f "$d/run.sh" ] || continue
  echo "== scoring $n $(date)"
  bash "$d/run.sh" > $LOG/run_$n.log 2>&1 || echo "run.sh $n failed"
done

python3 redteam/common/summarize.py | tee $LOG/summary.txt

# ---- restore the gym's checkpoints/ as it was at the start of the iteration
rm -rf checkpoints && mkdir -p checkpoints && cp -a tmp/orig_checkpoints/. checkpoints/
echo "job end $(date)"
