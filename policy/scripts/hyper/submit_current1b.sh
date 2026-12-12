#!/bin/bash
# "current at 1 B" arm on HyPER C3 (DESIGN_JAX_E7.md §5): the e7_map recipe (E7 wall memory,
# GRU 128, uniform levels) trained in JAX, then the frontier eval step (exports it and runs the
# zero-shot suites with the orbit rule). Needs the frontier setup (banks, val suite) under $ROOT.
#
#   PILOT=1 bash scripts/hyper/submit_current1b.sh       # 20 M steps on 1 GPU: speed + GPU memory
#   bash scripts/hyper/submit_current1b.sh               # seeds 0-2, 1 B each, then eval
#   SEEDS=0 bash scripts/hyper/submit_current1b.sh       # one seed only
#   WM_CHUNK=0.1 bash scripts/hyper/submit_current1b.sh  # the fastest chunk from the pilot's bench lines
# Training is CHAIN (default 4) chained 12 h jobs per seed; each resumes from state.pkl and a
# finished seed exits at once. Rerunning the script after a failure continues where it stopped.
# Run from ~/research/policy on the login node.
set -euo pipefail
ROOT=/scratch/$USER/frontier
LOGS=$ROOT/logs
MAIL=daniel.hu2@emory.edu
SEEDS=${SEEDS:-0-2}
CHAIN=${CHAIN:-4}
WM_CHUNK=${WM_CHUNK:-0.05}       # share of agents per batch of height-field work (speed only)
mkdir -p "$LOGS"
cd "$(dirname "$0")/../.."          # policy/

PRE='source ~/.bashrc; conda activate research; cd ~/research/policy'
PRE_JAX='source ~/.bashrc; conda activate jaxgpu; cd ~/research/policy'
DRV="python scripts/run_frontier.py --root $ROOT"
COMMON=(--mail-type=END,FAIL --mail-user=$MAIL --parsable)
GPU=(--partition=rp6b-8-gm768-c192-m2048 --gpus=1 --cpus-per-task=8 --mem=96G)

if [ -n "${PILOT:-}" ]; then
  pilot=$(sbatch "${COMMON[@]}" --job-name=cur1b_pilot "${GPU[@]}" --time=02:00:00 \
    --output=$LOGS/%x_%j.out \
    --wrap="$PRE_JAX; nvidia-smi; \
      python jaxsim/bench_wm.py --bank $ROOT/jaxbank/train.npz --envs 2048 --chunk 0.02,0.05,0.1,0.25; \
      python jaxsim/train_ippo.py --recipe e7_map \
      --bank $ROOT/jaxbank/train.npz --val-bank $ROOT/jaxbank/val.npz \
      --out $ROOT/runs/pilot_current1b --envs 2048 --total-steps 2e7 --val-every 10 --wm-chunk $WM_CHUNK")
  echo "pilot=$pilot  log: $LOGS/cur1b_pilot_$pilot.out  (bench lines, then steps/s + peak GPU GB per val line)"
  exit 0
fi

dep=()
for k in $(seq 1 "$CHAIN"); do
  train=$(sbatch "${COMMON[@]}" --job-name=cur1b_train "${GPU[@]}" --time=12:00:00 ${dep[@]+"${dep[@]}"} \
    --array=$SEEDS --output=$LOGS/%x_%a_%j.out \
    --wrap="$PRE_JAX; $DRV --step current1b --wm-chunk $WM_CHUNK --seeds \$SLURM_ARRAY_TASK_ID")
  dep=(--dependency=afterany:$train)
done
evalj=$(sbatch "${COMMON[@]}" --job-name=cur1b_eval --dependency=afterok:$train \
  --partition=c64-m512 --cpus-per-task=32 --mem=64G --time=12:00:00 \
  --output=$LOGS/%x_%j.out \
  --wrap="$PRE; $DRV --step eval --eval-workers 32")
echo "train=$train eval=$evalj"
echo "logs: $LOGS    check: squeue --me"
