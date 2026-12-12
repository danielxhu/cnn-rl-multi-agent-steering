#!/bin/bash
# Frontier comparison on HyPER C3 (DESIGN_FRONTIER.md), submitted as one Slurm chain:
#   setup (CPU: banks + val suite)
#     -> frontier seeds 0-2 (1 GPU each, ai-gpu)   } in parallel
#     -> compromise seeds 0-2 (CPU, 16 cores each) }
#       -> eval (CPU: export, zero-shot suites, statistics)
# Every step resumes, so rerunning this script after a failure continues where it stopped.
# Run from ~/research/policy on the login node:  bash scripts/hyper/submit_frontier.sh
set -euo pipefail
ROOT=/scratch/$USER/frontier
LOGS=$ROOT/logs
MAIL=daniel.hu2@emory.edu
mkdir -p "$LOGS"
cd "$(dirname "$0")/../.."          # policy/

PRE='source ~/.bashrc; conda activate research; cd ~/research/policy'
# JAX training gets its own env: torch cu128's CUDA libs break jax's cuBLAS/cuSolver on Blackwell
PRE_JAX='source ~/.bashrc; conda activate jaxgpu; cd ~/research/policy'
DRV="python scripts/run_frontier.py --root $ROOT"
COMMON=(--mail-type=END,FAIL --mail-user=$MAIL --parsable)

# Resubmit only the frontier arm (+ eval) while a compromise array is already running:
#   COMPROMISE_JOB=<array job id> bash scripts/hyper/submit_frontier.sh
if [ -n "${COMPROMISE_JOB:-}" ]; then
  frontier=$(sbatch "${COMMON[@]}" --job-name=fr_frontier \
    --partition=rp6b-8-gm768-c192-m2048 --gpus=1 --cpus-per-task=8 --mem=64G \
    --time=12:00:00 --array=0-2 --output=$LOGS/%x_%a_%j.out \
    --wrap="$PRE_JAX; $DRV --step frontier --seeds \$SLURM_ARRAY_TASK_ID")
  evalj=$(sbatch "${COMMON[@]}" --job-name=fr_eval --dependency=afterok:$frontier:$COMPROMISE_JOB \
    --partition=c64-m512 --cpus-per-task=32 --mem=64G --time=12:00:00 \
    --output=$LOGS/%x_%j.out \
    --wrap="$PRE; $DRV --step eval --eval-workers 32")
  echo "frontier=$frontier eval=$evalj (compromise=$COMPROMISE_JOB kept)"
  exit 0
fi

setup=$(sbatch "${COMMON[@]}" --job-name=fr_setup --partition=c64-m512 \
  --cpus-per-task=32 --mem=64G --time=06:00:00 --output=$LOGS/%x_%j.out \
  --wrap="$PRE; $DRV --step setup --workers 32")

frontier=$(sbatch "${COMMON[@]}" --job-name=fr_frontier --dependency=afterok:$setup \
  --partition=rp6b-8-gm768-c192-m2048 --gpus=1 --cpus-per-task=8 --mem=64G \
  --time=12:00:00 --array=0-2 --output=$LOGS/%x_%a_%j.out \
  --wrap="$PRE_JAX; $DRV --step frontier --seeds \$SLURM_ARRAY_TASK_ID")

compromise=$(sbatch "${COMMON[@]}" --job-name=fr_compromise --dependency=afterok:$setup \
  --partition=c64-m512 --cpus-per-task=16 --mem=48G \
  --time=1-00:00:00 --array=0-2 --output=$LOGS/%x_%a_%j.out \
  --wrap="$PRE; $DRV --step compromise --seeds \$SLURM_ARRAY_TASK_ID --eval-workers 4")

evalj=$(sbatch "${COMMON[@]}" --job-name=fr_eval --dependency=afterok:$frontier:$compromise \
  --partition=c64-m512 --cpus-per-task=32 --mem=64G --time=12:00:00 \
  --output=$LOGS/%x_%j.out \
  --wrap="$PRE; $DRV --step eval --eval-workers 32")

echo "setup=$setup frontier=$frontier compromise=$compromise eval=$evalj"
echo "logs: $LOGS    check: squeue --me"
