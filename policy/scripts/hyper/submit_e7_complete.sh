#!/bin/bash
# "E7 complete" arm on HyPER C3 (DESIGN_E7_COMPLETE.md): wall map + visit cost 2 + safety filter 0.3
# with est_ema inside training + SFL, in JAX (train_ippo.py --recipe e7_complete), 3 seeds x 1 B,
# then all arms evaluated with filter 0.3 + est_ema into a new results dir, then results copied home.
# Needs the frontier setup (banks, val suite) under $ROOT (submit_frontier.sh does it).
#
#   PILOT=1 bash scripts/hyper/submit_e7_complete.sh      # 2 h on 1 GPU: bench (e7_map vs complete) + 20 M steps
#   bash scripts/hyper/submit_e7_complete.sh              # the full unattended chain (train -> eval -> copy)
#   SEEDS=0 bash scripts/hyper/submit_e7_complete.sh      # one seed only
#   AFTER=123:456 bash scripts/hyper/submit_e7_complete.sh  # eval also waits for these jobs (frontier chains)
#   EVAL_ONLY=1 bash scripts/hyper/submit_e7_complete.sh  # only eval + copy (e.g. after a fix)
#   DRY=1 bash scripts/hyper/submit_e7_complete.sh        # print the sbatch commands, submit nothing
# Knobs: STEPS (agent-steps per seed, default 1e9; set before the first link), CHAIN (12 h training links per seed, default 8 = 96 h budget; links after a finished seed
# exit at once), WM_CHUNK (from the pilot's bench lines, default 0.05), EVAL_CHAIN (12 h eval links,
# default 2), EVAL_BOTH=1 (also the plain filter variant into zeroshot/).
# Every job resumes (train: state.pkl; eval: skips finished CSVs), so rerunning this script after a
# failure continues where it stopped. Run from ~/research/policy on the login node.
set -euo pipefail
ROOT=/scratch/$USER/frontier
LOGS=$ROOT/logs
MAIL=daniel.hu2@emory.edu
SEEDS=${SEEDS:-0-2}
CHAIN=${CHAIN:-8}
EVAL_CHAIN=${EVAL_CHAIN:-2}
WM_CHUNK=${WM_CHUNK:-0.05}
STEPS=${STEPS:-1e9}              # agent-steps per seed; lower only if the pilot is very slow
SEED_LIST=$(python3 -c "import sys; a,_,b=sys.argv[1].partition('-'); print(','.join(map(str,range(int(a),int(b or a)+1))))" "$SEEDS")
[ -n "${DRY:-}" ] || mkdir -p "$LOGS"
cd "$(dirname "$0")/../.."          # policy/

PRE='source ~/.bashrc; conda activate research; cd ~/research/policy'
PRE_JAX='source ~/.bashrc; conda activate jaxgpu; cd ~/research/policy'
DRV="python scripts/run_frontier.py --root $ROOT"
COMMON=(--mail-type=END,FAIL --mail-user=$MAIL --parsable)
GPU=(--partition=rp6b-8-gm768-c192-m2048 --gpus=1 --cpus-per-task=8 --mem=96G)
CPU=(--partition=c64-m512 --cpus-per-task=32 --mem=64G)

submit() {                           # sbatch, or print it with DRY=1 (fake job id)
  if [ -n "${DRY:-}" ]; then echo "sbatch $*" >&2; echo "DRY$RANDOM"; else sbatch "$@"; fi
}

if [ -n "${PILOT:-}" ]; then
  pilot=$(submit "${COMMON[@]}" --job-name=e7c_pilot "${GPU[@]}" --time=02:00:00 \
    --output=$LOGS/%x_%j.out \
    --wrap="$PRE_JAX; nvidia-smi; \
      python jaxsim/bench_wm.py --bank $ROOT/jaxbank/train.npz --envs 2048 --chunk 0.02,0.05,0.1 --complete; \
      python jaxsim/train_ippo.py --recipe e7_complete \
      --bank $ROOT/jaxbank/train.npz --val-bank $ROOT/jaxbank/val.npz \
      --out $ROOT/runs/pilot_e7_complete --envs 2048 --total-steps 2e7 --val-every 10 --wm-chunk $WM_CHUNK")
  echo "pilot=$pilot  log: $LOGS/e7c_pilot_$pilot.out"
  echo "  bench lines: 'wallmap on' (= e7_map) vs 'e7_complete ...' per chunk; then steps/s + peak GPU GB"
  exit 0
fi

train=""
if [ -z "${EVAL_ONLY:-}" ]; then
  dep=()
  for k in $(seq 1 "$CHAIN"); do
    train=$(submit "${COMMON[@]}" --job-name=e7c_train "${GPU[@]}" --time=12:00:00 ${dep[@]+"${dep[@]}"} \
      --array=$SEEDS --output=$LOGS/%x_%a_%j.out \
      --wrap="$PRE_JAX; $DRV --step e7_complete --total-steps $STEPS --wm-chunk $WM_CHUNK --seeds \$SLURM_ARRAY_TASK_ID")
    dep=(--dependency=afterany:$train)
  done
fi

# eval: afterany, so a timed-out link never blocks it; it evaluates whatever exists
after=""
[ -n "$train" ] && after="afterany:$train"
[ -n "${AFTER:-}" ] && after="${after:+$after,}afterany:$AFTER"
dep=(); [ -n "$after" ] && dep=(--dependency=$after)
EV="$DRV --step eval --seeds $SEED_LIST --eval-workers 32 --eval-variant est_ema"
[ -n "${EVAL_BOTH:-}" ] && EV="$EV; $DRV --step eval --seeds $SEED_LIST --eval-workers 32 --eval-variant filter"
for k in $(seq 1 "$EVAL_CHAIN"); do
  evalj=$(submit "${COMMON[@]}" --job-name=e7c_eval "${CPU[@]}" --time=12:00:00 ${dep[@]+"${dep[@]}"} \
    --output=$LOGS/%x_%j.out --wrap="$PRE; $EV")
  dep=(--dependency=afterany:$evalj)
done

# copy home: /scratch -> ~/research/policy/results/e7_complete (zero-shot, train logs, Slurm logs)
DST='$HOME/research/policy/results/e7_complete'
copyj=$(submit "${COMMON[@]}" --job-name=e7c_copy --partition=c64-m512 --cpus-per-task=1 --mem=4G \
  --time=01:00:00 --dependency=afterany:$evalj --output=$LOGS/%x_%j.out \
  --wrap="mkdir -p $DST/train $DST/slurm_logs; \
    rsync -a $ROOT/zeroshot_est_ema/ $DST/zeroshot_est_ema/ || true; \
    [ -d $ROOT/zeroshot ] && rsync -a $ROOT/zeroshot/ $DST/zeroshot/ || true; \
    for r in $ROOT/runs/e7_complete_seed* $ROOT/runs/pilot_e7_complete; do [ -d \$r ] || continue; \
      mkdir -p $DST/train/\$(basename \$r); \
      cp \$r/log.csv \$r/val.csv \$r/args.json $DST/train/\$(basename \$r)/ 2>/dev/null || true; \
      cp \$r/params_*.npz $DST/train/\$(basename \$r)/ 2>/dev/null || true; done; \
    for m in $ROOT/models/e7_complete*; do [ -d \$m ] && mkdir -p $DST/models && cp -r \$m $DST/models/; done; \
    cp $LOGS/e7c_* $DST/slurm_logs/ 2>/dev/null || true; \
    du -sh $DST; ls -R $DST | head -100")
echo "train(last link)=${train:-none} eval(last)=$evalj copy=$copyj"
echo "logs: $LOGS    check: squeue --me    results: $DST"
