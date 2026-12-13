# Build guide B: official SFL + IPPO on JaxNav, adapters, and our method on JaxNav

Written 13 Dec 2026 by the session on branch `claude/hopeful-hopper-f7e7c7` (worktree
`.claude/worktrees/hopeful-hopper-f7e7c7`), for an agent that finishes the brief alone.
You know nothing about this repo yet. Read §1–§3 first, then do §4 in order.

**Hard deadline.** Everything must be committed (on this branch only; no push, no merge
to `main`) and ready by **end of 15 Dec 2026**. Daniel submits one unattended Slurm
chain on 16 Dec and is unreachable from 17 Dec. Anything not verified must be marked
**UNTESTED** in `policy/DESIGN_JAXNAV.md` and in the final report.

Daniel chats in Chinese and wants short answers; all docs in English.

---

## 0. Goal and definition of done

The brief has six parts. "Done" means every file below exists, is committed, and the
local tests in §6 pass.

| # | Part | Files (all new) |
|---|---|---|
| 1 | Official SFL code trains their multi-agent JaxNav config, unchanged, 3 seeds, chained, resumable; their numbers written down | `policy/jaxnav/install_env.sh`, `policy/jaxnav/_compat.py`, `policy/jaxnav/sfl_train.py`, `policy/jaxnav/sfl_eval.py`, `policy/jaxnav/reference.py`, `policy/results/jaxnav/reference.json` |
| 2 | Zero-shot: their trained params run in our `evaluate.py` / `zeroshot_eval.py` suites (test4, novel, crowd4–16, shield 0.3) | `policy/jaxsim/adapters/__init__.py`, `policy/jaxsim/adapters/jaxnav.py` (geometry + obs), `policy/jaxnav/jaxnav_net_np.py` (numpy forward), `policy/jaxnav/controller.py`, `policy/jaxnav/eval_ours.py` |
| 3 | Retrain their network + hyper-parameters in our JAX sim on our level bank, variants (a) their LiDAR obs, (b) our 50 numbers | `policy/jaxsim/lidar.py` (configurable LiDAR, new file only), `policy/jaxnav/train_ours.py` |
| 4 | Our method (`e7_map`, later `e7_complete`) on JaxNav maps, evaluated on their test set | `policy/jaxsim/adapters/jaxnav_levels.py` (JaxNav level → our `Scene` / suite dir), `policy/jaxnav/make_jaxnav_suite.py` |
| 5 | One launcher, chained and unattended, ending with results copied to `~/research/policy/results/jaxnav/` | `policy/scripts/hyper/submit_jaxnav.sh`, `policy/jaxnav/run_jaxnav.py` (step driver) |
| 6 | Design doc | `policy/DESIGN_JAXNAV.md` |

Do **not** edit: `policy/jaxsim/wallmap.py`, `policy/jaxsim/shield.py` (if present),
`policy/jaxsim/train_ippo.py` (other sessions own them), nor `policy/evaluate.py`,
`policy/scripts/zeroshot_eval.py`, `policy/jaxsim/sim.py` (import them instead). Nothing in
`policy/baselines/` (another session).

Outputs on the cluster (all under `ROOT=/scratch/dxhu2/jaxnav`):

```
ROOT/sfl/runs/sfl_seed{0,1,2}/      state.pkl, model.safetensors, metrics.jsonl, done.flag
ROOT/sfl/eval/eval_10000_envs_seed{0,1}/MA-Learnability/{0,1,2}.csv   (their CSV format)
ROOT/ours_sim/runs/{lidar,ours50}_seed{0,1,2}/   (part 3)
ROOT/suites/jaxnav_test/            (part 4: their test levels as our suite)
ROOT/zeroshot/runs/*.csv            (zeroshot_eval-format per-scene CSVs)
ROOT/zeroshot/*                     (e7_stats output)
→ copied at the end to ~/research/policy/results/jaxnav/
```

---

## 1. Current state

### Done (research only; no code was written)

- Nothing committed for this brief before this guide. Branch base: `a3ca1be`
  (`DESIGN_JAX_E7: launch notes`), same as `main`.
- Official repos read and the facts in §3 extracted:
  - SFL: `https://github.com/amacrutherford/sampling-for-learnability`, commit
    **`8b14e2ec07b38dc33a9df476b84faa2f3ca5fd3b`** (21 Oct 2025, last commit). Apache-2.0.
  - JaxMARL: `https://github.com/FLAIROx/JaxMARL`. **Pin `a21c1bc`** (1 Jun 2025, the last
    commit before the 2026 rewrite of `jaxnav/`). Apache-2.0.
  - JaxUED: `https://github.com/DramaCow/jaxued`, commit
    **`0f8f1284677375b889e4f13a32c9617cd009f8c4`**. Apache-2.0.
- **Verified on the Mac:** with Python 3.11, jax 0.7.2 (CPU), flax 0.12.0, optax 0.2.9,
  distrax 0.1.9, chex 0.1.92, gymnax 1.1.0, `matplotlib<3.10`, and the three repos
  installed with `--no-deps`, `from jaxmarl.environments.jaxnav.jaxnav_env import JaxNav`,
  `import sfl.runners, sfl.train.common.network` succeed **after** the two shims in
  §5 (P1, P2). Training itself was not run yet.
- A local venv with that set exists at
  `/private/tmp/claude-501/s/324598751421/scratchpad/sflenv` and clones at
  `.../scratchpad/ext/{sfl,jaxmarl,jaxued}`. The scratchpad can be wiped; recreate with
  task T0.

### Half done

Nothing (no file was started).

### Not started

Everything in §4 (T0–T12).

Rough completion of the brief: **~10 %** (investigation and version pinning).

---

## 2. Repo facts you need

### Layout

- Repo root (Mac): `/Users/danielhu/Desktop/research` (main checkout) and this worktree.
  On the cluster: `~/research` = `/users/dxhu2/research` (only `policy/`, `sim/`,
  `requirements*.txt` are synced there; other sessions rsync into it).
- `sim/` = numpy simulator and scene generator. `sim/config.py` `Config`:
  world 100×100, `agent_radius 2.0`, `fov_deg 220`, `fov_range 22`, `n_sectors 16`,
  `max_turn_deg 25`, `max_speed 2.5` (per step), `max_steps 300`, `wall_thickness 3.0`
  (walls are capsules, half 1.5), `min_bottleneck 5.2`.
- `sim/physics.py` `Simulator(scene, cfg)`: attributes `pos (n,2)`, `heading (n,)`,
  `speed (n,)`, `active (n,) bool`, `outcome` list (`"goal" | "collision" | "timeout" |
  None`), `steps`, `scene`, `cfg`; private geometry arrays `_obs_c, _obs_r, _seg_a, _seg_e,
  _cap_c, _cap_r, _wall_lines`. `step(actions)` with actions `(n,2)`: column 0 turn in
  [-1,1] (× 25°, applied **before** the move), column 1 speed in [0,1] (× 2.5), then
  move along the new heading. `observe()` → `(n, 51)`.
- `sim/scene.py`: `Region(x0,y0,x1,y1)`, `RegionSet`, `Obstacle(c, r)`,
  `Agent(pos, heading, goal_region=None)`, `Scene(...)`, `Scene.from_dict / as_dict`,
  `boundary_walls(world)`. Scene JSON example (`policy/data/suites/test4/scene_00000.json`):
  keys `id, seed, layout, bottleneck, walls [[[x,y],[x,y]],...], obstacles, start_region
  [x0,y0,x1,y1], goal_region, groups, agents [{pos, heading}], world {...}`.
  Read `Scene.from_dict` (sim/scene.py:242) before writing T9.
- A suite = a directory with `suite.json` (keys `name, seed, layouts, per_layout, agents,
  obstacles, heading, n_scenes, scenes [ids], sim {Config as dict}`) and
  `scene_NNNNN.json`. `policy/suites.py` `load_suite(dir)` → `[(name, Scene)]`.
- Suites on the Mac: `/Users/danielhu/Desktop/research/policy/data/suites/{test4,test_mixed,
  novel,crowd4,crowd8,crowd12,crowd16}` (not in git). On the cluster they are at
  `~/research/policy/data/suites` (used by `run_frontier.py --step eval`).

### Observation formats

- Simulator observation, 51 numbers: 16 sectors × 3 classes (obstacle, wall, agent; nearest
  hit per sector over 220°, divided by 22) = 48, then goal distance /150 (column 48),
  bearing /π, own speed /2.5.
- Policy observation **50** = the 51 without column 48 (`env.to_policy_obs`,
  `jaxsim/train_ippo.py GOAL_DIST_COL = 48`). With the E7 wall memory on: **52** = 50 +
  downhill direction (cos, sin); a multi-exit agent's bearing follows its locked exit.
- JaxNav observation, **205** = 200 LiDAR + 5 (see §3).

### JAX simulator (`policy/jaxsim/`)

- `sim.py`: `params(cfg) -> Params`, `reset(lv)`, `observe(P, lv, st) -> (N,51)`,
  `step(P, lv, st, actions, geo_bank=None) -> (st, obs, rew)`; ray helpers
  `_ray_circles(p, dirs, centers, radii)` and `_ray_segments(p, dirs, a, e)` (reuse them
  in `lidar.py`). Outcome codes `RUNNING, GOAL, COLLISION, TIMEOUT = 0,1,2,3`.
- `bank.py`: level dict keys `valid (N,) pos0 head0 obs_c obs_r seg_a seg_e cap_c wall_a
  wall_b goal_id rects (F,G,4) geo`; padding sizes `N,O,W,F,G = 8,8,32,2,4`.
- `train_ippo.py`: the reference for how to train on the bank (copy its structure, do not
  edit it): `load_bank(path, jnp, dtype)`, the `Carry` tuple, auto-reset per env,
  `run_levels` for whole-episode validation, `state.pkl` resume. Training sim config:
  `replace(Config(), progress_metric="geodesic", timeout_penalty=25.0)`.
- `net.py`: our GRU actor-critic in torch layout; `net.actions_to_sim`.
- `export_ckpt.py`: npz → `evaluate.py` checkpoint (for our 50/52-number policies only).
- Level bank on the cluster: `/scratch/dxhu2/frontier/jaxbank/{train,val}.npz` (built by
  `run_frontier.py --step setup`).

### Evaluation

- Controller interface used by `evaluate.run_episode(scene, controller, sim_cfg)`:
  `controller.reset(sim)` and `controller.act(sim, obs51) -> (n,2)` actions in sim units
  (turn [-1,1], speed [0,1]). `shield.Shield(inner, sim_cfg, margin=0.3)` wraps any
  controller with the same interface (the "filter 0.3").
- `policy/scripts/zeroshot_eval.py` writes one per-scene CSV per model; columns =
  `suite, scene, layout, n_agents, bottleneck` + `evaluate.ROW_METRICS` +
  `E7_METRICS` + `multi_exit` + `stuck_rate, pause_steps, throughput, path_ratio`.
  Its `make_controller` only knows checkpoints and ORCA, so for JaxNav policies write
  `policy/jaxnav/eval_ours.py` that imports `zeroshot_eval._chunk`'s pieces
  (`run_episode`, `scene_extras`) and builds the controller itself, writing the **same
  columns**.
- `policy/scripts/e7_stats.py --runs DIR --out OUT --suites S --compare a:b,...`: one
  `<variant>_seed<k>.csv` per run in DIR; bootstrap CIs, IQM, P(improvement).
- Our existing checkpoints: `policy/models/e7_map_seed{0,1,2}/ckpt_best.pt` (evaluate with
  `--exit-rule orbit --shield 0.3`, the "current" arm). `e7_complete` is being built by
  another session; leave a placeholder path variable for it.
- `policy/scripts/run_frontier.py` is the model for a step driver (`--step`, `--root`,
  skip finished outputs, resume). `policy/scripts/hyper/submit_current1b.sh` is the model
  for chained Slurm jobs (`--dependency=afterany` between links, `afterok` for eval).

### HyPER C3 cluster (docs/HYPER_QUICKSTART.md)

- Login `dxhu2@cirrostratus.it.emory.edu` (password + Duo). SSH alias `hyper` with
  ControlMaster exists. **Never log in yourself.** Run `ssh -O check hyper`; only if it
  prints `Master running` may you use `ssh hyper '<cmd>'`. If it is down, ask Daniel to
  run `ssh hyper` in his own terminal, or carry on locally. On the login node only
  install/rsync/sbatch; anything heavier goes through `srun`/`sbatch`.
- Rsync your code to a **separate dir** `~/research_jaxnav/` (do not touch `~/research`,
  other sessions sync there), e.g.
  `rsync -av --exclude data --exclude models policy sim requirements*.txt hyper:~/research_jaxnav/`.
  The final launcher, however, runs from `~/research/policy` after Daniel syncs this
  branch there on 16 Dec; make paths relative to the script (`cd "$(dirname "$0")/../.."`).
- Storage: `/users/dxhu2` 50 GB, backed up (code, conda envs); `/scratch/dxhu2` 1 TB, no
  backup (runs, logs). Logs: `/scratch/dxhu2/jaxnav/logs/%x_%j.out`.
- GPU partitions: `rp6b-8-gm768-c192-m2048` (RTX PRO 6000 Blackwell 96 GB, account
  `ai-gpu`, 1000 GPU-h running commitment; this is what the frontier jobs used) and
  `rp6b-1-gm96-c8-m64` (general, shares a 300 GPU-h / 4 GPU cap). CPU: `c64-m512`.
  `--time`, `--mem` required; GPU partitions need `--gpus=1`. Hour caps count the
  **remaining walltime of running jobs**; keep each link ≤ 12 h.
- Conda envs: `research` (py3.11, torch 2.11+cu128, jax 0.7.2: use for CPU eval and
  anything with torch) and `jaxgpu` (`jax[cuda12]==0.7.2` + optax only: our JAX
  training). **Torch and CUDA-jax in one env break cuBLAS/cuSolver on Blackwell.** The new
  env for this brief is `jaxnav` (T1), jax only, never torch.
- Mail: `--mail-type=END,FAIL --mail-user=daniel.hu2@emory.edu`.
- Speed anchor: our JAX sim (16 rays) did 282 k agent-steps/s on one RTX PRO 6000
  (1 B steps ≈ 1 h).

### GPU-hour budget (estimate; put the measured numbers in DESIGN_JAXNAV.md)

| Job | Per seed | 3 seeds |
|---|---|---|
| Official SFL MA JaxNav, 3e8 env-steps (`TOTAL_TIMESTEPS` counts env steps; ×4 agents) | paper page summary: ~25 h on an RTX 4090; expect 10–25 h on Blackwell **[unverified]** | 30–75 GPU-h |
| Their eval on 10 000 levels × 10 episodes × 2 eval seeds | ~0.5–1 h | 2–3 GPU-h |
| Part 3 retrain in our sim, 200-beam LiDAR, 3e8 agent-steps | 2–6 h | 6–18 h per variant; (b) is ~1 h |
| Zero-shot + JaxNav-suite eval | CPU, `c64-m512`, 32 cores | ~6–12 CPU-h |
| **Total** | | **≈ 45–110 GPU-h**, well inside `ai-gpu`'s 1000 |

---

## 3. Facts about the official code (read once, rely on these)

### SFL training script `sfl/train/jaxnav_sfl.py` (731 lines)

- Hydra config `sfl/train/config/jaxnav-sfl.yaml` + `env/jaxnav.yaml` +
  `learning/ippo-jaxnav.yaml`. The multi-agent sweep
  `sweep_configs/jaxnav-ma/jaxnav-ma_sfl_5seeds.yaml` only overrides
  `env.num_agents=4 env.test_set=multi SEED=0..4 GROUP_NAME=jaxnav-sfl-5seeds`.
  So the "unchanged" command is:
  `python sfl/train/jaxnav_sfl.py env.num_agents=4 env.test_set=multi SEED=<s> WANDB_MODE=disabled`.
- Values (do not change): `NUM_ENVS 256` (128 from the SFL buffer + 128 freshly sampled),
  `NUM_STEPS 512`, `TOTAL_TIMESTEPS 3e8`, `LR 2.5e-4` annealed linearly, `UPDATE_EPOCHS 4`,
  `NUM_MINIBATCHES 4`, `GAMMA 0.99`, `GAE_LAMBDA 0.95`, `CLIP_EPS 0.04`, `ENT_COEF 0.0`,
  `VF_COEF 0.5`, `MAX_GRAD_NORM 0.5`, `FC_DIM_SIZE 512`, `HIDDEN_SIZE 512`,
  `EVAL_FREQ 50` (updates per SFL buffer refresh), `NUM_CHECKPOINTS 4`.
  SFL: `BATCH_SIZE 1000`, `NUM_BATCHES 5` (5000 random levels), `ROLLOUT_STEPS 1000`,
  `NUM_TO_SAVE 100` (buffer = top-100 by Σ_agents p(1−p)). Training levels: JaxNav's own
  random generator (`Grid-Rand-Poly`, 11×11 cells of 1 m, fill up to 0.6 of the 9×9
  interior, `sample_test_case_type: grid`), not a fixed bank.
- `NUM_UPDATES = 3e8 // 512 // 256 = 2288`; outer Python loop of
  `2288 // 50 = 45` iterations, each a jitted `train_and_eval_step` (SFL buffer + 50 PPO
  updates + evals). **This loop is the resume point.**
- `EVAL_SAMPLED_SET_PATH` defaults to `sfl/data/test_sets/sampled_tc_100e_1a.pkl`
  (1 agent) even in the 4-agent sweep; `sampled_tc_100e_4a.pkl` also ships. Check on the
  Mac (T3) whether the 1-agent file loads with `num_agents=4`; if it errors, override
  `EVAL_SAMPLED_SET_PATH=sfl/data/test_sets/sampled_tc_100e_4a.pkl` and **say so** in the
  doc (it only affects logged eval, not training).
- No resume: it saves only params (`save_params` → `model.safetensors`, flat dict keyed
  with `,` separators) every `45 // 4 = 11` outer steps and at the end, then uploads a
  wandb artifact. `log_buffer` renders maps with `fig.canvas.tostring_rgb()`
  (removed in matplotlib ≥ 3.10).
- Network `sfl/train/common/network.py` `ActorCriticRNN`: Dense 512 (orthogonal √2) →
  ReLU → `ScannedRNN` (flax `GRUCell` 512, reset where `done`) → actor: Dense 512
  (orth 2) → ReLU → Dense 2 (orth 0.01); `log_std` param (zeros) → `distrax
  MultivariateNormalDiag`; critic: Dense 512 (orth 2) → ReLU → Dense 1. Returns
  `(hidden, pi, value, dormancy)` when `LOG_DORMANCY` (True in config). Input dim
  `env.lidar_num_beams + 5 = 205`.
- Eval protocol (`sfl/deploy/eval_jaxnav_multi_agent_{0,1,2}_*.py`): 10 000 levels in
  `sfl/data/eval/jaxnav/eval_multi_agent_10000e.pkl` (list of 4 batched `State`s of 2500,
  generated with `valid_path_check=True`), `EvalSampledRunner` with `n_episodes=10`,
  `greedy=False`, per-level win rate; run with eval seed 0 and 1; CVaR at α ∈ {0.1, 1, 2,
  5, 10, 20, 50, 100} % uses seed-0 to rank levels and seed-1 to score them (unbiased).
  The rollout script loads params from wandb; replace that with a local path.
- **The authors' own per-level results ship in the repo:**
  `sfl/data/eval/results/jaxnav-multi/eval_10000_envs_seed_{0,1}/{MA-Learnability,MA-DR,
  MA-PLR-PVL,MA-PLR-MaxMC,MA-ACCEL-MaxMC}/{0,1,2}.csv` (columns `env-id,win-rates,returns`;
  MA-Learnability also has `4.csv`). These are the reference numbers (T4).
- No trained checkpoints are in the repo (`checkpoints` is git-ignored).

### JaxNav env (`jaxmarl/environments/jaxnav/jaxnav_env.py` @ a21c1bc)

- Config used: `rad 0.3` (spawn/goal spacing), agent body = **0.5 m square**
  (`default_coords` ±0.25), `goal_radius 0.3`, `dt 0.1`, `max_steps 500`,
  `max_v 1.0` m/s, `max_v_acc 1.0`, `max_w 0.6` rad/s, `max_w_acc 1.0`, `min_v 0`,
  not evaporating (finished/crashed agents freeze until all are done), `rew_lambda 0.5`.
- Action (continuous): target `(v, ω)`; the env clips the change per step by the
  accelerations: |Δv| ≤ 0.1 m/s, |Δω| ≤ 0.1 rad/s per 0.1 s step; v ∈ [0, 1], ω ∈ [−0.6, 0.6];
  unicycle update `pos += v·dt·(cosθ, sinθ)`, then `θ += ω·dt`.
- Observation (normalised, 205): `lidar/6 − 0.5` (200 beams, `linspace(−π, π, 200)`
  relative to heading, so first and last beam coincide; range 6 m sampled at
  `linspace(0, 6, 120)`, reading = first sample inside a filled cell **or another robot**,
  no hit → 6 m: the LiDAR is classless and sees robots), then `v/1 − 0.5`, `ω/0.6`,
  `clip(goal_dist, 0, 6)/6 − 0.5`, `wrap(goal_angle − θ)/π`, `rew_lambda − 0.5` (= 0).
- So it gets goal **distance** (clipped at 6 m) and 360° full-resolution range data; our
  policy gets 220°, 16 sectors, bearing only. This favours them; state it in the doc.

### Scale between the two worlds

Use `S = our_radius / their_half_width = 2.0 / 0.25 = 8` world units per metre
(their body's inscribed circle = our disc). Then: their cell 1 m = 8 units; their map
11 m = 88 units (fits our 100 world with an offset of 6); their LiDAR 6 m = 48 units (ours
22); their goal radius 0.3 m = 2.4 units; their max step 0.1 m = 0.8 units (ours 2.5); their
max turn per step 0.06 rad = 3.4° (ours 25°). Time scale: one of our steps ≈ **K = 3** of
their steps (3 × 0.8 = 2.4 ≤ 2.5 units, 3 × 3.4° = 10.3° ≤ 25°).

---

## 4. Tasks, in order

Each task: file, signatures, key code, test command, expected result. Commit after each
task that passes its test (`git add <files>; git commit -m "..."`; message ends with
`Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`).

### T0. Local test env (Mac, ~5 min)

```bash
SP=/private/tmp/claude-501/s/324598751421/scratchpad   # or any scratch dir
mkdir -p $SP/ext && cd $SP/ext
git clone -q https://github.com/amacrutherford/sampling-for-learnability.git sfl && git -C sfl checkout -q 8b14e2ec07b38dc33a9df476b84faa2f3ca5fd3b
cd $SP && uv venv -q -p 3.11 sflenv && source sflenv/bin/activate
uv pip install -q "jax==0.7.2" "jaxlib==0.7.2" flax==0.12.0 optax==0.2.9 distrax==0.1.9 chex==0.1.92 \
  gymnax==1.1.0 safetensors hydra-core omegaconf pandas "matplotlib<3.10" pillow wandb tqdm pyyaml dotmap
uv pip install -q --no-deps "jaxmarl @ git+https://github.com/FLAIROx/JaxMARL@a21c1bc" \
  "jaxued @ git+https://github.com/DramaCow/jaxued@0f8f1284677375b889e4f13a32c9617cd009f8c4"
uv pip install -q --no-deps -e ext/sfl
```

For running our own repo code with flax you also need `numpy`, `scipy`, `opencv-python`
only if `sim/` imports it (check `sim/render.py`); torch is in
`/Users/danielhu/Desktop/research/pilot/.venv` (use that for `evaluate.py`-based steps;
`jaxenv/.venv` has jax without flax/torch).

### T1. `policy/jaxnav/install_env.sh` (cluster env `jaxnav`)

Mirror how `jaxgpu` was built: a conda env with **jax only, no torch**, so the
`nvidia-*-cu12` wheels from `jax[cuda12]` are the only CUDA libs.

```bash
#!/bin/bash
# Usage (login node, ~10 min, no GPU needed):  bash policy/jaxnav/install_env.sh
set -euo pipefail
source ~/.bashrc
SRC=${SRC:-$HOME/src_jaxnav}            # clones of the pinned repos
conda create -y -n jaxnav python=3.11
conda activate jaxnav
pip install "jax[cuda12]==0.7.2" optax==0.2.9 flax==0.12.0 distrax==0.1.9 chex==0.1.92 gymnax==1.1.0 \
    safetensors hydra-core omegaconf pandas "matplotlib<3.10" pillow wandb tqdm pyyaml dotmap
# CUDA 12.9 runtime libs for Blackwell (sm_120); jax[cuda12] may pull older ones
pip install -U "nvidia-cublas-cu12>=12.9" "nvidia-cuda-runtime-cu12>=12.9" "nvidia-cusolver-cu12>=11.7.5" \
    "nvidia-cusparse-cu12>=12.5.10" "nvidia-cudnn-cu12>=9.8" "nvidia-cuda-nvcc-cu12>=12.9"
mkdir -p $SRC && cd $SRC
[ -d sfl ] || git clone https://github.com/amacrutherford/sampling-for-learnability.git sfl
git -C sfl checkout 8b14e2ec07b38dc33a9df476b84faa2f3ca5fd3b
pip install --no-deps "jaxmarl @ git+https://github.com/FLAIROx/JaxMARL@a21c1bc" \
    "jaxued @ git+https://github.com/DramaCow/jaxued@0f8f1284677375b889e4f13a32c9617cd009f8c4"
pip install --no-deps -e sfl
python -c "import torch" 2>/dev/null && { echo "torch must NOT be in jaxnav"; exit 1; } || true
pip freeze > $SRC/jaxnav_freeze.txt
```

Before writing the `-U nvidia-*` line, ask Daniel (or check with
`ssh hyper 'conda activate jaxgpu && pip freeze | grep nvidia'` if the socket is up) which
nvidia wheel versions `jaxgpu` has, and copy them exactly. That env is known to train
on the RTX PRO 6000.

Test (needs a GPU node; via `srun`, never on the login node):

```bash
srun -p rp6b-1-gm96-c8-m64 --gpus=1 --mem=16G --time=0:20:00 bash -lc \
 'conda activate jaxnav; python -c "import jax,jax.numpy as jnp; print(jax.devices()); x=jnp.ones((512,512)); print((x@x).sum()); print(jnp.linalg.qr(x+jnp.eye(512))[0].shape)"'
```

Expected: `[CudaDevice(id=0)]`, `1.3421773e+08`, `(512, 512)`. If the QR line fails with a
cuSolver error, that is pitfall P3; the training code must init on CPU (it does, T3).

### T2. `policy/jaxnav/_compat.py`

```python
"""Shims so the pinned SFL/JaxMARL code runs on jax 0.7.2 (see BUILD_GUIDE_B §5)."""
import sys, types
import jax

def install():
    if not hasattr(jax, "tree_map"):              # removed in jax 0.6; SFL calls it everywhere
        jax.tree_map = jax.tree_util.tree_map
    try:
        import brax  # noqa: F401
    except ImportError:                            # jaxmarl/__init__ imports mabrax -> brax
        class _Stub(types.ModuleType):
            def __getattr__(self, n):
                if n.startswith("__"):
                    raise AttributeError(n)
                return type(n, (), {})
        b, e = _Stub("brax"), _Stub("brax.envs")
        b.envs = e
        sys.modules["brax"], sys.modules["brax.envs"] = b, e

def cpu_init(fn, *args):
    """Run a param-init function on the CPU (flax orthogonal init = QR; cuSolver QR
    fails on Blackwell with jax 0.7.2), then move the result to the default device."""
    with jax.default_device(jax.devices("cpu")[0]):
        out = fn(*args)
    return jax.device_put(out, jax.devices()[0])
```

Test: `python -c "import sys; sys.path.insert(0,'policy/jaxnav'); import _compat; _compat.install(); from jaxmarl.environments.jaxnav.jaxnav_env import JaxNav; print(JaxNav(num_agents=4).agents)"`
→ `['agent_0', 'agent_1', 'agent_2', 'agent_3']`.

### T3. `policy/jaxnav/sfl_train.py` (official training, resumable)

Vendored copy of `sfl/train/jaxnav_sfl.py` @ 8b14e2e. Header:

```
# Derived from sampling-for-learnability/sfl/train/jaxnav_sfl.py @ 8b14e2e
# (Apache-2.0, (c) Rutherford et al.). Changes are marked "# [ours]": resume,
# local logging, CPU init, no wandb artifacts. The algorithm and config are unchanged.
```

Copy the file verbatim, then make only these changes:

1. Top: `import _compat; _compat.install()` before any jaxmarl/sfl import; add
   `--root`-style config keys via Hydra: `+OUT_DIR=/scratch/.../sfl_seed0` (use `+` so
   Hydra accepts a new key), and read it as `config["OUT_DIR"]`.
2. `network_params = network.init(...)` → `network_params = _compat.cpu_init(network.init, _rng, init_hstate, init_x)`.
3. Remove `log_buffer` calls (matplotlib, wandb images). Keep `wandb.init(mode="disabled")`
   working (it is cheap) or replace the callback's `wandb.log` with appending a JSON line
   to `OUT_DIR/metrics.jsonl` (convert arrays with `np.asarray(x).tolist()`).
   `jax.experimental.io_callback` still exists in jax 0.7.2.
4. Resume: after building `runner_state` and before the loop:
   ```python
   ck = os.path.join(OUT, "state.pkl")                       # [ours]
   start = 0
   if os.path.exists(ck):
       S = pickle.load(open(ck, "rb"))
       runner_state = jax.tree_util.tree_map(jnp.asarray, S["runner_state"])
       rng = jnp.asarray(S["rng"]); start = S["eval_step"] + 1
   ```
   Note `runner_state[0]` is a flax `TrainState` (contains `apply_fn` and `tx`, which are
   not picklable as arrays). Pickle `(train_state.params, train_state.opt_state,
   train_state.step)` plus the remaining runner_state entries
   (`env_state, start_state, obsv, done, hstate, update_steps, rng`) via
   `jax.device_get`, and rebuild with `train_state.replace(params=..., opt_state=...,
   step=...)`. The loop becomes `for eval_step in range(start, n_outer):`, and at the end
   of each iteration save atomically (write `state.tmp`, then `os.replace`). Also save
   `model.safetensors` every iteration (cheap) with their `save_params`, and touch
   `OUT/done.flag` after the last one. If `done.flag` exists at start: print and exit 0.
5. Replace the `artifact` / `run.name` lines with the local save. Keep
   `checkpoint_steps` logic only if you want the 4 intermediate copies
   (`model_<eval_step>.safetensors`).
6. Run from the SFL clone root (relative paths `sfl/data/...`): the driver does
   `cd $SRC/sfl` and calls `python <repo>/policy/jaxnav/sfl_train.py --config-path
   $SRC/sfl/sfl/train/config --config-name jaxnav-sfl ...` (Hydra needs the config dir
   because the file moved). Also `hydra.run.dir=$OUT/hydra` to keep outputs off `$HOME`.

Exact command (per seed):

```bash
cd $SRC/sfl && python ~/research/policy/jaxnav/sfl_train.py \
  --config-path $SRC/sfl/sfl/train/config --config-name jaxnav-sfl \
  env.num_agents=4 env.test_set=multi SEED=$S WANDB_MODE=disabled \
  +OUT_DIR=/scratch/dxhu2/jaxnav/sfl/runs/sfl_seed$S hydra.run.dir=/scratch/dxhu2/jaxnav/sfl/runs/sfl_seed$S/hydra
```

Mac test (tiny; minutes on CPU): same command with
`learning.NUM_ENVS=8 learning.NUM_ENVS_FROM_SAMPLED=4 learning.NUM_ENVS_TO_GENERATE=4
learning.NUM_STEPS=16 learning.TOTAL_TIMESTEPS=2560 learning.EVAL_FREQ=5 BATCH_SIZE=8
NUM_BATCHES=2 ROLLOUT_STEPS=32 NUM_TO_SAVE=4`. Note `TOTAL_TIMESTEPS = 2 × 5 × 16 × 8 = 1280`
gives 2 outer steps; use 2560 for 4. Expected: 4 lines in `metrics.jsonl`, a `state.pkl`,
`model.safetensors`, `done.flag`. Then kill a run after 2 outer steps (Ctrl-C) and rerun:
it must print the resume step and finish at 4 with the **same final params** as an
uninterrupted run (compare the safetensors with `np.allclose`). This proves resume.
Also confirm the `EVAL_SAMPLED_SET_PATH` question from §3 here.

Validity check that the code is unchanged: `diff -u $SRC/sfl/sfl/train/jaxnav_sfl.py
policy/jaxnav/sfl_train.py` must show only `# [ours]` hunks; paste the hunk count into
DESIGN_JAXNAV.md.

### T4. `policy/jaxnav/reference.py` → `policy/results/jaxnav/reference.json`

Compute the authors' numbers from their shipped CSVs, with the exact logic of
`sfl/deploy/eval_jaxnav_multi_agent_2_analyse.py`:

```python
def summarise(root, group, seeds=(0, 1, 2), total=10_000,
              percents=(0.1, 1, 2, 5, 10, 20, 50, 100)) -> dict:
    # win[s] = per-level win rates of training seed s, eval seed 0 (ranking)
    # unb[s] = same levels, eval seed 1 (scoring)
    # mean_win = mean over seeds of win[s].mean(); std over seeds
    # cvar[p]  = mean over seeds of unb[s][argsort(win[s])[:int(p/100*total)]].mean()
```

Run it for all 5 groups (Learnability = SFL, DR, PLR-PVL, PLR-MaxMC, ACCEL-MaxMC) and write
`reference.json` with `{group: {mean_win, std_win, cvar: {p: value}}}`. Also print a
markdown table; paste it into DESIGN_JAXNAV.md §"Reference numbers". These numbers are
from **their** CSVs (not read off the paper figures); say so. Commit the JSON (small).
Licence: the CSVs are Apache-2.0; derived numbers are fine to commit with attribution.

Test: `python policy/jaxnav/reference.py --sfl $SRC/sfl` prints 5 rows; MA-Learnability
must have the highest CVaR at small α (that is the paper's claim). If not, the logic is
wrong.

### T5. `policy/jaxnav/sfl_eval.py` (their protocol on our trained params)

Port `eval_jaxnav_multi_agent_1_rollout.py` without wandb:

```python
def main(params_paths: list[Path], out_dir: Path, sfl_root: Path, eval_seed: int,
         n_episodes=10, chunk=2500): ...
```

- Env: `JaxNav(num_agents=4, **env_params)` with `env_params` from
  `$SRC/sfl/sfl/train/config/env/jaxnav.yaml` and `map_params.valid_path_check=True`.
- Network: `ActorCriticRNN(2, config=learning_cfg)` with `LOG_DORMANCY=True`.
- Levels: `pickle.load(open(sfl_root/"sfl/data/eval/jaxnav/eval_multi_agent_10000e.pkl","rb"))`
  (list of 4 batched states). For each: `EvalSampledRunner(_rng, env, network,
  ScannedRNN.initialize_carry, hidden_size=512, greedy=False, env_init_states=states,
  n_episodes=10, n_envs=2500)`; `o = runner.run(_rng, params)`; collect
  `o['eval-sampled/multi-agent-win-rate']` and `['eval-sampled/multi-agent-return']`.
- RNG exactly as theirs: `rng = PRNGKey(eval_seed)`; for each chunk
  `rng,_rng = split(rng)` for the runner, `rng,_rng = split(rng)` for `run`.
- Write `out_dir/eval_10000_envs_seed_{eval_seed}/MA-Learnability-ours/{train_seed}.csv`
  with columns `env-id,win-rates,returns`, so `reference.py` can summarise ours the same
  way (`--group MA-Learnability-ours`).

Mac test: with the tiny params from T3, run on the 1000-level file
(`eval_multi_agent_1000e.pkl`, one chunk of 1000, `n_episodes=1`). Expected: a 1000-row
CSV, win rates in [0, 1] (near 0 for an untrained policy).
Cluster sanity: after training, our 3-seed mean win rate should lie within ~2 std of
the authors' MA-Learnability `mean_win` from T4, and our CVaR curve close to theirs.
That is the reproduction check.

### T6. `policy/jaxnav/jaxnav_net_np.py` (numpy forward of their params)

Needed so the controller runs in `evaluate.py` workers (env `research`, no flax).

```python
def load(path) -> dict          # safetensors.numpy.load_file; unflatten keys on ","
def initial_state(n) -> np.ndarray   # zeros (n, 512)
def step(p, obs (n,205), h (n,512), first (n,) bool) -> (mean (n,2), h)
```

Param tree (flax names; confirm by printing the keys of a T3 checkpoint):
`params/Dense_0` (embedding), `params/ScannedRNN_0/GRUCell_0/{ir,iz,in,hr,hz,hn}`,
`params/Dense_1` (actor hidden), `params/Dense_2` (actor out), `params/Dense_3`,
`params/Dense_4` (critic), `params/log_std`. Flax `GRUCell` (check against the installed
flax 0.12 source, `flax/linen/recurrent.py`):
`r = σ(x W_ir + b_ir + h W_hr)`, `z = σ(x W_iz + b_iz + h W_hz)`,
`n = tanh(x W_in + b_in + r ⊙ (h W_hn + b_hn))`, `h' = (1 − z) ⊙ n + z ⊙ h`
(flax puts the biases on the input kernels for r, z and on both for n; verify which).
Kernels are `(in, out)` (x @ W). Reset `h = 0` where `first` before the cell.
Deterministic action = actor mean (no clipping; the env clips).

Test (Mac, sflenv): random obs batch of 7, 3 steps with a reset in the middle; compare
with `network.apply(params, h, (obs[None], done[None]))` → `pi.mean()`. Expected:
max abs diff < 1e-5.

### T7. `policy/jaxsim/lidar.py` (configurable LiDAR; new file only)

```python
def lidar_ranges(p, heading, lv, active, i, n_beams=200, fov=2*math.pi, rng=48.0,
                 classes=False, include_agents=True, quantise=None, R=2.0, wall_half=1.5)
    -> (n_beams,) or (3, n_beams) distances clipped to rng
```

- Beam angles `heading + linspace(-fov/2, fov/2, n_beams)` (JaxNav's convention:
  `linspace(-π, π, 200)`, endpoints duplicated).
- Hits: `sim._ray_circles` on obstacles, `sim._ray_segments` + `_ray_circles(cap_c,
  wall_half)` on walls, `_ray_circles` on other active agents (radius R). Classless =
  min over the three. `quantise=step`: JaxNav reads the first sample at or beyond the hit
  on the grid `linspace(0, rng, 120)`: `idx = ceil(d / (rng/119))`, value `idx*rng/119`,
  clipped to `rng`.
- Also a numpy twin `lidar_ranges_np(sim, i, ...)` using `Simulator._obs_c` etc., for the
  controller (or call the JAX one on CPU; numpy is simpler inside spawn workers).

Test: on a scene, with `n_beams=16, fov=220°, rng=22, classes=True` and sector-centred
angles, compare to `sim.observe()[:, :48]·22`: they differ only because ours uses
sector-centre offsets `(k+0.5)·step − half`; use those offsets in a test mode and expect
max abs diff < 1e-4.

### T8. `policy/jaxsim/adapters/jaxnav.py` (our scene → their 205 numbers) and `policy/jaxnav/controller.py`

Geometry constants in the adapter: `S = 8.0`, `RANGE = 6.0 * S` (48), `N_BEAMS = 200`,
`V_MAX = 1.0`, `W_MAX = 0.6`, `DV = 0.1`, `DW = 0.1` (per their step), `DT = 0.1`, `K = 3`.

```python
def jaxnav_obs(ranges (200,), v, w, goal_dist_units, goal_angle) -> (205,):
    lid = ranges / RANGE - 0.5
    gd = np.clip(goal_dist_units / S, 0, 6.0) / 6.0 - 0.5
    return concat([lid, [v / V_MAX - 0.5, w / W_MAX, gd, wrap(goal_angle) / pi, 0.0]])
```

Goal distance/angle from ground truth: nearest point of the agent's goal region
(`physics.Simulator._goal(i)` / `jaxsim.sim._nearest_point`). Note in the doc: they get
the distance (clipped at 6 m = 48 units) and 360° LiDAR; ours gets neither.

`JaxNavController(params_path, substeps=K, range_units=RANGE)`, interface `reset(sim)`,
`act(sim, obs51)`:

- per agent keep virtual state `(v, w)` (init 0) and the GRU `h` (init 0, `first=True`
  on the first call).
- `act`: for `k in range(K)`: build obs at the virtual pose (start = the sim pose; LiDAR
  re-cast at the virtual pose with other agents frozen at their sim positions), run
  `jaxnav_net_np.step`, apply their dynamics: `v = clip(v + clip(a0 − v, −DV, DV), 0, 1)`,
  `w = clip(w + clip(a1 − w, −DW, DW), −0.6, 0.6)`, `x += v·DT·S·(cosθ, sinθ)`,
  `θ += w·DT`. After K substeps, net displacement d and new heading θ_K give our action:
  `turn = wrap(atan2(d) − θ_0) / max_turn` (or `wrap(θ_K − θ_0)` when |d| < 1e-6),
  `speed = |d| / max_speed`, both clipped. (Our sim turns first, then moves straight; the
  chord of the K-step arc is what we can reproduce.)
- Keep `(v, w)` only for active agents; zero `h` is not needed after termination.

Fidelity checks to run and report (T8 test, Mac):
1. On 200 JaxNav levels converted with T9, compare `lidar_ranges(..., quantise=...)` at the
   start poses to JaxNav's own `env._get_obs(state)[:, :200]` unnormalised: report the
   share of beams within 0.05 m (one sample) and the max error. Expected: > 95 % within one
   sample; errors only near rounded cell corners (our capsule corners, radius 1.5 units =
   0.19 m).
2. Goal distance and angle: exact match (< 1e-5) on the same levels.
3. Dynamics: drive the controller with a fixed action in an empty scene; the chord after
   K substeps must equal JaxNav's 3-step `update_state` result × S (< 1e-6).

Then `policy/jaxnav/eval_ours.py`:

```bash
python jaxnav/eval_ours.py --params <model.safetensors> --suites test4,novel,crowd4,crowd8,crowd12,crowd16 \
  --data-root ~/research/policy/data/suites --shield 0.3 --workers 32 \
  --out $ROOT/zeroshot/runs/sfl_jaxnav_seed0.csv
```

Implementation: copy `zeroshot_eval.main`'s loop; in the worker build
`Shield(JaxNavController(params), sim_cfg, 0.3)` and call `run_episode(..., record=True)`
+ `scene_extras`. Same CSV columns. Mac test: `--limit 5 --suites test4` with the T3
params → a CSV with 5 rows and finite numbers.

### T9. `policy/jaxsim/adapters/jaxnav_levels.py` + `policy/jaxnav/make_jaxnav_suite.py` (their test set as our suite)

```python
def grid_to_walls(map_data (H,W) int, S=8.0, off=6.0, half=1.5) -> list[[[x,y],[x,y]]]
def level_to_scene(map_data, pos (4,2), theta (4,), goal (4,2), sid) -> Scene
```

- Coordinates: their (x, y) in metres → ours `off + S·x`, `off + S·y` (their grid index
  `map_data[row=y, col=x]`, cell (c, r) spans [c, c+1]×[r, r+1] m; check `scale_coords` and
  `check_point_map_collision` in `maps/grid_map.py`: `pos = floor(pos)`, `map[pos[1], pos[0]]`).
- Walls: every filled cell edge whose neighbour is free (or outside) is a boundary edge.
  Merge collinear consecutive edges with the same filled side into runs. Each run becomes
  one capsule centreline inset by `half` towards the filled side; at each end, shorten by
  `half` if the corner is convex (the cell beyond the end on the filled side is free),
  lengthen by `half` if concave (that cell is filled). Result: the capsules' outer faces lie
  on the cell boundaries; convex corners are rounded with radius 1.5 units (0.19 m).
- Agents: `Agent(pos, heading=theta)`; each agent its own goal: `Region` square centred on
  its goal with half-side `2.4·√π/2 = 2.13` units (same area as their 0.3 m disc). Use
  `Agent.goal_region`; check the field name in `sim/scene.py` `Agent`.
- `layout = "jaxnav"`, `bottleneck = None` (or compute with `reachability` if cheap;
  `metrics_for` skips None).
- `make_jaxnav_suite.py --levels eval_multi_agent_10000e.pkl --n 1000 --out $ROOT/suites/jaxnav_test`:
  load the pickle (needs jaxmarl importable for the `State` class: run it in env `jaxnav`
  or the Mac sflenv), take the first 1000 (and optionally all 10 000), write
  `scene_NNNNN.json` + `suite.json` (copy the `sim` block from
  `policy/data/suites/test4/suite.json` so `check_physics` passes; set `name, n_scenes,
  scenes, layouts ["jaxnav"], agents [4,4]`).

Test: `load_suite` reads it back; `Simulator(scene).observe()` works; no agent starts
inside a wall (`_hits_static(i)` False for all); plot 3 scenes with `sim/render.py` and
eyeball them against `env.init_render` of the same levels.

Then our method on JaxNav = plain `zeroshot_eval.py` on that suite (CPU, env
`research`):

```bash
python scripts/zeroshot_eval.py --model models/e7_map_seed0/ckpt_best.pt --exit-rule orbit --shield 0.3 \
  --suites jaxnav_test --data-root $ROOT/suites --out $ROOT/zeroshot/runs/current_jaxnav_seed0.csv --workers 32
```

And the SFL agent on the same converted suite via `eval_ours.py --suites jaxnav_test`,
plus SFL in its own env on the same 1000 levels (T5 numbers). Report all three; caveats:
our dynamics, not JaxNav's; our 220°/22-unit sensor sees only 22 of their 48 units.
`e7_complete`: add an `E7_COMPLETE_CKPT` variable in the driver; when the file exists,
evaluate it the same way (flags per its own design doc).

Optional, only if time remains: retrain `e7_map` on a bank of JaxNav-generated levels
(convert 50 000 from `JaxNav.reset` with `valid_path_check=True`, pack with
`jaxsim/bank.py:pack` after raising `W` → needs a new packer since `W=32` is too small;
skip unless T1–T12 are all done).

### T10. `policy/jaxnav/train_ours.py` (part 3: their network + hyper-parameters in our sim)

New trainer modelled on `jaxsim/train_ippo.py` (read it fully; copy structure, do not
import its `main`). Differences:

- Network: their `ActorCriticRNN` (copy the flax module into this file, 512/512, same
  inits, `log_std` init 0, `LOG_DORMANCY=False` path), init via `_compat.cpu_init`.
- Hyper-parameters (theirs): `NUM_ENVS 256`, `NUM_STEPS 512`, `LR 2.5e-4` linear anneal,
  4 epochs × 4 minibatches, γ 0.99, λ 0.95, clip 0.04, value clipping with 0.04 (theirs
  clips the value too), ent 0, vf 0.5, grad norm 0.5, advantages normalised per minibatch,
  no reward scaling (they use none). Total `3e8` env-steps × agents as their budget; log
  agent-steps too.
- Curriculum = their SFL on our bank: every 50 updates, 5 × 1000 random bank levels,
  rollout with the current stochastic policy to the episode end (our max 300 steps), score
  Σ_agents p(1−p), keep the top 100; each update's envs = 128 from that buffer + 128 uniform
  from the bank. (Episodes of our sim; `train_ippo.run_levels` shows how.)
- Reward: our training reward (`progress_metric="geodesic", timeout_penalty=25`), as
  `train_ippo.py`.
- Action: our action space (turn, speed), Gaussian mean → `net.actions_to_sim` mapping as
  in `train_ippo.py` (this is training in our sim, so our dynamics apply).
- `--obs lidar`: 205 numbers from T7/T8 at each step (200 classless beams, 360°, range 48,
  quantised; own (speed, last turn) normalised; goal dist/angle; 0). `--obs ours50`: the
  50 numbers (`jnp.delete(obs51, 48, -1)`).
- Resume exactly as `train_ippo.py` (`state.pkl`, `--resume`), `log.csv`, `val.csv` on
  `/scratch/dxhu2/frontier/jaxbank/val.npz`, params saved as safetensors in their format
  (so T6/T8 load them; for `ours50`, `T8` needs a 50-number variant of the controller:
  feed `to_policy_obs(obs51)` and map the output with `actions_to_sim`).

Mac test: `--envs 8 --T 16 --total-steps 2e4 --sfl-batch 8 --sfl-batches 2 --sfl-top 4`
on `/Users/danielhu/Desktop/research/policy/data/jaxbank/` if present, else build a tiny
bank: `python jaxsim/bank.py --n 64 --out /tmp/b/train.npz` and `--n 16 --bank-seed 7
--out /tmp/b/val.npz` (env with numpy+scipy). Expected: `log.csv` rows, finite losses,
resume works (kill + rerun continues the update count). Cluster pilot: 2e7 steps, read
steps/s, then size the chain links.

### T11. `policy/jaxnav/run_jaxnav.py` (step driver) and `policy/scripts/hyper/submit_jaxnav.sh`

Driver steps (each skips finished outputs, resumes unfinished ones):

| step | env | does |
|---|---|---|
| `setup` | research (CPU) | `make_jaxnav_suite.py` (1000 levels), `reference.py` |
| `sfl --seeds s` | jaxnav (GPU) | T3 for seed s (exits 0 at once if `done.flag`) |
| `sfl_eval` | jaxnav (GPU) | T5 for seeds 0,1,2 × eval seeds 0,1; `reference.py` on ours |
| `ours_sim --obs lidar|ours50 --seeds s` | jaxgpu or jaxnav (GPU) | T10 |
| `eval` | research (CPU, 32 workers) | `eval_ours.py` for SFL params (our suites + jaxnav_test), T10 params, `zeroshot_eval.py` for e7_map(+e7_complete) on jaxnav_test; `e7_stats.py --compare current:sfl_jaxnav,...`; copy `$ROOT/{zeroshot,sfl/eval,reference.json}` and train logs to `~/research/policy/results/jaxnav/` |

The `research` env needs flax? No: `eval_ours.py` uses the numpy net (T6) and
`safetensors.numpy`. Check `safetensors` is installed in `research`
(`pip install safetensors` there if not; ask Daniel first, it is a shared env).

Launcher skeleton (copy the style of `submit_current1b.sh`):

```bash
#!/bin/bash
# bash scripts/hyper/submit_jaxnav.sh        (from ~/research/policy on the login node)
# PILOT=1 bash ... : 1 outer SFL step + 2e7 steps of ours_sim, prints speed lines
set -euo pipefail
ROOT=/scratch/$USER/jaxnav; LOGS=$ROOT/logs; MAIL=daniel.hu2@emory.edu
SEEDS=${SEEDS:-0-2}; CHAIN=${CHAIN:-3}
mkdir -p "$LOGS"; cd "$(dirname "$0")/../.."
PRE='source ~/.bashrc; conda activate research; cd ~/research/policy'
PRE_NAV='source ~/.bashrc; conda activate jaxnav; cd ~/research/policy'
DRV="python jaxnav/run_jaxnav.py --root $ROOT"
COMMON=(--mail-type=END,FAIL --mail-user=$MAIL --parsable)
GPU=(--partition=rp6b-8-gm768-c192-m2048 --gpus=1 --cpus-per-task=8 --mem=96G --time=12:00:00)
setup=$(sbatch "${COMMON[@]}" --job-name=jn_setup --partition=c64-m512 --cpus-per-task=8 --mem=32G \
  --time=02:00:00 --output=$LOGS/%x_%j.out --wrap="$PRE_NAV; $DRV --step setup")
dep=(--dependency=afterok:$setup)
for k in $(seq 1 "$CHAIN"); do                      # SFL: 3 x 12 h links per seed
  sfl=$(sbatch "${COMMON[@]}" --job-name=jn_sfl "${GPU[@]}" "${dep[@]}" --array=$SEEDS \
    --output=$LOGS/%x_%a_%j.out --wrap="$PRE_NAV; $DRV --step sfl --seeds \$SLURM_ARRAY_TASK_ID")
  dep=(--dependency=afterany:$sfl)
done
sfleval=$(sbatch ... --dependency=afterok:$sfl --wrap="$PRE_NAV; $DRV --step sfl_eval")
# ours_sim lidar and ours50: same pattern, own chains, depending on setup only
evalj=$(sbatch ... --partition=c64-m512 --cpus-per-task=32 --mem=64G --time=12:00:00 \
  --dependency=afterok:$sfleval:$oursL:$oursB --wrap="$PRE; $DRV --step eval --workers 32")
echo "setup=$setup sfl=$sfl sfl_eval=$sfleval eval=$evalj"
```

Pitfall: `afterok` on the last link fails if the run finished in an earlier link and the
later link exited 0 (fine) — but a link that times out ends `TIMEOUT` (not ok), so the
last link must have enough time. Size CHAIN from the pilot (`PILOT=1`): links needed =
ceil(hours per seed / 11). Alternatively make eval depend `afterany` and let the eval
step refuse (and say so) if a `done.flag` is missing.

`setup` needs jaxmarl to unpickle the levels, so it runs in `jaxnav` on a CPU partition
(jax falls back to CPU; set `JAX_PLATFORMS=cpu`).

Test: `bash -n` on the script; a `--dry-run` flag in the driver prints every command;
run `python jaxnav/run_jaxnav.py --root /tmp/jn --step all --dry-run` locally.

### T12. `policy/DESIGN_JAXNAV.md`

Sections: 1 Plan (parts 1–4 and why); 2 Versions (the three commits, pip freeze excerpt,
shims); 3 Reference numbers (T4 table) and the reproduction criterion; 4 Adapter
(scale S=8, K=3, obs mapping, action mapping, information advantage: goal distance +
360° + 48-unit range) and the fidelity check results (T8 1–3); 5 Retrain variants;
6 JaxNav suite conversion and its caveats; 7 GPU-hour estimate (§2 table, replaced by
pilot numbers if available); 8 Exact commands (install, pilot, full launch, check
`squeue --me`, logs path, rsync results back:
`rsync -av hyper:~/research/policy/results/jaxnav/ policy/results/jaxnav/`); 9 Resume
(rerun `submit_jaxnav.sh`; every step resumes; how to resubmit only eval); 10 What is
UNTESTED (everything that only ran on the Mac with tiny configs; GPU speed; Blackwell QR;
whether the 1-agent sampled eval set loads with 4 agents; numbers vs the paper).

---

## 5. Pitfalls (hit or expected) and fixes

- **P1 `jax.tree_map` removed** (jax ≥ 0.6) but SFL and its utils call it → `_compat.install()`
  sets `jax.tree_map = jax.tree_util.tree_map` before importing sfl.
- **P2 `jaxmarl/__init__` imports `mabrax` → `brax`** (and JaxMARL@a21c1bc pins
  `jax<=0.4.38`, `brax==0.10.3`, `scipy<=1.12`) → install jaxmarl with `--no-deps` and
  stub `brax` (`_compat.install`). Do not `pip install jaxmarl` with deps: it would
  downgrade jax.
- **P3 cuSolver QR fails on Blackwell with jax 0.7.2** (it broke `jaxsim/net.py` on
  11 Dec; fixed there by host-side numpy QR). Flax `orthogonal` init uses QR → init on
  CPU (`_compat.cpu_init`).
- **P4 torch + CUDA-jax in one env** breaks cuBLAS/cuSolver on Blackwell → env `jaxnav`
  has no torch; eval (torch for e7 checkpoints) runs in `research` on CPU.
- **P5 matplotlib ≥ 3.10 removed `tostring_rgb`** (used by `log_buffer`) → pin
  `matplotlib<3.10` and drop `log_buffer` anyway.
- **P6 Latest JaxMARL (2026) rewrote `jaxnav/`** (goal-distance limits, typing) and
  requires Python ≥ 3.11 → pin a21c1bc; its changes vs Dec 2024 (`69e1888`) are default
  values only, and the SFL config passes all of them explicitly.
- **P7 Hydra** writes `outputs/` into the cwd and needs `--config-path` when the script
  moves → pass `hydra.run.dir` and `--config-path`.
- **P8 the pickled eval levels** contain JaxNav `State` dataclasses → unpickle only with
  jaxmarl importable (env `jaxnav` / sflenv).
- **P9 Their training does not resume**; a 12 h link would lose everything → T3 resume
  with full TrainState + env state + rng. Prove bit-identity on the Mac.
- **P10 `afterok` vs `afterany`** in chains: links `afterany`, the eval `afterok` on the
  last link (see T11).
- **P11 `sys.path` collision**: `jaxsim/bank.py` puts `policy/` first, so `import wallmap`
  gets the numpy module; use `from jaxsim import wallmap` if you need the JAX one.
- **P12 vmapped while_loops pay for the slowest lane** (JaxNav's test-case sampler uses
  `while_loop`) → fine for their training; for T10's bank-based training there is none.
- **P13 Our step = turn then straight move**; their unicycle integrates an arc → the
  controller uses the chord of K substeps (T8). Document it.
- **P14 Spawn safety after conversion**: our wall capsules have rounded corners; an agent
  spawned at a cell centre is 4 units from the cell edge, i.e. ≥ R + 0 from the capsule
  face; check `_hits_static` at spawn (T9 test).
- **Licences.** SFL, JaxMARL, JaxUED: Apache-2.0: vendoring `sfl_train.py` is allowed
  with the header notice and a note of changes; keep a copy of their LICENSE text
  reference in DESIGN_JAXNAV.md. Their shipped result CSVs are Apache-2.0 too; commit only
  derived summaries. **No trained weights of anyone else are committed.** Long et al.
  2018 (Acmece repo) has **no licence**: never commit its weights or code (other session's
  scope anyway). MIT repos (HEIGHT, RL-RVO-Nav): not part of this brief.
- **Git hygiene.** Commit on `claude/hopeful-hopper-f7e7c7` only; no push, no merge. Do
  not commit `policy/data/`, `/scratch` outputs, or checkpoints. Never use bare
  `git stash`.

---

## 6. Verification checklist (sanity numbers)

Local (Mac):
- [ ] T2: `JaxNav(num_agents=4).agents` prints 4 names on jax 0.7.2.
- [ ] T3: tiny run finishes; interrupted + resumed run gives identical final params
      (`np.allclose`, atol 0). `diff` vs upstream shows only `# [ours]` hunks.
- [ ] T4: 5 groups summarised; MA-Learnability best at small-α CVaR. Paste the table.
- [ ] T5: 1000-row CSV from tiny params.
- [ ] T6: numpy vs flax mean action max |diff| < 1e-5.
- [ ] T7: sector-mode LiDAR equals `sim.observe()` rays (< 1e-4).
- [ ] T8: LiDAR fidelity > 95 % of beams within one 0.05 m sample; goal dist/angle exact;
      3-substep chord equals JaxNav `update_state` × 8.
- [ ] T9: suite loads, no agent spawns in a wall, plots match.
- [ ] T10: tiny training logs, resumes.
- [ ] T11: `bash -n` ok; driver `--dry-run` lists every command; paths only under
      `/scratch/$USER/jaxnav` and `~/research/policy/results/jaxnav`.

Cluster (only if `ssh -O check hyper` is up; otherwise mark UNTESTED):
- [ ] T1 GPU smoke test prints `CudaDevice`, matmul, QR shape.
- [ ] `PILOT=1` job: SFL outer-step time and env-steps/s; T10 agent-steps/s and peak GPU
      memory. Compute hours per seed; set `CHAIN`.
- After the real runs (Daniel, after 16 Dec): our SFL 3-seed mean win rate on the 10 000
  levels within ~2 std of the authors' `MA-Learnability mean_win` (T4); CVaR curve of the
  same shape. If far below, first suspect version drift (P6) or the `EVAL_SAMPLED_SET_PATH`
  override, not the algorithm.

---

## 7. Local vs cluster

| Work | Where |
|---|---|
| T0, T2–T10 code and tiny tests, T12 | Mac |
| T1 env build, GPU smoke test, pilot | Cluster, via `ssh hyper` only when the master socket is up; build on the login node is fine (pip), tests via `srun` |
| Full SFL training (3 seeds), their eval, T10 full runs, final CPU eval | Cluster, the single 16 Dec submission (`submit_jaxnav.sh`), launched by Daniel |

Final report to the starting session (Chinese, short): what is committed (hashes), what
ran where, what is UNTESTED, and the exact two commands for Daniel on 16 Dec:

```bash
cd ~/research/policy && bash jaxnav/install_env.sh        # once, if env jaxnav is missing
cd ~/research/policy && bash scripts/hyper/submit_jaxnav.sh
```
