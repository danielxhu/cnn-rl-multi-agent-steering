# E7 complete in JAX — design, port check, speed, HyPER launch

Status: implemented 12–13 Dec 2026 on branch `claude/jovial-tharp-286ed6`
(not merged, not pushed). Port check passes in float64 (§3). GPU speed:
measured by the pilot (§5), not here. Replaces the planned plain
`current1b` arm (DESIGN_JAX_E7.md), whose code stays.

## 1. What the arm is

One policy that contains everything shown to help so far, trained 1 B
agent-steps in JAX, 3 seeds:

| part | source | in training | at evaluation |
|---|---|---|---|
| wall map (E7 memory + height-field direction) | DESIGN_E7 §1, `jaxsim/wallmap.py` | yes | yes (numpy `WallMemory`) |
| visit cost W = 2 | DESIGN_E7 §14.3 (u_trap +5.2) | yes (`--wallmap-visit 2`) | yes (as trained) |
| safety filter, margin 0.3, `stuck = rotate` | DESIGN_SHIELD §1–2 | yes, in the env (`--shield 0.3`) | yes (as trained) |
| `est_ema` neighbour motion in the filter | DESIGN_SHIELD §4 (agent crashes −66…−86 %) | yes (`--shield-motion est_ema`) | yes (as trained) |
| SFL curriculum | DESIGN_FRONTIER §2 | yes (`--sfl-rho 0.5`, as the frontier arm) | – |
| GRU 128, bearing-only obs (52 numbers) | e7_map | yes | yes |

`python jaxsim/train_ippo.py --recipe e7_complete ...` sets all of it unless a
flag is given: `--wallmap on --wallmap-visit 2 --shield 0.3 --shield-motion
est_ema --shield-penalty 0 --hidden 128` (SFL defaults of the frontier arm).
The exit rule in training is `enclosed` (as e7_map); evaluation uses the
orbit rule, as for `current` and `current1b`.

**Penalty 0** (decision for this run): the filter is part of the
environment and is always on at evaluation, so relying on it is not a
failure; a penalty would reward avoiding edits that are often harmless. The
flag exists (`--shield-penalty P`) if a later ablation wants it.

## 2. What was built

### 2.1 `est_ema` in numpy (`policy/shield.py`)

`Shield(..., agent_motion="none" | "est" | "est_ema")`, default `"none"`
(every earlier result unchanged). The rule is the one of
`scripts/agent_predict_test.py` (DESIGN_SHIELD §4), moved into the class:
agent ray hits → blobs (adjacent sectors, hit points < 2R + 0.5 apart);
centre = mean of hit points pushed R along their rays; velocity = centre −
nearest centre of this agent's previous step (gate 7), EMA 0.5, clamped to
`max_speed`; 3 × 12 ring points at radius R round centre + {0, 0.5, 1} v;
ray hits kept. Per-agent blob memory, cleared by `begin`. Check: the new
class and the test script's `est` / `est_ema` give identical trajectories
(12/12 crowd16 scenes each, e7_map seed 0, orbit).

Exposed everywhere a filter is built:

| where | flag / field |
|---|---|
| `evaluate.py` | `--shield-motion {none,est,est_ema}` (default: as trained, else none) |
| `scripts/zeroshot_eval.py` | `--shield-motion` (same default) |
| `scripts/run_frontier.py --step eval` | `--eval-variant {filter,est_ema}`: `est_ema` re-evaluates **every** arm with filter 0.3 + est_ema into `zeroshot_est_ema/` → `results/frontier_est_ema/` |
| `train.py` (torch) | `--shield-motion` → `EnvConfig.shield_motion` |
| checkpoints | `EnvConfig.shield_motion`; `evaluate.trained_motion` |

### 2.2 JAX ports

**Visit cost** (`jaxsim/wallmap.py`, `wm_params(visit=W)`): `WM.visits`
(N, 50, 50) float32; each step, every active agent with a field adds W to
its field cell, and the descent runs on field + visits (both float32, as the
reference). Off (None) when W = 0, so e7_map is unchanged.

**Safety filter** (`jaxsim/shield.py`): `shield_params(cfg, margin,
agent_motion)`, `reset(SP, st)`, `apply(SP, st, state, obs, actions)` per
env, `vmap` over envs. Fixed-size, masked point set per agent: 16 obstacle +
16 wall hits, 2 × 15 × 6 joining points, 16 agent hits, and with est_ema 16
blobs × 36 ring points (every possible blob, none dropped) = 804 points; 45
swept segments (the wanted step + 11 turns × 4 speeds) against all of them.
Same order of operations as numpy: candidates speeds-outer / turns-inner,
first minimum wins, sequential blob sums; both clearance levels evaluated
and selected (`R + margin`, then `R + 0.05`, or "not closer" when already
inside); `rotate` with the committed escape side. Only `stuck = rotate` is
ported (the trained rule).

**In the training step** (`train_ippo.py`, as `env.MultiAgentEnv.step` with
`EnvConfig.shield`): network sample → `actions_to_sim` → filter (on the
current observation's 48 ray columns and the true pose) → simulator. PPO
stores the sampled action and its log-probability; the filter is part of the
environment. `--shield-penalty` is subtracted per edited agent-step. The
filter state lives in `Carry.sh` and is reset with the scene. Validation and
SFL scoring run with the filter, as `evaluate.trained_shield` does for torch.
`log.csv` gets a `shield_edit_rate` column (edited / alive agent-steps).

**Export** (`jaxsim/export_ckpt.py`): reads `wallmap_visit`, `shield`,
`shield_penalty`, `shield_motion` from `args.json` into the `EnvConfig`, so
`evaluate.py` / `zeroshot_eval.py` rebuild `WallMemory(visit=2)` and wrap the
policy in `Shield(0.3, agent_motion="est_ema")` without any flag. Checked on
a Mac smoke run: the exported controller is `gru+shield0.3+est_ema`, visit 2.

## 3. Port check (Mac CPU)

`jaxsim/port_check.py --wallmap --visit 2 --shield 0.3 --shield-motion
est_ema --policy <e7_map seed 0 weights> --noise 0.1`: numpy `Simulator` +
`WallMemory(visit 2)` + `Shield(est_ema)` beside the JAX simulator +
`jaxsim/wallmap.py` + `jaxsim/shield.py`, same scenes, same policy actions.
Per active agent-step: downhill and bearing columns (as DESIGN_JAX_E7 §3),
the filtered action (mismatch > 1e-6) and the edited flag. Both sides then
step with the numpy filtered action.

PORT_TABLE

## 4. Speed (Mac CPU) and GPU-hour estimate

SPEED_TABLE

## 5. Launch on HyPER (16 Dec)

Prerequisites: the frontier setup has run (`/scratch/$USER/frontier/jaxbank/
{train,val}.npz`, `suites/val`); this branch checked out in `~/research`
(`git fetch && git checkout claude/jovial-tharp-286ed6`, or rsync from the
Mac); conda envs `jaxgpu` (training) and `research` (eval) as for the
frontier arm; `policy/data/suites/{test4,novel,crowd4,...,crowd16}` present.

```bash
cd ~/research/policy
DRY=1 bash scripts/hyper/submit_e7_complete.sh       # print every sbatch line, submit nothing
PILOT=1 bash scripts/hyper/submit_e7_complete.sh     # optional, 2 h: bench + 20 M steps
bash scripts/hyper/submit_e7_complete.sh             # the whole unattended chain
```

To make the eval wait for the frontier/compromise chains too (so it
evaluates their final checkpoints): `AFTER=<jobid>:<jobid> bash
scripts/hyper/submit_e7_complete.sh` (the job ids printed by their
launchers).

The chain:

1. `e7c_train`: array over seeds 0-2, `CHAIN` = 8 links of 12 h on 1 GPU
   each (96 h budget per seed), `afterany` between links. Each link runs
   `run_frontier.py --step e7_complete`, which resumes from `state.pkl` and
   exits at once when the seed has 1 B steps. Params kept at 50 M / 200 M /
   500 M (`params_<n>.npz`), best (val) and last.
2. `e7c_eval`: `afterany` on the last training link (+ `AFTER`), CPU, 32
   cores, `EVAL_CHAIN` = 2 links of 12 h. `run_frontier.py --step eval
   --eval-variant est_ema`: exports e7_complete (best, 50M, 200M, 500M) and any
   frontier / current1b params, evaluates every arm that exists (e3_both,
   current, compromise, frontier + milestones, current1b, e7_complete +
   milestones) with filter 0.3 + est_ema on test4, novel, crowd4-16, then
   `e7_stats.py` with the comparisons below. Output `$ROOT/zeroshot_est_ema/`
   and `~/research/policy/results/frontier_est_ema/`. `EVAL_BOTH=1` also runs
   the plain-filter variant (`zeroshot/`).
3. `e7c_copy`: `afterany` on the eval; copies `zeroshot_est_ema/`,
   `zeroshot/`, the e7_complete `log.csv` / `val.csv` / `args.json` /
   `params_*.npz`, the exported checkpoints and the Slurm logs to
   `~/research/policy/results/e7_complete/`.

Every job ends with a mail (END / FAIL) to daniel.hu2@emory.edu.

## 6. If something fails

| symptom | what to do |
|---|---|
| a training link FAILED (not TIMEOUT) | read `logs/e7c_train_<seed>_<job>.out`; fix; rerun `SEEDS=<k> bash scripts/hyper/submit_e7_complete.sh` (resumes from `state.pkl`) |
| all links used, seed below 1 B | `CHAIN=4 SEEDS=<k> bash scripts/hyper/submit_e7_complete.sh` (resumes; eval and copy follow again) |
| out of GPU memory | `WM_CHUNK=0.02` (smaller batches of field work) and rerun; resumes |
| eval died / incomplete | `EVAL_ONLY=1 bash scripts/hyper/submit_e7_complete.sh`; finished CSVs are skipped |
| one model's eval CSV is broken | delete `$ROOT/zeroshot_est_ema/runs/<name>.csv`, `EVAL_ONLY=1 ...` |
| copy job missed something | rerun `EVAL_ONLY=1 EVAL_CHAIN=1 ...` (eval skips everything, then copies) |
| without Slurm (one GPU) | `python scripts/run_frontier.py --root /scratch/$USER/frontier --step e7_complete --seeds 0` |

`state.pkl` is written atomically at every validation (25 updates), so a
killed link loses at most 25 updates.

## 7. What to check when results arrive

In `~/research/policy/results/e7_complete/`:

1. **Training ran to the end**: `train/e7_complete_seed*/log.csv` last
   `agent_steps` ≥ 1e9; `params_50000000.npz`, `params_200000000.npz`,
   `params_500000000.npz` exist.
2. **Learning curve**: `val.csv` success rising (the e7_map Mac sanity run
   reached ~0.6 val success at 1.5 M steps); no collapse late in training
   (`log_std_*` not exploding, `approx_kl` < ~0.05).
3. **Filter use**: `shield_edit_rate` in `log.csv` should fall over training
   (the policy learns to need the filter less even with penalty 0). If it
   stays > 20 %, the policy leans on the filter; compare its test success
   with and without the filter (`evaluate.py --shield-motion none`, or a
   numpy eval without the filter needs a manual config edit).
4. **Main comparison** (`zeroshot_est_ema/table_stats.md` and `stats.json` from `e7_stats.py`,
   all arms with filter 0.3 + est_ema): `current_vs_e7_complete`,
   `frontier_vs_e7_complete`, `compromise_vs_e7_complete`, and milestones
   `e7_complete50M_vs_e7_complete` etc. Look at success, agent crash,
   timeout and loop, per suite; the CIs are paired scene bootstraps.
   Expectation: e7_complete ≥ current on test4 / crowd; the visit cost should
   show on novel u_trap; est_ema in training may lower crowd agent crashes
   beyond the eval-only est_ema.
5. **Scale vs recipe**: `e7_complete50M` vs `current` (both ~50 M) separates
   the recipe from the 20 × more steps.
6. Sanity: every arm has 3 seeds in `zeroshot_est_ema/runs/` (6 suites,
   5,506 scenes each); missing arms simply did not exist at eval time.

## 8. Files

- new: `jaxsim/shield.py`, `scripts/hyper/submit_e7_complete.sh`, this file
- changed: `shield.py` (`agent_motion`), `evaluate.py`, `scripts/zeroshot_eval.py`,
  `scripts/run_frontier.py` (`e7_complete` arm, `--eval-variant`, missing
  arms skipped), `policyconfig.py` (`shield_motion`), `env.py`, `train.py`,
  `jaxsim/wallmap.py` (visit cost), `jaxsim/train_ippo.py` (filter, visit,
  recipe), `jaxsim/export_ckpt.py`, `jaxsim/port_check.py` (`--visit`,
  `--shield`), `jaxsim/bench_wm.py` (`--complete`)
