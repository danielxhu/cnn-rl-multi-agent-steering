# E7 complete in JAX — design, port check, speed, HyPER launch

Status: implemented 12–13 Dec 2026 on branch `claude/jovial-tharp-286ed6`
(not merged, not pushed). Port check passes in float64 (§3); Mac sanity run
of 3 M steps learns and evaluates end to end (§4.1). GPU speed: not measured
(no cluster access from here); estimate and the pilot in §4–5. One rule
change to the filter with est_ema (§2.3). Replaces the planned plain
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

### 2.3 Rule change: separate clearance levels for agent points (13 Dec)

Found while testing training with the filter. The 25 Nov filter has one
point set and two levels: keep `R + 0.3`, else `R + 0.05`, and an agent
already closer than `R + 0.05` to *any* point only must not get closer. With
est_ema, a neighbour's ring points (radius R round its estimated centre)
often lie within `R + 0.05` of the agent, which then drops to "not closer"
for **all** points, walls included, and can be let into a wall.

| JAX, 256 training levels, goal-biased random actions, 300 steps (1,246 agents) | goal | static crash | agent crash |
|---|---|---|---|
| no filter | 275 | 709 | 262 |
| filter, rays only (`none`) | 816 | **0** | 392 |
| filter + est_ema, joint levels (DESIGN_SHIELD §4 rule) | 853 | **35** | 318 |
| filter + est_ema, split levels (now) | **865** | **0** | 340 |

The numpy evaluation in DESIGN_SHIELD §4 shows the same effect, small with a
trained policy: static crashes 0.00 % (rays) vs 0.01–0.03 % (est / est_ema).
With the near-random policy of early training it is 2.8 % of agents, so it
matters for training with the filter.

Now (numpy and JAX, `agent_motion` ≠ `none` only): the static points (wall and
obstacle hits, joining points) and the agent points (agent ray hits + rings)
are two sets, each with its own levels (`R + 0.3` / `R + 0.05`, or "not
closer" when the agent is already inside that set's `R + 0.05`); a step must
satisfy both. `agent_motion = "none"` is unchanged (one set), so every
earlier result stands. `scripts/agent_predict_test.py` keeps the old joint
rule. Effect on a trained policy
(e7_map seed 0, orbit rule, filter 0.3 + est_ema, numpy, 1000 scenes each):

| | test4 success / agent / static crash (%) | crowd16 success / agent / static crash (%) |
|---|---|---|
| joint levels (`agent_predict_test.py`) | 99.02 / 0.15 / 0.03 | 97.92 / 1.03 / 0.05 |
| split levels (`shield.py` now) | **99.05** / 0.15 / **0.00** | **97.94** / 1.03 / **0.00** |

The wall crashes go and nothing else moves. (Seed 0 alone is better than the
3-seed means of DESIGN_SHIELD §4.)

## 3. Port check (Mac CPU)

`jaxsim/port_check.py --wallmap --visit 2 --shield 0.3 --shield-motion
est_ema --policy <e7_map seed 0 weights> --noise 0.1`: numpy `Simulator` +
`WallMemory(visit 2)` + `Shield(est_ema)` beside the JAX simulator +
`jaxsim/wallmap.py` + `jaxsim/shield.py`, same scenes, same policy actions.
Per active agent-step: downhill and bearing columns (as DESIGN_JAX_E7 §3),
the filtered action (mismatch > 1e-6) and the edited flag. Both sides then
step with the numpy filtered action.

| scenes | exit rule | precision | agent-steps | downhill / bearing mismatches | filter edits numpy / JAX | filter action / flag mismatches | exit switches numpy / JAX |
|---|---|---|---|---|---|---|---|
| training 300 | enclosed | float64 | 65,452 | **0 / 0** | 670 / 670 | **0 / 0** (worst 1e-15) | 0 / 0 |
| crowd8 300 (8 agents) | enclosed | float64 | 92,507 | **0 / 0** | 1,264 / 1,264 | **0 / 0** | 0 / 0 |
| novel 500 | orbit | float64 | 185,318 | 2 (0.001 %) / 0 | 2,188 / 2,188 | **0 / 0** | **393 / 393** |
| training 300 | enclosed | float32 | 63,814 | 79 (0.12 %) / 0 | 759 / 759 | 8 (0.013 %) / 0 | 0 / 0 |

(The joint-level rule of §2.3 gave the same counts before the change; the
split changes nothing on these runs, as no agent here was inside a ring and
near a wall at once.)

The filter port is exact in float64: same edited agent-steps, same actions to
1e-15, on scenes with up to 8 agents where est_ema matters (crowd8: 1.4 % of
agent-steps edited). The two float64 downhill mismatches on novel come from
the visit cost: no raster difference, field values that differ by 7.6e-6
between the codes (both float32 fields) and, with the integer visit costs
added, become a near-tie in the steepest-descent choice. The float32 rows are
the frame-face raster cells and descent near-ties of DESIGN_JAX_E7 §3 (in all
listed cases the differing raster cells are all on the frame faces), plus 8
filter actions (0.013 %) where a candidate's clearance sits within float32
rounding of `R + margin` (e.g. turn −1.0 vs −0.8 at the same speed). Neither
is a port bug; evaluation always runs numpy.

## 4. Speed (Mac CPU) and GPU-hour estimate

`jaxsim/bench_wm.py --complete`: E envs × 8 agents, goal-biased random
actions, no network; e7_map's environment (wall map) against e7_complete's
(wall map + visit cost + filter with est_ema). Mac CPU, float32, idle:

| envs | environment | chunk | agent-steps/s | ms per env-step |
|---|---|---|---|---|
| 2048 | simulator only | – | 167,091 | 38 |
| 2048 | e7_map (wall map) | 0.02 | 4,497 | 1,412 |
| 2048 | **e7_complete** | 0.02 | **3,305** | 2,323 |
| 256 | e7_map | 0.05 | 2,411 | 333 |
| 256 | e7_complete | 0.05 | 1,925 | 469 |

(256 envs: measured with two port checks running; same load for both rows.)

**Slowdown: 1.36× per agent-step at 2048 envs** (1.25× at 256). Per env-step
it is 1.6×, but the filter keeps more agents alive (fewer crashes), and the
cost of training is per agent-step. The filter (804 points × 45 swept
segments per agent, no loops) costs about 0.65× the wall map on the CPU; on a
GPU it is dense elementwise work and should cost relatively less than the
wall map's while-loops. With the network and PPO update (`train_ippo.py`, 64
envs, SFL on) the Mac trains e7_complete at ~3,000–3,600 agent-steps/s.

**GPU estimate** (not measured; the pilot measures it). Known: the frontier
arm (simulator + SFL, no wall map) ran 1 B in 43 min on the GPU at ~445 k
agent-steps/s (`results/frontier/train/frontier_seed*/log.csv`), 2.7× the
Mac's simulator-only bench. If the wall map kept its Mac cost ratio (37×
the simulator), e7_map would run ~12 k/s and e7_complete ~8.8 k/s on the
GPU: **~32 h per seed, ~95 GPU-h for 3 seeds** (worst case). If the GPU
handles the wall map 3–5× better than that ratio (likely for the dense
dilations and scans), 27–45 k/s: **6–10 h per seed, 20–30 GPU-h**. The chain
is sized for the worst case with margin: 8 × 12 h links (96 h) per seed;
links after a finished seed exit at once and cost nothing. Eval: ~0.5–0.8 s
per scene in numpy with the filter + est_ema (crowd16 the slowest); 13 arms ×
3 seeds × 5,506 scenes ≈ 30–60 core-hours, ~1–2 h on 32 cores per variant.

If the pilot shows < 3 k agent-steps/s (1 B > 96 h): `STEPS=5e8` (set before
the first link; the learning rate anneals over it) or `CHAIN=12`.

## 4.1 Mac sanity run (13 Dec)

`train_ippo.py --recipe e7_complete --envs 64 --total-steps 3e6`
(2,000-level bank, 256-level val bank, SFL candidates 256 / buffer 128),
~3,300 agent-steps/s, 15 min. JAX validation success (deterministic, with
the filter): 0.85 at 0.24 M, 0.87 at 0.5 M, 0.92 at 1.7 M, 0.95 at 2.9 M;
`shield_edit_rate` 0.22 at the first update → 0.17 at the tenth. Exported
(`export_ckpt.py`: visit 2, shield 0.3, est_ema picked up from `args.json`)
and run by the numpy stack (`zeroshot_eval.py --exit-rule orbit`, no filter
flag: as trained), first 200 scenes:

| suite | success | agent crash | static crash | timeout | loop |
|---|---|---|---|---|---|
| test4 | 96.75 | 3.25 | 0.00 | 0.00 | 1.38 |
| crowd16 | 92.59 | 7.41 | 0.00 | 0.00 | 2.32 |

After only 3 M steps it is already near e7_map + filter (97.2 on test4); the
remaining failures are agent crashes, which longer training should lower. No
wall crashes anywhere, as the filter promises. `--resume` with the filter
state in the carry: checked (smoke run, resumed from update 2).

## 5. Launch on HyPER (16 Dec)

Prerequisites: the frontier setup has run (`/scratch/$USER/frontier/jaxbank/
{train,val}.npz`, `suites/val`); this branch checked out in `~/research`
(`git fetch && git checkout claude/jovial-tharp-286ed6`, or rsync from the
Mac); conda envs `jaxgpu` (training) and `research` (eval) as for the
frontier arm; `policy/data/suites/{test4,novel,crowd4,...,crowd16}` present.

```bash
cd ~/research/policy
DRY=1 bash scripts/hyper/submit_e7_complete.sh       # print every sbatch line, submit nothing
PILOT=1 bash scripts/hyper/submit_e7_complete.sh     # optional, 2 h: bench + 20 M steps (do it 14-15 Dec if possible)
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

Pilot output (`logs/e7c_pilot_<job>.out`): the bench lines (`wallmap on,
chunk c` = e7_map, `e7_complete ... chunk c`) give the GPU slowdown and the
best chunk: then `WM_CHUNK=<best> bash scripts/hyper/submit_e7_complete.sh`.
`steps/s` and `peak GPU … GB` follow at every validation line. 1 B takes
1e9 / (steps/s) s; if that is > 96 h, use `STEPS=5e8` or `CHAIN=12`.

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
