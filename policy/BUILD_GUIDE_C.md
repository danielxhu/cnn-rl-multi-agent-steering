# Build guide C: published baselines (Long 2018, HEIGHT, RL-RVO-Nav) and classical baselines (TTC, social force)

Written 13 Dec 2026 by the session on branch `claude/sad-knuth-db3f6c`. It is for an
agent that knows nothing about this repo and must finish the brief alone.
**Hard deadline: everything ready to submit by the end of 15 Dec 2026.** Daniel
launches one Slurm chain on 16 Dec and leaves on 17 Dec with no Claude access.

Every fact below was read from the upstream code on 12 Dec 2026, unless it is marked
**[assumption]** or **[unverified]**.

---

## 0. Goal and definition of done

### 0.1 The brief

There are three published methods with released weights:
- Long et al. 2018 (unofficial weights);
- HEIGHT (T-ASE 2026);
- RL-RVO-Nav (RA-L 2022).

For each method:
- **(a) Sanity check.** Fetch the code and weights with a script that pins the commit
  and checks a checksum. Show that their own demo or eval roughly reproduces their
  reported numbers.
- **(b) Adapter.** Map our simulator state to their inputs and their action to ours.
  Document every place where the adapter gives them more information than our
  policy gets.
- **(c) Controller.** It must be usable by `policy/scripts/zeroshot_eval.py` on the
  suites test4, novel, crowd4, crowd8, crowd12 and crowd16, with and without safety
  filter 0.3.
- **(d) Retraining recipe.** Their architecture trained in our simulator. Use JAX
  where that is cheap and torch on the GPU where it is not (HEIGHT). Give a GPU-hour
  estimate.

There are two classical baselines, TTC (Karamouzas 2014) and social force (Helbing
1995):
- implement each as a controller next to ORCA;
- tune each with CMA-ES on the training layouts, as a CPU job.

**Priority:**
1. zero-shot evaluation of all three methods;
2. the classical baselines;
3. retraining.

If time runs out, ship items 1 and 2 and leave item 3 as documented recipes.

### 0.2 Files that must exist when done

All are on branch `claude/sad-knuth-db3f6c`, committed. Do not push and do not
merge to main.

| File | What |
|---|---|
| `policy/baselines/__init__.py` | empty |
| `policy/baselines/fetch.py` | clones the pinned commits, downloads the weights, verifies SHA-256, writes into `$BASELINES_EXT` (default `policy/baselines/_ext/`, gitignored) |
| `policy/baselines/common.py` | `Scale`, beam casting, neighbour lists, action conversion (§3) |
| `policy/baselines/long2018.py` | `LongNet` (our own re-implementation, same state-dict names) + `LongController` |
| `policy/baselines/height.py` | `HeightNet` (re-implementation, same state-dict names) + `HeightController` |
| `policy/baselines/rlrvo.py` | `RvoNet` + `RvoController` |
| `policy/baselines/third_party/rl_rvo_nav/` | MIT-licensed copies of `rvo_inter.py`, `reciprocal_vel_obs.py`, and their `LICENSE` |
| `policy/baselines/classical.py` | `TTCController`, `SocialForceController` |
| `policy/baselines/cmaes.py` | minimal CMA-ES (numpy; no `cma` package on the cluster or the Mac) |
| `policy/baselines/tune_classical.py` | CMA-ES driver; writes `best_params.json` |
| `policy/baselines/sanity/long_circle.py` | Long circle-crossing harness (their Stage demo needs ROS, so it is re-implemented) |
| `policy/baselines/sanity/rvo_own_test.py` | runs RL-RVO-Nav's own `post_train.policy_test` (CPU, py3.8 env) |
| `policy/baselines/sanity/height_own_test.sh` | runs HEIGHT's own `test.py` (CPU, py3.8 conda env, pybullet) |
| `policy/baselines/sanity/height_net_equiv.py` | checks that our `HeightNet` equals their module on random inputs |
| `policy/baselines/retrain_jax.py` | JAX PPO for the Long CNN and the RL-RVO biGRU in our JAX sim |
| `policy/baselines/retrain_height_torch.py` | torch PPO for HEIGHT on our numpy env (GPU for the network) |
| `policy/baselines/run_baselines.py` | step driver for the chain (`--step fetch|sanity|zeroshot|tune|classical_eval|retrain_*|collect`), resumable |
| `policy/scripts/hyper/submit_baselines.sh` | the one unattended Slurm chain (§6) |
| `policy/DESIGN_BASELINES.md` | per-method status (verified / partly / untested), adapter fidelity notes, exact commands, resume steps |
| small edits: `policy/evaluate.py`, `policy/scripts/zeroshot_eval.py`, `.gitignore`, `policy/tests/run_tests.py` | §2.4 |

### 0.3 Outputs and where they land

- The chain writes under `/scratch/$USER/baselines/` (Slurm logs in `logs/`).
- Its last step copies `results/` to `~/research/policy/results/baselines/`. That is
  `/users/dxhu2/research/policy/results/baselines/`, with this layout:
  - `zeroshot/<method>_<variant>[_shield0.3].csv`: one per-scene CSV per
    controller, written by `zeroshot_eval.py`;
  - `sanity/<method>.txt`: their numbers next to ours;
  - `tune/<ttc|sf>/best_params.json` and `tune/<ttc|sf>/history.csv`;
  - `retrain/<method>_seed<k>/`: checkpoints, plus `zeroshot/` CSVs of the retrained
    policies;
  - `summary.md`: one table of success / collision / timeout per suite.

### 0.4 Done means

1. `python tests/run_tests.py` passes, including the new baseline tests (§7).
2. Locally, with `--limit 5` on test4, each of these runs and writes a CSV:
   `zeroshot_eval.py --model baseline:long`, `baseline:height`, `baseline:rlrvo`,
   `baseline:ttc` and `baseline:sf`.
3. `bash -n policy/scripts/hyper/submit_baselines.sh` is clean. A dry run, using
   `DRY=1` to echo the `sbatch` lines, prints the whole chain.
4. If the cluster socket is up, the chain has been smoke-tested with tiny sizes
   (`SMOKE=1`) and every step exited 0.
5. `DESIGN_BASELINES.md` states the honest status of each item.
6. Daniel gets a report in Chinese that says what is unfinished.

---

## 1. Current state (13 Dec 2026)

**Done.** These are research notes only. **No code file is written and nothing is
committed except this guide.**
- Upstream code was cloned and read; §4 holds the facts.
- Weights were downloaded once and their checksums recorded (§4).

The scratch copies below are on Daniel's Mac and may be wiped. `fetch.py` must
recreate them.
- Clones are in `/private/tmp/claude-501/s/638419375473/scratchpad/up/`.
- A py3.8 venv with torch 2.2.2, gym 0.26.2 and numpy 1.23.5 is at
  `.../scratchpad/venv38`, made with `uv venv -p 3.8`. IR-SIM v2.5 and RL-RVO-Nav's
  `gym_env` are installed editable in it.

**Half done.** The RL-RVO own-test runner script was written in the scratchpad
(`.../scratchpad/runners/rvo_test.py`) but never run. Daniel declined that run
(reason unknown), so do not run their pickled-args loader locally without asking.
Build the args from `pre_train.txt` instead (§4.3) and run it in the cluster chain.

**Not started:** everything in §0.2.

Rough progress on the brief is about 15 %: research done, no deliverable.

**Repo state.**
- Base commit: `a3ca1be` (`DESIGN_JAX_E7: launch notes`).
- The branch also contains `8899787` (JAX E7 port) and `080a6b5`.
- Other sessions work in parallel:
  - E7 in `policy/jaxsim/` and `policy/shield.py`;
  - SFL/JaxNav in `policy/jaxnav/` and `policy/jaxsim/adapters/jaxnav*`.

  Do not edit their files. Keep your code in `policy/baselines/`. Touch
  `evaluate.py` only for the registry hook.

---

## 2. Repo facts you need

### 2.1 Layout and environments

**Imports.**
- `sim/` holds the simulator: `config.py`, `physics.py`, `scene.py`,
  `reachability.py`, `layouts.py`.
- `policy/` holds RL and evaluation.
- Every `policy/` module starts with `import _paths  # noqa: F401`, which appends
  `sim/` to `sys.path`. Then `from physics import Simulator` works.
- New modules in `policy/baselines/` must first insert `policy/` into the path:
  `sys.path.insert(0, str(Path(__file__).resolve().parents[1]))`, then `import _paths`.
- No module name may clash with `sim/` (`config`, `scene`, `physics`, …).

**Mac Python environments.**
- There is no `python` on PATH. `python3` is 3.14 without numpy.
- `/Users/danielhu/Desktop/research/pilot/.venv/bin/python` has torch 2.12, numpy
  2.5 and cv2, and no scipy. Use it for evaluation.
- `/Users/danielhu/Desktop/research/jaxenv/.venv/bin/python` has jax and optax, but
  no torch and no flax.
- `uv` is at `~/.local/bin/uv`.

**Suites.** They are not in the worktree (gitignored). Use
`--data-root /Users/danielhu/Desktop/research/policy/data/suites`, which holds
`test4 test_mixed novel crowd4 crowd8 crowd12 crowd16`. On HyPER they are at
`~/research/policy/data/suites`.

### 2.2 Simulator facts (`sim/config.py`, `sim/physics.py`)

**World and agents.**
- World: 100 × 100 units, origin bottom-left, y up.
- Agent radius 2.
- `max_speed` 2.5 units/step, `max_turn_deg` 25, `max_steps` 300.
- Walls are capsules of thickness 3, so `wall_half` is 1.5. Obstacles are discs of
  radius 4–10.

**Sensor.** FOV 220°, range 22, 16 sectors.

**Action.** `(turn ∈ [-1, 1], speed ∈ [0, 1])`.
- The heading changes first by `turn·max_turn`.
- Then the agent moves `speed·max_speed` along the new heading.
- No reverse.

**Observation.** `sim.observe()` returns `(n, 51)`:
- `[0:16]`: obstacle distance per sector / 22;
- `[16:32]`: wall distance per sector / 22;
- `[32:48]`: agent distance per sector / 22;
- `[48]`: goal distance / 150;
- `[49]`: goal bearing / π;
- `[50]`: speed / 2.5.

What the policy gets:
- The policy obs drops `[48]`, which leaves **50 dims**.
- E7 adds 2 wall-memory dims, which gives **52 dims**.
- Baselines here never use those; they read the simulator state directly.

**State that controllers read.**
- Agents: `sim.pos (n, 2)`, `sim.heading (n)` in radians with 0 = +x and CCW
  positive, `sim.speed (n)` in units/step, `sim.active (n)`.
- Goal: `sim.scene.goal_for(sim.scene.agents[i])`. It has `.nearest_point(p)`,
  `.contains(p)` and `.distance_to(p)`, and may be a `RegionSet`.
- Geometry:
  - obstacles: `sim._obs_c (m, 2)`, `sim._obs_r (m)`;
  - wall capsule edges: `sim._seg_a`, `sim._seg_e`;
  - wall caps: `sim._cap_c`, `sim._cap_r`;
  - wall centre lines: `sim.scene.walls`.

**Ray casting.** `physics._ray_circles(p, dirs, centers, radii)` and
`physics._ray_segments(p, dirs, a, e)` return the nearest hit per direction, or
`inf`. Reuse them for any beam count: `dirs = [cos(θ+off), sin(θ+off)]`.

### 2.3 Evaluation code

**`policy/evaluate.py`.**
- The controller protocol is `reset(sim)` plus `act(sim, obs51) -> (n, 2)`. Rows
  for inactive agents are ignored.
- `run_episode(scene, ctrl, sim_cfg, record=)` runs one scene.
- ORCA lives in `policy/orca.py`, class `ORCAController(mode="straight"|"path", walls="chain")`.
  The parts to reuse:
  - `_straight` and `_path`: preferred velocity, where `path` follows the geodesic
    field;
  - `_statics`: obstacle discs plus wall disc chains, spacing `WALL_STEP = 1.0`,
    reach `WALL_REACH = 8`;
  - `velocity_to_action(v_star, heading, v_pref, cfg)`: velocity to `(turn, speed)`.

**`policy/scripts/zeroshot_eval.py`.**
- `make_controller(model, sim_cfg, exit_rule, shield)` currently handles
  `orca_*` and checkpoint paths.
- Pass `--shield 0.3` for filter 0.3. `shield.Shield(inner, sim_cfg, 0.3)` wraps any
  controller.
- Note: the current code does not wrap `orca_*` in the shield. Your new branch must
  wrap baselines when `--shield` is given.

**Statistics.** `policy/scripts/e7_stats.py --runs DIR --out DIR` computes IQM and
bootstrap CIs over the `<variant>_seed<k>.csv` per-scene files. Name the baseline
CSVs `<variant>_seed0.csv` (for example `long_theirs_seed0.csv`) so it can read them.

**Tests.** `policy/tests/run_tests.py` is a plain harness: decorate functions with
`@test` and run `python tests/run_tests.py`.

### 2.4 The minimal hook (the only edits outside `policy/baselines/`)

In `policy/evaluate.py`, add near the controllers:
```python
CONTROLLERS = {}            # name -> factory(sim_cfg, **kw) -> controller (policy/baselines registers)
def make_named_controller(name, sim_cfg):
    import baselines.registry  # noqa: F401  (fills CONTROLLERS)
    key, _, arg = name.partition(":")
    return CONTROLLERS[key](sim_cfg, arg)
```

In `zeroshot_eval.make_controller`, add the following before the checkpoint branch:
```python
if model.startswith("baseline:"):
    from evaluate import make_named_controller
    ctrl = make_named_controller(model[len("baseline:"):], sim_cfg)
    if shield is not None:
        from shield import Shield
        ctrl = Shield(ctrl, sim_cfg, shield)
    return ctrl
```

The model string is `baseline:<method>[:<variant>]`. Examples:
- `baseline:long:theirs`
- `baseline:long:ours`
- `baseline:height:theirs`
- `baseline:rlrvo:theirs_chain`
- `baseline:ttc:path`
- `baseline:sf:path:/path/best_params.json`

The registry lives in `policy/baselines/registry.py`. Factories must be importable
in `spawn` workers, so keep them at module level.

Add `policy/baselines/_ext/` to `.gitignore`.

### 2.5 HyPER C3

Read `docs/HYPER_QUICKSTART.md` and the model scripts `policy/scripts/hyper/submit_frontier.sh`
and `submit_current1b.sh`.

**Access.**
- Login: `dxhu2@cirrostratus.it.emory.edu`, alias `hyper`. A ControlMaster socket
  exists only after Daniel logs in himself.
- **Run `ssh -O check hyper` first. If it fails, never try to log in** (password +
  Duo). Write down what needs the cluster and carry on locally.
- Sync code to a separate directory: `rsync -av --exclude _ext policy/ hyper:~/research_baselines/policy/`
  (and `sim/` likewise). Do not touch `~/research`, which other sessions sync to.
  The final chain itself runs from `~/research/policy`, after Daniel syncs on 16 Dec.

**Storage.**
- `/users/dxhu2`: 50 GB, backed up. Code and envs go here.
- `/scratch/dxhu2`: 1 TB, no backup. Runs and logs go here.

**Partitions.**

| Use | Partition | Settings |
|---|---|---|
| CPU | `c64-m512` | 64 cores |
| CPU, short | `c64-m512-priority-short` | `--qos=short12` for ≤ 12 h |
| GPU | `rp6b-8-gm768-c192-m2048` | RTX Pro 6000 Blackwell, `ai-gpu`, 1000 GPU-h cap |
| GPU | `rp6b-1-gm96-c8-m64` | general, cap 4 GPUs and 300 GPU-h running |

**Conda envs.**
- `research`: torch cu128, numpy. Use it for evaluation and torch.
- `jaxgpu`: JAX. Torch's CUDA libs break jax on Blackwell, so never mix the two.
- The sanity step needs **one new env** created inside the job, `baselines38`
  (§4.2, §4.3). The job creates it if it is missing and then reuses it.

**Every `sbatch`** needs `--time`, `--mem` and `--partition`, plus `--gpus` on GPU
partitions. Use `--mail-type=END,FAIL --mail-user=daniel.hu2@emory.edu --parsable`.

### 2.6 GPU budget

Speed anchor: our JAX sim runs at about 282 k agent-steps/s with 16 rays on one
GPU, so 1 B steps take about 1 GPU-h. More beams slow it roughly in proportion.

Estimates for 3 seeds each:
- Long: 512 beams, 500 M steps/seed, about 3–5 h/seed, **10–15 GPU-h**.
- RL-RVO: VO features with a small biGRU, 1 B steps/seed, **3–5 GPU-h**.
- HEIGHT: torch with our numpy env. It is CPU-bound, about 2–5 k agent-steps/s
  with 32 CPU workers.
  - 50 M steps per seed takes about 3–7 h wall time.
  - Budget **15–25 GPU-h**, or run 1 seed only.
- Total about 30–45 GPU-h, well under the caps.

---

## 3. Shared adapter conventions (`policy/baselines/common.py`)

```python
@dataclass(frozen=True)
class Scale:
    L: float      # our units per metre  = our agent radius (2.0) / their robot radius
    T: float      # seconds of their time per one of our steps
    def m(self, d_units):          return d_units / self.L
    def units(self, d_m):          return d_m * self.L
    def ms(self, speed_units_step): return speed_units_step / (self.L * self.T)   # their m/s
    def to_action(self, v_ms, w_rads, cfg):   # their (v, ω) -> our normalised (turn, speed)
        turn  = np.clip(w_rads * self.T / cfg.max_turn, -1, 1)
        speed = np.clip(v_ms * self.L * self.T / cfg.max_speed, 0, 1)   # no reverse in our sim
        return turn, speed
```

**Default time scale: `match_speed`.** T is chosen so that their maximum linear
speed maps to our `max_speed` (2.5 units/step). The option `native` sets T to
their dt. Agents are then much slower and time out more often. Report it only as
an extra.

```python
def cast_beams(sim, i, offsets, max_range, classes=("obstacle","wall","agent")) -> np.ndarray  # units, inf->max_range
def goal_point(sim, i) -> np.ndarray      # nearest point of the goal region (exits: nearest member)
def others(sim, i, rng=None, fov_deg=None) -> list[int]  # active agents j != i, optional range/FOV filter
```

**Sensor variants** for every learned method; report both:
- `theirs`: their beam count, range and FOV; neighbour range as in their code. This
  is the best case for them.
- `ours`: their encoding, but truncated to our information. Range is 22 units and
  FOV is 220°. Any beam or neighbour outside that reads as "nothing there", which
  means their max-range value or a padding entry.

**Information they get that our policy does not.** List these in
DESIGN_BASELINES.md for each method:
- the goal **distance**: we give bearing only;
- beams at full resolution, where we give 16 sectors;
- exact neighbour positions and velocities, for HEIGHT and RL-RVO;
- absolute world pose, for HEIGHT;
- obstacle geometry as circles and segments, for RL-RVO;
- privileged ground-truth velocities, with no sensing noise.

The classical controllers get privileged state as well, the same as ORCA.

---

## 4. Methods, one section each

### 4.1 Long et al. 2018 (unofficial Acmece implementation)

**Source.** `https://github.com/Acmece/rl-collision-avoidance`, commit
`c7cb93372ca5a16b5f32419b89d2f0302c4e9dc1` (2021-01-21).

**Licence: NONE.**
- Evaluate only.
- **Never commit or redistribute their code or weights.** That includes copying
  their `net.py` and vendoring the `.pth` files.
- `fetch.py` downloads them into `_ext/` (gitignored).
- Write the network yourself from the description below. Matching parameter names
  is fine.

**Weights** are `policy/stage1_1.pth`, `stage1_2.pth` and `stage2.pth` in the repo.
Use `stage2.pth`, the final curriculum stage. SHA-256:

| File | SHA-256 |
|---|---|
| stage1_1.pth | `8ff3e705d926667470d09909d658f86a4db3d956b9574a21ec9ec5ed7dcc0d93` |
| stage1_2.pth | `47c86bb0f1676d79514fc18d4dd56aca79f60614403ff45f200c5256c706efc7` |
| stage2.pth | `30a9192b1ffd15193525fce6e4a9ac687e93c454b1ce4c90a1498b22c3974100` |

Load with `torch.load(path, map_location="cpu", weights_only=True)`. It is a plain
state dict.

**Network** (actor only; ignore the critic keys with `strict=False`, or build both
heads):
```
x: (B, 3, 512) lidar frames (oldest first); goal: (B, 2); speed: (B, 2)
act_fea_cv1 = Conv1d(3, 32, k=5, s=2, p=1) -> ReLU      # 512 -> 255
act_fea_cv2 = Conv1d(32, 32, k=3, s=2, p=1) -> ReLU     # 255 -> 128
flatten (4096) -> act_fc1 Linear(4096,256) -> ReLU
cat(goal, speed) -> act_fc2 Linear(260,128) -> ReLU
v = sigmoid(actor1 Linear(128,1)); w = tanh(actor2 Linear(128,1))   # deterministic = mean
critic: crt_fea_cv1/crt_fea_cv2/crt_fc1/crt_fc2/critic, same shapes
logstd: (2,)
```

**Their observation**, from `stage_world1.py` and `circle_test.py` (Stage, dt = 0.1 s):
- Lidar: 512 beams over 180° (−90° … +90°, right to left), range 6 m. Missing or
  infinite readings become 6. Normalise each beam as `d/6 − 0.5`. The beams see
  everything (walls and robots) with no classes.
- 3 frames stacked in a deque, oldest first. At reset all 3 frames are the first scan.
- Goal: `[local_x, local_y]` in metres in the robot frame, with x forward and y left.
  This is cartesian, not polar.
- Speed: `[v, w]` from odometry, in m/s and rad/s.
- Action: `v ∈ [0, 1]` m/s and `w ∈ [−1, 1]` rad/s, clipped.
- Robot: a 0.44 × 0.38 m box. **[assumption]** Use radius 0.22 m, so L = 2.0/0.22 ≈
  9.09.

**Adapter**, with `match_speed`: T = 2.5/(1.0·9.09) = 0.275 s.
- Beams: `off_k = −π/2 + (k+0.5)·π/512`, k = 0..511. Their 180° lies inside our 220°.
  - `theirs`: `max_range = 6·L` ≈ 54.5 units.
  - `ours`: hits beyond 22 units read as 6 m.

  Cast against obstacles, walls (segments and caps) and other active agents (discs
  of radius 2). Convert each hit to metres with `/L`, cap it at 6, and normalise.
- Goal: `R(−θ)·(goal_point − pos)/L`.
- Speed: `v = sim.speed[i]/(L·T)`. For `w`, keep each agent's last commanded ω, and
  use 0 at reset.
- Action: `turn, speed = scale.to_action(v, w, cfg)`.
- ω max is 1 rad/s × 0.275 s = 15.8°/step, below our 25°.

**Sanity (a).**
- Their demo needs ROS Kinetic and Stage, which is not feasible. Re-implement the
  circle-crossing test in `sanity/long_circle.py`:
  - N robots in metres, discs of r = 0.22, dt = 0.1 s, unicycle;
  - start on a circle, goal antipodal;
  - collision when centres are < 0.44 m apart;
  - success within 0.5 m of the goal (`goal_size`);
  - no walls.

  Use their native units and dt here, not our simulator.
- Expected values (paper, from a page summary, **[unverified]**): circle success
  100 % up to 15 robots and about 96.5 % at 20, against NH-ORCA 78 %.
- "Roughly reproduces" means success ≥ 0.85 at N = 10–15 on a circle of radius about
  8 m.
- If it is much lower, check these in order: beam order, normalisation, goal frame,
  frame order. Write the numbers to `sanity/long.txt`.

**Retraining (d)** in `retrain_jax.py --arch long`:
- add a configurable-beam lidar to the JAX sim, implemented in `policy/baselines/`;
  do not edit `jaxsim/`;
- PPO with their CNN, 3-frame stack, goal in polar or cartesian form, and their
  action squashing;
- two-stage curriculum: 4 agents in the open layout, then all 10 layouts with
  agents (2, 8);
- 500 M steps per seed, 3 seeds.

### 4.2 HEIGHT (Liu et al., T-ASE 2026)

**Source.** `https://github.com/Shuijing725/CrowdNav_HEIGHT`, commit
`65451bcdd1f3fbebaf6e96a0de73aaa56d74ca05` (2025-12-26). MIT licence, so copying
code with the licence is allowed. A clean re-implementation is still preferred, to
avoid the dependency chain on gym and baselines.

**Weights.**
- Google Drive folder `1B1EA_gTMKg3hFQ_PXpQYjA8JBRHgmEQR`.
- The needed file is `HEIGHT pretrained weights and testing results/random_env (for sim benchmarking)/HEIGHT.zip`,
  Drive file id `1dVavBMrn38v84QxhneoyZb1cir4GWjDz`.
  - zip SHA-256: `61e6524a072c1a7e57903e7b01a49e25f6c6dbb6637bac7df3c0cd330cbb878e`.
  - Inside it: `HEIGHT/checkpoints/237800.pt`, SHA-256
    `0687b60d8d4034274dc9810eeb80a311fbbd8b0ce5c3693b70dbea56adfdb473`.
  - Also inside: `HEIGHT/configs/config.py` and `HEIGHT/test/*.log`.
- Download with `pip install gdown`, then
  `gdown --id 1dVavBMrn38v84QxhneoyZb1cir4GWjDz -O HEIGHT.zip`. It worked from the
  Mac on 12 Dec.
- Load as a plain state dict with `weights_only=True`. **There is no observation
  normalisation:** `VecNormalize(ob=False)`.

**Their reported number**, from their own log `test/test_237800.ptcircle_crossing.log`
(500 episodes): success 0.88, collision 0.12 (humans 0.09, obstacles 0.02,
walls 0.00), timeout 0.00, navigation time 18.31 s, path length 10.34 m.

**Network** `selfAttn_merge_srnn_lidar`, discrete. State-dict keys and shapes (all
verified):
```
base.robot_linear.0          Linear(5,64)+ReLU              robot_node [px,py,gx,gy,theta]
base.spatial_attn.embedding_layer.0  Linear(4,128)+ReLU     spatial_edges (11 humans x 4)
base.spatial_attn.{q,k,v}_linear     Linear(128,128) each
base.spatial_attn.multihead_attn     nn.MultiheadAttention(128, 8 heads) (in_proj_weight 384x128, out_proj)
   called as mha(q, k, v, key_padding_mask=~valid), seq-first layout [11, B, 128]
base.spatial_linear.0        Linear(128,64)+ReLU
base.attn.temporal_edge_layer.0 / spatial_edge_layer.0  Linear(64,128) each (1 head)
   score_j = <temporal(robot_emb), spatial(h_j)> * (11 / sqrt(128)); masked_fill(-1e9); softmax over j
   weighted = sum_j score_j * h_j  (64-d)
base.lidar_embed: 0 Conv1d(1,16,10,s2) 2 Conv1d(16,32,5,s2) 4 Conv1d(32,32,5,s2) 6 Conv1d(32,32,5,s2)
                  (ReLU after each), 8 Flatten, 9 Linear(256,64), 10 ReLU   # 180 -> 86 -> 41 -> 19 -> 8
base.humanNodeRNN.robot_linear Linear(64,32)+ReLU (input = robot embedding)
base.humanNodeRNN.human_linear Linear(64,32)+ReLU (input = weighted)
base.humanNodeRNN.lidar_linear Linear(64,64)+ReLU (input = lidar embedding)
   cat -> 128 -> base.humanNodeRNN.gru GRU(128,128); hidden * mask (mask 0 at the first step)
base.actor: 0 Linear(128,256) Tanh 2 Linear(256,256) Tanh
dist.linear Linear(256,9)  -> deterministic action = argmax
(critic keys exist; not needed)
```
The masks come from `detected_human_num`. Entries at index ≥ that count are padding,
and the count is at least 1.

**Their observation**, from `crowd_sim_tb2_obs.py` and `config.py`:
- `robot_node` is **absolute world** `[px, py, gx, gy, θ]` in metres. The arena is
  ±4.5 m, the circle radius 4 m and the goal distance 5–6 m.
- `spatial_edges` is (11, 4), `max_human_num` = 7 + 2 + 1 + 1.
  - Each visible human gets `[rel_x, rel_y, vx, vy]` in the **robot frame**, rotated
    by `−(θ − π/2)`, so the robot heading is +y.
  - Velocities are absolute but rotated into that frame, in m/s.
  - Rows are sorted by distance. Invisible rows are 15.
  - Humans are detected by a 360° camera ray test (occlusion counts) within 25 m.
- `point_clouds` (1, 180): ray angles `θ + k·2°`, k = 0..179, CCW from the heading,
  range 25 m, distances in metres.
  - **Humans are excluded** (`lidar_pc_include_humans=False`).
  - Walls and obstacles are included; a miss reads 25.
- Action: discrete 9, each a **change** of the desired velocity:
  `{0:(+.05,+.1),1:(+.05,0),2:(+.05,−.1),3:(0,+.1),4:(0,0),5:(0,−.1),6:(−.05,+.1),7:(−.05,0),8:(−.05,−.1)}`.
  - Then `v_des` is clipped to [−0.5, 0.5] m/s and `w_des` to [−1, 1] rad/s.
  - Turtlebot, dt = 0.1 s, robot radius 0.2 m, humans radius 0.25 m.

**Adapter.** L = 10. With `match_speed`, T = 2.5/(0.5·10) = 0.5 s, i.e. 5 of their
steps per one of ours.
- Keep `(v_des, w_des)` for each agent and reset them to 0.
- Each decision adds `delta × (T/0.1)` (that is ×5), then clips. This keeps their
  acceleration per second. **[assumption]** Document it.
- `v_des < 0` → speed 0, since our sim has no reverse.
- `w·T` can reach 28.6°, which is clipped to 25°.
- Positions: `(x − 50)/L`, so our 100-unit world becomes ±5 m, close to their arena.
- Other agents are "humans".
  - `theirs`: all others within 25 m (that is everyone), the 11 nearest, **no
    occlusion** (more information than theirs; document it).
  - `ours`: within 22 units and ±110°.
- Lidar `theirs`: 180 rays, range 250 units capped at 25 m, walls and obstacles only.
  `ours`: beyond 22 units or outside ±110° reads 25.
- Recurrent: one 128-d hidden per agent, mask 0 on the first step.

The self-play caveat matters: HEIGHT was trained among ORCA humans that do not react
much to the robot. Every agent running HEIGHT is out of distribution. That is a
finding, not a bug.

**Sanity (a).**
1. `sanity/height_net_equiv.py`. Import their `training/networks/selfAttn_srnn_merge_lidar.py`
   with stub modules:
   - `sys.modules['training.networks.envs']` gets a dummy `VecNormalize` class;
   - `training/networks/utils.py` only needs `init`;
   - build `config` from their `HEIGHT/configs/config.py`, and set
     `config.training.cuda=False`.

   Load `237800.pt` into theirs and ours, feed 100 random batches, and run 3
   recurrent steps. Expect max |Δ logits| < 1e-5. This runs locally with the pilot
   venv.
2. **Their own eval, on the cluster:** `sanity/height_own_test.sh`.
   - Make conda env `baselines38` with python 3.8 and:
     - `pip install -r requirements.txt` from their repo;
     - torch 1.12.1 CPU, from `pip install torch==1.12.1+cpu -f https://download.pytorch.org/whl/torch_stable.html`;
     - `git clone https://github.com/openai/baselines && pip install -e baselines`;
     - pybullet;
     - Python-RVO2, from `git clone https://github.com/sybrenstuvel/Python-RVO2`,
       then `pip install cython cmake` and `python setup.py build && python setup.py install`.
   - Edit `test.py` lines 20–33 with `sed`:
     `--model_dir trained_models/HEIGHT`, `--test_model 237800.pt`, `--cpu True`,
     `--visualize False`.
   - Run `python test.py`.
   - Expect success ≈ 0.88 ± 0.03 on 500 episodes (`env.test_size = 500`).
   - CPU time is **[unverified]**. Give it 12 h on `c64-m512`.

**Retraining (d)** in `retrain_height_torch.py`:
- run their network as is (import our `HeightNet`), using PPO with their
  hyper-parameters from config.py:
  - lr 5e-5, RMSprop with eps 1e-5 and alpha 0.99;
  - clip 0.2, 5 epochs, 2 minibatches, 30 steps per rollout;
  - entropy 0.01, γ 0.99, λ 0.95;
- give it our numpy `MultiAgentEnv`, with the obs built by the same adapter;
- all agents learn with shared weights;
- 16–32 env processes, GPU for the network;
- 50 M agent-steps per seed, 1–3 seeds, 15–25 GPU-h;
- optional; decide after the zero-shot results.

### 4.3 RL-RVO-Nav (Han et al., RA-L 2022)

**Source.** `https://github.com/hanruihua/rl_rvo_nav`, commit
`8f3c34c943e3b9d55fae8955d62ee5497805742b` (2026-10-21). MIT licence.
- It depends on IR-SIM v2.5: `https://github.com/hanruihua/intelligent-robot-simulator`
  at tag v2.5, commit `c74fcd24bf8bb43fe36ff1d1a0b7fcc899851b3d`.
- **Weights in the repo:** `rl_rvo_nav/pre_trained_model/pre_trained/`.

| File | SHA-256 |
|---|---|
| `pre_train_check_point_1000.pt` | `6cd4f586878a51218f1630def892357ad40126fd675b2b093dd03b830edd0268` |
| `pre_train` (a pickle of args; do not unpickle in our controller) | `0b7924db59b61a5a49941dcd9a8ef9d229e703e5fae0480bb3111db079a24f40` |
| `pre_train.txt` (the same args, readable) | `270a1840aa5889d7cf059fc3498daefc39782ab503db115af6490416b9073c12` |

- The checkpoint is a dict with `model_state`, `pi_optimizer` and `vf_optimizer`.
  Load it with `torch.load(..., weights_only=True)`.

**Args** (`pre_train.txt`):
- `state_dim` 6, `rnn_input_dim` 8, `rnn_hidden_dim` 256, `rnn_mode` biGRU;
- `hidden_sizes_ac` (256, 256), activation ReLU, output Tanh;
- `neighbors_region` 4, `neighbors_num` 5;
- trained 10 robots, circle mode 3, `random_bear` True;
- world step 0.1 s, `vel_max` [1.5, 1.5], robot radius 0.2.

**Network**, with keys under `pi.`:
```
pi.rnn_reader.rnn_net  GRU(8, 256, batch_first, bidirectional)   # _reverse keys present
hn: (2, 1, 256) -> squeeze -> sum over directions -> 256
cat(robot_state[0:6], hn) -> pi.rnn_reader.ln LayerNorm(262)
pi.net_out: 0 Linear(262,256) ReLU 2 Linear(256,256) ReLU 4 Linear(256,2) Tanh   -> a_inc (mean)
```
Note: `rnn_ac.__init__` calls `torch.cuda.synchronize()`, which crashes without
CUDA. Our re-implementation does not need it.

**Their observation per robot**, from `ir_gym.observation_reward` and `rvo_inter`.
All values are in the **world frame**, in metres, and rounded to 2 decimals.
- `propri = [vx, vy, vx_des, vy_des, θ, r_coll]`.
  - `v` is the current omni velocity, `v·(cos θ, sin θ)`.
  - `v_des = 1.5·(cos, sin)(angle to goal)`, or 0 within `goal_threshold` = 0.2 m.
  - `r_coll = radius + radius_exp`. That is 0.2 + 0.2 = **0.4** in their test world
    (`test_world.yaml`) and 0.3 in training. Use 0.4 to match their reported test.
    **[decide and document]**
- Exteroceptive part: up to `nm` = 5 VO entries, each
  `[apex_x, apex_y, cos(left), sin(left), cos(right), sin(right), min_dis, 1/(exp_time+0.2)]`.
  - Neighbours use the RVO apex, the mean of the two velocities. Static circles use
    the VO apex (0, 0). Line segments use apex (0, 0) with the tangent angles of the
    endpoints.
  - Only objects within `neighbors_region` (4 m) count.
  - The list is sorted by `(-input_exp_time, min_dis)` in reverse, and the **last 5**
    are kept, i.e. the most imminent, then the nearest.
  - With no entries, use one zero entry (8 zeros).
  - `exp_time` uses the robot's **last absolute action**, zero at reset. Pass that
    action per agent.
- Robot state used by `rvo_inter`: `[x, y, vx, vy, r_coll, vx_des, vy_des]`.
  Neighbours are `[x, y, vx, vy, r]` with r = 0.2. Circles are `[x, y, 0, 0, r]`.
  Lines are `[np.array(p1), np.array(p2)]`.
- Call `rvo_inter(neighbor_region=4, neighbor_num=5, vxmax=1.5, vymax=1.5, acceler=0.5, env_train=False, exp_radius=0.2).config_vo_inf(robot_state, nei_list, cir_list, line_list, action)`.
- Copy `gym_env/gym_env/envs/rvo_inter.py` and `reciprocal_vel_obs.py` with
  `LICENSE` into `policy/baselines/third_party/rl_rvo_nav/`. Fix their package
  import (`from gym_env.envs.reciprocal_vel_obs import …` becomes a relative import),
  and note the change in a header comment.

**Action.** `a_inc` is the actor mean, rounded to 2 decimals.
1. `abs = a_inc + cur_vel_omni`, clipped to ±1.5 per component.
2. IR-SIM `omni2diff`:
   - `speed = min(|abs|, 1.5)`;
   - `diff = wrap(θ − atan2(abs))`;
   - `w = 0` if `|diff| < 0.1`, else `−diff/0.2`, clipped to `w_max` 1.5. Upstream
     clips only the upper bound; clip both ways and note it.
   - `v = max(0, speed·cos(diff))`;
   - if `speed ≤ 0.02` then `v = w = 0`;
   - round to 2 decimals.
3. Feed that `(v, w)` to `scale.to_action`.

**Adapter.** L = 10. With `match_speed`, T = 2.5/(1.5·10) ≈ 0.1667 s.
- Every quantity → metres (`/L`) and m/s (`/(L·T)`), with absolute world coordinates
  `/L`. Their world is 10 × 10 m and ours becomes 10 × 10 m.
- Walls, `walls=chain`, the default the survey asks for: discs of radius
  `wall_half/L` = 0.15 m every 1 unit along each wall (reuse ORCA's chain points).
  - Only discs within 4 m count.
  - Note: a wall chain can fill all 5 VO slots.
- Walls, `walls=lines`: one segment per wall centre line. Wall thickness is lost;
  document it.
- Obstacles are circles with their radius.
- `ours` variant: neighbour region 2.2 m and only within ±110° of the heading.

**Sanity (a): their own test**, in `sanity/rvo_own_test.py`.
- Environment: py3.8, `torch==2.2.2`, `numpy<1.24`, `gym==0.26.2`, matplotlib,
  pyyaml, imageio, scipy, installed with `uv pip`. Then
  `pip install -e irsim -e rl_rvo_nav/gym_env`, plus `PYTHONPATH=<rl_rvo_nav repo>`
  (its setup.py does not expose the `rl_rvo_nav` package).
- Use `gym.make('mrnav-v1', …, disable_env_checker=True).unwrapped`.
- Monkey-patch these three:
  - `torch.cuda.synchronize = lambda *a, **k: None`;
  - `torch.load` gets `map_location="cpu"`;
  - `args.use_gpu = False`.
- **Build args from `pre_train.txt`** with `ast.literal_eval`: replace the
  `<class ...>` entries with `nn.ReLU`, `nn.Tanh` and `nn.Identity`. Do not unpickle.
- Then call `post_train(...).policy_test('drl', ckpt, ...)`, as
  `policy_test_pre_train.py` does:
  - 100 episodes, `dis_mode` 3 (circle), robots 6 by default; also 10, 16 and 20;
  - `std_factor` 1e-5, `max_ep_len` 300.
- **Expected:** look up the paper's circle table (arXiv 2203.10229) with the
  web-fetch agent. This was **[not yet read]**. Reasonable target: success ≥ 0.9 for
  6–10 robots.
- The script runs on CPU in minutes. **Do not run it locally without Daniel's OK.**
  He declined the first attempt. Put it in the cluster chain.

**Retraining (d)** in `retrain_jax.py --arch rlrvo`:
- JAX VO features: circles and disc chains only, with the chain points precomputed
  per level, padded to a fixed count;
- biGRU over the 5 nearest entries;
- their reward (RVO-shaped, `reward_parameter` (3.0, 0.3, 0.0, 6.0, 0.3, 3.0, −0, 0))
  plus our goal and collision terms;
- 1 B steps per seed, 3 seeds, 3–5 GPU-h in all.

### 4.4 TTC power law (Karamouzas, Skinner & Guy 2014), in `policy/baselines/classical.py`

Subclass `orca.ORCAController` so you reuse `reset` (goals, geodesic fields, wall
chain points) and `_straight` / `_path` / `_statics`. Use `velocity_to_action`.

```python
class TTCController(ORCAController):
    def __init__(self, mode="path", k=1.5, tau0=3.0, xi=0.5, m=2.0, max_force=None, wall_weight=1.0, **kw)
    def act(self, sim, obs51):
        # for each active i: F = (v_pref - v_i)/xi
        #   for each neighbour j within neighbor_dist (22):  F += ttc_force(p_i - p_j?, ...)
        #   for each static disc (obstacle, wall-chain disc) in self._statics(p): same with v_j = 0, weight wall_weight
        # v_new = v_i + F*dt (dt = 1 step), clip |v_new| <= max_speed; action = velocity_to_action(v_new, heading, v_pref, cfg)
def ttc_force(w, v, rad, k, tau0, m):   # w = p_j - p_i, v = v_i - v_j, rad = r_i + r_j
    a = v@v; b = w@v; c = w@w - rad**2
    if c < 0: rad2 = 0.99*|w|; c = w@w - rad2**2   # already overlapping
    disc = b*b - a*c
    if disc <= 0 or abs(a) < 1e-9: return 0
    disc = sqrt(disc); t = (b - disc)/a
    if t <= 0: return 0
    return -k*exp(-t/tau0) * (v - (b*v - a*w)/disc) / (a * t**m) * (m/t + 1/tau0)
```

Units are units/step with dt = 1. The paper's defaults are k = 1.5, τ0 = 3 s and
ξ = 0.5 s. Tuning replaces them (§4.6).

Test: on `test4 --limit 20`, success should beat greedy (about 0.1–0.5 on mixed
layouts) and come close to `orca_path`. If agents freeze, check the sign of `w`.

### 4.5 Social force (Helbing & Molnár 1995), in the same file

```python
class SocialForceController(ORCAController):
    def __init__(self, mode="path", tau=0.5, A=2.0, B=1.0, Aw=2.0, Bw=0.5, lam=0.35, **kw)
    # F = (v_pref - v)/tau
    #   + sum_j A*exp((2R - d_ij)/B) * n_ij * (lam + (1-lam)*(1+cos phi_ij)/2)   # phi: angle between v_i and -n_ij
    #   + sum_walls/obstacles Aw*exp((R - d_iw)/Bw) * n_iw                       # d_iw: distance to the surface
    # v_new = clip(v + F, max_speed) -> velocity_to_action
```

Use nearest points on the wall centre lines (subtract `wall_half`) and on obstacle
circles. Units are world units and steps.

### 4.6 CMA-ES tuning (CPU), in `cmaes.py` and `tune_classical.py`

**`cmaes.py`.** A textbook (μ/μ_w, λ)-CMA-ES in numpy with rank-one and rank-μ
updates and step-size adaptation; about 100 lines. Optimise in log space for
positive parameters.
- λ = 12, σ0 = 0.5 in log units, 25 generations.
- That is about 300 evaluations.

**Objective.** Mean success minus 0.5 × collision rate, over 200 fixed training
scenes.
- Build the scenes with `env.sample_scene(EnvConfig(), Config(), rng)` and
  `rng = np.random.default_rng([4242, k])`. These seeds are disjoint from the suites'
  7000, 8000 and 9000. Use the 10 layouts and agents (2, 8).
- Evaluate with a `multiprocessing` spawn pool of 64 on `c64-m512`.

**Output.** `best_params.json`, `history.csv`, then a final evaluation of the tuned
controller on all suites, with and without shield 0.3. Run it about 4–8 h with
`--qos=short12` on the priority-short partition.

---

## 5. Order of work (do these in order; commit after each)

1. `.gitignore`: add `policy/baselines/_ext/`.
2. `fetch.py`: `git clone` plus `git checkout <commit>` for the three repos and
   IR-SIM; gdown for the HEIGHT zip; verify the SHA-256 values above; skip whatever
   is already present.
   - Test: `pilot/.venv/bin/python policy/baselines/fetch.py` downloads everything
     and prints `OK` for each checksum.
3. `common.py` and the registry hook (§2.4). Test: `--model baseline:greedy`, a
   trivial wrapper, runs through `zeroshot_eval.py`.
4. `long2018.py`, `sanity/long_circle.py`, and a local run of the circle test.
5. `rlrvo.py` with the vendored VO code. Test: `--limit 5` on test4.
6. `height.py`, then `sanity/height_net_equiv.py`, which must pass, then `--limit 5`.
7. `classical.py`, `cmaes.py` and `tune_classical.py`. Test: a 1-generation smoke
   run locally with 10 scenes.
8. `run_baselines.py` and `submit_baselines.sh` (§6), then `DRY=1`.
9. `DESIGN_BASELINES.md`.
10. Retraining scripts, with a smoke run: 2 iterations on the Mac CPU (jaxenv) for
    the JAX scripts, and 1 iteration for torch.
11. If `ssh -O check hyper` succeeds: rsync to `~/research_baselines/` and run
    `SMOKE=1` steps with `srun`/`sbatch`, short and small.

Local example command:
```bash
cd policy && ../pilot/.venv/bin/python scripts/zeroshot_eval.py --model baseline:long:theirs \
  --suites test4 --data-root /Users/danielhu/Desktop/research/policy/data/suites \
  --out /tmp/long_test4.csv --limit 5 --workers 4
```
(Run it from the worktree's `policy/` directory, with the pilot venv's absolute path.)

---

## 6. The Slurm chain (`policy/scripts/hyper/submit_baselines.sh`)

Copy the structure of `submit_frontier.sh`:
- `set -euo pipefail`, `ROOT=/scratch/$USER/baselines`;
- `PRE='source ~/.bashrc; conda activate research; cd ~/research/policy'`, and
  `PRE_JAX` with `jaxgpu`;
- every step is `python baselines/run_baselines.py --root $ROOT --step <s>`, and each
  step skips work whose output already exists, so rerunning the script resumes.

```
fetch        (CPU, c64-m512, 1h)            git clones + gdown into $ROOT/_ext, checksums
  -> sanity  (CPU, c64-m512, 12h)           long_circle, rvo_own_test (uv py3.8 venv), height_net_equiv, height_own_test (conda baselines38)
  -> zeroshot array (CPU, c64-m512, 32 cpu, 12h; one task per controller x {no shield, shield 0.3})
        controllers: long:theirs long:ours height:theirs height:ours rlrvo:theirs_chain rlrvo:ours_chain rlrvo:theirs_lines
        suites: test4,novel,crowd4,crowd8,crowd12,crowd16
  -> tune array (CPU, c64-m512-priority-short --qos=short12, 64 cpu, 12h): ttc, sf
       -> classical_eval (CPU, 32 cpu, 8h): ttc/sf tuned + default, +-shield 0.3
  -> retrain_long array 0-2 (GPU rp6b-8, 1 GPU, 12h, PRE_JAX)   } after fetch only
  -> retrain_rlrvo array 0-2 (GPU, 8h, PRE_JAX)                 }
  -> retrain_height array 0 (GPU + 32 cpu, 24h, PRE)            }
       -> retrain_eval (CPU, 32 cpu, 8h): zero-shot suites on retrained checkpoints
collect  (CPU, 1h, --dependency=afterany on all of the above)
          writes $ROOT/results/summary.md, then rsync -a $ROOT/results/ ~/research/policy/results/baselines/
```

Use `afterany` for `collect`, so that partial results still get copied when a
retraining run fails. Every other edge is `afterok`.

The script supports:
- `DRY=1`: echo the `sbatch` lines instead of submitting;
- `SMOKE=1`: tiny sizes (`--limit 3`, 1 CMA generation, 2 training iterations).

Print all job IDs at the end.

---

## 7. Pitfalls and fixes

**Licences.**
- Long 2018 has **no licence**: evaluate only, and never commit its code or weights.
  Write the network from the shapes above.
- HEIGHT and RL-RVO are MIT: you may vendor files, but keep their `LICENSE`.

**Pickles.** Never `torch.load` with `weights_only=False` or `pickle.load` on
downloaded files inside our controllers. The RL-RVO `pre_train` args pickle can be
replaced by `pre_train.txt`.

**Downloaded code.**
- Keep it in `_ext/` or `$ROOT/_ext`.
- Run their scripts with explicit paths.
- Never `cd` into a download and run python there: a planted module could shadow an
  import.

**Mac.** There is no `python` on PATH, so use the venv paths in §2.1.

**`--data-root`.** The suites are not in the worktree; always pass `--data-root`.

**Spawn pools.** Controller factories must be module-level and importable in
`spawn` workers. The `baseline:` string is passed to workers, not the object.

**Shield.** `zeroshot_eval.make_controller` does not wrap ORCA in the shield. Make
sure your `baseline:` branch does.

**Units.**
- Our speed is per step; theirs is per second.
- Use `Scale` everywhere.
- Unit-test `to_action(v_max, 0)` → speed 1.0 under `match_speed`.

**Frames.**
- HEIGHT's robot frame has the **heading along +y**, from the rotation `−(θ − π/2)`.
- Long's has the heading along +x.
- RL-RVO uses the world frame.

Getting these wrong gives agents that circle or reverse.

**HEIGHT.**
- The action is a velocity *change*: keep the state per agent and reset it in
  `reset(sim)`.
- Their reverse speed cannot be executed by our sim; clip it to 0.

**RL-RVO.**
- `exp_time` features need the last absolute action of each agent.
- Rounding to 2 decimals is part of their pipeline; keep it.

**Dead agents.** Rows for inactive agents must still be returned as zeros. Others
must not "see" inactive agents, the same as the simulator, which drops inactive
agents from the rays.

**Multi-exit scenes** (`RegionSet` goals). Use `goal.nearest_point(p)`, as the
simulator does.

**JAX and torch.** Do not import torch in `jaxgpu` jobs.

**Cluster access.** Only via an existing socket (`ssh -O check hyper`). Never
attempt a password or Duo login.

**Cluster CPU sanity jobs.** pybullet and RVO2 builds may fail. Make the HEIGHT
own-test step soft-fail (`|| echo FAILED >> sanity/height.txt`), so the chain
continues.

---

## 8. Verification checklist (sanity numbers)

- [ ] `fetch.py` prints that all checksums match (§4).
- [ ] `height_net_equiv.py`: max |Δ logits| < 1e-5 across 3 recurrent steps.
- [ ] `long_circle.py`: success ≥ 0.85 at N = 10 and ≥ 0.8 at N = 15. The paper
      claims about 1.0 **[unverified]**.
- [ ] RL-RVO own test, 6 robots, circle, 100 episodes: success ≥ 0.9, or within
      0.1 of the paper table.
- [ ] HEIGHT own test, 500 episodes: success 0.88 ± 0.03 against their log.
- [ ] Zero-shot on test4 (`theirs` variants): no crash, and every rate in [0, 1].
  - Expect them below our e7_map policy. Our e7_map seed0 test4 is about 0.92–0.96;
    see `policy/DESIGN_E7.md`.
  - If a method gets success < 0.05, suspect the adapter (frame or units) before
    concluding anything.
  - Run 5 scenes with `record=True` and look at a trajectory.
- [ ] Shield 0.3 lowers the collision rate for each method.
- [ ] Tuned TTC and SF get validation success ≥ their defaults, with a CMA history
      that improves.
- [ ] `submit_baselines.sh` passes `DRY=1` and `bash -n`. `SMOKE=1` passes on the
      cluster, if it is reachable.
- [ ] `DESIGN_BASELINES.md` has a status row per method: (a) sanity, (b) adapter,
      (c) controller, (d) retraining, each marked verified, partly or untested.

---

## 9. Local vs cluster

| Local (Mac) | Needs the cluster |
|---|---|
| fetch, all controllers, `--limit` evals, `height_net_equiv`, `long_circle`, CMA-ES smoke, JAX/torch training smoke (2 iterations), `bash -n` / `DRY=1` | full zero-shot suites (hours on CPU), CMA-ES at full size, HEIGHT own test (pybullet env), RL-RVO own test (Daniel declined running it locally), all retraining |

Cluster use before 16 Dec is limited to short smoke jobs:
- only through `ssh hyper` when `ssh -O check hyper` succeeds;
- code goes to `~/research_baselines/`.

The full chain is submitted once, by Daniel, on 16 Dec, from `~/research/policy`.
