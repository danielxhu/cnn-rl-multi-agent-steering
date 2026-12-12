# E7 wall memory in JAX — design, port check, speed, HyPER launch

Status: implemented 12 Dec 2026 on branch `claude/festive-nightingale-68e8ca`
(not merged). Port check passes in float64 (§3). GPU speed and memory: to be
measured by the HyPER pilot (§4). Goal: train the `e7_map` recipe ("current")
on the GPU and add a **current at 1 B steps** arm to the frontier comparison
(DESIGN_FRONTIER.md §1).

## 1. What was ported

`policy/jaxsim/wallmap.py` is a pure-JAX copy of `policy/wallmap.py`
(`WallMemory`, DESIGN_E7.md §1), batched over E envs × N agents.

| part | numpy reference | JAX port |
|---|---|---|
| raster (0.5 cell, 200 × 200 per agent) | static ray hits (obstacles, walls) + points joining neighbouring hits closer than `min_bottleneck`, a quarter cell apart | same points (`np.linspace` reproduced), one scatter per agent and step |
| free mask (2.0 cells, 50 × 50) | `cv2.distanceTransform(DIST_L2, 5)`; free if any raster cell of the 4 × 4 block has clearance ≥ R and none < `LEAK_GUARD` | dilation of the raster by the two chamfer disks of the 5 × 5 mask (a = 1, b = 1.4, c = 2.1969): offsets at chamfer distance < 4 cells (R = 2.0) and < 1.2 cells (0.6). Exact: 0 differing cells on 200 random rasters incl. borders |
| virtual goal | method A: ray along the bearing leaves `[4, 96]²` | same |
| height field | `geodesic_wavefront(reach = 2)`: 16 directions, segmented running minimum along chains, sweeps until nothing improves by 1e-6 | same chains and sweep order; the per-run minimum is an associative segmented minimum (no +1e6 offsets, which would cost float32 its precision); `lax.while_loop`, stop at 1e-6 (float64) or 1e-3 (float32, where one ulp of a path length is ~1e-5), cap 64 sweeps |
| reachability test | `geodesic_distance(field, p)` finite | `jaxsim.sim._geo_dist` with cell 2.0 |
| exits | lock the nearest exit; at a field update switch when the own cell is unreachable, up to `len(exits) + 1` fields | same (`while_loop`); the exit count of a padded goal is read from the bank (padding repeats the last member) |
| orbit rule (eval option) | switch when the direction to the target turned ≥ 180° in one sense | same (`wm_params(exit_rule="orbit")`) |
| downhill | 3 steepest-descent steps, 8 neighbours, no corner cutting; bearing if no field / no descent | same, on a 9 × 9 window around the agent (everything the descent can reach) |
| odometry noise | `none` / `low` / `high` | **`none` only** (training uses none; noise is an evaluation option, and evaluation stays in numpy) |
| visit cost (`wallmap_visit`) | §14.3, off for e7_map | not ported |

Observation (as `env.MultiAgentEnv` with `wallmap = "on"`): the 50 numbers,
column [48] = bearing to the locked exit for multi-exit agents, plus
(cos, sin) of the downhill direction relative to the heading = 52. Inactive
agents get zeros in the two extra columns and their memory is frozen.

**Field-update cost.** A field update is due at `steps % wallmap_every == 0`
(per env) and when an agent has none yet; about a quarter of the agents per
step once envs drift out of phase. Under `vmap` a `while_loop` runs every
lane until the slowest one is done, so a plain `vmap(update_field)` pays the
worst sweep count (13) times the worst exit-loop count (4) for every agent:
the first version reached only 248 agent-steps/s at 2048 × 8 on the Mac.
`_refresh` therefore works in three chunked stages (`_chunked`: compact the
rows of a mask with `jnp.nonzero`, a `while_loop` over chunks of `--wm-chunk`
× E × N rows): (1) free mask, sources and 4 sweeps for every due agent;
(2) more sweeps only for fields not yet converged; (3) the switch loop only
for multi-exit agents whose target is cut off. Every due agent is served in
the same step, so the result is exact for any chunk size; the chunk only
changes speed and memory.

Memory per agent: raster 40 kB (bool) + field 10 kB, so 2048 envs × 8 agents
≈ 0.8 GB of state, plus the batched wavefront's temporaries.

## 2. Wiring

- `jaxsim/train_ippo.py --wallmap on [--wallmap-every 4] [--wm-chunk 0.25]`:
  the carry holds the memory (`Carry.wm`, a new last field, so old
  `state.pkl` files still resume), the stored observation is the 52 numbers.
  When an env finishes, its memory is reset and the new scene observed in the
  same call. Validation and SFL scoring run the wall memory too.
- `--recipe e7_map` = `--wallmap on --hidden 128 --sfl-rho 0` unless given:
  e7_map's observation, network width and level sampling (uniform over the
  50 k bank of `env.bank_scene`, the same generator and layouts as
  `sample_scene`). Reward as e7_map (geodesic progress, timeout 25).
  Differences from the torch run that remain: 2048 envs instead of 80, BPTT
  over the whole 128-step rollout instead of L = 32 chunks, a fixed 50 k level
  bank instead of fresh scenes, validation on the JAX val bank.
- `jaxsim/export_ckpt.py`: input width 52 → `EnvConfig(wallmap="on",
  wallmap_every=<args.json>)`, so `evaluate.py` and `scripts/zeroshot_eval.py`
  rebuild the numpy `WallMemory` and accept `--exit-rule orbit`,
  `--odo-noise`, `--shield` exactly as for the torch e7_map checkpoints.
- `scripts/run_frontier.py --step current1b`: the arm (1 B steps, params kept
  at 50 M / 200 M / 500 M); `--step eval` exports `current1b` and
  `current1b50M` and evaluates them with the orbit rule, and adds the
  comparisons current vs current1b, current1b vs frontier, current vs
  current1b50M.
- `scripts/hyper/submit_current1b.sh`: Slurm launcher (§5).

## 3. Port check (12 Dec 2026, Mac CPU)

`jaxsim/port_check.py --wallmap`: the numpy `Simulator` + `WallMemory` and
the JAX simulator + `jaxsim/wallmap.py` step side by side on the same scene
with the same actions. Actions come from the trained `e7_map_seed0` policy
run on the numpy side's 52 numbers, plus N(0, 0.1) noise (`--policy`), so
episodes are long and realistic (random actions end in ~20 steps and never
switch exits). Compared per step and active agent: the two downhill columns
and the bearing column [48]; per agent and episode: exit-switch count and
final locked exit. A row counts as a mismatch when a column differs by more
than 1e-3. Scenes: 500 training-distribution scenes (`sample_scene`, all 10
layouts) and the 500 `novel` scenes (l_turn, blocked_exit, switchback,
u_trap, maze), where the orbit rule switches exits.

| scenes | exit rule | precision | agent-steps | downhill / bearing mismatches | exit switches numpy / JAX | agents with different switches |
|---|---|---|---|---|---|---|
| training 500 | enclosed | float64 | 100,800 | **0 / 0** (worst 3e-8) | 0 / 0 | 0 |
| training 500 | orbit | float64 | 100,400 | **0 / 0** | 2 / 2 | 0 |
| novel 500 | enclosed | float64 | 211,201 | **0 / 0** | 1 / 1 | 0 |
| novel 500 | orbit | float64 | 163,434 | **0 / 0** | **353 / 353** | 0 |
| training 500 | enclosed | float32 | 102,620 | 54 (0.05 %) / 0 | 0 / 0 | 0 |
| novel 500 | orbit | float32 | 163,137 | 714 (0.44 %) / 615 | 334 / 323 | 13 of 2000 |

float64 is the port: identical, step for step, including every exit switch
(the worst column difference, 3e-8, is the float32 rounding of the numpy
observation). The training run uses float32; its differences have two
causes, both outside the port:

1. **Knife-edge raster cells on the frame.** The boundary walls are 3 thick,
   so their inner faces lie at x, y = 1.5 and 98.5, exactly on edges of the
   0.5 raster. A ray hit on the frame lands in either cell depending on the
   last bit of its coordinates; in float32 (positions ~1e-5 off the float64
   simulator) the whole face can sit one raster cell over. In every listed
   mismatch case the differing raster cells are all on the frame faces
   (`--explain`, e.g. 51 of 51, 85 of 85). One raster cell can open or shut
   a 2.0 field cell next to the frame, which bends the downhill direction
   near the frame and, in the novel mazes, flips some reachability tests and
   with them an exit switch (13 of 2000 agents).
2. **Near-ties in the descent.** Field values that differ by ~3e-5 in
   float32 can swap the steepest neighbour (one case of 54 with no raster
   difference).

Both are precision effects of the reference rule itself (the numpy rule is
equally knife-edged; float64 just happens to round the same way in both
codes). They are rare (0.05 % of training agent-steps) and only affect
training; evaluation always runs the numpy wall memory. Not fixed.

Also checked: free mask vs `cv2.distanceTransform` on 200 random rasters
(borders included), 0 differing cells; the wavefront vs `geodesic_wavefront`
on 100 random masks, equal reach and values to float32 rounding (8e-6).

### 3.1 Export and evaluation

A first Mac sanity run (`--recipe e7_map`, 2 k-level bank, 64 envs, first
version of the refresh): validation success 0.354 (256 levels,
deterministic) after 0.29 M agent-steps. `export_ckpt.py` turned `params_last.npz` into a
`wallmap = "on"` checkpoint; `scripts/zeroshot_eval.py --exit-rule orbit
--shield 0.3` ran it on 100 test4 / 100 novel scenes (success 0.925 / 0.568)
and `evaluate.py --exit-rule orbit --odo-noise low` on crowd4, both through
the numpy `WallMemory`. `--resume` with the memory in the carry works.

Final sanity run (staged refresh, `--wm-chunk 0.05`, same bank, 64 envs,
~2,000 agent-steps/s on the Mac): validation success 0.443 / 0.543 / 0.608
at 0.5 / 1.0 / 1.5 M agent-steps. Its `params_best.npz`, exported, on the
same 400 test4 scenes (deterministic, enclosed rule, no filter):

| simulator + wall memory | test4 success (400 scenes) |
|---|---|
| CPU `sim/` + numpy `WallMemory` (`zeroshot_eval.py`) | 0.718 |
| JAX `jaxsim.sim` + `jaxsim/wallmap.py` (float32) | 0.713 |

So the trained policy behaves the same on both stacks (within 1 point, as
DESIGN_FRONTIER §2 required for the frontier arm).


## 4. Speed and memory

`jaxsim/bench_wm.py`: E envs × 8 agents, goal-biased random actions, no
network, after 16 warm-up steps; the simulator alone, then with the wall
memory at each `--chunk`. Mac (Apple M-series CPU, 10 cores, float32,
other jobs idle):

| envs × agents | wall map | chunk | agent-steps/s | ms per env-step |
|---|---|---|---|---|
| 2048 × 8 | off | – | 143,000 | 43 |
| 2048 × 8 | on | 0.25 (first version: plain vmap + pending queue) | 248 | 25,000 |
| 2048 × 8 | on | 0.25 (staged refresh) | 545 | 11,400 |
| 2048 × 8 | on | **0.02** (staged refresh) | **5,720** | 1,084 |
| 64 × 8 | on | 0.25 | 4,450 | 53 |

Peak process memory on the Mac at 2048 × 8: 3.0–3.5 GB (raster 0.66 GB,
fields 0.16 GB, the rest jit buffers). With the network and PPO update
(`train_ippo.py`, 64 envs) the Mac trains at ~1,300 agent-steps/s, about the
torch CPU pipeline's 1.4 k (13 h for 50 M). The CPU is not the target: the
wall memory is 25–100 × the simulator's cost, all of it in batched
elementwise work (dilations, segmented-min scans) that the GPU does well.

**GPU: not measured yet** (no GPU here). The pilot (§5) prints the same
benchmark on the RTX PRO 6000 for chunks 0.02 / 0.05 / 0.1 / 0.25, then
trains 20 M steps and prints `steps/s` and `peak GPU … GB`. Expectation,
not measured: memory 2–5 GB at 2048 × 8 (state ~0.8 GB + chunk
temporaries), far below 96 GB; speed between 20 k and 100 k agent-steps/s,
so 1 B steps takes 3–14 h per seed (the frontier arm without the wall map
runs ~280 k/s). If the pilot is below ~20 k/s (> 14 h per seed), options in
order: raise `--wallmap-every` to 8 (as DESIGN_E7 §4 allowed), fewer envs per
GPU with two seeds per GPU, or 500 M steps instead of 1 B.


## 5. Launch on HyPER

Prerequisite: the frontier setup has run (`/scratch/$USER/frontier/jaxbank/
{train,val}.npz` and `suites/val` exist; `submit_frontier.sh` does it), and
this branch is checked out in `~/research`.

```bash
cd ~/research/policy
PILOT=1 bash scripts/hyper/submit_current1b.sh     # 20 M steps, 2 h limit: speed + peak GPU memory
bash scripts/hyper/submit_current1b.sh             # 3 seeds x 1 B (array 0-2), then eval
```

The pilot log (`/scratch/$USER/frontier/logs/cur1b_pilot_<job>.out`) first
prints the benchmark for chunks 0.02 / 0.05 / 0.1 / 0.25, then `steps/s` and
`peak GPU … GB` at every validation (`runs/pilot_current1b/log.csv` has
`agent_steps_per_s` per update). Take the fastest chunk:
`WM_CHUNK=<best> bash scripts/hyper/submit_current1b.sh` (default 0.05). A
1 B run takes 1e9 / (steps/s) seconds; training is `CHAIN` = 4 chained 12 h
GPU jobs per seed (each resumes from `state.pkl`; raise `CHAIN` if the pilot
says > 48 h). One seed first: `SEEDS=0 bash scripts/hyper/submit_current1b.sh`.
The eval job reruns `run_frontier.py --step eval`, which skips suites
already evaluated and adds `current1b` / `current1b50M` (orbit rule) and
their comparisons; it expects the frontier and compromise runs to exist.
Without Slurm (one GPU, `jaxgpu` env):

```bash
python scripts/run_frontier.py --root /scratch/$USER/frontier --step current1b --seeds 0
```

## 6. Files

- new: `jaxsim/wallmap.py`, `jaxsim/bench_wm.py`, `scripts/hyper/submit_current1b.sh`, this file
- changed: `jaxsim/train_ippo.py` (`--wallmap`, `--recipe`, `--wm-chunk`,
  peak GPU memory in the progress line), `jaxsim/port_check.py`
  (`--wallmap`, `--suite`, `--policy`), `jaxsim/export_ckpt.py` (52-input
  weights), `scripts/run_frontier.py` (`current1b` arm)
