# Published state of the art for our setting: survey and reproduction plan (12 Dec 2026)

Companion to [`FRONTIER_LIT.md`](FRONTIER_LIT.md) (what to build on) and
[`RELATED_WORK.md`](RELATED_WORK.md) (novelty). This file answers Daniel's
critique of [`policy/DESIGN_FRONTIER.md`](../policy/DESIGN_FRONTIER.md): the
"frontier" arm is our own port of the SFL/JaxNav recipe, not the published
methods themselves. It covers step 1 of the three-step plan and plans steps 2
and 3.

## 0. Brief

**Our setting.** Many agents, decentralised, no map, no communication.
- Observation: 50 numbers, namely 16 sectors × 3 classes (obstacle, wall,
  agent; nearest hit per sector) over 220°, range 22, plus the goal bearing and
  our own speed. No goal distance.
- Action: turn (±25° per step) plus speed (≤ 2.5 per step).
- Agent radius 2, so the sensor range is 11 radii.

**Research questions.**
- **RQ1.** Which published methods (2023–2026, plus the older baselines everyone
  still uses) are strong in decentralised, mapless, multi-agent navigation
  with range sensing and a goal direction?
- **RQ2.** Which of them can we actually reproduce: released code, released
  weights, a licence that allows it, and an observation we can map onto ours?
- **RQ3.** Which open external benchmark should our method run on, and what
  does the port need?

**How this was searched.**
- Four perspectives, run in parallel:
  - multi-robot DRL local planners;
  - crowd and social navigation;
  - learned MAPF and continuous multi-agent routing;
  - navigation foundation models and classical baselines.
- Two follow-up rounds filled the gaps: 2025–26 papers, Arena weights, SFL
  checkpoints, TTC.
- Each entry was checked on its arXiv abstract or HTML page and its official
  repository (README and licence in the sidebar). Pages were read on 12 Dec
  2026.
- Full paper tables were mostly not read.
  - Headline numbers come from the abstract, the README, or the part of the
    HTML that was read.
  - "n/s" means the page does not state it.
  - **[unverified]** marks anything I could not confirm.

## 1. Candidate table

Mapping difficulty onto our 50-number observation and turn + speed action:
**L** = a resampling wrapper only; **M** = needs extra quantities that our
simulator already has (ground truth) but our policy never sees; **H** = needs a
different sensor (camera, depth) or a different world model (grid, discrete
moves).

### 1a. Multi-robot / single-robot RL local planners (range sensing)

| Method | Venue | Code (licence) | Weights | Observation | Action | Map | Benchmark open? | Headline numbers |
|---|---|---|---|---|---|---|---|---|
| **JaxNav + SFL** (Rutherford et al., "No Regrets") | NeurIPS 2024 (repo README) | [sampling-for-learnability](https://github.com/amacrutherford/sampling-for-learnability) (Apache-2.0); env in [JaxMARL](https://github.com/FLAIROx/JaxMARL/tree/main/jaxmarl/environments/jaxnav) | **No.** README mentions a `checkpoints/` folder; none at the repo root **[unverified in subfolders]** | 200 range beams, 360°, max 6 m; own linear and angular velocity; goal as polar vector (distance clipped to range) | continuous (v, ω) differential drive; 15-action discrete option | L–M (needs goal distance; beams are classless **[unverified]**) | **Yes**, JAX, grid maps of 1 m cells, `num_agents` free (paper: 4, IPPO) | Multi-agent: SFL beats all UED baselines (figures only). Multi-agent SFL run ≈ 25 h on one RTX 4090 (from a page summary) |
| **Long et al.** | ICRA 2018 **[venue not on arXiv page]**; arXiv 1709.10082 | No official code. Unofficial [Acmece/rl-collision-avoidance](https://github.com/Acmece/rl-collision-avoidance) (**no licence file**; author not affiliated with the paper) | **Yes, unofficial:** `policy/stage1_1.pth`, `stage1_2.pth`, `stage2.pth` | 3 stacked frames × 512 beams, 180°, 4 m; goal in polar form (distance, angle); own (v, ω) | continuous v∈(0,1), ω∈(−1,1) | **L** (closest to ours, but needs goal distance) | Stage circle and random scenes; simple to rebuild | Circle: 100 % success up to 15 robots, 96.5 % at 20, vs NH-ORCA 78 % (summary) |
| Fan et al. (hybrid MRCA) | IJRR 2020 **[venue not confirmed]**; arXiv 1808.03841 | n/s | n/s | as Long + hybrid rule switching **[unverified]** | (v, ω) | L | no | n/s |
| **RL-RVO-Nav** (Han et al.) | RA-L 2022 | [hanruihua/rl_rvo_nav](https://github.com/hanruihua/rl_rvo_nav) (MIT) | **Yes:** README runs a pretrained model (`policy_test_pre_train.py`); file path n/s | sequence of VO/RVO vectors to obstacles and neighbours, bidirectional RNN; goal **[n/s]** | differential drive; exact form n/s | **M** (needs neighbour velocities and circle-shaped obstacles; our walls are segments) | IR-SIM, open | Better success, travel time and speed than SOTA (abstract; no numbers) |
| **MuRoSim** (Jestel et al.) | ICRA 2024 | [iml130/MuRoSim](https://github.com/iml130/MuRoSim) (MIT, C++20 + pybind11) | No | 2D lidar (example: 32 beams); full vector n/s | holonomic (vx, vy, ω) | L | **Yes**: simulator plus 2026 procedural map generators (sparse, maze, graph, WFC) | 2026 follow-up (arXiv 2605.02528, ETFA 2026 per README): sparse-trained specialist 3.3 % on mazes; mixed-generator policy 91.5 ± 1.1 %; A* subgoal input 98.9 ± 0.4 % |
| Arena 3.0 / 4.0 / ROSNavRL | RSS 2024 / ICRA 2025 (org README) | [Arena-Rosnav](https://github.com/Arena-Rosnav/arena-rosnav) (MIT); [rosnav-rl](https://github.com/Arena-Rosnav/rosnav-rl) (MIT) | **No** for ROS 2; old ROS 1 repo (GPL-2.0, unmaintained since 2023) has an `agents/` folder **[contents unverified]** | LaserScan (example 720 beams, 30 m) + goal pose | Twist (v, ω) | L | Yes, but ROS 2 / Gazebo / Isaac; heavy | Platform papers; no planner numbers in abstracts |
| FlashNav (Wang et al.) | arXiv 2606.15846, 2026, venue n/s | **Not released** | No | **sector-pooled ranges** + goal distance and direction + velocity (very close to ours) | (v, ω) or (vx, vy, ω) | L | BARN | BARN: success 94.0 %, score 0.462 vs 0.388 for the best baseline; trains in < 30 s on one RTX 5090. Single-agent |
| NavRL (Xu et al.) | RA-L 2025 | [Zhefan-Xu/NavRL](https://github.com/Zhefan-Xu/NavRL) (MIT) | **Yes** (README: "pretrained model"; path n/s) | 3D UAV perception (Isaac Sim) **[details n/s]** | velocity + VO safety shield | H (3D, UAV) | Isaac Sim | "fewest collisions" (abstract) |
| CAMAR (Pshenitsyn, Panov, Skrynnik) | arXiv 2508.12845, 2025, venue n/s | [AIRI-Institute/CAMAR](https://github.com/AIRI-Institute/CAMAR) (licence n/s) | n/s | lidar-*inspired* vectors to the closest objects (no ray tracing) + goal direction | continuous force or (v, ω) | M | **Yes**, JAX, up to 100 k env-steps/s | random_grid success: MAPPO 0.83, RRT*+PD 0.68, IPPO 0.41; labmaze: RRT*+PD 0.69, MAPPO 0.57 |
| VMAS navigation (Bettini et al.) | DARS 2022 | [VMAS](https://github.com/proroklab/VectorizedMultiAgentSimulator) (GPL-3.0); [BenchMARL](https://github.com/facebookresearch/BenchMARL) (MIT) | No | own position and velocity + relative goal vector + 12 lidar rays, range 0.35 | 2D force (holonomic) | M (absolute position) | Yes, torch | plots only |

### 1b. Crowd / social navigation (pedestrians as other agents)

| Method | Venue | Code (licence) | Weights | Observation | Action | Map | Benchmark | Headline |
|---|---|---|---|---|---|---|---|---|
| **HEIGHT** (Liu et al.) | T-ASE 2026 (DOI 10.1109/TASE.2025.3646588) | [CrowdNav_HEIGHT](https://github.com/Shuijing725/CrowdNav_HEIGHT) (MIT) | **Yes**, [Google Drive](https://drive.google.com/drive/folders/1B1EA_gTMKg3hFQ_PXpQYjA8JBRHgmEQR) | heterogeneous graph over robot, humans and obstacles; policy variants named `..._lidar`, `lidar_gru` (lidar input inferred from names **[unverified]**) | n/s **[unverified]** | **M** (needs human positions) | CrowdSim 3D, open | Beats SOTA in success and time (abstract; no numbers read) |
| CrowdNav++ (Liu et al.) | ICRA 2023 | [CrowdNav_Prediction_AttnGraph](https://github.com/Shuijing725/CrowdNav_Prediction_AttnGraph) (MIT) | **Yes**, `trained_models/` in repo | human states + predicted trajectories (attention graph) | n/s | M (no walls at all) | CrowdSim, open | n/s |
| DRL-VO (Xie & Dames) | T-RO 2023 | [drl_vo_nav](https://github.com/TempleRAIL/drl_vo_nav) (GPL-3.0) | default path `src/model/drl_vo.zip` in launch file **[presence unverified]** | lidar history + pedestrian kinematic maps + sub-goal | steering + forward velocity | M | Gazebo + pedsim (ROS), heavy | n/s |
| DR-MPC (Han et al.) | RA-L 2025 | [DR-MPC](https://github.com/James-R-Han/DR-MPC) (no licence) | n/s | past robot velocities, path nodes, human positions | (v, ω) | H (needs a global path) | CrowdNav-based | sim success 0.57 vs ORCA 0.60 |
| GA3C-CADRL (Everett et al.) | IROS 2018 / IEEE Access 2021 | [gym-collision-avoidance](https://github.com/mit-acl/gym-collision-avoidance) (MIT) | Ships the **SA-CADRL** policy; GA3C weights in a separate repo **[unverified]** | other agents' states (LSTM) + goal | (v, heading) | M | open gym | n/s |

### 1c. Learned MAPF / grid coordination

| Method | Venue | Code (licence) | Weights | Observation | Action | Map |
|---|---|---|---|---|---|---|
| MAPF-GPT | AAAI 2025 | [MAPF-GPT](https://github.com/CognitiveAISystems/MAPF-GPT) (MIT) | **Yes**, [HuggingFace](https://huggingface.co/aandreychuk/MAPF-GPT) 2M / 6M / 85M | tokenised 11×11 **cost-to-go** window + neighbours' goals and actions | 5 discrete grid moves | **H**: cost-to-go needs the global map, so it is not mapless |
| SCRIMP | IROS 2023 **[venue not on arXiv page]** | [marmotlab/SCRIMP](https://github.com/marmotlab/SCRIMP) (MIT) | Yes, Dropbox link in README | 3×3 FOV channels incl. heuristic maps + communication | grid moves | H (communication, grid) |
| Follower (Learn to Follow) | AAAI 2024 **[not on arXiv page]** | not linked on arXiv | n/s | 11×11 obstacles + planned path + agents | grid moves | H (uses a global path) |
| POGEMA benchmark | ICLR 2025 | Cognitive-AI-Systems/pogema (MIT) | — | (2R+1)² × 3 grid FOV | grid moves | H |

### 1d. Navigation foundation models

| Model | Venue | Weights | Input | Can our setting feed it? |
|---|---|---|---|---|
| GNM / ViNT / NoMaD | ICRA 2023 / CoRL 2023 / (ICRA 2024, not stated in repo) | Yes, MIT, Google Drive | RGB frames + **image goal** (topological map) → waypoints | **No**: no camera, no image goals |
| NavDP | ICRA 2026 (repo header) | form-gated, CC BY-NC-SA | RGB-D + point / image goal → trajectories | No: depth camera |
| X-Mobility (NVIDIA) | arXiv 2024–25 | Yes, Apache-2.0, HF | camera images | No |
| NavFoM | arXiv 2509.12129 (venue n/s) | **not released** | multi-view RGB + language | No |
| RangeNav (ETH) | arXiv 2610.29845 (Oct 2026) | **not yet** ("coming soon") | 360° LiDAR range image, 183 k-param encoder | Partly: a 360° range image can be rendered from our sim, but the class split and goal format do not match. **Watch** |
| Gigaflow (Apple) | arXiv 2502.03349 | n/s | driving vectors | No (driving) |

Verdict: the vision models need a camera our world does not have. Rendering
one from a 2D sketch scene would test the renderer, not the policy. **No
navigation foundation model is a fair zero-shot baseline in our setting
today.** RangeNav is the only one with a LiDAR input, and it has not released
its code or weights.

### 1e. Classical baselines

| Method | Reference | Code (licence) | Status in our repo |
|---|---|---|---|
| ORCA | van den Berg et al. 2011; [RVO2](https://github.com/snape/RVO2), [Python-RVO2](https://github.com/sybrenstuvel/Python-RVO2) (Apache-2.0) | yes | done (`policy/orca.py`, DESIGN_ORCA) |
| TTC power law | Karamouzas, Skinner & Guy, *PRL* 113, 238701 (2014), verified on APS | no official code found **[unverified]**; implement from the paper (one force term) | missing |
| Social force | Helbing & Molnár 1995; [PySocialForce](https://github.com/yuxiang-gao/PySocialForce) (MIT, Moussaïd 2010 extension) | yes | missing |

All three get privileged neighbour states. They are a reference point, not a
mapless competitor.

## 2. What the table shows (RQ1, RQ2)

- **Few published multi-robot planners release usable weights.** Three methods
  in or near our setting do:
  - Long et al., unofficial weights with no licence;
  - RL-RVO-Nav, MIT, multi-robot;
  - the CrowdNav++ / HEIGHT family, MIT, a single robot among scripted humans.

  The methods that define the recent recipe (SFL/JaxNav, MuRoSim, FlashNav,
  CAMAR) release code at most, never weights. So "zero-shot with their
  weights" is possible for only about three methods. For the rest, the honest
  reproduction is **their code, retrained by us**.
- **Nobody else uses our exact observation.**
  - Every lidar method gives the goal as distance plus angle; we give the
    bearing only.
  - None splits ranges by class. JaxNav's classless lidar is the closest
    **[class handling unverified]**.
  - Any zero-shot adapter therefore feeds them *more* than our policy sees
    (goal distance, full-resolution beams). That favours them, so it is safe
    for a fair comparison.
- **The closest 2026 work points the same way we do.** FlashNav pools ranges by
  sector, like we do. The MuRoSim 2026 follow-up finds that procedural map
  diversity, plus an A* subgoal, drives generalisation: success rises from
  3.3 % to 91.5–98.9 %. That suggests our "hand-designed feature" story should
  be compared against "map diversity" and "planner subgoal" arms, not only
  against more training steps.
- **Crowd navigation solves a different problem.** Its methods assume one
  learner among scripted humans, with human positions given. They are
  strong, but they are not decentralised self-play. Use one as a
  representative, not several.
- **Learned MAPF does not fit.** All of it assumes a grid with discrete moves,
  and MAPF-GPT and Follower use global cost-to-go or path information. It is
  not mapless; leave it out of the main table.

## 3. Shortlist (ranked)

| Rank | Method | Zero-shot with their weights | Retrain in our JAX sim | Why |
|---|---|---|---|---|
| 1 | **SFL + IPPO on JaxNav, official code** | no weights; train their code on JaxNav ourselves, then transfer | yes (their network and hyper-parameters on our levels) | Answers the critique directly: replaces our homemade port with the authors' code and configuration. JAX, Apache-2.0, multi-agent lidar. Also step 3's benchmark. |
| 2 | **Long et al. 2018** (Acmece weights) | **yes** (3 checkpoints) | yes (CNN over 3 × 512 beams, PPO, two-stage curriculum) | The canonical decentralised multi-robot lidar policy, and the closest observation and action to ours. Every paper in this line compares against it. |
| 3 | **HEIGHT** (T-ASE 2026) | **yes** (Drive weights) | yes, but needs porting a graph transformer | Newest peer-reviewed method with weights; handles crowds *and* obstacles; MIT. |
| 4 | **RL-RVO-Nav** (RA-L 2022) | **yes** | yes (small RNN) | The only multi-robot, decentralised planner with MIT code and weights; a VO-shaped reward is a different design from ours. |

Alternates:
- MuRoSim with its procedural generators: code only. Use it as a
  generalisation *suite*, not as a method.
- CAMAR's MAPPO: JAX, but no ray-traced sensing.

Watch, no release yet: FlashNav, RangeNav.

Licence caveat for #2: the Acmece repository has **no licence**. Running it
for evaluation is fine. Redistributing its weights or code in our repository
is not; download them in a script instead.

## 4. Integration plans

Shared adapter idea:
- Their observation comes from **our simulator's ground truth**, cast at their
  sensor resolution. Do not resample our 16 sectors, because that would starve
  their policy.
- Their action is mapped to our turn and speed with clipping.
- Scale distances by agent radius. Our radius is 2 and our range 22 (11
  radii).
- Report both variants:
  - "their sensor, their range" (best case for them);
  - "their sensor, our range and FOV, rest zero-padded" (same information as
    us).
- Compute anchor: about 282 k agent-steps/s on our JAX sim with 16 rays, so
  1 B steps is about 1 GPU-hour. More rays slow it roughly in proportion to
  the ray count. The estimates below assume 3 seeds.

### 4.1 SFL / JaxNav, official code (rank 1)

- **Zero-shot.**
  1. Train the official `sampling-for-learnability` multi-agent JaxNav config,
     unchanged (their 4-agent IPPO).
  2. Write a JaxNav observation adapter in `policy/jaxsim/adapters/jaxnav.py`:
     - 200 beams over 360° to range 6 m, rescaled by robot size (their robot is
       a 0.5 m square, ours a radius-2 disc);
     - own (v, ω) from our speed and last turn;
     - goal (distance, angle) from ground truth.
  3. Map their (v, ω) action to our speed and turn, clipped to our limits.
  4. Evaluate with our `evaluate.py` suites (test4, novel, crowd4–16).
- **Retrain in our sim.**
  - Their network and hyper-parameters on our level bank.
  - Two observation variants: (a) their 200-beam observation; (b) our 50
    numbers. Variant (b) isolates "their recipe" from "their sensor".
  - The SFL sampler is already ported; diff it against theirs and adopt their
    constants.
- **GPU-hours.**
  - Their JaxNav training: about 25 h per seed on an RTX 4090 (page
    summary), so roughly 10–25 h per seed on Blackwell, **[unverified]**
    40–75 h in all.
  - Retraining in our sim at 200 beams: about 5–10× slower than 16 rays, so
    about 1 B steps in 5–10 h per seed, 15–30 h in all.
  - Total about 60–100 GPU-h.

### 4.2 Long et al. (rank 2)

- **Zero-shot.**
  - Port the Acmece network (PyTorch; the code is Python 2.7 and ROS Kinetic,
    but the policy file is plain PyTorch) to a numpy or torch controller.
  - Observation: 512 beams over the front 180°, range 4 m rescaled, for the
    last 3 frames. Goal as (distance, angle). Own (v, ω).
  - Action: v ∈ (0, 1) × our max speed; ω × our max turn. Their ω is a rate,
    so match the time step.
  - CPU only, about 1 day of work.
- **Retrain.**
  - Add a configurable-beam lidar to `jaxsim` (also needed for 4.1).
  - Their CNN with PPO, two-stage curriculum. Their stage 1 is a simple
    scene; stage 2 adds more robots.
  - Train on our 10 layouts with 3 seeds. Budget 500 M steps per seed at
    1.5 k rays (512 × 3): about 30–50 k agent-steps/s, so about 3–5 h per
    seed and 10–15 GPU-h in all.

### 4.3 HEIGHT (rank 3)

- **Zero-shot.**
  - Build a wrapper that gives each agent:
    - the positions of the other agents in view, to stand in for "humans";
    - obstacles as lidar or points, per their `lidar` variant
      **[input format unverified; read `crowd_nav/configs` first]**;
    - the robot state and the goal.
  - Every other agent runs the same HEIGHT policy (self-play).
  - Caveat: HEIGHT was trained with scripted humans, so mutual yielding is out
    of distribution. That is a real finding, not a bug.
  - About 2–3 days of work.
- **Retrain.**
  - Port the graph transformer to Flax, or call torch through DLPack.
  - Train in our sim with all agents learning.
  - Budget 200 M steps per seed: the attention network is slower than the
    environment, about 10–20 GPU-h in all, plus about 1 week of engineering.
  - Optional; decide after the zero-shot result.

### 4.4 RL-RVO-Nav (rank 4)

- **Zero-shot.**
  - Compute VO/RVO vectors from ground truth: neighbours as discs with
    velocity.
  - Walls are segments. Approximate them by chains of discs of radius about
    1 (our wall half-thickness) inside the sensor range.
  - Goal as in their IR-SIM environment **[format unverified]**.
  - Map their differential-drive action to ours.
  - CPU, about 2 days.
- **Retrain.**
  - Vectorised VO features in JAX (cheap) and their bidirectional GRU.
  - About 1 B steps in 3–5 GPU-h in all.

### 4.5 Classical (no GPU)

Add TTC power law and social force next to ORCA, tuned with CMA-ES on the
training layouts (FRONTIER_LIT #7). About 1–2 days, CPU.

**Total for step 2:** about 100–150 GPU-h on HyPER C3, plus about 3 weeks of
engineering. Run the zero-shot runs (CPU) first; they decide whether 4.3 is
worth retraining.

## 5. External benchmark for our method (RQ3)

**Choice: JaxNav multi-agent (primary).**
- It is open (JAX, Apache-2.0) and multi-agent.
- It has lidar sensing and is the benchmark the SFL authors report on.
- It runs at our speed on the same GPUs.

**Secondary choices.**
- MuRoSim's procedural generators: a generalisation suite (maze, WFC). Its
  2026 numbers give an outside reference.
- BARN: single-robot. Only if a reviewer asks for a standard benchmark.
- CAMAR: a JAX multi-agent routing benchmark with published MAPPO numbers,
  but no ray tracing, so it needs an adapter.

**Port to JaxNav.**
1. **Observation wrapper** (`jaxsim/adapters/from_jaxnav.py`).
   - From JaxNav's state, cast 16 rays over the front 220°. Classes: grid
     cells are walls and other robots are agents. JaxNav has no separate
     "obstacle" class, so leave that channel at max range, or label small
     connected components as obstacles.
   - Use JaxNav's own lidar only if it can separate robots from walls
     **[unverified]**.
   - Goal bearing from its polar goal; drop the distance. Our own speed from
     its state.
   - Scale range to match the agent-size ratio. 11 radii with a 0.25 m
     half-width gives 2.75 m; JaxNav's sensor reaches 6 m. Report both 2.75 m
     and 6 m.
2. **E7 wall memory.**
   - The seen-wall map needs ego pose, which JaxNav's state has. That counts
     as odometry; state it.
   - The orbit-exit rule runs unchanged.
3. **Action.** Our (turn, speed) maps to JaxNav (ω, v): ω = turn / dt, v =
   speed / dt, scaled by robot size and clipped to JaxNav limits.
4. **Protocol.** Two runs:
   - **retrain** `e7_map` inside JaxNav (fair: SFL also trains there);
   - **zero-shot** transfer of our existing weights.

   Evaluate on the SFL repository's held-out level sets and metrics
   (success, collision, timeout). Compare against the numbers from the 4.1
   runs, not against figures read off the paper.
5. **Cost.** About 1 week of engineering. Retraining takes about 3–10 GPU-h
   (16 rays, near our throughput).

## 6. Verification gaps

- Venue not on the arXiv page: Long et al. (ICRA 2018), Fan et al. (IJRR
  2020), SCRIMP (IROS 2023), Follower (AAAI 2024), NoMaD (ICRA 2024). These
  are commonly cited venues, but I did not confirm them.
- **SFL checkpoints:** the README mentions them, but no `checkpoints/` folder
  is at the repo root. Subfolders were not opened.
- **JaxNav lidar classes:** it is unknown whether the beams see other robots
  as distinct from walls. Read `jaxnav_env.py` before writing the adapter.
- **HEIGHT and CrowdNav++ observation and action spaces:** not in the README
  or abstract. Read the configs.
- **RL-RVO-Nav and NavRL weight file paths:** the README says weights exist;
  the files were not located.
- **Headline numbers:** the SFL multi-agent and Long et al. numbers come from
  page summaries, not verbatim tables. HEIGHT, DRL-VO, RL-RVO-Nav and
  CrowdNav++ report no numbers in their abstracts or READMEs.
- **TTC power law:** the official code page failed to load (certificate
  error). Code status unknown.
- **Possibly missed:** 2025–26 multi-robot DRL work with released weights.
  Searches found no new peer-reviewed, decentralised, lidar-based multi-robot
  planner with weights beyond those listed. A search by citations to Long et
  al. 2018 could still turn one up.
