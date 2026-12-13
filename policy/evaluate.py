"""Evaluate a controller on fixed suites (DESIGN.md §5.2–§5.3).

    python evaluate.py --ckpt RUN/ckpt_best.pt --suites test4,test_mixed --data-root D --out OUT
    python evaluate.py --greedy                --suites test4,test_mixed --data-root D --out OUT
    python evaluate.py --orca straight|path    --suites test4,test_mixed --data-root D --out OUT

Owns: the controllers (``GreedyController`` = ``physics.greedy_action``,
``PolicyController`` = a trained network; ``orca.ORCAController`` lives in
``orca.py``), ``run_episode`` (one scene, one
episode, the §5.3 row), the CLI that writes ``per_scene.csv``, ``metrics.json``
and ``trajectories/``, and ``Validator`` (the same code on a suite, for
``train.py``).

Invariants:
- One scene = one episode with the simulator exactly as trained (collision ends
  the agent). No noise, deterministic policy unless ``--stochastic`` (then a
  fixed-seed generator).
- ``run_episode`` steps the ``Simulator`` itself; the collision split asks
  ``Simulator._hits_static`` at the step the agent was removed (the simulator
  gives static hits precedence, and so does this).
- Episodes are independent, so a process pool changes nothing but speed.
- Evaluation runs the suite's physics with the *default* reward
  (DESIGN_E3.md §3.2): the metrics count outcomes, which no reward changes, and
  the simulator builds no geodesic fields (``orca_path`` builds its own, as
  its map). A checkpoint trained on different physics
  (anything but reward fields and style) is refused.
- E7 (DESIGN_E7.md §5.1): every row also carries ``loop_rate``,
  ``loop_success_rate``, ``noloop_success_rate``, ``exit_switches`` and
  ``multi_exit``; validation (``Validator``) leaves them out, so ``val.csv``
  keeps its columns. A policy trained with ``wallmap = "on"`` keeps its wall
  memory inside ``PolicyController``.
- ``metrics.json`` identity carries ``variant``: the run directory's name
  without ``_seed<k>`` (``greedy`` for the null model, ``orca_straight`` /
  ``orca_path`` for ORCA, DESIGN_ORCA.md §3).
"""
from __future__ import annotations

import _paths  # noqa: F401

import argparse
import csv
import json
import math
import multiprocessing as mp
import re
from pathlib import Path

import numpy as np
import torch

from env import (ObsStack, actions_to_sim, base_obs_dim, in_training_layouts, obs_dim,
                 to_policy_obs, wallmap_on)
from nets import ActorCritic
from physics import Simulator, greedy_action
from policyconfig import RunConfig, default_reward, physics_fields, sim_config_from_dict
from scene import Scene
from suites import load_suite

BOTTLENECK_BINS = [(5.2, 7.0), (7.0, 10.0), (10.0, 15.0), (15.0, math.inf)]
ROW_METRICS = ["success_rate", "collision_rate", "static_collision_rate",
               "agent_collision_rate", "timeout_rate", "collision_violations",
               "remaining_agents", "finish_time", "mean_finish_step", "mean_path_length",
               "all_reached"]
# DESIGN_E7.md §5.1: in per_scene.csv and metrics.json, never in validation (val.csv)
E7_METRICS = ["loop_rate", "loop_success_rate", "noloop_success_rate", "exit_switches"]
LOOP_MIN_STEP = 0.2                 # steps shorter than this carry no heading
LOOP_TURN = 2 * math.pi             # a loop: the cumulative heading change spans 360 deg


def turning(path) -> float:
    """max - min of the cumulative signed heading change along ``path`` (radians).

    Steps shorter than ``LOOP_MIN_STEP`` are dropped; fewer than 3 steps -> 0.
    The loop metric of the 16 Nov failure analysis (DESIGN_E7.md §5.1)."""
    p = np.asarray(path, float).reshape(-1, 2)
    d = np.diff(p, axis=0)
    d = d[np.hypot(d[:, 0], d[:, 1]) > LOOP_MIN_STEP]
    if len(d) < 3:
        return 0.0
    h = np.arctan2(d[:, 1], d[:, 0])
    dh = (np.diff(h) + np.pi) % (2 * np.pi) - np.pi
    cum = np.concatenate([[0.0], np.cumsum(dh)])
    return float(cum.max() - cum.min())


def is_multi_exit(scene) -> bool:
    from scene import RegionSet
    return any(isinstance(g, RegionSet) and len(g) > 1
               for g in (scene.goal_for(a) for a in scene.agents))


# ------------------------------------------------------------ controllers

class GreedyController:
    name = "greedy"

    def reset(self, sim):
        pass

    def act(self, sim, obs51):
        return np.stack([greedy_action(sim, i) for i in range(len(sim.pos))])


class PolicyController:
    """A trained actor-critic acting on the 50-number (or stacked) observation."""

    def __init__(self, run_cfg: RunConfig, weights: dict, deterministic=True, seed=0,
                 odo_noise=None, exit_rule="enclosed", wallmap_visit=None):
        self.cfg, self.det = run_cfg, deterministic
        self.exit_rule = exit_rule
        self.wallmap_visit = wallmap_visit          # None: as trained
        self.seed = seed
        self.odo_noise = odo_noise or getattr(run_cfg.env, "odo_noise", "none")
        torch.set_num_threads(1)
        self.model = ActorCritic(obs_dim(run_cfg.env), run_cfg.net)
        self.model.set_weights(weights)
        self.model.eval()
        self.gen = torch.Generator().manual_seed(seed)
        self.name = run_cfg.net.memory

    def reset(self, sim):
        n = len(sim.pos)
        self.state = self.model.initial_state(n)
        self.first = torch.ones(n, dtype=torch.bool)
        ec = self.cfg.env
        self.stack = (ObsStack(n, ec.stack_k, base_obs_dim(ec)) if ec.memory == "stack" else None)
        self.wm = None
        if wallmap_on(ec):
            from dataclasses import replace
            from wallmap import WallMemory
            rng = None
            if self.odo_noise != "none":
                # per scene, so the drift does not depend on how scenes are chunked
                import zlib
                key = zlib.crc32(json.dumps(sim.scene.as_dict(), sort_keys=True).encode())
                rng = np.random.default_rng([self.seed, key])
            if self.wallmap_visit is not None:
                ec = replace(ec, wallmap_visit=self.wallmap_visit)
            self.wm = WallMemory(sim.cfg, replace(ec, odo_noise=self.odo_noise), rng,
                                 exit_rule=self.exit_rule)
            self.wm.reset(sim)

    @property
    def exit_switches(self):
        return None if self.wm is None else self.wm.switches

    def act(self, sim, obs51):
        obs = to_policy_obs(obs51, self.cfg.env)
        if self.wm is not None:
            obs = self.wm.observe(sim, obs)
        if self.stack is not None:
            if self.first.any():
                self.stack.clear(self.first.numpy())
            obs = self.stack.push(obs)
        with torch.no_grad():
            dist, _, self.state = self.model.step(torch.from_numpy(obs), self.state, self.first)
            a = dist.mean
            if not self.det:
                a = a + dist.stddev * torch.randn(a.shape, generator=self.gen)
        self.first = torch.zeros_like(self.first)
        return actions_to_sim(a.numpy())


def load_policy(ckpt_path, deterministic=True, seed=0):
    from train import load_ckpt
    ck = load_ckpt(Path(ckpt_path))
    cfg = RunConfig.from_dict(ck["config"])
    ctrl = PolicyController(cfg, {k: v.numpy() for k, v in ck["model"].items()},
                            deterministic, seed)
    return ctrl, cfg, sim_config_from_dict(ck["config"]["sim"]), ck


# ---------------------------------------------------------------- episode

def run_episode(scene, controller, sim_cfg, env_cfg=None, record=False) -> dict:
    """One scene, one episode; the §5.3 row (plus trajectories when ``record``)."""
    sim = Simulator(scene, sim_cfg)
    controller.reset(sim)
    obs = sim.observe()
    n = len(scene.agents)
    static_hit = np.zeros(n, bool)
    was_active = sim.active.copy()
    done = sim.done
    while not done:
        obs, _, done = sim.step(controller.act(sim, obs))
        for i in range(n):
            if was_active[i] and sim.outcome[i] == "collision":
                static_hit[i] = sim._hits_static(i)       # position is frozen at the hit
        was_active = sim.active.copy()
    st = sim.stats()
    coll = np.array([o == "collision" for o in sim.outcome])
    reached = [i for i in range(n) if sim.outcome[i] == "goal"]
    row = {"layout": scene.layout, "n_agents": n, "bottleneck": scene.bottleneck,
           "success_rate": st["success_rate"], "collision_rate": st["collision_rate"],
           "static_collision_rate": float((coll & static_hit).sum() / n),
           "agent_collision_rate": float((coll & ~static_hit).sum() / n),
           "timeout_rate": st["timeout_rate"], "collision_violations": st["collision_violations"],
           "remaining_agents": st["remaining_agents"], "finish_time": st["finish_time"],
           "mean_finish_step": (float(np.mean([sim.finish_step[i] for i in reached]))
                                if reached else float("nan")),
           "mean_path_length": st["mean_path_length"],
           "all_reached": int(len(reached) == n)}
    loops = np.array([turning(t) >= LOOP_TURN for t in sim.trajectories])
    goal = np.array([o == "goal" for o in sim.outcome])
    sw = getattr(controller, "exit_switches", None)
    row.update(loop_rate=float(loops.mean()) if n else 0.0,
               loop_success_rate=float(goal[loops].mean()) if loops.any() else float("nan"),
               noloop_success_rate=float(goal[~loops].mean()) if (~loops).any() else float("nan"),
               exit_switches=float(np.mean(sw)) if sw is not None else 0.0,
               multi_exit=int(is_multi_exit(scene)))
    if record:
        row["trajectories"] = [[list(map(float, p)) for p in t] for t in sim.trajectories]
        row["outcomes"] = list(sim.outcome)
        row["collision_pos"] = [list(map(float, sim.pos[i])) if coll[i] else None
                                for i in range(n)]
    return row


# ------------------------------------------------------------ aggregation

def _mean(rows, key):
    v = [r[key] for r in rows if r[key] is not None and not (isinstance(r[key], float)
                                                              and math.isnan(r[key]))]
    return float(np.mean(v)) if v else float("nan")


def summarise(rows: list) -> dict:
    keys = ROW_METRICS + [k for k in E7_METRICS if rows and all(k in r for r in rows)]
    return {"scenes": len(rows), **{k: _mean(rows, k) for k in keys}}


def metrics_for(rows: list) -> dict:
    """``overall``, ``per_layout`` and ``per_bottleneck`` of one suite's rows."""
    layouts = sorted({r["layout"] for r in rows})
    out = {"overall": summarise(rows),
           "per_layout": {l: summarise([r for r in rows if r["layout"] == l]) for l in layouts},
           "per_bottleneck": {}}
    for lo, hi in BOTTLENECK_BINS:
        sel = [r for r in rows if r["bottleneck"] is not None and lo <= r["bottleneck"] < hi]
        key = f"[{lo:g},{'inf' if hi == math.inf else format(hi, 'g')})"
        out["per_bottleneck"][key] = summarise(sel) if sel else {"scenes": 0}
    if rows and all("multi_exit" in r for r in rows):          # DESIGN_E7.md §5.2
        sel = [r for r in rows if r["multi_exit"]]
        out["multi_exit"] = summarise(sel) if sel else {"scenes": 0}
    return out


# --------------------------------------------------------------- pool code

def _eval_chunk(args):
    """Worker: a list of scene dicts -> rows. Module-level so ``spawn`` can pickle it."""
    cfg_dict, weights, scene_dicts, sim_dict, deterministic, seed = args[:6]
    odo = args[6] if len(args) > 6 else None
    exit_rule = args[7] if len(args) > 7 else "enclosed"
    shield = args[8] if len(args) > 8 else None
    if shield is None:
        shield = trained_shield(RunConfig.from_dict(cfg_dict))
    stuck = args[9] if len(args) > 9 else "rotate"
    visit = args[10] if len(args) > 10 else None
    cfg = RunConfig.from_dict(cfg_dict)
    motion = args[11] if len(args) > 11 and args[11] is not None else trained_motion(cfg)
    sim_cfg = sim_config_from_dict(sim_dict)
    ctrl = PolicyController(cfg, weights, deterministic, seed, odo, exit_rule, visit)
    if shield is not None:
        from shield import Shield
        ctrl = Shield(ctrl, sim_cfg, shield, stuck=stuck, agent_motion=motion)
    return [run_episode(Scene.from_dict(d), ctrl, sim_cfg) for d in scene_dicts]


def trained_shield(run_cfg):
    """The filter margin a checkpoint was trained with (DESIGN_SHIELD.md), else None."""
    m = getattr(run_cfg.env, "shield", -1.0)
    return m if m >= 0 else None


def trained_motion(run_cfg):
    """The filter's neighbour-motion rule a checkpoint was trained with ("none" if none)."""
    return getattr(run_cfg.env, "shield_motion", "none") if trained_shield(run_cfg) is not None \
        else "none"


def _greedy_chunk(args):
    scene_dicts, sim_dict = args
    sim_cfg = sim_config_from_dict(sim_dict)
    return [run_episode(Scene.from_dict(d), GreedyController(), sim_cfg) for d in scene_dicts]


def _orca_chunk(args):
    from orca import ORCAController
    mode, scene_dicts, sim_dict = args[:3]
    walls = args[3] if len(args) > 3 else "chain"
    sim_cfg = sim_config_from_dict(sim_dict)
    ctrl = ORCAController(mode, walls=walls)
    return [run_episode(Scene.from_dict(d), ctrl, sim_cfg) for d in scene_dicts]


class Validator:
    """Deterministic policy on a suite, optionally in a persistent process pool.

    ``layouts`` keeps only the scenes of those training layouts, so a layout
    held out of training cannot choose ``ckpt_best.pt`` (DESIGN_E4.md §3);
    with all ten layouts every scene stays, in order."""

    def __init__(self, suite_dir, sim_cfg, workers=0, layouts=None):
        from dataclasses import asdict
        items = load_suite(suite_dir)
        if layouts is not None:
            items = [(n, s) for n, s in items if in_training_layouts(s, layouts, sim_cfg)]
            if not items:
                raise ValueError(f"{suite_dir}: no validation scene of {list(layouts)}")
        self.names, scenes = zip(*items)
        self.scene_dicts = [s.as_dict() for s in scenes]
        self.sim_dict = asdict(sim_cfg)
        self.workers = workers
        self.pool = mp.get_context("spawn").Pool(workers) if workers > 0 else None

    def run(self, run_cfg, weights) -> dict:
        n = len(self.scene_dicts)
        k = max(1, self.workers) * 2
        chunks = [self.scene_dicts[i::k] for i in range(k)]
        jobs = [(run_cfg.to_dict(), weights, c, self.sim_dict, True, 0) for c in chunks if c]
        parts = self.pool.map(_eval_chunk, jobs) if self.pool else [_eval_chunk(j) for j in jobs]
        rows = [r for p in parts for r in p]
        assert len(rows) == n
        m = metrics_for(rows)
        out = {k: v for k, v in m["overall"].items() if k not in E7_METRICS}
        out.pop("scenes")
        for l, v in m["per_layout"].items():
            out[f"success_{l}"] = v["success_rate"]
        return out

    def close(self):
        if self.pool:
            self.pool.close()
            self.pool.join()


# ------------------------------------------------------------------- CLI

def evaluate_suites(controller_factory, chunk_fn_args, suites: dict, workers: int, out: Path,
                    identity: dict, sim_cfg):
    """Evaluate ``suites`` ({name: dir}) and write the outputs of §5.3."""
    out.mkdir(parents=True, exist_ok=True)
    (out / "trajectories").mkdir(exist_ok=True)
    pool = mp.get_context("spawn").Pool(workers) if workers > 0 else None
    all_rows, metrics = [], {"identity": identity, "suites": {}}
    try:
        for sname, sdir in suites.items():
            names, scenes = zip(*load_suite(sdir))
            dicts = [s.as_dict() for s in scenes]
            k = max(1, workers) * 4
            idx = [list(range(i, len(dicts), k)) for i in range(k)]
            jobs = [chunk_fn_args([dicts[j] for j in ix]) for ix in idx if ix]
            fn = jobs[0][0]
            parts = [pool.map(fn, [j[1] for j in jobs])] if pool else [[fn(j[1]) for j in jobs]]
            rows = [None] * len(dicts)
            for ix, part in zip([i for i in idx if i], parts[0]):
                for j, r in zip(ix, part):
                    rows[j] = r
            for name, sc, r in zip(names, scenes, rows):
                r.update(suite=sname, scene=name, layout=sc.layout)
            metrics["suites"][sname] = metrics_for(rows)
            all_rows += rows
            # trajectories of the first scene of each layout, for the path figures (§5.3)
            ctrl = controller_factory()
            seen = set()
            for name, sc in zip(names, scenes):
                if sc.layout in seen:
                    continue
                seen.add(sc.layout)
                rec = run_episode(sc, ctrl, sim_cfg, record=True)
                (out / "trajectories" / f"{sname}_{name}.json").write_text(json.dumps({
                    "suite": sname, "scene": name, "layout": sc.layout,
                    "scene_data": sc.as_dict(), "trajectories": rec["trajectories"], "outcomes": rec["outcomes"],
                    "collision_pos": rec["collision_pos"]}))
    finally:
        if pool:
            pool.close()
            pool.join()
    cols = ["suite", "scene", "layout", "n_agents", "bottleneck"] + ROW_METRICS + \
        [k for k in E7_METRICS + ["multi_exit"] if all_rows and k in all_rows[0]]
    with open(out / "per_scene.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(all_rows)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics


def variant_of(ckpt_path) -> str:
    """``E:/policy-runs/e3_geo_seed1/ckpt_best.pt`` -> ``e3_geo``."""
    return re.sub(r"_seed\d+$", "", Path(ckpt_path).resolve().parent.name)


def check_physics(trained_cfg, eval_cfg, ckpt):
    """Refuse a checkpoint whose physics (not reward, not style) differs from the suite's."""
    a, b = physics_fields(trained_cfg), physics_fields(eval_cfg)
    diff = {k: (a[k], b[k]) for k in a.keys() & b.keys() if a[k] != b[k]}
    if diff:
        raise SystemExit(f"{ckpt}: trained on different physics than the suite: {diff}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--ckpt", type=Path)
    g.add_argument("--greedy", action="store_true")
    g.add_argument("--orca", choices=["straight", "path"], help="ORCA baseline (DESIGN_ORCA.md)")
    ap.add_argument("--orca-walls", choices=["chain", "nearest"], default="chain",
                    help="ORCA wall model; 'nearest' reproduces results before 20 Nov 2026")
    ap.add_argument("--suites", default="test4,test_mixed")
    ap.add_argument("--data-root", type=Path, default=Path("data"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--stochastic", action="store_true")
    ap.add_argument("--seed", type=int, default=0, help="sampling seed with --stochastic")
    ap.add_argument("--exit-rule", choices=["enclosed", "orbit"], default="enclosed",
                    help="wall memory: switch exits also after circling one (DESIGN_E7.md §11)")
    ap.add_argument("--odo-noise", choices=["none", "low", "high"], default=None,
                    help="odometry drift of the E7 wall memory (DESIGN_E7.md §5.3)")
    ap.add_argument("--wallmap-visit", type=float, default=None, metavar="W",
                    help="wall memory: visit cost on the height field (DESIGN_E7.md §14.3); "
                         "default as trained")
    ap.add_argument("--shield", type=float, default=None, metavar="MARGIN",
                    help="safety filter after the network (shield.py); off by default")
    ap.add_argument("--shield-stuck", choices=["rotate", "hold"], default="rotate",
                    help="'hold' reproduces the 21 Nov filter (DESIGN_E7.md §13)")
    ap.add_argument("--shield-motion", choices=["none", "est", "est_ema"], default=None,
                    help="filter: neighbour-motion estimate (shield.py, DESIGN_SHIELD.md §4); "
                         "default as trained, else none")
    a = ap.parse_args(argv)
    suites = {s: a.data_root / s for s in a.suites.split(",")}
    first = json.loads((next(iter(suites.values())) / "suite.json").read_text())
    from dataclasses import asdict
    sim_cfg = default_reward(sim_config_from_dict(first["sim"]))
    if a.greedy:
        identity = {"controller": "greedy", "variant": "greedy", "seed": None, "ckpt": None}
        factory = GreedyController
        make_args = lambda dicts: (_greedy_chunk, (dicts, asdict(sim_cfg)))
    elif a.orca:
        from orca import ORCAController
        identity = {"controller": "orca", "variant": f"orca_{a.orca}", "seed": None,
                    "ckpt": None, "orca_walls": a.orca_walls}
        factory = lambda: ORCAController(a.orca, walls=a.orca_walls)
        make_args = lambda dicts: (_orca_chunk, (a.orca, dicts, asdict(sim_cfg), a.orca_walls))
    else:
        _, cfg, trained_cfg, ck = load_policy(a.ckpt, not a.stochastic, a.seed)
        check_physics(trained_cfg, sim_cfg, a.ckpt)
        weights = {k: v.numpy() for k, v in ck["model"].items()}
        identity = {"controller": cfg.net.memory, "variant": variant_of(a.ckpt),
                    "seed": cfg.seed, "ckpt": str(a.ckpt), "reward": cfg.reward,
                    "iteration": ck.get("iteration"), "agent_steps": ck.get("agent_steps"),
                    "deterministic": not a.stochastic}
        if a.odo_noise is not None:
            if not wallmap_on(cfg.env):
                raise SystemExit("--odo-noise needs a checkpoint trained with --wallmap on")
            identity["odo_noise"] = a.odo_noise
        if a.exit_rule != "enclosed":
            if not wallmap_on(cfg.env):
                raise SystemExit("--exit-rule needs a checkpoint trained with --wallmap on")
            identity["exit_rule"] = a.exit_rule
        if a.wallmap_visit is not None:
            if not wallmap_on(cfg.env):
                raise SystemExit("--wallmap-visit needs a checkpoint trained with --wallmap on")
            identity["wallmap_visit"] = a.wallmap_visit
        if a.shield is None:
            a.shield = trained_shield(cfg)              # trained with it: always on
        if a.shield_motion is None:
            a.shield_motion = trained_motion(cfg)
        if a.shield is not None:
            identity["shield"] = a.shield
            identity["shield_stuck"] = a.shield_stuck
            if a.shield_motion != "none":
                identity["shield_motion"] = a.shield_motion
        elif a.shield_motion != "none":
            raise SystemExit("--shield-motion needs --shield (or a checkpoint trained with it)")

        def factory():
            ctrl = PolicyController(cfg, weights, not a.stochastic, a.seed, a.odo_noise,
                                    a.exit_rule, a.wallmap_visit)
            if a.shield is None:
                return ctrl
            from shield import Shield
            return Shield(ctrl, sim_cfg, a.shield, stuck=a.shield_stuck,
                          agent_motion=a.shield_motion)
        make_args = lambda dicts: (_eval_chunk, (cfg.to_dict(), weights, dicts, asdict(sim_cfg),
                                                 not a.stochastic, a.seed, a.odo_noise,
                                                 a.exit_rule, a.shield, a.shield_stuck,
                                                 a.wallmap_visit, a.shield_motion))
    m = evaluate_suites(factory, make_args, suites, a.workers, a.out, identity, sim_cfg)
    for sname, sm in m["suites"].items():
        print(f"\n{sname}  ({sm['overall']['scenes']} scenes)   success  collision  timeout")
        for l, v in {**sm["per_layout"], "OVERALL": sm["overall"]}.items():
            print(f"  {l:12s} {v['success_rate']:8.3f} {v['collision_rate']:9.3f} "
                  f"{v['timeout_rate']:8.3f}")


if __name__ == "__main__":
    main()
