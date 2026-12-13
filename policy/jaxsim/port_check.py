"""Step-by-step check of ``jaxsim.sim`` against ``sim/physics.py``.

    python jaxsim/port_check.py --n 300            # float64: must match to rounding
    python jaxsim/port_check.py --n 300 --f32      # float32: how often outcomes differ

Scenes: training-distribution scenes (``env.sample_scene``, 2-8 agents, every
training layout, multi-exit included). Reward: the e3 / e7 training reward
(geodesic progress, timeout penalty 25). Actions: random, seeded, the same
for both simulators; an agent's action is drawn biased toward its goal
bearing so that episodes reach goals as well as walls.

Per step: max |obs diff|, max |reward diff|, max |position diff|, and equal
active flags; per episode: equal outcomes. Prints the worst values and the
number of mismatching episodes; exits non-zero on a float64 mismatch.

    python jaxsim/port_check.py --n 500 --wallmap               # E7 wall memory (jaxsim/wallmap.py)
    python jaxsim/port_check.py --n 500 --wallmap --exit-rule orbit
    python jaxsim/port_check.py --n 500 --wallmap --f32
    python jaxsim/port_check.py --n 200 --wallmap --visit 2 --shield 0.3 --shield-motion est_ema \
        --policy <e7_map params .npz>                         # E7 complete (DESIGN_E7_COMPLETE.md)

``--wallmap``: the same scenes and simulators, plus ``wallmap.WallMemory``
(numpy) beside ``jaxsim.wallmap`` on the 50-number observation. Actions
are drawn from the numpy side (turn toward its downhill direction plus
noise, so that agents follow the field, meet walls and switch exits) and
fed to both. Per step and active agent: the two downhill columns, the
bearing column [48] (locked exit); per agent and episode: exit switches
and the final locked exit. A column pair counts as a mismatch when the
directions differ by more than 1e-3; each one is listed with its cause
(``--explain``).

``--visit W``: visit cost on both sides (``wallmap_visit``). ``--shield M``:
the numpy ``Shield`` (margin M, ``--shield-motion``) and ``jaxsim/shield.py``
filter the same actions with their own observation and state; per active
agent-step the filtered actions and the edited flag are compared (a mismatch:
an action differs by more than 1e-6, or the flag differs). Both simulators
then take the numpy filtered actions, so one mismatch does not cascade.
"""
from __future__ import annotations

import sys
from pathlib import Path

POLICY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(POLICY))
sys.path.insert(0, str(POLICY / "jaxsim"))

import _paths  # noqa: F401,E402

import argparse  # noqa: E402
import time  # noqa: E402
from dataclasses import replace  # noqa: E402

import numpy as np  # noqa: E402

TOL64 = 1e-6


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--f32", action="store_true")
    ap.add_argument("--wallmap", action="store_true", help="check jaxsim/wallmap.py")
    ap.add_argument("--exit-rule", choices=["enclosed", "orbit"], default="enclosed")
    ap.add_argument("--every", type=int, default=4)
    ap.add_argument("--explain", type=int, default=10, help="print this many mismatches")
    ap.add_argument("--suite", type=Path, default=None,
                    help="--wallmap: scenes of this suite (e.g. data/suites/novel: blocked_exit, "
                         "u_trap, maze, where exits get switched) instead of training scenes")
    ap.add_argument("--noise", type=float, default=0.3, help="--wallmap: turn noise of the actions")
    ap.add_argument("--speed", type=float, default=1.0, help="--wallmap: max speed of the actions")
    ap.add_argument("--policy", type=Path, default=None,
                    help="--wallmap: actions from these 52-input weights (torch layout .npz, e.g. "
                         "an e7_map checkpoint) on the numpy side's observation, plus --noise; "
                         "long realistic episodes with exit switches")
    ap.add_argument("--visit", type=float, default=0.0, help="--wallmap: visit cost W")
    ap.add_argument("--shield", type=float, default=None, help="--wallmap: check the filter too")
    ap.add_argument("--shield-motion", choices=["none", "est", "est_ema"], default="none")
    a = ap.parse_args(argv)
    if a.wallmap:
        return check_wallmap(a)
    import jax
    if not a.f32:
        jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp

    import bank
    import sim as J
    from config import Config
    from env import sample_scene
    from physics import Simulator
    from policyconfig import EnvConfig

    cfg = replace(Config(), progress_metric="geodesic", timeout_penalty=25.0)
    P = J.params(cfg)
    stepj = jax.jit(lambda lv, st, act: J.step(P, lv, st, act))
    obsj = jax.jit(lambda lv, st: J.observe(P, lv, st))
    rng = np.random.default_rng(a.seed)
    ec = EnvConfig()
    worst = dict(obs=0.0, rew=0.0, pos=0.0)
    bad_active = bad_outcome = steps = 0
    big = cells = 0                                   # obs entries off by > 1e-3
    codes = {"goal": J.GOAL, "collision": J.COLLISION, "timeout": J.TIMEOUT}
    t0 = time.time()
    for k in range(a.n):
        sc = sample_scene(ec, cfg, rng)
        n = len(sc.agents)
        s = Simulator(sc, cfg)
        lv = {key: jnp.asarray(v) for key, v in bank.pack(sc, cfg).items()}
        st = J.reset(lv)
        o_np = s.observe()
        o_j = np.asarray(obsj(lv, st))[:n]
        worst["obs"] = max(worst["obs"], float(np.abs(o_np - o_j).max()))
        while not s.done:
            act = np.zeros((bank.N, 2))
            b = o_np[:, 49] * np.pi / cfg.max_turn
            act[:n, 0] = np.clip(b + rng.normal(0, 0.8, n), -1, 1)
            act[:n, 1] = rng.uniform(0.2, 1.0, n)
            o_np, r_np, _ = s.step(act[:n])
            st, o_j, r_j = stepj(lv, st, jnp.asarray(act))
            o_j, r_j = np.asarray(o_j)[:n], np.asarray(r_j)[:n]
            steps += 1
            diff = np.abs(o_np - o_j)
            worst["obs"] = max(worst["obs"], float(diff.max()))
            big += int((diff > 1e-3).sum())
            cells += diff.size
            worst["rew"] = max(worst["rew"], float(np.abs(r_np - r_j).max()))
            worst["pos"] = max(worst["pos"], float(np.abs(s.pos - np.asarray(st.pos)[:n]).max()))
            if not np.array_equal(s.active, np.asarray(st.active)[:n]):
                bad_active += 1
                break                       # diverged: the rest of the episode differs
        want = [codes[o] for o in s.outcome]
        got = [int(x) for x in np.asarray(st.outcome)[:n]]
        bad_outcome += want != got
    dt = time.time() - t0
    print(f"{'float32' if a.f32 else 'float64'}: {a.n} scenes, {steps} steps, {dt:.0f} s")
    print(f"  worst |obs| {worst['obs']:.2e}  |reward| {worst['rew']:.2e}  |pos| {worst['pos']:.2e}")
    print(f"  obs entries off by > 1e-3: {big} of {cells} ({100 * big / max(1, cells):.4f} %)")
    print(f"  episodes with an active-flag mismatch {bad_active}, outcome mismatch {bad_outcome}")
    if not a.f32 and (bad_active or bad_outcome or max(worst.values()) > TOL64):
        sys.exit(1)


def check_wallmap(a):
    import jax
    if not a.f32:
        jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp

    import bank
    import sim as J
    from config import Config
    from env import sample_scene, to_policy_obs
    from jaxsim import wallmap as JW
    from physics import Simulator
    from policyconfig import EnvConfig
    NW = _numpy_wallmap()                                  # the reference, policy/wallmap.py

    cfg = replace(Config(), progress_metric="geodesic", timeout_penalty=25.0)
    P = J.params(cfg)
    WP = JW.wm_params(cfg, a.every, a.exit_rule, visit=a.visit)
    ec = EnvConfig(wallmap="on", wallmap_every=a.every, wallmap_visit=a.visit)
    SH = a.shield is not None
    if SH:
        from jaxsim import shield as JS
        from shield import Shield
        SP = JS.shield_params(cfg, a.shield, a.shield_motion)
        sh_resetj = jax.jit(lambda st: JS.reset(SP, st))
        sh_applyj = jax.jit(lambda st, ss, o, act: JS.apply(
            SP, st, ss, o.astype(jnp.float32).astype(o.dtype), act))   # float32 obs, as numpy
    f = np.float32 if a.f32 else np.float64
    stepj = jax.jit(lambda lv, st, act: J.step(P, lv, st, act))
    obsj = jax.jit(lambda lv, st: J.observe(P, lv, st))
    one = lambda x: jax.tree.map(lambda y: y[None], x)            # noqa: E731
    resetj = jax.jit(lambda lv, st: one(JW.reset(WP, lv, st)))

    @jax.jit
    def wmj(lv, st, wm, o51):
        o = jnp.delete(o51, 48, axis=-1).astype(jnp.float32).astype(o51.dtype)  # float32 obs, as env
        wm, out, sw = JW.observe(WP, one(lv), one(st), wm, o[None])
        return wm, out[0], sw

    rng = np.random.default_rng(a.seed)
    tr = EnvConfig()
    pol = None
    if a.policy is not None:
        import net
        z = np.load(a.policy)
        wts = {key: jnp.asarray(z[key], jnp.float32) for key in z.files}
        Hp = int(wts["actor_body.fc1.weight"].shape[0])
        pol = jax.jit(lambda o, h, fi: net.step(wts, o, h, fi))
    cnt = dict(steps=0, rows=0, dir_bad=0, bear_bad=0, sw_bad=0, tgt_bad=0, agents=0, multi=0,
               switches_np=0, switches_j=0, diverged=0, fields=0, sh_rows=0, sh_edit_np=0,
               sh_edit_j=0, sh_flag_bad=0, sh_act_bad=0)
    worst_sh = 0.0
    worst = dict(extra=0.0, bear=0.0)
    sweeps = []
    examples = []
    suite = None
    if a.suite is not None:
        from suites import load_suite
        suite = [sc for _, sc in load_suite(a.suite)]
    t0 = time.time()
    skipped = 0
    for k in range(min(a.n, len(suite)) if suite else a.n):
        sc = suite[k] if suite else sample_scene(tr, cfg, rng)
        try:
            packed = bank.pack(sc, cfg)
        except ValueError:                                 # larger than the fixed arrays
            skipped += 1
            continue
        n = len(sc.agents)
        s = Simulator(sc, cfg)
        wm = NW.WallMemory(cfg, ec, exit_rule=a.exit_rule)
        wm.reset(s)
        lv = {key: jnp.asarray(v.astype(f) if v.dtype.kind == "f" else v)
              for key, v in packed.items()}
        st = J.reset(lv)
        wj = resetj(lv, st)
        o_np = s.observe()
        o_j = obsj(lv, st)
        if SH:
            shn = Shield(None, cfg, a.shield, agent_motion=a.shield_motion)
            shn.begin(s)
            ssj = sh_resetj(st)
        cnt["agents"] += n
        if pol is not None:
            hpol = net.initial_state(n, Hp)
            first = jnp.ones(n, bool)
        cnt["multi"] += sum(len(g) > 1 for g in wm.goals)
        while True:
            out_np = wm.observe(s, to_policy_obs(o_np, ec))
            wj, out_j, sw = wmj(lv, st, wj, o_j)
            sweeps.append(int(sw))                       # fields computed this step
            out_j = np.asarray(out_j)[:n]
            act_ = s.active.copy()
            cnt["steps"] += 1
            cnt["rows"] += int(act_.sum())
            de = np.abs(out_np[:, 50:] - out_j[:, 50:]).max(1)
            db = np.abs(out_np[:, 48] - out_j[:, 48])
            worst["extra"] = max(worst["extra"], float(de[act_].max(initial=0)))
            worst["bear"] = max(worst["bear"], float(db[act_].max(initial=0)))
            for i in np.flatnonzero(act_ & ((de > 1e-3) | (db > 1e-3))):
                cnt["dir_bad"] += bool(de[i] > 1e-3)
                cnt["bear_bad"] += bool(db[i] > 1e-3)
                if len(examples) < a.explain:
                    examples.append(_explain(wm, wj, i, s, out_np[i], out_j[i], k, JW, WP))
            if s.done:
                break
            act = np.zeros((bank.N, 2))
            if pol is not None:
                mean, _, _, hpol = pol(jnp.asarray(out_np), hpol, first)
                first = jnp.zeros(n, bool)
                raw = np.asarray(mean, np.float64) + rng.normal(0, a.noise, (n, 2))
                act[:n] = np.stack([np.clip(raw[:, 0], -1, 1), np.clip((raw[:, 1] + 1) / 2, 0, 1)], 1)
            else:
                dang = np.arctan2(out_np[:, 51], out_np[:, 50])
                act[:n, 0] = np.clip(dang / cfg.max_turn + rng.normal(0, a.noise, n), -1, 1)
                act[:n, 1] = rng.uniform(0.2, a.speed, n)
            if SH:
                a_np, ed_np = shn.filter(s, o_np, act[:n])
                a_j, ed_j, ssj = sh_applyj(st, ssj, o_j, jnp.asarray(act, f))
                a_j, ed_j = np.asarray(a_j)[:n], np.asarray(ed_j)[:n]
                dd = np.abs(a_np - a_j).max(1)
                cnt["sh_rows"] += int(act_.sum())
                cnt["sh_edit_np"] += int(ed_np.sum())
                cnt["sh_edit_j"] += int(ed_j.sum())
                cnt["sh_flag_bad"] += int((ed_np != ed_j).sum())
                cnt["sh_act_bad"] += int((dd[act_] > 1e-6).sum())
                worst_sh = max(worst_sh, float(dd[act_].max(initial=0)))
                if (dd[act_] > 1e-6).any() and len(examples) < a.explain:
                    i = int(np.flatnonzero(act_ & (dd > 1e-6))[0])
                    examples.append(f"filter scene {k} step {s.steps} agent {i}: np {a_np[i]} "
                                    f"jax {a_j[i]} want {act[i]} edited {ed_np[i]}/{ed_j[i]}")
                act[:n] = a_np
            o_np, _, _ = s.step(act[:n])
            st, o_j, _ = stepj(lv, st, jnp.asarray(act, f))
            if not np.array_equal(s.active, np.asarray(st.active)[:n]):
                cnt["diverged"] += 1
                break
        swj = np.asarray(wj.switches)[0, :n]
        tgj = np.asarray(wj.target)[0, :n]
        cnt["switches_np"] += int(wm.switches.sum())
        cnt["switches_j"] += int(swj.sum())
        cnt["sw_bad"] += int((wm.switches != swj).sum())
        cnt["tgt_bad"] += int((np.asarray(wm.target) != tgj).sum())
    dt = time.time() - t0
    prec = "float32" if a.f32 else "float64"
    src = a.suite.name if a.suite else "training"
    print(f"wallmap ({a.exit_rule}, every {a.every}), {prec}, {src} scenes: {a.n - skipped} scenes "
          f"({skipped} too large skipped), {cnt['steps']} steps, "
          f"{cnt['rows']} agent-steps, {cnt['agents']} agents ({cnt['multi']} multi-exit), {dt:.0f} s")
    print(f"  worst |downhill col| {worst['extra']:.2e}   |bearing col| {worst['bear']:.2e}")
    print(f"  agent-steps with downhill off > 1e-3: {cnt['dir_bad']} "
          f"({100 * cnt['dir_bad'] / max(1, cnt['rows']):.4f} %), bearing off: {cnt['bear_bad']}")
    print(f"  exit switches numpy {cnt['switches_np']}  jax {cnt['switches_j']}; agents with a "
          f"different switch count {cnt['sw_bad']}, different final exit {cnt['tgt_bad']}")
    print(f"  simulator divergence (episodes cut short) {cnt['diverged']}; height fields computed "
          f"(JAX) {sum(sweeps)}")
    if SH:
        print(f"  filter (margin {a.shield}, {a.shield_motion}): {cnt['sh_rows']} agent-steps, edited "
              f"numpy {cnt['sh_edit_np']} jax {cnt['sh_edit_j']}; edited-flag mismatches "
              f"{cnt['sh_flag_bad']}, action mismatches > 1e-6 {cnt['sh_act_bad']} "
              f"(worst {worst_sh:.2e})")
    for e in examples:
        print("   ", e)
    bad = cnt["dir_bad"] + cnt["bear_bad"] + cnt["sw_bad"] + cnt["tgt_bad"] + cnt["diverged"] + \
        cnt["sh_flag_bad"] + cnt["sh_act_bad"]
    if not a.f32 and bad:
        sys.exit(1)


def _numpy_wallmap():
    """``policy/wallmap.py`` by path (``jaxsim/wallmap.py`` shares its name)."""
    import importlib.util
    if "wallmap_np" not in sys.modules:
        spec = importlib.util.spec_from_file_location("wallmap_np", POLICY / "wallmap.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules["wallmap_np"] = mod
        spec.loader.exec_module(mod)
    return sys.modules["wallmap_np"]


def _explain(wm, wj, i, s, row_np, row_j, scene, JW, WP):
    """One mismatch: which stage differs (free mask, field, descent tie)."""
    fj = np.asarray(wj.field)[0, i]
    fn = wm.field[i]
    msg = (f"scene {scene} step {s.steps} agent {i}: np ({row_np[50]:+.3f},{row_np[51]:+.3f}) "
           f"jax ({row_j[50]:+.3f},{row_j[51]:+.3f})")
    if fn is None:
        return msg + "; numpy has no field"
    diff = wm.occ[i] != np.asarray(wj.occ)[0, i]
    occ_bad = int(diff.sum())
    # the frame's inner faces (1.5, 98.5) lie exactly on raster cell edges
    edge = np.zeros_like(diff)
    for k in (2, 3, diff.shape[0] - 4, diff.shape[0] - 3):
        edge[k, :] = edge[:, k] = True
    occ_frame = int((diff & edge).sum())
    fin = np.isfinite(fn) & np.isfinite(fj)
    fdiff = float(np.abs(fn[fin] - fj[fin]).max()) if fin.any() else 0.0
    reach = int((np.isfinite(fn) != np.isfinite(fj)).sum())
    return msg + f"; raster cells differ {occ_bad} ({occ_frame} on the frame faces), field reach differs {reach}, max field diff {fdiff:.2e}"


if __name__ == "__main__":
    main()
