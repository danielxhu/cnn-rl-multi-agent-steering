"""Speed and memory of the E7 wall memory in JAX (DESIGN_JAX_E7.md §4).

    python jaxsim/bench_wm.py --bank data/jaxbank/train.npz --envs 2048 --chunk 0.02,0.05,0.1

Steps E envs x 8 agents with goal-biased random actions (no network): the
simulator alone, then simulator + wall memory (field work in chunks of
``--chunk`` x E x N agents). Warm-up steps first so that the envs drift out of phase as in
training. Prints env-steps/s, agent-steps/s and the device's peak memory.

``--complete``: each chunk is also timed with the E7 complete environment
(visit cost 2 + safety filter 0.3 with est_ema before every step,
DESIGN_E7_COMPLETE.md), for the slowdown against e7_map.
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


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--bank", type=Path, required=True)
    ap.add_argument("--envs", type=int, default=2048)
    ap.add_argument("--chunk", default="0.02,0.05,0.1,0.25",
                    help="as train_ippo.py --wm-chunk; a comma list is timed one by one")
    ap.add_argument("--warmup", type=int, default=64)
    ap.add_argument("--steps", type=int, default=64)
    ap.add_argument("--complete", action="store_true", help="also time visit cost + filter + est_ema")
    a = ap.parse_args(argv)
    import jax
    import jax.numpy as jnp

    import sim as J
    from config import Config
    from jaxsim import wallmap as JW
    from train_ippo import load_bank

    cfg = replace(Config(), progress_metric="geodesic", timeout_penalty=25.0)
    P = J.params(cfg)
    from jaxsim import shield as JS
    WPS = {False: JW.wm_params(cfg), True: JW.wm_params(cfg, visit=2.0)}
    SP = JS.shield_params(cfg, 0.3, "est_ema")
    bank, geo, _ = load_bank(a.bank, jnp, np.float32)
    L, N, E = int(bank["valid"].shape[0]), int(bank["valid"].shape[1]), a.envs
    take = lambda b, i: jax.tree.map(lambda x: x[i], b)          # noqa: E731
    v_reset = jax.vmap(J.reset)
    v_obs = jax.vmap(lambda lv, st: J.observe(P, lv, st))
    v_step = jax.vmap(lambda lv, st, act: J.step(P, lv, st, act, geo), (0, 0, 0))
    v_wm_reset = {k: jax.vmap(lambda lv, st, WP=WP: JW.reset(WP, lv, st)) for k, WP in WPS.items()}
    v_sh_reset = jax.vmap(lambda st: JS.reset(SP, st))
    v_sh = jax.vmap(lambda st, ss, o, act: JS.apply(SP, st, ss, o, act))

    def step(c, key, wm_on, cap, full=False):
        idx, st, o51, wm, ss = c
        WP = WPS[full]
        k1, k2 = jax.random.split(key)
        lv = take(bank, idx)
        turn = jnp.clip(o51[..., 49] * jnp.pi / P.max_turn + 0.5 * jax.random.normal(k1, o51[..., 0].shape), -1, 1)
        act = jnp.stack([turn, jnp.full_like(turn, 0.6)], -1)
        alive = st.active.sum()
        if full:
            act, _, ss = v_sh(st, ss, o51, act)
        st, o51, _ = v_step(lv, st, act)
        done = ~st.active.any(1)
        nidx = jnp.where(done, jax.random.randint(k2, (E,), 0, L), idx)
        nlv = take(bank, nidx)
        rst = v_reset(nlv)
        sel = lambda x, y: jnp.where(done.reshape((-1,) + (1,) * (x.ndim - 1)), x, y)   # noqa: E731
        st = jax.tree.map(sel, rst, st)
        o51 = sel(v_obs(nlv, rst), o51)
        if wm_on:
            wm = jax.tree.map(sel, v_wm_reset[full](nlv, rst), wm)
            wm, _, _ = JW.observe(WP, nlv, st, wm, jnp.delete(o51, 48, axis=-1), cap)
        if full:
            ss = jax.tree.map(sel, v_sh_reset(rst), ss)
        return (nidx, st, o51, wm, ss), alive

    def runner(wm_on, n, cap, full):
        @jax.jit
        def run(c, key):
            return jax.lax.scan(lambda cc, k: step(cc, k, wm_on, cap, full), c, jax.random.split(key, n))
        return run

    idx = jnp.arange(E) % L
    lv = take(bank, idx)
    st = v_reset(lv)
    dev = jax.devices()[0]
    print(f"device {dev.platform} {dev.device_kind}; {E} envs x {N} agents")
    cases = [(False, None, False)]
    for x in a.chunk.split(","):
        cases += [(True, float(x), False)] + ([(True, float(x), True)] if a.complete else [])
    for wm_on, ch, full in cases:
        c0 = (idx, st, v_obs(lv, st), v_wm_reset[full](lv, st), v_sh_reset(st))
        cap = max(16, int(ch * E * N)) if wm_on else None
        warm, run = runner(wm_on, a.warmup, cap, full), runner(wm_on, a.steps, cap, full)
        c, _ = warm(c0, jax.random.PRNGKey(0))
        jax.block_until_ready(run(c, jax.random.PRNGKey(1)))       # compile
        t = time.time()
        c, alive = run(c, jax.random.PRNGKey(2))
        jax.block_until_ready(c)
        dt = time.time() - t
        tag = ("e7_complete (visit + filter + est_ema)" if full else "wallmap") + \
            (f" on, chunk {ch}" if wm_on else " off")
        print(f"  {tag}: {E * a.steps / dt:,.0f} env-steps/s, "
              f"{int(alive.sum()) / dt:,.0f} agent-steps/s ({dt / a.steps * 1e3:.1f} ms/step)"
              , flush=True)
    ms = dev.memory_stats() or {}
    if "peak_bytes_in_use" in ms:
        print(f"  peak device memory {ms['peak_bytes_in_use'] / 2**30:.2f} GB")
    else:
        import resource
        print(f"  peak process RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30:.2f} GB "
              "(CPU: no device memory stats)")


if __name__ == "__main__":
    main()
