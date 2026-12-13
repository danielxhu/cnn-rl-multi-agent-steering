"""Pure-JAX port of ``policy/shield.py`` (safety filter; DESIGN_E7_COMPLETE.md §2).

    SP = shield_params(cfg, margin=0.3, agent_motion="est_ema")
    ss = jax.vmap(lambda st: reset(SP, st))(stb)                      # per env
    act, edited, ss = jax.vmap(lambda st, s, o, a: apply(SP, st, s, o, a))(stb, ss, obs, act)

``apply`` filters the simulator actions (N, 2) of one env (N agents) with
the agents' own observation rows (only the 48 ray columns are read, so the
51-, 50- and 52-number observations all work) and poses, as
``Shield.filter``: the wanted step is kept if its swept segment stays
``R + margin`` from every sensed point; else the candidate (heading offsets
0, ±5 … ±25° within ``max_turn`` × speeds 1, 0.75, 0.5, 0.25 of the wanted
one) whose end point is nearest the wanted end point; else the same search
at ``R + SQUEEZE``; an agent already closer than ``R + SQUEEZE`` only must
not get closer; with no safe step it turns in place towards the freer side
(``stuck = "rotate"``, the only rule ported; it keeps that side until a safe
step exists). Inactive agents are not touched.

Sensed points (fixed size, masked): obstacle and wall ray hits, the 6
interior points of every joining segment between adjacent hits closer than
``min_bottleneck``, agent ray hits, and with ``agent_motion`` = ``est`` /
``est_ema`` 3 × 12 ring points per agent blob (``Shield.motion_points``:
blobs of adjacent agent hits, centre pushed R along the rays, velocity from
the nearest blob of the previous step within ``GATE``, EMA 0.5, clamped to
``max_speed``). Up to ``n_sectors`` blobs per agent, so no blob is ever
dropped. With ``agent_motion`` the static points and the agent points (hits +
rings) have their own clearance levels (``Shield.points``, DESIGN_E7_COMPLETE
§2.3); with ``none`` all points form one set, as the 25 Nov filter. Same order of operations as the numpy code (sequential blob sums,
first-minimum candidate choice), so float64 reproduces it to rounding
(``port_check.py --shield``).
"""
from __future__ import annotations

import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

import sim as J

SPEEDS = (1.0, 0.75, 0.5, 0.25)
TURNS_DEG = (0, 5, -5, 10, -10, 15, -15, 20, -20, 25, -25)
SQUEEZE = 0.05
JOIN = tuple(np.linspace(0, 1, 8)[1:-1])
RING = np.stack([np.cos(np.linspace(0, 2 * math.pi, 12, endpoint=False)),
                 np.sin(np.linspace(0, 2 * math.pi, 12, endpoint=False))], 1)
CV_SAMPLES = (0.0, 0.5, 1.0)
GATE = 7.0
EMA = 0.5
BLOB_JOIN = 0.5
MOTIONS = ("none", "est", "est_ema")
E_OBSTACLE, E_WALL, E_AGENT = 0, 1, 2


class SParams(NamedTuple):
    R: float
    fov_range: float
    n_sectors: int
    sector_off: tuple       # (S,) mean ray offset per sector, as Shield.begin
    max_turn: float
    max_speed: float
    min_bottleneck: float
    margin: float
    motion: int             # index into MOTIONS


class SState(NamedTuple):
    """Filter state of one env (N agents); batched with a leading E axis."""
    escape: jax.Array       # (N,) committed turn side, 0 = none
    prev_c: jax.Array       # (N, S, 2) blob centres of the last step
    prev_v: jax.Array       # (N, S, 2) their velocities
    prev_n: jax.Array       # (N,) int32 number of valid blobs


def shield_params(cfg, margin=0.3, agent_motion="none") -> SParams:
    if margin < 0:
        raise ValueError("margin must be >= 0")
    if agent_motion not in MOTIONS:
        raise ValueError(agent_motion)
    S = cfg.n_sectors
    off = np.asarray(J.params(cfg).sector_off).reshape(S, -1).mean(1)
    return SParams(cfg.agent_radius, cfg.fov_range, S, tuple(float(x) for x in off), cfg.max_turn,
                   cfg.max_speed, cfg.min_bottleneck, float(margin), MOTIONS.index(agent_motion))


def reset(SP, st) -> SState:
    n, f = st.pos.shape[0], st.pos.dtype
    S = SP.n_sectors
    return SState(jnp.zeros(n, f), jnp.zeros((n, S, 2), f), jnp.zeros((n, S, 2), f),
                  jnp.zeros(n, jnp.int32))


def _dist(a, b):
    d = a - b
    return jnp.sqrt(d[..., 0] * d[..., 0] + d[..., 1] * d[..., 1])


def _rays(SP, p, h, o, k):
    S = SP.n_sectors
    f = p.dtype
    r = o[k * S:(k + 1) * S].astype(f)
    ang = h + jnp.asarray(SP.sector_off, f)
    dirs = jnp.stack([jnp.cos(ang), jnp.sin(ang)], 1)
    q = p[None, :] + (r * SP.fov_range)[:, None] * dirs
    return r, r < 1.0 - 1e-6, q, dirs


def sensed(SP, p, h, o, agents=True):
    """``Shield.sensed`` -> (points (M, 2), valid (M,)); ``agents=False``: static only."""
    f = p.dtype
    pts, oks = [], []
    jn = jnp.asarray(JOIN, f)[None, :, None]
    for k in (E_OBSTACLE, E_WALL) + ((E_AGENT,) if agents else ()):
        _, hit, q, _ = _rays(SP, p, h, o, k)
        pts.append(q)
        oks.append(hit)
        if k == E_AGENT:
            continue
        a, b = q[:-1], q[1:]
        join = hit[:-1] & hit[1:] & (_dist(a, b) < SP.min_bottleneck)
        seg = a[:, None, :] + jn * (b - a)[:, None, :]                       # (S-1, 6, 2)
        pts.append(seg.reshape(-1, 2))
        oks.append(jnp.repeat(join, len(JOIN)))
    return jnp.concatenate(pts), jnp.concatenate(oks)


def blobs(SP, p, h, o):
    """``Shield.blobs`` -> centres (S, 2), number of blobs (slots [0, n) valid)."""
    S, R = SP.n_sectors, SP.R
    _, hit, q, dirs = _rays(SP, p, h, o, E_AGENT)
    near = jnp.concatenate([jnp.zeros(1, bool),
                            hit[:-1] & (_dist(q[1:], q[:-1]) < 2 * R + BLOB_JOIN)])
    start = hit & ~near
    gid = jnp.cumsum(start.astype(jnp.int32)) - 1
    val = q + R * dirs
    acc = jnp.zeros((S, 2), p.dtype)
    cnt = jnp.zeros(S, p.dtype)
    for k in range(S):                       # sequential sums, as np.mean over a blob's rows
        g = jnp.clip(gid[k], 0, S - 1)
        acc = acc.at[g].add(jnp.where(hit[k], val[k], 0.0))
        cnt = cnt.at[g].add(jnp.where(hit[k], 1.0, 0.0))
    cen = acc / jnp.maximum(cnt, 1.0)[:, None]
    return cen, start.sum().astype(jnp.int32)


def motion(SP, p, h, o, prev_c, prev_v, prev_n):
    """``Shield.motion_points`` -> (points (S * 36, 2), valid, new centres, velocities, count)."""
    S = SP.n_sectors
    f = p.dtype
    cen, nb = blobs(SP, p, h, o)
    slot = jnp.arange(S)
    d = _dist(cen[:, None, :], prev_c[None, :, :])                        # (S, S)
    d = jnp.where(slot[None, :] < prev_n, d, jnp.inf)
    k = jnp.argmin(d, 1)
    dk = jnp.take_along_axis(d, k[:, None], 1)[:, 0]
    matched = dk < GATE
    v = cen - prev_c[k]
    if MOTIONS[SP.motion] == "est_ema":
        v = EMA * v + (1 - EMA) * prev_v[k]
    sp = jnp.hypot(v[:, 0], v[:, 1])
    v = jnp.where((sp > SP.max_speed)[:, None], v * (SP.max_speed / jnp.where(sp > 0, sp, 1.0))[:, None], v)
    v = jnp.where(matched[:, None], v, 0.0)
    ring = jnp.asarray(RING, f)
    pts = jnp.stack([cen[:, None, :] + fs * v[:, None, :] + SP.R * ring[None] for fs in CV_SAMPLES], 1)
    ok = jnp.broadcast_to((slot < nb)[:, None, None], (S, len(CV_SAMPLES), len(RING)))
    keep = (slot < nb)[:, None]
    return pts.reshape(-1, 2), ok.reshape(-1), jnp.where(keep, cen, 0.0), jnp.where(keep, v, 0.0), nb


def _clearance(p, q, pts, ok):
    """Min distance of the swept segment p -> q to the valid points (inf if none)."""
    e = q - p
    ll = e[0] * e[0] + e[1] * e[1]
    w = pts - p
    t = jnp.where(ll > 1e-12, jnp.clip((w[:, 0] * e[0] + w[:, 1] * e[1]) / jnp.where(ll > 1e-12, ll, 1.0),
                                       0, 1), 0.0)
    c = pts - (p[None, :] + t[:, None] * e[None, :])
    return jnp.where(ok, jnp.hypot(c[:, 0], c[:, 1]), jnp.inf).min()


def _free_side(SP, o, f):
    S = SP.n_sectors
    r = jnp.minimum(o[E_OBSTACLE * S:(E_OBSTACLE + 1) * S].astype(f), o[E_WALL * S:(E_WALL + 1) * S].astype(f))
    off = np.asarray(SP.sector_off)
    rel = (off + math.pi) % (2 * math.pi) - math.pi
    left = jnp.where(jnp.asarray(rel > 0), r, 0.0).sum()
    right = jnp.where(jnp.asarray(rel < 0), r, 0.0).sum()
    return jnp.where(left >= right, 1.0, -1.0).astype(f)


def _one(SP, p, h, o, a, active, escape, prev_c, prev_v, prev_n):
    f = p.dtype
    if MOTIONS[SP.motion] == "none":
        pts, ok = sensed(SP, p, h, o)                                    # one set
        pa, oa = jnp.zeros((1, 2), f), jnp.zeros(1, bool)                # empty agent set
    else:
        pts, ok = sensed(SP, p, h, o, agents=False)                      # static set
        _, hit, qa, _ = _rays(SP, p, h, o, E_AGENT)
        mp_, mo, nc, nv, nn = motion(SP, p, h, o, prev_c, prev_v, prev_n)
        pa, oa = jnp.concatenate([qa, mp_]), jnp.concatenate([hit, mo])  # agent set
        prev_c = jnp.where(active, nc, prev_c)
        prev_v = jnp.where(active, nv, prev_v)
        prev_n = jnp.where(active, nn, prev_n)
    turn, sp = jnp.clip(a[0], -1, 1).astype(f), jnp.clip(a[1], 0, 1).astype(f)
    want_h = h + turn * SP.max_turn
    want = p + sp * SP.max_speed * jnp.stack([jnp.cos(want_h), jnp.sin(want_h)])
    turns = jnp.asarray(np.radians(np.asarray(TURNS_DEG, float)), f)
    hh = jnp.tile(want_h + turns, len(SPEEDS))                              # speeds outer, turns inner
    fr = jnp.repeat(jnp.asarray(SPEEDS, f), len(TURNS_DEG))
    valid = jnp.abs(jnp.mod(hh - h + math.pi, 2 * math.pi) - math.pi) <= SP.max_turn + 1e-9
    q = p[None, :] + (fr * sp * SP.max_speed)[:, None] * jnp.stack([jnp.cos(hh), jnp.sin(hh)], 1)
    need, floor = SP.R + SP.margin, SP.R + SQUEEZE
    dq = _dist(q, want[None, :])

    def set_(x, okx):
        """Clearance of the wanted step and of each candidate, and the two levels."""
        cw = _clearance(p, want, x, okx)
        cc = jax.vmap(lambda qq: _clearance(p, qq, x, okx))(q)
        c = x - p[None, :]
        cur = jnp.where(okx, jnp.hypot(c[:, 0], c[:, 1]), jnp.inf).min()
        two = cur >= floor
        L1 = jnp.where(two, need, cur - 1e-6)
        return cw, cc, L1, jnp.where(two, floor, L1)
    ws, cs, s1, s2 = set_(pts, ok)
    wa, ca, a1, a2 = set_(pa, oa)

    def level(Ls, La):
        good = valid & (cs >= Ls) & (ca >= La)
        j = jnp.argmin(jnp.where(good, dq, jnp.inf))
        return (ws >= Ls) & (wa >= La), good.any(), j
    ok1, f1, j1 = level(s1, a1)
    ok2, f2, j2 = level(s2, a2)          # equals level 1 when neither set has a second level
    is_ok = ok1 | (~f1 & ok2)
    found = ~is_ok & (f1 | f2)
    j = jnp.where(f1, j1, j2)
    best = jnp.stack([(hh[j] - h) / SP.max_turn, fr[j] * sp])
    side = jnp.where(escape == 0, _free_side(SP, o, f), escape)
    act = jnp.where(is_ok, a.astype(f), jnp.where(found, best, jnp.stack([side, jnp.zeros((), f)])))
    new_esc = jnp.where(is_ok | found, 0.0, side)
    edited = active & ~is_ok
    return (jnp.where(active, act, a.astype(f)), edited, jnp.where(active, new_esc, escape),
            prev_c, prev_v, prev_n)


def apply(SP, st, ss: SState, obs, actions):
    """One env: (filtered actions (N, 2), edited (N,) bool, new state)."""
    act, ed, esc, pc, pv, pn = jax.vmap(lambda p, h, o, a, al, e, c, v, n: _one(SP, p, h, o, a, al, e, c, v, n))(
        st.pos, st.heading, obs, actions, st.active, ss.escape, ss.prev_c, ss.prev_v, ss.prev_n)
    return act, ed, SState(esc, pc, pv, pn)
