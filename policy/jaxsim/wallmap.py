"""Pure-JAX port of ``policy/wallmap.py`` (E7 wall memory; DESIGN_JAX_E7.md).

    WP = wm_params(cfg, every=4, exit_rule="enclosed")
    wm = jax.vmap(lambda lv, st: reset(WP, lv, st))(lvb, stb)          # per env
    wm, obs52, nf = observe(WP, lvb, stb, wm, obs50, chunk)              # batched (E, N, ...)

``observe`` is the batched counterpart of ``WallMemory.observe`` for E envs
of N agents: ``obs50`` (E, N, 50) is the policy observation (simulator
observation without the goal distance), the result (E, N, 52) has the
bearing column [48] of a multi-exit agent replaced by the bearing to its
locked exit and the downhill (cos, sin) appended. Inactive agents keep
their row and get zero extra columns, and their memory is not touched.

Same rule as the numpy reference, step for step:

- raster (0.5 cell) of the static ray hits (obstacles, walls) placed at the
  agent's pose (no odometry noise: ``odo_noise = "none"`` only), plus the
  points joining neighbouring hits closer than ``min_bottleneck``;
- free mask of the 2.0 field cells: a cell is free if any raster cell of its
  4 x 4 block has clearance >= agent radius and none has clearance <
  ``LEAK_GUARD``. The reference uses ``cv2.distanceTransform(DIST_L2, 5)``,
  a 5 x 5 chamfer metric; "clearance < t" is "an occupied cell lies at
  chamfer offset < t", so the test is a dilation by the chamfer disk
  (``_chamfer_rows``), exact, no approximation;
- virtual goal (method A), sources within ``SOURCE_R``, the 16-direction
  wavefront of ``reachability.geodesic_wavefront`` (same chains, same sweep
  order; the running minimum per run is an associative segmented minimum
  instead of the +1e6 offsets, so float32 keeps its precision), repeated
  until no cell improves by more than 1e-6 (1e-3 in float32, where one ulp
  of a path length is ~1e-5; ``lax.while_loop``, capped at ``max_sweeps``);
- exit lock (nearest exit at reset), switch when the target is cut off at
  the agent's position, up to ``len(exits) + 1`` fields per update; the
  ``orbit`` rule as an option;
- downhill: 3 steepest-descent steps on the field cells, 8 neighbours, no
  corner cutting; the bearing when there is no descent;
- visit cost (``wm_params(visit=W)``, DESIGN_E7.md §14.3; 0 = off, the
  e7_map rule): each step an active agent with a field adds W to the field
  cell it is in (``WM.visits``, float32 as the reference) and the descent
  runs on field + visits; the field itself and the exit test are unchanged.

Field updates (``steps % every == 0`` or none yet) are the expensive part.
Under ``vmap`` a ``while_loop`` runs every lane until the slowest is done,
so ``_refresh`` works in chunked stages (``_chunked``): the first sweeps for
every due agent, more sweeps only for unconverged fields, the exit switch
loop only for agents whose target is cut off. Exact for any ``chunk``.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

POLICY = Path(__file__).resolve().parents[1]
if str(POLICY) not in sys.path:
    sys.path.insert(0, str(POLICY))
import _paths  # noqa: F401,E402

import sim as J  # noqa: E402

EXTRA = 2
RASTER = 0.5
FIELD_CELL = 2.0
BOX_MARGIN = 4.0
SOURCE_R = 4.0
LEAK_GUARD = 0.6
DESCENT_STEPS = 3
FIELD_REACH = 2
ORBIT_TURN = math.pi
BCOL = 48                       # bearing column of the 50-number observation
_NBRS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
_CHAMFER = (1.0, 1.4, 2.1969)   # OpenCV DIST_L2, mask 5: axis, diagonal, knight


class WParams(NamedTuple):
    every: int
    orbit: bool
    world: float
    R: float
    fov_range: float
    min_bottleneck: float
    n_sectors: int
    sector_off: tuple           # (S,) mean ray offset of each sector
    m: int                      # raster cells per side
    mc: int                     # field cells per side
    f: int                      # raster cells per field cell
    kseg: int                   # max points of a joining segment
    rows_r: tuple               # chamfer disk < R / RASTER: ((dy, half width), ...)
    rows_leak: tuple            # chamfer disk < LEAK_GUARD / RASTER
    max_sweeps: int
    visit: float = 0.0          # visit cost per step (DESIGN_E7 §14.3); 0 = off


class WM(NamedTuple):
    """Wall memory of one env (N agents); batched with a leading E axis."""
    occ: jax.Array        # (N, m, m) bool
    field: jax.Array      # (N, mc, mc) float32, inf = unreachable
    has_field: jax.Array  # (N,) bool: a field exists (sources found)
    computed: jax.Array   # (N,) bool
    target: jax.Array     # (N,) int32 locked exit
    blocked: jax.Array    # (N, G) bool
    switches: jax.Array   # (N,) int32
    orbit: jax.Array      # (N,) turning of the direction to the target
    prev_dir: jax.Array   # (N,)
    has_prev: jax.Array   # (N,) bool
    visits: jax.Array = None  # (N, mc, mc) float32 visit cost (visit > 0), else None


def _chamfer_rows(thr: float) -> tuple:
    """Offsets at 5 x 5 chamfer distance < thr, as rows (dy, half width)."""
    a, b, c = _CHAMFER
    r = int(math.ceil(thr)) + 2
    n = 2 * r + 1
    d = np.full((n, n), np.inf)
    d[r, r] = 0.0
    steps = [(dy, dx, w) for dy in range(-2, 3) for dx in range(-2, 3)
             for w in [{1: a, 2: b, 5: c}.get(dy * dy + dx * dx)] if w is not None]
    for _ in range(4 * n):                          # Bellman-Ford on the small grid
        for dy, dx, w in steps:
            src = d[max(0, -dy):n - max(0, dy), max(0, -dx):n - max(0, dx)]
            dst = d[max(0, dy):n - max(0, -dy), max(0, dx):n - max(0, -dx)]
            np.minimum(dst, src + w, out=dst)
    rows = []
    for dy in range(-r, r + 1):
        xs = np.flatnonzero(d[dy + r] < thr) - r
        if len(xs):
            assert np.array_equal(xs, np.arange(-xs.max(), xs.max() + 1)), "disk row not contiguous"
            rows.append((dy, int(xs.max())))
    return tuple(rows)


def wm_params(cfg, every=4, exit_rule="enclosed", max_sweeps=64, visit=0.0) -> WParams:
    if exit_rule not in ("enclosed", "orbit"):
        raise ValueError(exit_rule)
    S = cfg.n_sectors
    off = J.params(cfg).sector_off
    off = tuple(float(x) for x in np.asarray(off).reshape(S, -1).mean(1))
    m = int(round(cfg.world / RASTER))
    mc = int(round(cfg.world / FIELD_CELL))
    kseg = int(math.ceil(cfg.min_bottleneck / (RASTER / 4))) + 1
    return WParams(int(every), exit_rule == "orbit", cfg.world, cfg.agent_radius, cfg.fov_range,
                   cfg.min_bottleneck, S, off, m, mc, m // mc, kseg,
                   _chamfer_rows(cfg.agent_radius / RASTER), _chamfer_rows(LEAK_GUARD / RASTER),
                   int(max_sweeps), float(visit))


# ------------------------------------------------------------------ helpers
def _wrap(a):
    return jnp.mod(a + math.pi, 2 * math.pi) - math.pi


def n_regions(rects):
    """Real members of a padded goal (G, 4): padding repeats the last member."""
    diff = (rects[1:] != rects[:-1]).any(-1)
    return 1 + diff.sum().astype(jnp.int32)


def _rect_dist(r, p):
    q = jnp.stack([jnp.clip(p[0], r[0], r[2]), jnp.clip(p[1], r[1], r[3])])
    return q, jnp.hypot(p[0] - q[0], p[1] - q[1])


def bearing_to(r, pos, heading):
    q, _ = _rect_dist(r, pos)
    rel = jnp.arctan2(q[1] - pos[1], q[0] - pos[0]) - heading
    return _wrap(rel) / math.pi


# ------------------------------------------------------------------- memory
def insert(WP, occ, pos, head, o):
    """Mark the static hits of one agent's rays (``o``: its 50-number row)."""
    S, K = WP.n_sectors, WP.kseg
    f = pos.dtype
    ang = head + jnp.asarray(WP.sector_off, f)
    dirs = jnp.stack([jnp.cos(ang), jnp.sin(ang)], 1)
    xs, oks = [], []
    k = jnp.arange(K)
    for cls in (0, 1):                                    # E_OBSTACLE, E_WALL
        r = o[cls * S:(cls + 1) * S].astype(f)
        hit = r < 1.0 - 1e-6
        pts = pos[None, :] + (r * WP.fov_range)[:, None] * dirs
        xs.append(pts)
        oks.append(hit)
        p, q = pts[:-1], pts[1:]
        d = jnp.hypot(q[:, 0] - p[:, 0], q[:, 1] - p[:, 1])
        join = hit[:-1] & hit[1:] & (d < WP.min_bottleneck)
        n = jnp.maximum(2, jnp.ceil(d / (RASTER / 4)).astype(jnp.int32) + 1)       # (S-1,)
        step = 1.0 / (n - 1).astype(f)
        t = jnp.where(k[None, :] == (n - 1)[:, None], 1.0, k[None, :] * step[:, None])  # np.linspace
        seg = p[:, None, :] * (1 - t[..., None]) + q[:, None, :] * t[..., None]   # (S-1, K, 2)
        xs.append(seg.reshape(-1, 2))
        oks.append((join[:, None] & (k[None, :] < n[:, None])).reshape(-1))
    pts = jnp.concatenate(xs)
    ok = jnp.concatenate(oks)
    ix = jnp.floor(pts[:, 0] / RASTER).astype(jnp.int32)
    iy = jnp.floor(pts[:, 1] / RASTER).astype(jnp.int32)
    ok = ok & (ix >= 0) & (ix < WP.m) & (iy >= 0) & (iy < WP.m)
    iy = jnp.where(ok, iy, WP.m)                          # dropped
    return occ.at[iy, ix].set(True, mode="drop")


def _shift(a, dy, dx):
    """b[y, x] = a[y + dy, x + dx] (False outside)."""
    m0, m1 = a.shape
    p = max(abs(dy), abs(dx))
    ap = jnp.pad(a, p)
    return ap[p + dy:p + dy + m0, p + dx:p + dx + m1]


def _dilate(occ, rows):
    """Cells with an occupied cell at an offset of the disk ``rows``."""
    widths = sorted({w for _, w in rows})
    hor = {}
    for w in widths:
        h = occ
        for dx in range(1, w + 1):
            h = h | _shift(occ, 0, dx) | _shift(occ, 0, -dx)
        hor[w] = h
    out = jnp.zeros_like(occ)
    for dy, w in rows:
        out = out | _shift(hor[w], dy, 0)
    return out


def free_mask(WP, occ):
    """(mc, mc) field cells an agent centre may use (``WallMemory.free_mask``)."""
    near_r = _dilate(occ, WP.rows_r)              # clearance < agent radius
    near_l = _dilate(occ, WP.rows_leak)           # clearance < LEAK_GUARD
    mc, f = WP.mc, WP.f
    ok_r = (~near_r).reshape(mc, f, mc, f).any(axis=(1, 3))
    ok_l = (~near_l).reshape(mc, f, mc, f).all(axis=(1, 3))
    return ok_r & ok_l


def virtual_goal(WP, pos, head, bearing):
    lo, hi = BOX_MARGIN, WP.world - BOX_MARGIN
    q = jnp.clip(pos, lo, hi)
    a = head + bearing * math.pi
    u = jnp.stack([jnp.cos(a), jnp.sin(a)])
    big = jnp.asarray(jnp.inf, pos.dtype)
    ts = jnp.where(u > 1e-12, (hi - q) / jnp.where(u > 1e-12, u, 1.0),
                   jnp.where(u < -1e-12, (lo - q) / jnp.where(u < -1e-12, u, 1.0), big))
    tmin = ts.min()
    t = jnp.where(jnp.isfinite(tmin), jnp.maximum(0.0, tmin), 0.0)
    return q + t * u


# -------------------------------------------------------------- wavefront
def _lines(mc):
    """Static chain data of ``reachability.geodesic_wavefront`` (reach 2)."""
    from reachability import _chains, _geo_moves_of
    moves = _geo_moves_of(FIELD_REACH)
    lines = []
    for dy, dx, c, _ in moves:
        if (dy, dx) < (-dy, -dx):
            continue
        idx, valid = _chains(mc, dy, dx)
        lines.append((dy, dx, c, idx, valid))
    return moves, lines


def _segmin(w, brk):
    """Running minimum along axis 1 restarting where ``brk`` is set."""
    def op(a, b):
        wa, fa = a
        wb, fb = b
        return jnp.where(fb, wb, jnp.minimum(wa, wb)), fa | fb
    return jax.lax.associative_scan(op, (w, brk), axis=1)[0]


def _wave_prep(WP, free, dtype, cell=FIELD_CELL):
    """Per free mask: the chains of every line with their break flags."""
    mc = WP.mc
    moves, lines = _lines(mc)
    n = mc * mc
    ok = {}
    for dy, dx, _c, crossed in moves:
        o = free & _shift(free, -dy, -dx)
        for cy, cx in crossed:
            o = o & _shift(free, -cy, -cx)
        ok[(dy, dx)] = o.ravel()
    prep = []
    for dy, dx, c, idx, valid in lines:
        gidx = jnp.asarray(np.where(valid, idx, n))
        idx_j, valid_j = jnp.asarray(idx), jnp.asarray(valid)
        fwd = ~(ok[(dy, dx)][idx_j] & valid_j)
        bwd = (~(ok[(-dy, -dx)][idx_j] & valid_j))[:, ::-1]
        ramp = jnp.arange(idx.shape[1], dtype=dtype) * (c * cell)
        # every cell sits on exactly one chain of a line: write back by gathering
        # through the inverse permutation (a batched scatter is slow on CPU)
        flat = np.where(valid, idx, n).ravel()
        inv = np.zeros(n, np.int64)
        inv[flat[flat < n]] = np.flatnonzero(flat < n)
        prep.append((gidx, fwd, bwd, ramp, jnp.asarray(inv)))
    return prep


def _wave_run(prep, De, nmax):
    """Sweeps over all lines until no cell improves by ``tol`` or ``nmax``
    sweeps -> (De, sweeps done, last sweep improved something).

    ``De`` (mc * mc + 1,): values, the last slot an always-inf pad. The
    reference stops when no cell improves by 1e-6 (float64); in float32 one
    ulp of a path length (~1e-5) can flip back and forth, so 1e-3 there."""
    tol = 1e-6 if De.dtype == jnp.float64 else 1e-3

    def sweep(De):
        for gidx, fwd, bwd, ramp, inv in prep:
            V = De[gidx]
            Rf = _segmin(V - ramp, fwd) + ramp
            Rb = (_segmin(V[:, ::-1] - ramp, bwd) + ramp)[:, ::-1]
            best = jnp.minimum(jnp.minimum(Rf, Rb), V)
            De = jnp.append(best.ravel()[inv], jnp.asarray(jnp.inf, De.dtype))
        return De

    def body(c):
        k, De, _ = c
        new = sweep(De)
        return k + 1, new, (new < De - tol).any()

    return jax.lax.while_loop(lambda c: c[2] & (c[0] < nmax), body,
                              (jnp.int32(0), De, jnp.bool_(True)))


def wavefront(WP, free, D):
    """(mc, mc) float32 path lengths over ``free`` from the sources ``D`` (flat)
    -> (field, sweeps): ``reachability.geodesic_wavefront(reach=2)``."""
    De = jnp.append(D, jnp.asarray(jnp.inf, D.dtype))
    k, De, _ = _wave_run(_wave_prep(WP, free, D.dtype), De, WP.max_sweeps)
    return _as_field(WP, De), k


def _as_field(WP, De):
    return De[:WP.mc * WP.mc].reshape(WP.mc, WP.mc).astype(jnp.float32)


def sources(WP, free, goal_pt):
    """Flat initial values: free cells within ``SOURCE_R`` of the virtual goal."""
    mc = WP.mc
    c = (jnp.arange(mc, dtype=goal_pt.dtype) + 0.5) * FIELD_CELL
    px, py = jnp.meshgrid(c, c)
    dist = jnp.hypot(px - goal_pt[0], py - goal_pt[1])
    return jnp.where(free & (dist <= SOURCE_R), dist, jnp.inf).ravel()


def field_for(WP, free, goal_pt):
    D = sources(WP, free, goal_pt)
    fld, k = wavefront(WP, free, D)
    return fld, jnp.isfinite(D).any(), k


def _reachable(WP, fld, p):
    """isfinite(``geodesic_distance(field, p, FIELD_CELL)``) with no goal."""
    P = J.Params(*([0.0] * len(J.Params._fields)))._replace(geo_cell=FIELD_CELL)
    look = lambda iy, ix: fld[iy, ix]                     # noqa: E731
    return jnp.isfinite(J._geo_dist(P, look, WP.mc, p, jnp.inf))


# ---------------------------------------------------------------- switching
def _switch(rects, nreg, pos, target, blocked, switches):
    """``WallMemory._switch`` -> (target, blocked, switches, changed)."""
    G = rects.shape[0]
    real = jnp.arange(G) < nreg
    blocked = blocked.at[target].set(True)
    blocked = jnp.where((blocked & real).sum() >= nreg, jnp.zeros_like(blocked), blocked)
    _, d = jax.vmap(lambda r: _rect_dist(r, pos))(rects)
    new = jnp.argmin(jnp.where(real & ~blocked, d, jnp.inf)).astype(jnp.int32)
    changed = new != target
    return new, blocked, switches + changed.astype(jnp.int32), changed


def _target_goal(WP, rects, target, pos, head):
    b = bearing_to(rects[target], pos, head)
    return virtual_goal(WP, pos, head, b)


def _switch_loop(WP, free, rects, pos, head, target, blocked, switches, orbit, has_prev, fld, hasf):
    """The rest of ``WallMemory.update_field`` after a first field ``fld`` whose
    target is cut off: switch, new field, test, ... (``len(exits) + 1`` fields
    in all, the switch also after the last one, as the reference)."""
    nreg = n_regions(rects)

    def body(c):
        k, _, target, blocked, switches, orbit, has_prev, fld, hasf = c
        target, blocked, switches, changed = _switch(rects, nreg, pos, target, blocked, switches)
        orbit, has_prev = jnp.zeros_like(orbit), jnp.bool_(False)
        more = changed & (k < nreg + 1)
        nf, nh, _ = field_for(WP, free, _target_goal(WP, rects, target, pos, head))
        fld, hasf = jnp.where(more, nf, fld), jnp.where(more, nh, hasf)
        cut = nh & ~_reachable(WP, nf, pos)
        return k + 1, more & cut, target, blocked, switches, orbit, has_prev, fld, hasf

    c = jax.lax.while_loop(lambda c: c[1], body, (jnp.int32(1), jnp.bool_(True), target, blocked,
                                                  switches, orbit, has_prev, fld, hasf))
    return c[2:]



# ----------------------------------------------------------------- descent
def downhill(WP, fld, has_field, pos, head, bearing):
    """(cos, sin) of the downhill direction relative to the heading.

    Everything the descent can touch lies within 4 cells of the agent's
    cell (one fallback step + 3 descent steps), so it runs on a 9 x 9 window
    of the field padded with inf (outside the grid = not finite)."""
    m, Rw = WP.mc, 1 + DESCENT_STEPS
    W = 2 * Rw + 1
    cx = jnp.clip(jnp.floor(pos[0] / FIELD_CELL), 0, m - 1).astype(jnp.int32)
    cy = jnp.clip(jnp.floor(pos[1] / FIELD_CELL), 0, m - 1).astype(jnp.int32)
    win = jax.lax.dynamic_slice(jnp.pad(fld, Rw, constant_values=jnp.inf), (cy, cx), (W, W))
    win = win.ravel()
    fin = jnp.isfinite(win)
    # pressed against a remembered wall: the best finite neighbour first
    c = Rw
    by, bx, bv, found = c, c, jnp.inf, jnp.bool_(False)
    for dy, dx in _NBRS:
        y, x = c + dy, c + dx                       # static
        ok = fin[y * W + x]
        v = win[y * W + x]
        take = ok & (~found | (v < bv))
        by, bx = jnp.where(take, y, by), jnp.where(take, x, bx)
        bv, found = jnp.where(take, v, bv), found | ok
    own_fin = fin[c * W + c]
    none = ~own_fin & ~found
    sy, sx = jnp.where(own_fin, c, by), jnp.where(own_fin, c, bx)
    y0, x0 = sy, sx
    stopped = jnp.bool_(False)
    for _ in range(DESCENT_STEPS):
        nb = jax.lax.dynamic_slice(win.reshape(W, W), (y0 - 1, x0 - 1), (3, 3))
        nf = jnp.isfinite(nb)
        ny, nx, nv, any_ = y0, x0, nb[1, 1], jnp.bool_(False)
        for dy, dx in _NBRS:
            ok = nf[1 + dy, 1 + dx]
            if dy and dx:
                ok = ok & nf[1 + dy, 1] & nf[1, 1 + dx]
            v = nb[1 + dy, 1 + dx]
            take = ok & (v < nv)
            ny, nx, nv, any_ = (jnp.where(take, y0 + dy, ny), jnp.where(take, x0 + dx, nx),
                                jnp.where(take, v, nv), any_ | take)
        move = any_ & ~stopped
        y0, x0 = jnp.where(move, ny, y0), jnp.where(move, nx, x0)
        stopped = stopped | ~any_
    bottom = (y0 == sy) & (x0 == sx) & (sy == c) & (sx == c)
    gy, gx = cy + y0 - c, cx + x0 - c
    tgt = jnp.stack([(gx + 0.5) * FIELD_CELL, (gy + 0.5) * FIELD_CELL]).astype(pos.dtype)
    v = tgt - pos
    use = has_field & ~none & ~bottom & (jnp.hypot(v[0], v[1]) > 1e-6)
    ang = jnp.where(use, jnp.arctan2(v[1], v[0]) - head, bearing * math.pi)
    return jnp.stack([jnp.cos(ang), jnp.sin(ang)])


# ---------------------------------------------------------------------- API
def reset(WP, lv, st) -> WM:
    """Empty memory of one env; each agent locks its nearest exit."""
    N = st.pos.shape[0]
    rects = lv["rects"][lv["goal_id"]]                         # (N, G, 4)
    G = rects.shape[1]

    def lock(r, p):
        nreg = n_regions(r)
        _, d = jax.vmap(lambda q: _rect_dist(q, p))(r)
        return jnp.argmin(jnp.where(jnp.arange(G) < nreg, d, jnp.inf)).astype(jnp.int32)
    f = st.pos.dtype
    z = jnp.zeros(N, bool)
    return WM(jnp.zeros((N, WP.m, WP.m), bool), jnp.zeros((N, WP.mc, WP.mc), jnp.float32), z, z,
              jax.vmap(lock)(rects, st.pos), jnp.zeros((N, G), bool), jnp.zeros(N, jnp.int32),
              jnp.zeros(N, f), jnp.zeros(N, f), z,
              jnp.zeros((N, WP.mc, WP.mc), jnp.float32) if WP.visit > 0 else None)


def _chunked(mask, chunk, fn, bufs):
    """Apply ``fn`` to the rows in ``mask``, ``chunk`` rows at a time.

    ``fn(ids, bufs)`` -> pytree of (chunk, ...) rows, written to ``bufs`` (flat
    (A, ...) arrays) at ``ids``. A ``lax.while_loop`` over chunks, so the cost
    follows the number of rows in ``mask`` (zero when none) and a vmapped
    inner loop only waits for the slowest row of its own chunk."""
    A = mask.shape[0]
    chunk = min(chunk, A)

    def body(c):
        m, bufs = c
        ids = jnp.nonzero(m, size=chunk, fill_value=A)[0]
        res = fn(jnp.minimum(ids, A - 1), bufs)
        bufs = jax.tree.map(lambda b, r: b.at[ids].set(r, mode="drop"), bufs, res)
        return m.at[ids].set(False, mode="drop"), bufs

    return jax.lax.while_loop(lambda c: c[0].any(), body, (mask, bufs))[1]


FIRST_SWEEPS = 4                 # sweeps every due field gets before the stragglers are split off


def _refresh(WP, wm, pos, head, rects, need, chunk):
    """``WallMemory.update_field`` for the agents in ``need`` (flat (A,) arrays).

    Exact, in three chunked stages so that a vmapped loop never runs every
    lane for the worst lane's count: (1) free mask, sources and
    ``FIRST_SWEEPS`` sweeps for every due agent; (2) more sweeps for the fields
    not yet converged; (3) the switch loop for multi-exit agents whose target
    is cut off at their position."""
    A = need.shape[0]
    chunk = A if chunk is None else chunk
    dt = pos.dtype
    n = WP.mc * WP.mc
    v = jax.vmap

    def stage1(ids, _):
        free = v(lambda o: free_mask(WP, o))(wm.occ[ids])
        D = v(lambda fr, r, t, p, h: sources(WP, fr, _target_goal(WP, r, t, p, h)))(
            free, rects[ids], wm.target[ids], pos[ids], head[ids])
        De = jnp.concatenate([D, jnp.full((D.shape[0], 1), jnp.inf, dt)], 1)
        _, De, more = v(lambda fr, d: _wave_run(_wave_prep(WP, fr, dt), d, FIRST_SWEEPS))(free, De)
        return free, De, more, jnp.isfinite(D).any(1)

    bufs = (jnp.zeros((A, WP.mc, WP.mc), bool), jnp.full((A, n + 1), jnp.inf, dt),
            jnp.zeros(A, bool), jnp.zeros(A, bool))
    free, De, more, hasf = _chunked(need, chunk, stage1, bufs)

    def stage2(ids, bufs):
        free, De = bufs
        _, d, _ = v(lambda fr, d: _wave_run(_wave_prep(WP, fr, dt), d, WP.max_sweeps - FIRST_SWEEPS))(
            free[ids], De[ids])
        return free[ids], d

    free, De = _chunked(need & more, max(1, chunk // 4), stage2, (free, De))
    fld = v(lambda d: _as_field(WP, d))(De)
    nreg = v(n_regions)(rects)
    cut = need & (nreg > 1) & hasf & ~v(lambda f, p: _reachable(WP, f, p))(fld, pos)

    st = (fld, hasf, wm.target, wm.blocked, wm.switches, wm.orbit, wm.has_prev)

    def stage3(ids, st):
        fl, hf, tg, bl, sw, orb, hp = (x[ids] for x in st)
        return _stage3_out(v(lambda *x: _switch_loop(WP, *x))(
            free[ids], rects[ids], pos[ids], head[ids], tg, bl, sw, orb, hp, fl, hf))

    fld, hasf, target, blocked, switches, orbit, has_prev = _chunked(cut, max(1, chunk // 16),
                                                                     stage3, st)
    keep = lambda new, old: jnp.where(need.reshape((-1,) + (1,) * (old.ndim - 1)), new, old)  # noqa: E731
    return wm._replace(field=keep(fld, wm.field), has_field=keep(hasf, wm.has_field),
                       target=target, blocked=blocked, switches=switches, orbit=orbit,
                       has_prev=has_prev, computed=wm.computed | need)


def _stage3_out(r):
    """``_switch_loop`` order -> the ``st`` order of ``_refresh``."""
    target, blocked, switches, orbit, has_prev, fld, hasf = r
    return fld, hasf, target, blocked, switches, orbit, has_prev


def observe(WP, lvb, stb, wm: WM, obs, chunk=None):
    """Batched ``WallMemory.observe`` -> (wm, obs (E, N, 52), fields computed).

    ``lvb`` / ``stb`` / ``wm``: E envs; ``obs`` (E, N, 50). ``chunk``: agents
    per vmapped batch of field work (performance only; None = all)."""
    E, N, _ = obs.shape
    f = stb.pos.dtype
    active = stb.active
    occ = jax.vmap(jax.vmap(lambda oc, p, h, o, a: jnp.where(a, insert(WP, oc, p, h, o), oc)))(
        wm.occ, stb.pos, stb.heading, obs, active)
    wm = wm._replace(occ=occ)
    rects = jax.vmap(lambda lv: lv["rects"][lv["goal_id"]])(lvb)            # (E, N, G, 4)
    flat = lambda x: x.reshape((E * N,) + x.shape[2:])                    # noqa: E731
    unflat = lambda x: x.reshape((E, N) + x.shape[1:])                    # noqa: E731
    fw = jax.tree.map(flat, wm)
    pos, head, rf, act = flat(stb.pos), flat(stb.heading), flat(rects), flat(active)
    update = jnp.repeat(stb.steps % WP.every == 0, N)
    need = act & (update | ~fw.computed)
    fw = _refresh(WP, fw, pos, head, rf, need, chunk)
    nf = need.sum()

    nreg = jax.vmap(n_regions)(rf)
    multi = nreg > 1
    tr = jax.vmap(lambda r, t: r[t])(rf, fw.target)
    # the reference stores the bearing in a float32 observation before using it
    b32 = lambda r, p, h: bearing_to(r, p, h).astype(jnp.float32).astype(obs.dtype)  # noqa: E731
    bear = jnp.where(multi, jax.vmap(b32)(tr, pos, head), flat(obs)[:, BCOL])
    if WP.orbit:
        a = head + bear.astype(f) * math.pi
        orb = jnp.where(fw.has_prev, fw.orbit + _wrap(a - fw.prev_dir), fw.orbit)
        chk = act & multi
        orbit = jnp.where(chk, orb, fw.orbit)
        prev = jnp.where(chk, a, fw.prev_dir)
        has_prev = fw.has_prev | chk
        trig = chk & (jnp.abs(orbit) >= ORBIT_TURN)
        t2, b2, s2, changed = jax.vmap(_switch)(rf, nreg, pos, fw.target, fw.blocked, fw.switches)
        sel = lambda new, old: jnp.where(trig.reshape((-1,) + (1,) * (old.ndim - 1)), new, old)  # noqa: E731
        fw = fw._replace(target=sel(t2, fw.target), blocked=sel(b2, fw.blocked),
                         switches=sel(s2, fw.switches), orbit=jnp.where(trig, 0.0, orbit),
                         prev_dir=prev, has_prev=has_prev & ~trig)
        fw = _refresh(WP, fw, pos, head, rf, trig & changed, chunk)
        nf = nf + (trig & changed).sum()
        tr = jax.vmap(lambda r, t: r[t])(rf, fw.target)
        bear = jnp.where(multi & trig & changed,
                         jax.vmap(b32)(tr, pos, head), bear)
    fld = fw.field
    if WP.visit > 0:                                 # WallMemory.downhill with visit > 0
        m = WP.mc
        cx = jnp.clip(jnp.floor(pos[:, 0] / FIELD_CELL), 0, m - 1).astype(jnp.int32)
        cy = jnp.clip(jnp.floor(pos[:, 1] / FIELD_CELL), 0, m - 1).astype(jnp.int32)
        inc = jnp.where(act & fw.has_field, jnp.float32(WP.visit), jnp.float32(0.0))
        visits = fw.visits.at[jnp.arange(E * N), cy, cx].add(inc)
        fw = fw._replace(visits=visits)
        fld = fld + visits
    dh = jax.vmap(lambda fl, hf, p, h, b: downhill(WP, fl, hf, p, h, b.astype(f)))(
        fld, fw.has_field, pos, head, bear)
    o = flat(obs)
    o = o.at[:, BCOL].set(jnp.where(act & multi, bear, o[:, BCOL]))
    extra = jnp.where(act[:, None], dh.astype(obs.dtype), 0.0)
    out = jnp.concatenate([o, extra], 1)
    return jax.tree.map(unflat, fw), unflat(out), nf
