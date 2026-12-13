"""Safety filter after the policy network (fixed, not learned).

    python evaluate.py --ckpt models/e7_map_seed0/ckpt_best.pt --shield 0.3 --out ...

After the network picks (turn, speed) for an agent, the swept step is checked
against what that agent's rays sensed THIS step: obstacle and wall hit points,
points on the segments joining adjacent wall/obstacle hits closer than
``min_bottleneck`` (the wallmap rule: no legal passage between them), and agent
hit points. If the step comes within ``agent_radius + margin`` of any of them,
it is replaced by the safe step whose end point is nearest the wanted one:
heading offsets 0, ±5, ..., ±25° (within ``max_turn``) x speeds 1, 0.75, 0.5,
0.25 of the requested speed. The margin is kept only while some step keeps it: if none does, the
search is repeated with clearance ``agent_radius + SQUEEZE``, so an agent can
pass a gap narrower than 2 (R + margin) but wider than 2 R; an agent already
closer than R + SQUEEZE must only not get closer. Under the 21 Nov rule
("not closer" once inside R + margin, no second search) agents stood in front
of or inside such gaps between round obstacles until timeout. If no step is
safe even then:

- ``stuck="rotate"`` (default since 25 Nov 2026): turn in place by the full
  ``max_turn`` towards the side whose rays see more free space, and keep that
  side until a safe step exists again. Under ``"hold"`` the network kept
  asking to go straight into the wall and the agent stood there until timeout
  (34 of 64 e7_map seed-0 test4 timeouts, all blocked by static surfaces).
- ``stuck="hold"``: turn as the network asks, at speed 0 (the 21 Nov rule;
  reproduces DESIGN_E7 §13).

Invariants:
- Uses the agent's own observation and pose only (as the wall memory does);
  no map, no other agent's state.
- Off unless asked for (``evaluate.py --shield``, or a checkpoint trained
  with ``EnvConfig.shield >= 0``, which always runs with its filter): every
  earlier result is unchanged. Wrapping never changes the inner controller's state or actions
  that are already safe.
- Origin: fork session of 20–21 Nov 2026 (e7_map test4 0.925 -> 0.964 at
  margin 0.3 with agents included).

Neighbour motion (``agent_motion``, DESIGN_SHIELD.md §4; default ``"none"``,
the filter as above). ``"est"`` / ``"est_ema"``: the agent ray hits are
grouped into blobs (adjacent sectors whose hit points are closer than
``2 R + BLOB_JOIN``); a blob's centre is the mean of its hit points pushed R
further along their rays; its velocity is the difference to the nearest blob
centre this agent saw the step before (within ``GATE``; else 0), with
``"est_ema"`` smoothed as ``EMA v_new + (1 - EMA) v_old`` (v_old: that
matched blob's velocity), then clamped to ``max_speed``. Every blob adds
``RING`` (12 points at radius R) round ``centre + f v`` for f in
``CV_SAMPLES``; the ray hit points are kept. The static points (walls,
obstacles, joins) and the agent points (ray hits + rings) are then checked
as two sets, each with its own clearance levels: the "not closer" rule for
an agent already inside ``R + SQUEEZE`` of a set applies to that set only.
(13 Dec 2026: with one joint set, an agent inside a neighbour's ring was let
as close to walls as to that ring: 0.01-0.03 % static crashes in evaluation,
2.8 % of agents with near-random training actions; split: see
DESIGN_E7_COMPLETE.md §2.3.) Own observation and pose only
(the blob memory is per agent, cleared by ``begin``). Same rule as the
``est`` / ``est_ema`` kinds of ``scripts/agent_predict_test.py`` (agent
crashes -86 % test4, -66 % crowd16 at margin 0.3); ported to JAX in
``jaxsim/shield.py``.
"""
from __future__ import annotations

import math

import numpy as np

from config import E_AGENT, E_OBSTACLE, E_WALL

TURNS = np.radians([0, 5, -5, 10, -10, 15, -15, 20, -20, 25, -25])   # offsets from the wanted heading
SPEEDS = (1.0, 0.75, 0.5, 0.25)                                       # fractions of the wanted speed
SQUEEZE = 0.05                                                        # clearance kept once inside R + margin
JOIN_POINTS = np.linspace(0, 1, 8)[1:-1, None]                        # interior points of a joining segment
AGENT_MOTION = ("none", "est", "est_ema")
RING = np.stack([np.cos(np.linspace(0, 2 * math.pi, 12, endpoint=False)),
                 np.sin(np.linspace(0, 2 * math.pi, 12, endpoint=False))], 1)
CV_SAMPLES = (0.0, 0.5, 1.0)          # disks at centre + f * velocity
GATE = 7.0                            # max centre jump between steps for a match
EMA = 0.5                             # est_ema: weight of the new velocity
BLOB_JOIN = 0.5                       # adjacent agent hits closer than 2 R + this: one blob


class Shield:
    """Controller wrapper: ``Shield(inner, sim_cfg, margin)``; same reset/act interface.

    ``inner=None`` + ``begin``/``filter``: the training environment's use
    (``EnvConfig.shield``), where the actions come from the rollout."""

    def __init__(self, inner, sim_cfg, margin=0.3, agents=True, stuck="rotate",
                 agent_motion="none"):
        if margin < 0:
            raise ValueError("margin must be >= 0")
        if stuck not in ("rotate", "hold"):
            raise ValueError(f"stuck must be 'rotate' or 'hold', not {stuck!r}")
        if agent_motion not in AGENT_MOTION:
            raise ValueError(f"agent_motion must be one of {AGENT_MOTION}, not {agent_motion!r}")
        if agent_motion != "none" and not agents:
            raise ValueError("agent_motion needs agents=True")
        self.inner, self.c, self.margin, self.agents = inner, sim_cfg, float(margin), agents
        self.stuck = stuck
        self.motion = agent_motion
        self.name = f"{getattr(inner, 'name', 'policy')}+shield{margin:g}" + \
            ("" if agent_motion == "none" else f"+{agent_motion}")
        self.n_mod = self.n_steps = 0

    def __getattr__(self, k):                 # exit_switches etc. of the inner controller
        if k == "inner":
            raise AttributeError(k)
        return getattr(self.inner, k)

    def reset(self, sim):
        self.inner.reset(sim)
        self.begin(sim)

    def begin(self, sim):
        """Per-scene state; ``reset`` without an inner controller (training env)."""
        self.off = np.asarray(sim._sector_off).reshape(self.c.n_sectors, -1).mean(1)
        self.escape = np.zeros(len(sim.pos))           # rotate: committed turn side, 0 = none
        self.prev = [[] for _ in range(len(sim.pos))]  # agent_motion: last step's [(centre, velocity)]

    def _free_side(self, o):
        """+1 (left) or -1 (right): the side whose wall/obstacle rays see further."""
        S = self.c.n_sectors
        r = np.minimum(np.asarray(o[E_OBSTACLE * S:(E_OBSTACLE + 1) * S], float),
                       np.asarray(o[E_WALL * S:(E_WALL + 1) * S], float))
        rel = (self.off + math.pi) % (2 * math.pi) - math.pi
        return 1.0 if r[rel > 0].sum() >= r[rel < 0].sum() else -1.0

    def sensed(self, p, h, o):
        """World-frame points the agent must keep clear of, from its observation row ``o``."""
        S, c = self.c.n_sectors, self.c
        ang = h + self.off
        dirs = np.stack([np.cos(ang), np.sin(ang)], 1)
        pts = []
        for k in (E_OBSTACLE, E_WALL) + ((E_AGENT,) if self.agents else ()):
            r = np.asarray(o[k * S:(k + 1) * S], float)
            hit = r < 1.0 - 1e-6
            q = p[None, :] + (r * c.fov_range)[:, None] * dirs
            pts.append(q[hit])
            if k == E_AGENT:
                continue
            for j in range(S - 1):
                if hit[j] and hit[j + 1] and math.dist(q[j], q[j + 1]) < c.min_bottleneck:
                    pts.append(q[j] + JOIN_POINTS * (q[j + 1] - q[j]))
        return np.concatenate(pts) if pts else np.zeros((0, 2))

    def blobs(self, p, h, o):
        """Estimated centres of the agents seen by the agent rays (sector order)."""
        S, c = self.c.n_sectors, self.c
        R = c.agent_radius
        r = np.asarray(o[E_AGENT * S:(E_AGENT + 1) * S], float)
        ang = h + self.off
        dirs = np.stack([np.cos(ang), np.sin(ang)], 1)
        q = p[None, :] + (r * c.fov_range)[:, None] * dirs
        groups = []
        for k in np.flatnonzero(r < 1.0 - 1e-6):
            if groups and groups[-1][-1] == k - 1 and math.dist(q[k], q[k - 1]) < 2 * R + BLOB_JOIN:
                groups[-1].append(k)
            else:
                groups.append([k])
        return [np.mean(q[g] + R * dirs[g], 0) for g in groups]

    def motion_points(self, i, p, h, o):
        """Disks along the estimated next step of every agent blob; updates agent i's blob memory."""
        prev, now, pts = self.prev[i], [], []
        for cen in self.blobs(p, h, o):
            v = np.zeros(2)
            if prev:
                d = [math.dist(cen, pc) for pc, _ in prev]
                k = int(np.argmin(d))
                if d[k] < GATE:
                    v = cen - prev[k][0]
                    if self.motion == "est_ema":
                        v = EMA * v + (1 - EMA) * prev[k][1]
                    sp = math.hypot(*v)
                    if sp > self.c.max_speed:
                        v *= self.c.max_speed / sp
            now.append((cen, v))
            for f in CV_SAMPLES:
                pts.append(cen + f * v + self.c.agent_radius * RING)
        self.prev[i] = now
        return np.concatenate(pts) if pts else np.zeros((0, 2))

    def points(self, i, p, h, o):
        """``agent_motion = "none"``: ``sensed``. Else (static points, agent points):
        ``sensed`` without the agent rays, and the agent ray hits plus the motion disks."""
        if self.motion == "none":
            return self.sensed(p, h, o)
        S = self.c.n_sectors
        o_st = np.array(o, float)
        r = o_st[E_AGENT * S:(E_AGENT + 1) * S].copy()
        o_st[E_AGENT * S:(E_AGENT + 1) * S] = 1.0              # no agent hits: static points only
        ang = h + self.off
        q = p[None, :] + (r * self.c.fov_range)[:, None] * np.stack([np.cos(ang), np.sin(ang)], 1)
        return self.sensed(p, h, o_st), np.concatenate([q[r < 1.0 - 1e-6],
                                                        self.motion_points(i, p, h, o)])

    @staticmethod
    def clear_of(p, q, pts, need):
        """The swept segment p->q stays at least ``need`` from every point."""
        if len(pts) == 0:
            return True
        e = q - p
        ll = float(e @ e)
        t = np.clip(((pts - p) @ e) / ll, 0, 1) if ll > 1e-12 else np.zeros(len(pts))
        return bool(np.hypot(*(pts - (p + t[:, None] * e)).T).min() >= need)

    def _search(self, p, h, want_h, sp, want, pts, nd):
        """The safe (turn, speed) nearest ``want`` at clearance ``nd``; None if none.
        The wanted step itself first (``"ok"``). ``pts`` / ``nd`` may be tuples
        (point sets and their clearances, all of which must hold)."""
        c = self.c
        if not isinstance(pts, tuple):
            pts, nd = (pts,), (nd,)
        clear = lambda q: all(self.clear_of(p, q, x, n) for x, n in zip(pts, nd))  # noqa: E731
        if clear(want):
            return "ok"
        best, bd = None, np.inf
        for f in SPEEDS:
            for dh in TURNS:
                hh = want_h + dh
                if abs((hh - h + math.pi) % (2 * math.pi) - math.pi) > c.max_turn + 1e-9:
                    continue
                q = p + f * sp * c.max_speed * np.array([math.cos(hh), math.sin(hh)])
                if clear(q):
                    d = math.dist(q, want)
                    if d < bd:
                        best, bd = ((hh - h) / c.max_turn, f * sp), d
        return best

    def act(self, sim, obs51):
        return self.filter(sim, obs51, self.inner.act(sim, obs51))[0]

    def filter(self, sim, obs51, actions):
        """Simulator actions (n, 2) -> (filtered copy, bool mask of edited agents)."""
        a = np.array(actions, float)
        edited = np.zeros(len(a), bool)
        c = self.c
        need = c.agent_radius + self.margin
        floor = c.agent_radius + SQUEEZE
        for i in np.flatnonzero(sim.active):
            self.n_steps += 1
            p, h = sim.pos[i].astype(float), float(sim.heading[i])
            pts = self.points(i, p, h, obs51[i])
            turn, sp = float(np.clip(a[i, 0], -1, 1)), float(np.clip(a[i, 1], 0, 1))
            want_h = h + turn * c.max_turn
            want = p + sp * c.max_speed * np.array([math.cos(want_h), math.sin(want_h)])

            def levels_of(x):
                cur = np.hypot(*(x - p).T).min() if len(x) else np.inf
                if self.stuck == "hold":                   # the 21 Nov rule
                    return [min(need, cur - 1e-6)]
                return [need, floor] if cur >= floor else [cur - 1e-6]   # margin first, then squeeze
            if isinstance(pts, tuple):                     # static and agent points, own levels each
                ls, la = levels_of(pts[0]), levels_of(pts[1])
                k = max(len(ls), len(la))
                levels = [(ls[min(j, len(ls) - 1)], la[min(j, len(la) - 1)]) for j in range(k)]
            else:
                levels = levels_of(pts)
            res = None
            for nd in levels:
                res = self._search(p, h, want_h, sp, want, pts, nd)
                if res is not None:
                    break
            if res == "ok":
                self.escape[i] = 0
                continue
            self.n_mod += 1
            edited[i] = True
            if res is not None:
                self.escape[i] = 0
                a[i] = res
            elif self.stuck == "hold":
                a[i] = (turn, 0.0)
            else:
                if self.escape[i] == 0:
                    self.escape[i] = self._free_side(obs51[i])
                a[i] = (self.escape[i], 0.0)
        return a, edited
