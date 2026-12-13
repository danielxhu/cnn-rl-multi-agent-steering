"""JAX-trained weights -> a checkpoint ``evaluate.py`` loads (torch environment).

    python jaxsim/export_ckpt.py runs/frontier_seed0/params_best.npz models/frontier_seed0/ckpt_best.pt

The config is the e3_both observation (50 numbers, bearing only, no wall
map) with a GRU of the trained width, or, for weights trained with
``--wallmap on`` (input width 52), the e7_map observation: ``wallmap = "on"``
with the run's ``wallmap_every`` (``args.json``, default 4), so
``evaluate.py`` / ``zeroshot_eval.py`` rebuild the numpy wall memory
(``--exit-rule orbit`` works as for the torch e7_map checkpoints); reward = the training reward
(geodesic progress, timeout 25). Weights trained with ``--wallmap-visit`` /
``--shield`` (``--recipe e7_complete``) carry ``wallmap_visit``, ``shield``,
``shield_penalty`` and ``shield_motion`` from ``args.json`` into the
``EnvConfig``, so evaluation always runs the trained filter (with its
neighbour-motion rule) and visit cost (``evaluate.trained_shield``); ``iteration`` / ``agent_steps`` from
``args.json`` / ``log.csv`` next to the weights when present.
"""
from __future__ import annotations

import sys
from pathlib import Path

POLICY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(POLICY))

import _paths  # noqa: F401,E402

import csv  # noqa: E402
import json  # noqa: E402

import numpy as np  # noqa: E402


def export(src: Path, dst: Path):
    import torch
    from config import Config
    from nets import ActorCritic
    from policyconfig import EnvConfig, NetConfig, RunConfig
    z = np.load(src)
    w = {k: z[k] for k in z.files}
    H, D = (int(x) for x in w["actor_body.fc1.weight"].shape)
    if D not in (50, 52):
        raise ValueError(f"input width {D}: expected 50 (no wall map) or 52 (wall map)")
    ra = {}
    args = src.parent / "args.json"
    if args.exists():
        ra = json.loads(args.read_text())
    env = EnvConfig(memory="gru", goal_obs="bearing", wallmap="on" if D == 52 else "off",
                    wallmap_every=int(ra.get("wallmap_every", 4)),
                    wallmap_visit=float(ra.get("wallmap_visit", 0.0)) if D == 52 else 0.0,
                    shield=float(ra.get("shield", -1.0)),
                    shield_penalty=float(ra.get("shield_penalty", 0.0)),
                    shield_motion=ra.get("shield_motion", "none") if float(ra.get("shield", -1.0)) >= 0
                    else "none")
    cfg = RunConfig(env=env, net=NetConfig(memory="gru", hidden=H),
                    reward={"timeout_penalty": 25.0, "progress_metric": "geodesic"})
    model = ActorCritic(D, cfg.net)
    model.set_weights(w)                                # fails loudly on any shape mismatch
    it = steps = None
    log = src.parent / "log.csv"
    if log.exists():
        rows = list(csv.DictReader(open(log)))
        if rows:
            it, steps = int(rows[-1]["update"]), int(rows[-1]["agent_steps"])
    dst.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": {k: v.cpu() for k, v in model.state_dict().items()},
                "config": cfg.to_dict(Config()), "iteration": it, "agent_steps": steps,
                "val": {}, "source": str(src)}, dst)
    print(f"{src} -> {dst} (hidden {H}, wallmap {env.wallmap}, visit {env.wallmap_visit}, "
          f"shield {env.shield}, motion {env.shield_motion})")


if __name__ == "__main__":
    export(Path(sys.argv[1]), Path(sys.argv[2]))
