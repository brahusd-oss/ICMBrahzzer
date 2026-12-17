"""One file per solved spot: the spot's features and, for every decision node that
the player to act reaches with at least MIN_MASS of their hands, the line of
actions, the solved strategy, the player's range there and the EV of each action."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from ..solver import cards

MIN_MASS = 0.01
MAX_DEPTH = 8   # actions; deeper lines are rare and noisy, and would make big spots ~4x larger
FORMAT = 1


def spot_features(t, preset: str, tree: dict) -> dict:
    from ..core.tournament import position_names
    n = len(t.table)
    pos = t.positions()
    order = [pos.index(p) for p in position_names(n)]
    pay = np.asarray(t.remaining_payouts, dtype=float)
    return {
        "players": n, "positions": position_names(n),
        "stacks_bb": [t.table[i].stack / t.bb for i in order],
        "field_bb": [float(x) / t.bb for x in t.field_stacks()[n:]],
        "players_left": t.players_left,
        "payouts_share": list(pay / pay.sum()) if pay.sum() > 0 else [],
        "ante_bb": t.ante / t.bb, "ante_type": t.ante_type,
        "preset": preset, "tree": tree,
        **({"ko": t.ko,
            "bounties_share": [t.table[i].bounty / pay.sum() for i in order],      # $ per prize-pool $
            "field_bounty_share": t.field_bounty / pay.sum()}
           if getattr(t, "has_bounties", False) and pay.sum() > 0 else {}),
    }


def write(folder: Path, solver, res, preset: str, extra: dict) -> Path:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    nodes, strat, reach, ev = [], [], [], []
    pool = solver.pool
    for nd in solver.tree.nodes:
        if nd.terminal >= 0:
            continue
        path = solver.node_path(nd.id)
        if len(path) > MAX_DEPTH:
            continue
        r = res.reach[nd.id]
        mass = float((cards.COMBOS * r).sum() / cards.COMBOS.sum())
        if mass < MIN_MASS:
            continue
        nodes.append({"path": path, "actions": list(nd.actions),
                      "player_pos": solver.tree.spot.positions[nd.player], "mass": round(mass, 5),
                      "pot_bb": nd.pot / solver.t.bb, "to_call_bb": nd.to_call / solver.t.bb})
        strat.append(np.asarray(res.strategy[nd.id], dtype=np.float16))
        reach.append(np.asarray(r, dtype=np.float16))
        e = np.asarray(res.ev[nd.id], dtype=float) / pool * 100   # % of the pool (or bb x 100 / bb in chip EV)
        ev.append(np.nan_to_num(e, nan=0.0).astype(np.float16))
    meta = {"format": FORMAT, "spot": spot_features(solver.t, preset, solver.settings.to_dict()),
            "solve": {"iterations": res.iterations, "seconds": round(res.seconds, 2),
                      "nash_distance_pct": solver.distance_pct(res),
                      "accuracy": extra.get("accuracy")},
            "extra": extra, "nodes": nodes, "time": time.time()}
    name = f"spot_{int(time.time() * 1000)}_{np.random.randint(1e6):06d}.npz"
    arrays = {"meta": np.array(json.dumps(meta))}
    for i, (s, r, e) in enumerate(zip(strat, reach, ev)):
        arrays[f"s{i}"], arrays[f"r{i}"], arrays[f"e{i}"] = s, r, e
    np.savez_compressed(folder / name, **arrays)
    return folder / name


def read(path: Path) -> dict:
    z = np.load(path, allow_pickle=False)
    meta = json.loads(str(z["meta"]))
    for i, nd in enumerate(meta["nodes"]):
        nd["strategy"] = z[f"s{i}"].astype(np.float32)
        nd["reach"] = z[f"r{i}"].astype(np.float32)
        nd["ev"] = z[f"e{i}"].astype(np.float32)
    return meta


def stats(folder: Path) -> tuple[int, float]:
    folder = Path(folder)
    if not folder.exists():
        return 0, 0.0
    files = list(folder.glob("spot_*.npz"))
    return len(files), sum(f.stat().st_size for f in files) / 1e6
