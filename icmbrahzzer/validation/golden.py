"""Golden reference spots: multiway solves saved at high precision.

There is no published answer for 3+ player spots, so these are regression
references: solved once with tight settings and stored, so any later change
to the engine (speed-ups, new features) can be checked against them.  They
show whether the solves *changed*, not whether they are right; the HU checks
and the exact equities cover correctness.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from ..core.tournament import Player, Tournament, example_final_table
from ..solver import cards
from ..solver.solve import PreflopSolver, SolveSettings
from ..solver.tree import TreeSettings, preset_settings

DATA = Path(__file__).resolve().parent / "data" / "golden"


def _t(stacks_bb, payouts, players_left, entrants, bb=1000.0, ante_bb=1.0):
    n = len(stacks_bb)
    # stacks in action order (UTG ... BU, SB, BB) -> table in action order with the button at n-3
    return Tournament(entrants=entrants, players_left=players_left, payouts=list(payouts), sb=bb / 2, bb=bb,
                      ante=ante_bb * bb, button=n - 3 if n >= 3 else 0,
                      table=[Player(f"P{i + 1}", s * bb) for i, s in enumerate(stacks_bb)])


def spots() -> dict[str, dict]:
    return {
        "3max_icm_pushfold": dict(
            desc="3 left, pays 50/30/20, BU 10bb, SB 14bb, BB 20bb, BB ante, push/fold",
            t=_t([10, 14, 20], [50, 30, 20], 3, 3), preset="Push / fold", quick=True),
        "4max_bubble_pushfold": dict(
            desc="Bubble: 4 left, 3 paid 50/30/20, CO 25bb, BU 12bb, SB 8bb, BB 18bb, push/fold",
            t=_t([25, 12, 8, 18], [50, 30, 20], 4, 4), preset="Push / fold", quick=True),
        "3max_sb_limp_er": dict(
            desc="3 left, 50/30/20, BU 15bb, SB 15bb, BB 15bb, push/fold + SB limp, equity realisation",
            t=_t([15, 15, 15], [50, 30, 20], 3, 3), preset="Push / fold + SB limp", quick=True),
        "6max_ft_standard": dict(
            desc="6 left final table (pays 30/20/14/10/8/6 of 100), 30/18/45/12/25/20bb, standard tree",
            t=_t([30, 18, 45, 12, 25, 20], [30, 20, 14, 10, 8, 6], 6, 6), preset="Standard (open, 3-bet, shove)",
            quick=False,
            golden=SolveSettings(iterations=2000, target_pct=0.0, samples=32, eval_samples=512, blocker_deals=96,
                                 check_every=1000)),
        "9max_ft_standard": dict(
            desc="The app's sample 9-handed final table, standard tree", t=example_final_table(),
            preset="Standard (open, 3-bet, shove)", quick=False,
            golden=SolveSettings(iterations=900, target_pct=0.0, samples=24, eval_samples=512, blocker_deals=64,
                                 check_every=1000)),
    }


# references run their full iteration count (no early stop: the Nash distance can be tiny while rarely
# reached nodes are still moving)
GOLDEN_SOLVE = SolveSettings(iterations=3000, target_pct=0.0, samples=60, eval_samples=3000, check_every=1000,
                             multiway="mc")


def solve_spot(spec: dict, solve: SolveSettings, tree: TreeSettings | None = None) -> tuple[PreflopSolver, object, float]:
    s = PreflopSolver(spec["t"], tree or preset_settings(spec["preset"]), solve)
    s.build()
    t0 = time.perf_counter()
    r = s.run()
    return s, r, time.perf_counter() - t0


def snapshot(s: PreflopSolver, r, min_mass: float = 0.01) -> dict:
    """The parts of a solution worth comparing: every node the player to act reaches with
    at least ``min_mass`` of their hands (any depth), with strategy, reach and action EVs."""
    nodes = []
    for nd in s.tree.nodes:
        if nd.terminal >= 0:
            continue
        reach = r.reach[nd.id]
        mass = float((cards.COMBOS * reach).sum() / cards.COMBOS.sum())
        if mass < min_mass:
            continue
        nodes.append({
            "path": s.node_path(nd.id), "actions": list(nd.actions), "mass": mass,
            "range_pct": [cards.range_pct(r.strategy[nd.id][i], reach) for i in range(len(nd.actions))],
            "freq": np.asarray(r.strategy[nd.id], dtype=np.float32),
            "reach": np.asarray(reach, dtype=np.float32),
            "ev": np.asarray(r.ev[nd.id], dtype=np.float32),
        })
    return {"root_ev": [float(x) for x in r.root_ev], "pool": s.pool,
            "nash_distance_pct": s.distance_pct(r), "iterations": r.iterations, "nodes": nodes}


def compare(golden: dict, now: dict) -> dict:
    """How far a new solution is from a stored one.

    * range differences (percentage points of the acting player's range), and
    * EV gap: how much worse the new strategy does than the stored one, judged by the
      stored EVs, per hand reaching the node, in % of the prize pool.  Differences
      between equally good actions cost nothing here.
    """
    by_path = {tuple(n["path"]): n for n in now["nodes"]}
    worst_pct, worst_node = 0.0, ""
    worst_gap, gap_node = 0.0, ""
    gaps = []
    num = den = 0.0
    matched = 0
    pool = golden["pool"] or 1.0
    for g in golden["nodes"]:
        n = by_path.get(tuple(g["path"]))
        if n is None or list(n["actions"]) != list(g["actions"]):
            continue
        matched += 1
        for i, a in enumerate(g["actions"]):
            d = abs(n["range_pct"][i] - g["range_pct"][i])
            if d > worst_pct:
                worst_pct, worst_node = d, " · ".join(g["path"]) + f" → {a}"
        w = cards.COMBOS * np.asarray(g["reach"], dtype=float)
        fg, fn = np.asarray(g["freq"], dtype=float), np.asarray(n["freq"], dtype=float)
        num += float((w * (np.abs(fn - fg).sum(axis=0) / 2)).sum())
        den += float(w.sum())
        ev = np.asarray(g["ev"], dtype=float)
        if np.isfinite(ev).any() and w.sum() > 0:
            ev = np.nan_to_num(ev, nan=-1e9)
            best = ev.max(axis=0)
            loss_new = (w * (best - (fn * ev).sum(axis=0))).sum() / w.sum()
            loss_old = (w * (best - (fg * ev).sum(axis=0))).sum() / w.sum()
            gap = max(0.0, float(loss_new - loss_old)) * 100 / pool
            gaps.append(gap)
            if gap > worst_gap:
                worst_gap, gap_node = gap, " · ".join(g["path"])
    ev_diff = max(abs(a - b) for a, b in zip(golden["root_ev"], now["root_ev"]))
    return {
        "nodes_matched": matched, "nodes_golden": len(golden["nodes"]),
        "worst_range_diff_pts": round(worst_pct, 3), "worst_at": worst_node,
        "avg_strategy_diff_pct": round(100 * num / den, 3) if den else 0.0,
        "worst_ev_gap_pct_pool": round(worst_gap, 4), "worst_ev_gap_at": gap_node,
        "mean_ev_gap_pct_pool": round(float(np.mean(gaps)), 5) if gaps else 0.0,
        "max_ev_diff_pct_pool": round(100 * ev_diff / pool, 4),
    }


def path_for(name: str) -> Path:
    return DATA / f"{name}.npz"


def load(name: str) -> dict | None:
    p = path_for(name)
    if not p.exists():
        return None
    z = np.load(p, allow_pickle=False)
    meta = json.loads(str(z["meta"]))
    nodes = []
    for i, nd in enumerate(meta["nodes"]):
        nodes.append({**nd, "freq": z[f"f{i}"], "reach": z[f"r{i}"], "ev": z[f"e{i}"]})
    meta["nodes"] = nodes
    return meta


def save(name: str, spec: dict, snap: dict, seconds: float, solve: SolveSettings):
    DATA.mkdir(parents=True, exist_ok=True)
    arrays = {}
    nodes = []
    for i, nd in enumerate(snap["nodes"]):
        arrays[f"f{i}"] = nd["freq"].astype(np.float16)
        arrays[f"r{i}"] = nd["reach"].astype(np.float16)
        arrays[f"e{i}"] = nd["ev"].astype(np.float32)
        nodes.append({k: v for k, v in nd.items() if k not in ("freq", "reach", "ev")})
    meta = {"name": name, "description": spec["desc"], "preset": spec["preset"],
            "solve": {k: (list(v) if isinstance(v, tuple) else v) for k, v in solve.__dict__.items()},
            "seconds": round(seconds, 1), **{k: v for k, v in snap.items() if k != "nodes"}, "nodes": nodes}
    np.savez_compressed(path_for(name), meta=np.array(json.dumps(meta)), **arrays)
    old = DATA / f"{name}.json"
    if old.exists():
        old.unlink()
