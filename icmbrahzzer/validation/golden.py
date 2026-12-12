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
            golden=SolveSettings(iterations=1500, target_pct=0.0, samples=64, eval_samples=1600, check_every=500)),
        "9max_ft_standard": dict(
            desc="The app's sample 9-handed final table, standard tree", t=example_final_table(),
            preset="Standard (open, 3-bet, shove)", quick=False,
            golden=SolveSettings(iterations=500, target_pct=0.0, samples=48, eval_samples=1200, check_every=250)),
    }


# references run their full iteration count (no early stop: the Nash distance can be tiny while rarely
# reached nodes are still moving)
GOLDEN_SOLVE = SolveSettings(iterations=3000, target_pct=0.0, samples=64, eval_samples=1600, check_every=500)


def solve_spot(spec: dict, solve: SolveSettings, tree: TreeSettings | None = None) -> tuple[PreflopSolver, object, float]:
    s = PreflopSolver(spec["t"], tree or preset_settings(spec["preset"]), solve)
    s.build()
    t0 = time.perf_counter()
    r = s.run()
    return s, r, time.perf_counter() - t0


def snapshot(s: PreflopSolver, r, min_mass: float = 0.01, max_depth: int = 5) -> dict:
    """The parts of a solution worth comparing: every node the player to act reaches with
    at least ``min_mass`` of their hands, up to ``max_depth`` actions deep."""
    tr = s.tree
    nodes = []
    for nd in tr.nodes:
        if nd.terminal >= 0:
            continue
        path = s.node_path(nd.id)
        if len(path) > max_depth:
            continue
        reach = r.reach[nd.id]
        mass = float((cards.COMBOS * reach).sum() / cards.COMBOS.sum())
        if mass < min_mass:
            continue
        nodes.append({
            "path": path, "actions": list(nd.actions), "mass": round(mass, 5),
            "range_pct": [round(cards.range_pct(r.strategy[nd.id][i], reach), 3) for i in range(len(nd.actions))],
            "freq": np.round(r.strategy[nd.id], 3).tolist(),
            "reach": np.round(reach, 4).tolist(),
        })
    pool = s.pool
    return {"root_ev": [round(float(x), 4) for x in r.root_ev], "pool": pool,
            "nash_distance_pct": round(s.distance_pct(r), 5), "iterations": r.iterations, "nodes": nodes}


def compare(golden: dict, now: dict) -> dict:
    """Differences between a stored snapshot and a new one."""
    by_path = {tuple(n["path"]): n for n in now["nodes"]}
    worst_pct = 0.0
    worst_node = ""
    num = den = 0.0
    matched = 0
    for g in golden["nodes"]:
        n = by_path.get(tuple(g["path"]))
        if n is None or n["actions"] != g["actions"]:
            continue
        matched += 1
        for i, a in enumerate(g["actions"]):
            d = abs(n["range_pct"][i] - g["range_pct"][i])
            if d > worst_pct:
                worst_pct, worst_node = d, " · ".join(g["path"]) + f" → {a}"
        w = cards.COMBOS * np.asarray(g["reach"])
        diff = np.abs(np.asarray(n["freq"]) - np.asarray(g["freq"])).sum(axis=0) / 2
        num += float((w * diff).sum())
        den += float(w.sum())
    ev_diff = max(abs(a - b) for a, b in zip(golden["root_ev"], now["root_ev"]))
    return {
        "nodes_matched": matched, "nodes_golden": len(golden["nodes"]),
        "worst_range_diff_pts": round(worst_pct, 3), "worst_at": worst_node,
        "avg_strategy_diff_pct": round(100 * num / den, 3) if den else 0.0,
        "max_ev_diff_pct_pool": round(100 * ev_diff / golden["pool"], 4) if golden["pool"] else 0.0,
    }


def path_for(name: str) -> Path:
    return DATA / f"{name}.json"


def load(name: str) -> dict | None:
    p = path_for(name)
    return json.loads(p.read_text()) if p.exists() else None


def save(name: str, spec: dict, snap: dict, seconds: float):
    DATA.mkdir(parents=True, exist_ok=True)
    out = {"name": name, "description": spec["desc"], "preset": spec["preset"],
           "solve": spec.get("golden", GOLDEN_SOLVE).__dict__, "seconds": round(seconds, 1), **snap}
    path_for(name).write_text(json.dumps(out, separators=(",", ":")))
