"""Random but realistic late-game tournament spots for training data.

Stages (MTT unless noted):
  near_bubble     a few to ~15% of the paid places away from the money
  bubble          1-3 players from the money (hand-for-hand)
  in_the_money    just past the bubble down to two full tables, with pay jumps
  near_ft_bubble  two tables left (e.g. 11-18 players for a 9-handed final table)
  ft_bubble       one player from the final table
  final_table     everyone left is at this table
  sit_and_go      single-table SNG (6 or 9 entrants), off by default
"""

from __future__ import annotations

import math

import numpy as np

from ..core.payouts import generate_payouts
from ..core.tournament import Player, Tournament

STAGES = {  # name: (label, weight)
    "near_bubble": ("Near the bubble", 0.18),
    "bubble": ("Bubble", 0.18),
    "in_the_money": ("In the money", 0.14),
    "near_ft_bubble": ("Near the final table bubble", 0.14),
    "ft_bubble": ("Final table bubble", 0.12),
    "final_table": ("Final table", 0.24),
    "sit_and_go": ("Sit & go", 0.15),
}
DEFAULT_STAGES = [s for s in STAGES if s != "sit_and_go"]


def _stacks(rng, n: int, avg_bb: float) -> list[float]:
    s = np.exp(rng.normal(np.log(avg_bb), 0.6, n))
    return list(np.clip(s, 1.2, 150.0))


def _preset(rng, avg_bb: float) -> str:
    if avg_bb < 10:
        return str(rng.choice(["Push / fold", "Push / fold + SB limp"], p=[0.6, 0.4]))
    if avg_bb < 20:
        return str(rng.choice(["Push / fold + SB limp", "Min-raise / shove", "Standard (open, 3-bet, shove)"],
                              p=[0.2, 0.4, 0.4]))
    if avg_bb < 35:
        return str(rng.choice(["Min-raise / shove", "Standard (open, 3-bet, shove)"], p=[0.3, 0.7]))
    return str(rng.choice(["Standard (open, 3-bet, shove)", "Deep (open, 3-bet, 4-bet)"], p=[0.75, 0.25]))


def _clamp(x, lo, hi):
    return max(lo, min(hi, x))


def _mtt(rng, stage: str, lo: int, hi: int):
    """(entrants, payouts, table max, players left, players at this table) or None if this draw doesn't fit."""
    tmax = int(rng.choice([9, 8, 6], p=[0.7, 0.15, 0.15]))
    if tmax < lo:
        tmax = 9
    entrants = int(rng.choice([60, 100, 200, 500, 1000, 2000, 3000]))
    payouts = generate_payouts(entrants, entrants * 100.0, paid_pct=float(rng.uniform(10, 20)),
                               first_share=float(rng.uniform(15, 25)))
    paid = len([p for p in payouts if p > 0])
    ft = tmax
    if stage == "near_bubble":
        if paid <= 2 * ft:
            return None
        left = paid + int(rng.integers(4, max(5, math.ceil(0.15 * paid)) + 1))
    elif stage == "bubble":
        if paid <= 2 * ft:
            return None
        left = paid + int(rng.integers(1, 4))
    elif stage == "in_the_money":
        if paid < 2 * ft + 2:
            return None
        left = int(rng.integers(2 * ft + 1, paid + 1))
    elif stage == "near_ft_bubble":
        left = int(rng.integers(ft + 2, 2 * ft + 1))
        if paid < left:
            return None
    elif stage == "ft_bubble":
        left = ft + 1
        if paid < left:
            return None
    else:  # final_table
        n = int(rng.integers(lo, min(hi, ft) + 1))
        return entrants, payouts, tmax, n, n
    if left > entrants:
        return None
    tables = math.ceil(left / tmax)
    n = int(round(left / tables + rng.uniform(-1, 1)))   # tables are kept balanced
    n = _clamp(_clamp(n, 2, tmax), lo, hi)
    return entrants, payouts, tmax, left, min(n, left)


def random_spot(rng: np.random.Generator, min_players: int = 3, max_players: int = 9,
                stages: list[str] | None = None) -> tuple[Tournament, str, dict]:
    """A random spot: (tournament, tree preset name, description)."""
    lo = max(3, min(min_players, 9))
    hi = max(lo, min(max_players, 9))
    stages = [s for s in (stages or DEFAULT_STAGES) if s in STAGES] or DEFAULT_STAGES
    w = np.array([STAGES[s][1] for s in stages])
    for _ in range(200):
        stage = str(rng.choice(stages, p=w / w.sum()))
        if stage == "sit_and_go":
            entrants = 9 if lo > 6 else int(rng.choice([6, 9]))
            n = int(rng.integers(lo, min(hi, entrants) + 1))
            payouts, tmax, left = {6: [65.0, 35.0], 9: [50.0, 30.0, 20.0]}[entrants], entrants, n
            break
        got = _mtt(rng, stage, lo, hi)
        if got is not None:
            entrants, payouts, tmax, left, n = got
            break
    else:  # pragma: no cover - every stage list has a feasible draw
        raise RuntimeError("could not draw a spot")
    bb = 1000.0
    avg_bb = float(np.exp(rng.uniform(np.log(6), np.log(45))))
    stacks = _stacks(rng, n, avg_bb)
    ante = str(rng.choice(["none", "bb", "each"], p=[0.15, 0.6, 0.25]))
    t = Tournament(
        name="training", entrants=entrants, payouts=list(payouts), players_left=left,
        sb=bb / 2, bb=bb, ante={"none": 0.0, "bb": bb, "each": bb / 8}[ante],
        ante_type="each" if ante == "each" else "bb", button=n - 3,
        table=[Player(f"P{i + 1}", s * bb) for i, s in enumerate(stacks)],
    )
    if left > n:
        t.field_mode = "explicit"
        t.field_explicit = [float(x) * bb for x in _stacks(rng, left - n, avg_bb)]
        t.total_chips_override = float(sum(stacks) * bb + sum(t.field_explicit))
    paid = len([p for p in payouts if p > 0])
    return t, _preset(rng, avg_bb), {"stage": stage, "kind": stage, "avg_bb": avg_bb, "ante": ante,
                                     "table_max": tmax, "paid": paid, "players_left": left}
