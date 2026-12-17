"""Random but realistic late-game tournament spots for training data.

Stages (MTT unless noted):
  near_bubble     a few to ~15% of the paid places away from the money
  bubble          1-3 players from the money (hand-for-hand)
  in_the_money    just past the bubble down to two full tables, with pay jumps
  near_ft_bubble  two tables left (e.g. 11-18 players for a 9-handed final table)
  ft_bubble       one player from the final table
  final_table     everyone left is at this table
  satellite       top places all win the same seat (sometimes a smaller cash prize for
                  the next place); from ~30% of the seats away down to the last
                  seat, multi-table or one table, plus single-table satellites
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

# Satellites: every seat is worth the same.  As on PokerStars/GGPoker and in live
# satellites, seats = floor(prize pool / seat value) and whatever is left over is
# paid in cash to the next player out (the bubble).  Some satellites guarantee
# more seats than the entries pay for (overlay), with no leftover.
SAT_STAGES = {
    "sat_near_bubble": ("Near the bubble", 0.3),
    "sat_bubble": ("Bubble", 0.3),
    "sat_last_table": ("Last table", 0.25),
    "sat_single_table": ("Single table", 0.15),
}
DEFAULT_SAT_STAGES = list(SAT_STAGES)
# seat value / buy-in (prize-pool part): $5.50 -> $55 is 10x, $22 -> $1,050 is ~50x, $215 -> $1,700 is ~8x
SAT_RATIOS = ([5, 6, 7, 8, 10, 11, 12, 15, 20, 25, 33, 50],
              [0.04, 0.06, 0.08, 0.12, 0.2, 0.12, 0.08, 0.08, 0.08, 0.05, 0.04, 0.05])


def satellite_payouts(entrants: int, ratio: float, guaranteed: int = 0) -> list[float]:
    """Seat values plus the leftover for the next place, in buy-ins (prize-pool part)."""
    pool = float(entrants)
    seats = int(pool // ratio)
    if guaranteed > seats:
        return [float(ratio)] * guaranteed
    left = pool - seats * ratio
    return [float(ratio)] * seats + ([round(left, 6)] if left > 1e-9 else [])


MIN_STACK_BB = 1.2
MAX_STACK_BB = 75.0   # hard limit for every player, at the table and off it


def _stacks(rng, n: int, avg_bb: float) -> list[float]:
    """Stacks spread around avg_bb, redrawn (not clipped) when outside the limits so
    nobody piles up at exactly the cap."""
    s = np.exp(rng.normal(np.log(avg_bb), 0.6, n))
    for _ in range(100):
        bad = (s < MIN_STACK_BB) | (s > MAX_STACK_BB)
        if not bad.any():
            break
        s[bad] = np.exp(rng.normal(np.log(avg_bb), 0.6, int(bad.sum())))
    return list(np.clip(s, MIN_STACK_BB, MAX_STACK_BB))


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


def _satellite(rng, stage: str, lo: int, hi: int):
    """(entrants, payouts, table max, players left, players at this table) or None."""
    tmax = int(rng.choice([9, 8, 6], p=[0.7, 0.1, 0.2]))
    if tmax < lo:
        tmax = 9
    if stage == "sat_single_table":
        entrants = tmax
        seats = int(rng.integers(1, 4 if tmax >= 8 else 3))
        # one seat with nothing for second is winner-take-all (no ICM), so it always pays a leftover
        exact = seats > 1 and rng.random() < 0.7
        ratio = entrants / seats if exact else entrants / (seats + rng.uniform(0.2, 0.8))
        payouts = satellite_payouts(entrants, ratio)
        seats = sum(1 for p in payouts if abs(p - payouts[0]) < 1e-9)
        if seats + 1 > min(hi, tmax):
            return None
        n = int(rng.integers(max(lo, seats + 1), min(hi, tmax) + 1))
        return entrants, payouts, tmax, n, n
    ratio = float(rng.choice(SAT_RATIOS[0], p=SAT_RATIOS[1]))
    seats = int(rng.choice([int(rng.integers(1, 6)), int(rng.integers(5, 31)), int(rng.integers(30, 301))],
                           p=[0.3, 0.45, 0.25]))
    if rng.random() < 0.1:  # guaranteed seats with an overlay
        entrants = int(seats * ratio * rng.uniform(0.6, 0.98))
        payouts = satellite_payouts(entrants, ratio, guaranteed=seats)
    else:
        entrants = int(seats * ratio + rng.integers(0, int(ratio)))
        payouts = satellite_payouts(entrants, ratio)
    seats = sum(1 for p in payouts if abs(p - payouts[0]) < 1e-9)
    if len(payouts) < 2:   # one seat and nothing else: winner-take-all, no ICM
        return None
    if stage == "sat_last_table":
        if seats + 1 > min(hi, tmax) or seats < 1:
            return None
        n = int(rng.integers(max(lo, seats + 1), min(hi, tmax) + 1))
        return entrants, payouts, tmax, n, n
    if stage == "sat_bubble":
        left = seats + int(rng.integers(1, 4))
    else:  # near the bubble: a few players to about double the seats left
        left = seats + int(rng.integers(4, max(5, seats) + 1))
    if left > entrants or left <= tmax:   # all on one table is the last-table stage
        return None
    tables = math.ceil(left / tmax)
    n = int(round(left / tables + rng.uniform(-1, 1)))
    n = _clamp(_clamp(n, 2, tmax), lo, hi)
    return entrants, payouts, tmax, left, min(n, left)


def pko_bounty(b0: float, stack: float, start: float) -> float:
    """Typical bounty for a stack in a PKO: busting a player with a stack like yours adds half of
    their bounty to yours, so bounty ~ start x (1 + (stack / starting stack - 1) / 2), never below start."""
    return b0 * max(1.0, 0.5 + 0.5 * stack / start) if start > 0 else b0


def random_spot(rng: np.random.Generator, min_players: int = 3, max_players: int = 9,
                stages: list[str] | None = None, satellite: bool = False,
                pko: bool = False) -> tuple[Tournament, str, dict]:
    """A random spot: (tournament, tree preset name, description).

    satellite=False draws only regular ICM spots, satellite=True only satellite spots,
    pko=True only progressive knockout spots (regular payout ladder plus bounties)."""
    if satellite and pko:
        raise ValueError("satellite and PKO spots are separate runs")
    lo = max(3, min(min_players, 9))
    hi = max(lo, min(max_players, 9))
    table = SAT_STAGES if satellite else STAGES
    default = DEFAULT_SAT_STAGES if satellite else DEFAULT_STAGES
    stages = [s for s in (stages or default) if s in table] or default
    w = np.array([table[s][1] for s in stages])
    for _ in range(500):
        stage = str(rng.choice(stages, p=w / w.sum()))
        if satellite:
            got = _satellite(rng, stage, lo, hi)
            if got is not None:
                entrants, payouts, tmax, left, n = got
                break
            continue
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
    info = {"stage": stage, "kind": stage, "avg_bb": avg_bb, "ante": ante, "satellite": satellite,
            "pko": pko, "table_max": tmax, "paid": paid, "players_left": left}
    if pko:
        per_entry = sum(payouts) / entrants                        # prize-pool part of one buy-in
        b0 = per_entry * float(rng.choice([1.0, 2 / 3, 1.5], p=[0.7, 0.2, 0.1]))   # 50/50, 60/40, 40/60
        start = avg_bb * bb * left / entrants                      # starting stack at these blinds
        for p in t.table:
            p.bounty = round(pko_bounty(b0, p.stack, start) * float(np.exp(rng.normal(0, 0.25))), 4)
            p.bounty = max(p.bounty, b0)
        t.ko = "pko"
        rest = t.field_explicit if left > n else []
        t.field_bounty = float(np.mean([pko_bounty(b0, s, start) for s in rest])) if rest else 0.0
        info.update(bounty_start=b0, start_stack_bb=start / bb)
    if satellite:
        info["seats"] = sum(1 for p in payouts if abs(p - payouts[0]) < 1e-9)
        info["leftover_share"] = (payouts[-1] / payouts[0]) if info["seats"] < len(payouts) else 0.0
    return t, _preset(rng, avg_bb), info
