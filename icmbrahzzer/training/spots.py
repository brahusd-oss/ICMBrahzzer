"""Random but realistic tournament spots for training data."""

from __future__ import annotations

import numpy as np

from ..core.payouts import generate_payouts
from ..core.tournament import Player, Tournament

KINDS = {"final_table": 0.5, "bubble": 0.3, "sit_and_go": 0.2}


def _stacks(rng, n: int, avg_bb: float) -> list[float]:
    s = np.exp(rng.normal(np.log(avg_bb), 0.6, n))
    return list(np.clip(s, 1.2, 150.0))


def _preset(rng, avg_bb: float) -> str:
    if avg_bb < 10:
        return rng.choice(["Push / fold", "Push / fold + SB limp"], p=[0.6, 0.4])
    if avg_bb < 20:
        return rng.choice(["Push / fold + SB limp", "Min-raise / shove", "Standard (open, 3-bet, shove)"],
                          p=[0.2, 0.4, 0.4])
    if avg_bb < 35:
        return rng.choice(["Min-raise / shove", "Standard (open, 3-bet, shove)"], p=[0.3, 0.7])
    return rng.choice(["Standard (open, 3-bet, shove)", "Deep (open, 3-bet, 4-bet)"], p=[0.75, 0.25])


def random_spot(rng: np.random.Generator, min_players: int = 3, max_players: int = 9) -> tuple[Tournament, str, dict]:
    """A random spot: (tournament, tree preset name, description)."""
    min_players = max(3, min(min_players, 9))
    max_players = max(min_players, min(max_players, 9))
    kind = rng.choice(list(KINDS), p=list(KINDS.values()))
    bb = 1000.0
    avg_bb = float(np.exp(rng.uniform(np.log(6), np.log(45))))
    if kind == "sit_and_go":
        entrants = 9 if min_players > 6 else int(rng.choice([6, 9]))
        n = int(rng.integers(min_players, min(max_players, entrants) + 1))
        payouts = {6: [65.0, 35.0], 9: [50.0, 30.0, 20.0]}[entrants]
        players_left = n
    else:
        entrants = int(rng.choice([45, 100, 200, 500, 1000, 3000]))
        payouts = generate_payouts(entrants, entrants * 100.0, paid_pct=float(rng.uniform(10, 20)),
                                   first_share=float(rng.uniform(15, 25)))
        paid = len([p for p in payouts if p > 0])
        if kind == "final_table":
            n = int(rng.integers(min_players, max_players + 1))
            players_left = n
        else:  # near the money with other tables still playing
            n = int(rng.integers(max(min_players, min(6, max_players)), max_players + 1))
            players_left = max(n, paid + int(rng.integers(-2, 12)))
            players_left = min(players_left, entrants)
    stacks = _stacks(rng, n, avg_bb)
    ante = rng.choice(["none", "bb", "each"], p=[0.15, 0.6, 0.25])
    t = Tournament(
        name="training", entrants=entrants, payouts=list(payouts), players_left=players_left,
        sb=bb / 2, bb=bb, ante={"none": 0.0, "bb": bb, "each": bb / 8}[ante],
        ante_type="each" if ante == "each" else "bb", button=n - 3 if n >= 3 else 0,
        table=[Player(f"P{i + 1}", s * bb) for i, s in enumerate(stacks)],
    )
    rest = players_left - n
    if rest > 0:
        t.field_mode = "explicit"
        t.field_explicit = [float(x) * bb for x in _stacks(rng, rest, avg_bb)]
        t.total_chips_override = float(sum(stacks) * bb + sum(t.field_explicit))
    preset = str(_preset(rng, avg_bb))
    return t, preset, {"kind": str(kind), "avg_bb": avg_bb, "ante": str(ante)}
