"""One-call analysis of a tournament spot, shared by the app and the CLI."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from .icm import DEFAULT_SEED, DEFAULT_TRIALS, EXACT_MAX_PLAYERS, icm_equity
from .pressure import pressure_matrices
from .tournament import Tournament


@dataclass
class Analysis:
    names: list[str]
    positions: list[str]
    stacks: np.ndarray
    stacks_bb: np.ndarray
    chip_pct: np.ndarray      # share of all chips in play
    ev: np.ndarray            # ICM $EV
    ev_se: np.ndarray         # Monte Carlo standard error (0 for exact)
    eq_pct: np.ndarray        # ICM $EV as % of the money still to be paid
    chip_ev: np.ndarray       # $ value if chips were worth a fixed rate (chip EV)
    bf: np.ndarray | None
    rp: np.ndarray | None
    method: str
    trials: int
    players_left: int
    remaining_pool: float
    seconds: float


def analyze(t: Tournament, method: str = "auto", trials: int = DEFAULT_TRIALS,
            pressure: bool = True, pressure_trials: int = 60_000, seed: int = DEFAULT_SEED,
            progress=None) -> Analysis:
    errs = t.validate()
    if errs:
        raise ValueError("\n".join(errs))
    start = time.perf_counter()
    stacks = t.field_stacks()
    payouts = t.remaining_payouts
    n_table = len(t.table)
    alive = int((stacks > 0).sum())
    exact = method == "exact" or (method == "auto" and alive <= EXACT_MAX_PLAYERS)
    used = "exact" if exact else "montecarlo"

    def stage(lo, hi):
        if not progress:
            return None
        return lambda d, n: progress(lo + (hi - lo) * d / max(n, 1))

    res = icm_equity(stacks, payouts, used, trials, seed, stage(0.0, 0.5 if pressure else 1.0))
    remaining = float(sum(payouts))
    total_chips = float(stacks.sum())
    chip_pct = stacks / total_chips
    # chip EV: every player is guaranteed the last remaining payout, the rest
    # of the money is split in proportion to chips
    floor_pay = float(payouts[len(stacks) - 1]) if len(payouts) >= len(stacks) else 0.0
    chip_ev = floor_pay + chip_pct * (remaining - floor_pay * len(stacks))
    bf = rp = None
    if pressure and n_table >= 2:
        bf, rp = pressure_matrices(stacks, payouts, list(range(n_table)), used,
                                   pressure_trials, seed, stage(0.5, 1.0))
    sl = slice(0, n_table)
    bb = t.bb if t.bb > 0 else 1.0
    return Analysis(
        names=[p.name for p in t.table],
        positions=t.positions(),
        stacks=stacks[sl],
        stacks_bb=stacks[sl] / bb,
        chip_pct=chip_pct[sl] * 100,
        ev=res.ev[sl],
        ev_se=res.stderr[sl],
        eq_pct=res.ev[sl] / remaining * 100 if remaining else res.ev[sl] * 0,
        chip_ev=chip_ev[sl],
        bf=bf,
        rp=rp,
        method=used,
        trials=res.trials,
        players_left=len(stacks),
        remaining_pool=remaining,
        seconds=time.perf_counter() - start,
    )
