"""Bubble factors and risk premiums.

For a hero ``i`` and villain ``j`` the evaluated all-in is for the effective
stack ``e = min(stack_i, stack_j)`` with no dead money:

* ``win``  - hero +e, villain -e
* ``lose`` - hero -e, villain +e

Bubble factor  BF = (EV_now - EV_lose) / (EV_win - EV_now)
    How many dollars of equity hero loses when losing the flip for every
    dollar gained when winning it.  1.0 means chip EV (no ICM pressure).

Risk premium   RP = BF / (1 + BF) - 0.5
    Extra equity (on top of the chip-EV 50%) hero needs to call an all-in
    with no dead money.  Pot odds with dead money change the absolute number
    needed, but RP is the standard quick read on ICM pressure.
"""

from __future__ import annotations

import numpy as np

from .icm import EXACT_MAX_PLAYERS, DEFAULT_SEED, MonteCarloICM, icm_exact


def _hero_ev_fn(stacks, payouts, method, trials, seed):
    s = np.asarray(stacks, dtype=float)
    alive = int((s > 0).sum())
    if method == "exact" or (method == "auto" and alive <= EXACT_MAX_PLAYERS):
        return lambda st, h: float(icm_exact(st, payouts)[h])
    mc = MonteCarloICM(trials, seed)
    return lambda st, h: mc.hero_equity(st, payouts, h)


def pressure_matrices(stacks, payouts, players=None, method: str = "auto",
                      trials: int = 60_000, seed: int = DEFAULT_SEED, progress=None):
    """Bubble-factor and risk-premium matrices.

    ``players`` - indexes (into ``stacks``) to build the matrix for; defaults
    to everyone.  Returns (bf, rp) with shape (k, k); the diagonal is NaN.
    """
    s = np.asarray(stacks, dtype=float)
    idx = list(range(len(s))) if players is None else list(players)
    k = len(idx)
    ev_of = _hero_ev_fn(s, payouts, method, trials, seed)
    base = {h: ev_of(s, h) for h in idx}
    bf = np.full((k, k), np.nan)
    total = k * (k - 1)
    done = 0
    for a, h in enumerate(idx):
        for b, v in enumerate(idx):
            if h == v:
                continue
            e = min(s[h], s[v])
            if e <= 0:
                continue
            win = s.copy()
            win[h] += e
            win[v] -= e
            lose = s.copy()
            lose[h] -= e
            lose[v] += e
            gain = ev_of(win, h) - base[h]
            loss = base[h] - ev_of(lose, h)
            bf[a, b] = loss / gain if gain > 1e-12 else np.inf
            done += 1
            if progress:
                progress(done, total)
    with np.errstate(invalid="ignore"):
        rp = bf / (1.0 + bf) - 0.5
    rp[np.isinf(bf)] = 0.5
    return bf, rp
