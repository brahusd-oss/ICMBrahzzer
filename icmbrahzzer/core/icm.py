"""ICM (Independent Chip Model) equity calculations.

Two engines are provided:

* ``icm_exact`` - exact Malmuth-Harville ICM using dynamic programming over
  subsets of players.  Cost grows roughly as ``2^n * n`` so it is used for up
  to ``EXACT_MAX_PLAYERS`` players still in the tournament.
* ``MonteCarloICM`` - Malmuth-Harville finishing orders sampled with the
  "exponential race" identity: if each player ``i`` gets an independent
  ``T_i ~ Exp(rate = stack_i)``, then sorting the ``T_i`` in ascending order
  gives a finishing order (1st, 2nd, ...) with exactly the Malmuth-Harville
  probabilities.  This makes big fields (hundreds or thousands of players)
  tractable.  Random numbers are seeded and reused across calls ("common
  random numbers") so that *differences* between scenarios, such as those
  used for bubble factors, have very little noise.

Conventions used everywhere in this package:

* ``stacks``  - chip counts of every player still in the tournament.
* ``payouts`` - prize for 1st, 2nd, 3rd ... place.  Places beyond the number
  of players still in the tournament have already been paid out and are
  ignored.  Missing places pay 0.
* A stack of 0 means the player busts in the hand being evaluated; busted
  players take the lowest remaining places (tied players split them evenly).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

EXACT_MAX_PLAYERS = 14
DEFAULT_TRIALS = 200_000
DEFAULT_SEED = 20261211
_BATCH = 4096


def _as_arrays(stacks, payouts):
    s = np.asarray(stacks, dtype=float).copy()
    if s.ndim != 1 or len(s) == 0:
        raise ValueError("stacks must be a non-empty list of numbers")
    if np.any(s < 0) or not np.all(np.isfinite(s)):
        raise ValueError("stacks must be finite and >= 0")
    n = len(s)
    p = np.zeros(n)
    pay = np.asarray(payouts, dtype=float)
    k = min(len(pay), n)
    p[:k] = pay[:k]
    return s, p


def _bust_places(s: np.ndarray, p: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split players into alive / busted and give busted players their share.

    Returns (alive_index, busted_index, ev_template) where ev_template already
    holds the equity of busted players.
    """
    alive = np.flatnonzero(s > 0)
    busted = np.flatnonzero(s <= 0)
    ev = np.zeros(len(s))
    if len(alive) == 0:
        raise ValueError("at least one player needs chips")
    if len(busted):
        m = len(alive)
        ev[busted] = p[m : m + len(busted)].mean()
    return alive, busted, ev


def icm_exact(stacks, payouts) -> np.ndarray:
    """Exact Malmuth-Harville ICM equity for every player."""
    s, p = _as_arrays(stacks, payouts)
    alive, _, ev = _bust_places(s, p)
    m = len(alive)
    if m > EXACT_MAX_PLAYERS:
        raise ValueError(
            f"exact ICM supports up to {EXACT_MAX_PLAYERS} players with chips, got {m}; "
            "use the Monte Carlo engine"
        )
    sa = s[alive]
    pa = p[:m]
    nz = np.flatnonzero(pa)
    if len(nz) == 0:
        return ev
    places = int(nz[-1]) + 1  # only places that pay something matter
    total = float(sa.sum())
    ev_alive = np.zeros(m)

    # layer: mask of already-placed players -> (probability, chips placed)
    layer: dict[int, list[float]] = {0: [1.0, 0.0]}
    for place in range(places):
        pay = pa[place]
        nxt: dict[int, list[float]] = {}
        last = place == places - 1
        for mask, (pr, placed) in layer.items():
            rem = total - placed
            if rem <= 0:
                continue
            for j in range(m):
                bit = 1 << j
                if mask & bit:
                    continue
                pj = pr * sa[j] / rem
                ev_alive[j] += pj * pay
                if not last:
                    key = mask | bit
                    slot = nxt.get(key)
                    if slot is None:
                        nxt[key] = [pj, placed + sa[j]]
                    else:
                        slot[0] += pj
        layer = nxt
    ev[alive] = ev_alive
    return ev


def finish_probabilities(stacks) -> np.ndarray:
    """Exact probability matrix P[i, k] = P(player i finishes in place k+1)."""
    s = np.asarray(stacks, dtype=float)
    n = len(s)
    out = np.zeros((n, n))
    for k in range(n):
        pay = np.zeros(n)
        pay[k] = 1.0
        out[:, k] = icm_exact(s, pay)
    return out


@dataclass
class MCResult:
    ev: np.ndarray
    stderr: np.ndarray
    trials: int


class MonteCarloICM:
    """Monte Carlo Malmuth-Harville ICM for large fields.

    The same seed always produces the same random draws, so evaluating two
    slightly different stack vectors gives results whose difference is almost
    free of sampling noise.
    """

    def __init__(self, trials: int = DEFAULT_TRIALS, seed: int = DEFAULT_SEED, batch: int = _BATCH):
        self.trials = int(trials)
        self.seed = int(seed)
        self.batch = int(batch)

    def _batches(self, n: int):
        done = 0
        b = 0
        while done < self.trials:
            size = min(self.batch, self.trials - done)
            rng = np.random.default_rng([self.seed, b])
            yield rng.standard_exponential((size, n))
            done += size
            b += 1

    def equity(self, stacks, payouts, progress=None) -> MCResult:
        """Equity of every player."""
        s, p = _as_arrays(stacks, payouts)
        alive, _, ev = _bust_places(s, p)
        m = len(alive)
        sa = s[alive]
        pa = p[:m]
        nz = np.flatnonzero(pa)
        if len(nz) == 0:
            return MCResult(ev, np.zeros(len(s)), 0)
        paid = int(nz[-1]) + 1
        inv = 1.0 / sa
        tot = np.zeros(m)
        tot2 = np.zeros(m)
        count = 0
        n_batches = -(-self.trials // self.batch)
        for bi, e in enumerate(self._batches(len(s))):
            t = e[:, alive] * inv  # finishing "times": smaller = better place
            rows = np.arange(t.shape[0])[:, None]
            if paid < m:
                top = np.argpartition(t, paid - 1, axis=1)[:, :paid]
                order = np.argsort(t[rows, top], axis=1)
                top = top[rows, order]
            else:
                top = np.argsort(t, axis=1)
            win = np.zeros_like(t)
            win[rows, top] = pa[:paid]
            tot += win.sum(axis=0)
            tot2 += (win * win).sum(axis=0)
            count += t.shape[0]
            if progress:
                progress(bi + 1, n_batches)
        mean = tot / count
        var = np.maximum(tot2 / count - mean * mean, 0.0)
        se = np.zeros(len(s))
        ev[alive] = mean
        se[alive] = np.sqrt(var / count)
        return MCResult(ev, se, count)

    def hero_equity(self, stacks, payouts, hero: int) -> float:
        """Equity of a single player (cheaper than ``equity``)."""
        s, p = _as_arrays(stacks, payouts)
        n = len(s)
        alive_mask = s > 0
        m = int(alive_mask.sum())
        if s[hero] <= 0:
            nb = n - m
            return float(p[m : m + nb].mean())
        pa = p[:m]
        others = np.flatnonzero(alive_mask)
        others = others[others != hero]
        inv_o = 1.0 / s[others]
        inv_h = 1.0 / s[hero]
        tot = 0.0
        count = 0
        for e in self._batches(n):
            th = e[:, hero] * inv_h
            to = e[:, others] * inv_o
            rank = (to < th[:, None]).sum(axis=1)  # 0 = 1st place
            tot += float(pa[rank].sum())
            count += len(th)
        return tot / count


def icm_equity(stacks, payouts, method: str = "auto", trials: int = DEFAULT_TRIALS,
               seed: int = DEFAULT_SEED, progress=None) -> MCResult:
    """Equity of every player with the best available engine.

    ``method`` is "auto", "exact" or "montecarlo".
    """
    s = np.asarray(stacks, dtype=float)
    alive = int((s > 0).sum())
    if method == "exact" or (method == "auto" and alive <= EXACT_MAX_PLAYERS):
        ev = icm_exact(s, payouts)
        return MCResult(ev, np.zeros(len(s)), 0)
    return MonteCarloICM(trials, seed).equity(s, payouts, progress)
