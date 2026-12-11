"""Fast ICM for the players at one table, used for every outcome of the tree.

* Up to ``EXACT_LIMIT`` players with chips left in the tournament: exact
  Malmuth-Harville (C implementation).
* Bigger fields: Monte Carlo with common random numbers.  The rest of the
  field is held fixed; for each trial only the fastest finishing "times" of
  the off-table players that can still matter (one per paid place) are kept,
  so every outcome costs ``trials x players-at-table x log(paid)``.
"""

from __future__ import annotations

import ctypes as C

import numpy as np

from . import engine as E

EXACT_LIMIT = 13


class TableICM:
    def __init__(self, field_stacks, payouts, n_table: int, trials: int = 12_000, seed: int = 7):
        s = np.asarray(field_stacks, dtype=float)
        self.k = n_table
        self.off = s[n_table:]
        self.off = self.off[self.off > 0]
        self.pay = np.asarray(payouts, dtype=float)
        self.n_total = n_table + len(self.off)
        pad = np.zeros(max(self.n_total, len(self.pay)))
        pad[: len(self.pay)] = self.pay
        self.pay_full = pad[: self.n_total]
        self.exact = self.n_total <= EXACT_LIMIT
        self.cache: dict[tuple, np.ndarray] = {}
        self.lib = E.load()
        if not self.exact:
            rng = np.random.default_rng(seed)
            paid = int(np.flatnonzero(self.pay_full > 0)[-1]) + 1 if np.any(self.pay_full > 0) else 0
            self.P = max(1, min(len(self.off), paid))
            self.trials = trials
            self.E = rng.standard_exponential((trials, n_table))
            top = np.empty((trials, self.P))
            inv = 1.0 / self.off
            for lo in range(0, trials, 1024):
                hi = min(trials, lo + 1024)
                t = rng.standard_exponential((hi - lo, len(self.off))) * inv
                if self.P < len(self.off):
                    t = np.partition(t, self.P - 1, axis=1)[:, : self.P]
                t.sort(axis=1)
                top[lo:hi] = t
            self.top = np.ascontiguousarray(top)
            self.pay_c = np.ascontiguousarray(self.pay_full)

    def __call__(self, table_stacks) -> np.ndarray:
        st = np.asarray(table_stacks, dtype=float)
        key = tuple(np.round(st, 4))
        hit = self.cache.get(key)
        if hit is not None:
            return hit
        out = np.zeros(self.k)
        alive = np.flatnonzero(st > 1e-9)
        busted = np.flatnonzero(st <= 1e-9)
        n_alive = len(alive) + len(self.off)
        if len(busted):
            out[busted] = self.pay_full[n_alive : n_alive + len(busted)].mean() if n_alive < self.n_total else 0.0
        if self.exact:
            all_st = np.concatenate([st[alive], self.off])
            ev = E.icm_exact_c(all_st, self.pay_full[:n_alive])
            out[alive] = ev[: len(alive)]
        else:
            sa = np.ascontiguousarray(st[alive])
            Ea = np.ascontiguousarray(self.E[:, alive])
            res = np.zeros(len(alive))
            self.lib.icm_table_mc(self.trials, len(alive), E.ptr(sa, C.c_double), E.ptr(Ea, C.c_double), self.P,
                                  E.ptr(self.top, C.c_double), len(self.pay_c), E.ptr(self.pay_c, C.c_double),
                                  E.ptr(res, C.c_double))
            out[alive] = res
        self.cache[key] = out
        return out
