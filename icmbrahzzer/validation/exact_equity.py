"""Exact preflop all-in equities by enumerating every board.

Combo pairs are grouped by suit symmetry (24 suit permutations), so a class
matchup needs only a handful of full enumerations.
"""

from __future__ import annotations

import ctypes as C
import itertools

from ..solver import cards, engine as E

RANKS_LOW = "23456789TJQKA"


def _combos(h: int) -> list[tuple[int, int]]:
    hi, lo = cards.ranks_of(h)
    k = cards.kind(h)
    out = []
    for s1 in range(4):
        for s2 in range(4):
            a, b = hi * 4 + s1, lo * 4 + s2
            if k == 0 and s1 < s2 or k == 1 and s1 == s2 or k == 2 and s1 != s2:
                out.append((a, b))
    return out


def _canon(a, b, c, d) -> tuple:
    best = None
    for perm in itertools.permutations(range(4)):
        m = lambda x: (x >> 2) * 4 + perm[x & 3]  # noqa: E731
        h1 = tuple(sorted((m(a), m(b))))
        h2 = tuple(sorted((m(c), m(d))))
        key = h1 + h2
        if best is None or key < best:
            best = key
    return best


def exact_class_equity(h: str, v: str) -> tuple[float, float]:
    """(win, tie) for class ``h`` against class ``v``, exact over all combos and boards."""
    lib = E.load()
    hi, vi = cards.INDEX[h], cards.INDEX[v]
    groups: dict[tuple, int] = {}
    for a, b in _combos(hi):
        for c, d in _combos(vi):
            if len({a, b, c, d}) < 4:
                continue
            key = _canon(a, b, c, d)
            groups[key] = groups.get(key, 0) + 1
    tot = sum(groups.values())
    W = T = 0.0
    for (a, b, c, d), mult in groups.items():
        w, t, n = C.c_double(), C.c_double(), C.c_double()
        lib.eng_exact_pair(a, b, c, d, C.byref(w), C.byref(t), C.byref(n))
        W += w.value * mult
        T += t.value * mult
    return W / tot, T / tot


# A spread of matchups: pairs vs pairs, dominated hands, coin flips, suited vs offsuit
MATCHUPS = [
    ("AA", "KK"), ("AA", "72o"), ("KK", "AKs"), ("QQ", "AKo"), ("AKs", "QQ"), ("22", "AKo"), ("JTs", "AKo"),
    ("AKo", "AQo"), ("A5s", "KQo"), ("T9s", "88"), ("65s", "AA"), ("K2o", "Q3o"), ("A2o", "KTs"),
    ("76s", "A9o"), ("33", "22"), ("AJs", "AJo"), ("98o", "T7o"), ("QJs", "AKs"), ("55", "A5o"), ("K9s", "Q9s"),
]
