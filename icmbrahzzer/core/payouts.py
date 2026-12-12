"""Payout structures: parsing pasted text and generating typical MTT payouts."""

from __future__ import annotations

import re

import numpy as np

_RANGE = re.compile(
    r"^\s*(?:#|place)?\s*(\d+)\s*(?:(?:-|–|to)\s*(\d+))?\s*(?:st|nd|rd|th)?\s*(?:[:=\t,)]|\.(?=\s)|\s)\s*\$?\s*([\d.,]+)\s*(%?)\s*$",
    re.IGNORECASE,
)


def _num(text: str) -> float:
    t = text.strip().replace(" ", "")
    # "1,234.50" -> 1234.50 ; "1.234,50" -> 1234.50 ; "1234,5" -> 1234.5
    if "," in t and "." in t:
        if t.rfind(",") > t.rfind("."):
            t = t.replace(".", "").replace(",", ".")
        else:
            t = t.replace(",", "")
    elif "," in t:
        head, _, tail = t.rpartition(",")
        t = t.replace(",", "") if len(tail) == 3 else head.replace(",", "") + "." + tail
    return float(t)


def parse_payouts(text: str, prize_pool: float | None = None) -> list[float]:
    """Parse a pasted payout list.

    Accepted forms (one entry per line, mixed freely):
        ``1: 25000`` / ``1st 25,000`` / ``2 $14,500`` / ``1. 25000`` / ``1) 25000``
        ``10-12: 1500``  (each of places 10, 11 and 12 pays 1500)
        ``1: 22.5%``     (percent of ``prize_pool``)
    or a plain list of amounts for 1st, 2nd, ... separated by new lines,
    commas, semicolons or tabs.
    """
    lines = [ln for ln in re.split(r"[\r\n]+", text) if ln.strip()]
    places: dict[int, float] = {}
    structured = bool(lines) and all(_RANGE.match(ln) for ln in lines)
    if structured:
        # "place amount" only when the places start at 1 and go up; otherwise
        # something like "30, 21" is a plain list of amounts
        starts = [int(_RANGE.match(ln).group(1)) for ln in lines]
        structured = starts[0] == 1 and all(b > a for a, b in zip(starts, starts[1:]))
    if structured:
        for ln in lines:
            m = _RANGE.match(ln)
            a = int(m.group(1))
            b = int(m.group(2) or a)
            val = _num(m.group(3))
            if m.group(4):
                if not prize_pool:
                    raise ValueError("percent payouts need a prize pool")
                val = prize_pool * val / 100.0
            if a < 1 or b < a:
                raise ValueError(f"bad place range in line: {ln!r}")
            for k in range(a, b + 1):
                places[k] = val
        n = max(places)
        return [places.get(k, 0.0) for k in range(1, n + 1)]
    tokens = [tok for tok in re.split(r"[\s;]+|,(?!\d{3}\b)", text) if tok.strip() and tok.strip() != "$"]
    out = []
    for tok in tokens:
        tok = tok.strip().lstrip("$")
        pct = tok.endswith("%")
        val = _num(tok.rstrip("%"))
        if pct:
            if not prize_pool:
                raise ValueError("percent payouts need a prize pool")
            val = prize_pool * val / 100.0
        out.append(val)
    return out


def format_payouts(payouts: list[float]) -> str:
    """Compact text form, grouping equal consecutive places (``10-12: 1500``)."""
    lines = []
    i = 0
    n = len(payouts)
    while i < n:
        j = i
        while j + 1 < n and abs(payouts[j + 1] - payouts[i]) < 1e-9:
            j += 1
        val = f"{payouts[i]:.2f}".rstrip("0").rstrip(".")
        lines.append(f"{i + 1}: {val}" if i == j else f"{i + 1}-{j + 1}: {val}")
        i = j + 1
    return "\n".join(lines)


def generate_payouts(entrants: int, prize_pool: float, paid_pct: float = 15.0,
                     first_share: float = 18.0, banded: bool = True,
                     min_cash: float | None = None) -> list[float]:
    """Typical MTT payout curve.

    Payout for place k follows ``c + A * (k**-alpha - P**-alpha)`` where P is
    the number of paid places and ``c`` the min cash, so the last paid place
    gets exactly ``min_cash``.  ``alpha`` is solved so that 1st place gets
    ``first_share`` percent of the pool.  Without ``min_cash`` this reduces to
    payouts proportional to ``1 / k**alpha``.  With ``banded`` the places from
    10th down are grouped into bands of equal payouts the way most sites do it
    (10-12, 13-15, 16-18, 19-27, ...).
    """
    paid = max(1, min(entrants, int(round(entrants * paid_pct / 100.0))))
    if paid == 1:
        return [float(prize_pool)]
    k = np.arange(1, paid + 1, dtype=float)
    target = min(max(first_share / 100.0, 1.0 / paid + 1e-6), 0.999)
    c = 0.0
    if min_cash and min_cash > 0:
        # keep min cash below the average payout and below the 1st place target
        c = min(float(min_cash), 0.9 * prize_pool / paid, 0.9 * target * prize_pool)

    def weights(alpha):
        if c == 0.0:
            return k ** -alpha
        base = k ** -alpha - paid ** -alpha
        a = (prize_pool - paid * c) / base.sum()
        return c + a * base

    def share(alpha):
        w = weights(alpha)
        return w[0] / w.sum()

    lo, hi = 1e-6, 20.0
    for _ in range(100):
        mid = (lo + hi) / 2
        if share(mid) < target:
            lo = mid
        else:
            hi = mid
    w = weights((lo + hi) / 2)
    if banded and paid > 9:
        w = w.copy()
        start = 9  # 0-based index of 10th place
        size = 3
        count = 0
        while start < paid:
            end = min(paid, start + size)
            w[start:end] = w[start:end].mean()
            start = end
            count += 1
            if count % 3 == 0:
                size *= 3 if size < 9 else 2
    pay = w / w.sum() * prize_pool
    # round to cents but keep the total exact
    pay = np.floor(pay * 100) / 100
    pay[0] += round(prize_pool - pay.sum(), 2)
    return [float(x) for x in pay]
