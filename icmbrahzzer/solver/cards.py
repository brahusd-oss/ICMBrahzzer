"""The 169 starting-hand classes, the 13x13 grid and range text."""

from __future__ import annotations

import numpy as np

RANKS = "AKQJT98765432"  # grid order: row/col 0 = ace
NCLS = 169


def class_name(h: int) -> str:
    r, c = divmod(h, 13)
    if r == c:
        return RANKS[r] * 2
    if r < c:
        return RANKS[r] + RANKS[c] + "s"
    return RANKS[c] + RANKS[r] + "o"


NAMES = [class_name(h) for h in range(NCLS)]
INDEX = {n: i for i, n in enumerate(NAMES)}


def kind(h: int) -> int:
    """0 pair, 1 suited, 2 offsuit."""
    r, c = divmod(h, 13)
    return 0 if r == c else (1 if r < c else 2)


COMBOS = np.array([6 if kind(h) == 0 else (4 if kind(h) == 1 else 12) for h in range(NCLS)], dtype=float)


def ranks_of(h: int) -> tuple[int, int]:
    """(high, low) ranks with 12 = ace ... 0 = deuce."""
    r, c = divmod(h, 13)
    a, b = 12 - r, 12 - c
    return (max(a, b), min(a, b))


def range_pct(freq: np.ndarray, reach: np.ndarray | None = None) -> float:
    """Share of all 1326 combos (weighted by reach if given) the frequencies cover, in %."""
    w = COMBOS if reach is None else COMBOS * reach
    tot = w.sum()
    return float((w * freq).sum() / tot * 100) if tot > 0 else 0.0


def range_text(freq: np.ndarray, min_freq: float = 0.005) -> str:
    """Range as text, e.g. ``AA, KK, AKs, AQo:55%`` (grid order)."""
    parts = []
    for h in range(NCLS):
        f = float(freq[h])
        if f < min_freq:
            continue
        parts.append(NAMES[h] if f > 0.995 else f"{NAMES[h]}:{f * 100:.0f}%")
    return ", ".join(parts)


def parse_range(text: str) -> np.ndarray:
    """Parse a range: ``AA, KK-TT, AKs, A5s+, KQo:50%, 22+``.  Returns frequencies."""
    out = np.zeros(NCLS)
    for raw in text.replace(";", ",").split(","):
        tok = raw.strip()
        if not tok:
            continue
        f = 1.0
        if ":" in tok:
            tok, fs = tok.split(":", 1)
            fs = fs.strip().rstrip("%")
            f = float(fs)
            f = f / 100 if f > 1 else f
        tok = tok.strip()
        for h in _expand(tok):
            out[h] = f
    return out


def _expand(tok: str) -> list[int]:
    tok = tok.replace("10", "T")
    up = tok.upper()
    if "-" in up:
        a, b = up.split("-", 1)
        ha, hb = _one(a), _one(b)
        ra, ca = divmod(ha, 13)
        rb, cb = divmod(hb, 13)
        if ra == ca and rb == cb:  # pairs range
            lo, hi = sorted((ra, rb))
            return [r * 13 + r for r in range(lo, hi + 1)]
        # same high card, kicker range
        k = kind(ha)
        if k == 1:
            lo, hi = sorted((ca, cb))
            return [ra * 13 + c for c in range(lo, hi + 1)]
        lo, hi = sorted((ra, rb))
        return [r * 13 + ca for r in range(lo, hi + 1)]
    plus = up.endswith("+")
    if plus:
        up = up[:-1]
    h = _one(up)
    if not plus:
        return [h]
    r, c = divmod(h, 13)
    if r == c:
        return [x * 13 + x for x in range(0, r + 1)]
    if r < c:  # suited: raise the kicker up to just below the high card
        return [r * 13 + x for x in range(r + 1, c + 1)]
    return [x * 13 + c for x in range(c + 1, r + 1)]


def _one(tok: str) -> int:
    tok = tok.strip()
    if len(tok) == 2 and tok[0] == tok[1]:
        return INDEX[tok]
    if len(tok) == 3:
        hi, lo, s = tok[0], tok[1], tok[2].lower()
        a, b = RANKS.index(hi), RANKS.index(lo)
        if a > b:
            hi, lo = lo, hi
        return INDEX[hi + lo + s]
    if len(tok) == 2:  # e.g. "AK" = both suited and offsuit -> caller handles; take suited
        return INDEX[tok[0] + tok[1] + "s"]
    raise ValueError(f"can't read hand {tok!r}")


# ---- equity realisation categories ------------------------------------------

ER_CATEGORIES = [
    "Pocket pairs",
    "Suited aces & broadways",
    "Suited connectors & gappers",
    "Other suited",
    "Offsuit aces & broadways",
    "Other offsuit",
]

# Defaults (in position, out of position).  They are rough, editable
# approximations of how much of its raw equity a hand realises postflop.
ER_DEFAULTS = {
    "Pocket pairs": (1.00, 0.85),
    "Suited aces & broadways": (1.05, 0.88),
    "Suited connectors & gappers": (1.02, 0.82),
    "Other suited": (0.95, 0.75),
    "Offsuit aces & broadways": (0.97, 0.78),
    "Other offsuit": (0.85, 0.62),
}


def er_category(h: int) -> str:
    hi, lo = ranks_of(h)
    k = kind(h)
    if k == 0:
        return "Pocket pairs"
    broad = hi == 12 or lo >= 8  # ace, or both cards ten or higher
    if k == 1:
        if broad:
            return "Suited aces & broadways"
        if hi - lo <= 3:
            return "Suited connectors & gappers"
        return "Other suited"
    return "Offsuit aces & broadways" if broad else "Other offsuit"


def er_vectors(factors: dict[str, tuple[float, float]] | None = None) -> tuple[np.ndarray, np.ndarray]:
    f = dict(ER_DEFAULTS)
    if factors:
        f.update(factors)
    ip = np.array([f[er_category(h)][0] for h in range(NCLS)], dtype=np.float32)
    oop = np.array([f[er_category(h)][1] for h in range(NCLS)], dtype=np.float32)
    return ip, oop
