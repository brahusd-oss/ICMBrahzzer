"""Comparison with HoldemResources' published heads-up push/fold equilibrium.

HRC publishes the equilibrium (chip EV, SB shoves or folds, BB calls or
folds) as charts giving, for every hand, the largest effective stack (in big
blinds, before blinds are posted) at which it shoves / calls.

* ``PUBLISHED``: values quoted on their chart page (no ante).
* Their full unsimplified data set (1-200bb in 0.05bb steps) is used instead
  when it is unpacked into ``data/hrc/`` (see ``load_dataset``).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..solver import cards
from .hu_reference import engine_hu_pushfold

DIR = Path(__file__).resolve().parent / "data" / "hrc"

# (hand, action, stack ranges where HRC plays it), no ante.  "53s push 12.9 - 3.8, 2.4" means it
# shoves from 3.8 up to 12.9bb and again at 2.4bb and below.
PUBLISHED = [
    ("T3s", "push", [(0.0, 7.7)]),
    ("Q2o", "call", [(0.0, 5.6)]),
    ("53s", "push", [(0.0, 2.4), (3.8, 12.9)]),
]


def edges(hand: str, action: str, lo: float, hi: float, step: float = 0.05) -> list[float]:
    """Stacks (bb) where the engine's play of ``hand`` flips between doing ``action`` and folding."""
    h = cards.INDEX[hand]
    out, prev = [], None
    for S in np.arange(lo, hi + 1e-9, step):
        push, call, _ = engine_hu_pushfold(float(S), iterations=800)
        f = (push if action == "push" else call)[h]
        on = f > 0.5
        if prev is not None and on != prev:
            out.append(round(float(S) - step / 2, 3))
        prev = on
    return out


def published_report() -> list[dict]:
    rows = []
    for hand, action, ranges in PUBLISHED:
        hrc_edges = sorted({x for r in ranges for x in r if x > 0})
        found = []
        for e in hrc_edges:
            got = edges(hand, action, max(1.0, e - 0.75), e + 0.75)
            found.append(min(got, key=lambda x: abs(x - e)) if got else None)
        rows.append({"hand": hand, "action": action, "hrc": hrc_edges, "engine": found})
    return rows


def load_dataset() -> dict | None:
    """HRC's full data set, if present: {stack: (push[169], call[169])}.  Filled in once the file
    format is known (the zip from holdemresources.net/hrdata/holdemresources_hu_equilibrium.zip)."""
    if not DIR.exists() or not any(DIR.iterdir()):
        return None
    from .hrc_dataset import read  # written for the actual file format
    return read(DIR)


def compare_report() -> dict:
    data = load_dataset()
    if data is None:
        rows = published_report()
        print("   vs HRC (thresholds quoted on their chart page; full data set not installed):")
        for r in rows:
            pairs = ", ".join(f"{h:g} → {e if e is not None else 'not found'}" for h, e in zip(r["hrc"], r["engine"]))
            print(f"     {r['hand']} {r['action']}: HRC → engine  {pairs}")
        return {"source": "published thresholds", "rows": rows}
    from .hrc_dataset import compare
    return compare(data)
