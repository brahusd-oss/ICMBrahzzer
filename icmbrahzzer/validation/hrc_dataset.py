"""HoldemResources' full heads-up push/fold equilibrium (data/hrc/hu_equilibrium.npz)
compared hand by hand with the engine."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..solver import cards
from .hu_reference import engine_hu_pushfold

DEFAULT_STACKS = [1.5, 2, 2.5, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 17.5, 20, 25, 30]


def read(directory: Path) -> dict:
    z = np.load(Path(directory) / "hu_equilibrium.npz")
    return {"stacks": z["stacks"].astype(float), "push": z["push"].astype(float) / 100,
            "call": z["call"].astype(float) / 100}


def at(data: dict, stack: float) -> tuple[np.ndarray, np.ndarray]:
    i = int(np.argmin(np.abs(data["stacks"] - stack)))
    return data["push"][i], data["call"][i]


def compare_stack(data: dict, stack: float, iterations: int = 1500) -> dict:
    hp, hc = at(data, stack)
    ep, ec, _ = engine_hu_pushfold(stack, iterations=iterations)
    w = cards.COMBOS / cards.COMBOS.sum()
    off_p = [cards.NAMES[h] for h in np.flatnonzero(np.abs(hp - ep) > 0.5)]
    off_c = [cards.NAMES[h] for h in np.flatnonzero(np.abs(hc - ec) > 0.5)]
    return {
        "stack": stack,
        "hrc_push": cards.range_pct(hp), "eng_push": cards.range_pct(ep),
        "hrc_call": cards.range_pct(hc), "eng_call": cards.range_pct(ec),
        "push_diff_pct": float((w * np.abs(hp - ep)).sum() * 100),
        "call_diff_pct": float((w * np.abs(hc - ec)).sum() * 100),
        "push_hands_off": off_p, "call_hands_off": off_c,
    }


def compare(data: dict, stacks=DEFAULT_STACKS) -> dict:
    print("   vs HoldemResources' full equilibrium data set (share of all hands played differently):")
    rows = []
    for S in stacks:
        r = compare_stack(data, S)
        rows.append(r)
        off = r["push_hands_off"] + [h + " (call)" for h in r["call_hands_off"]]
        print(f"     {S:>5}bb  push {r['eng_push']:6.2f}% (HRC {r['hrc_push']:6.2f}%)  call {r['eng_call']:6.2f}% "
              f"(HRC {r['hrc_call']:6.2f}%)  diff {r['push_diff_pct']:.2f}% / {r['call_diff_pct']:.2f}%"
              + (f"  hands: {', '.join(off)}" if off else ""))
    worst = max(max(r["push_diff_pct"], r["call_diff_pct"]) for r in rows)
    print(f"     worst: {worst:.2f}% of hands")
    return {"source": "HRC full data set", "rows": rows, "worst_diff_pct": worst}
