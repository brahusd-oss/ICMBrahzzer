"""Accuracy and speed report for the solver.

    python -m icmbrahzzer.validation              # everything
    python -m icmbrahzzer.validation --quick      # skip the big multiway spots
    python -m icmbrahzzer.validation --json report.json
    python -m icmbrahzzer.validation --update-golden [names...]

Sections:
  1. Equity table vs exact enumeration (every board).
  2. Heads-up push/fold: the engine vs an independent numpy solver, and vs
     HoldemResources' published equilibrium (their full data set when it is
     in icmbrahzzer/validation/data/hrc/, otherwise the thresholds quoted on
     their chart page).
  3. Golden multiway spots: time, iterations, Nash distance and how far the
     solution moved from the stored high-precision solve.
"""

from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np

from ..solver import cards, engine as E
from ..solver.solve import SolveSettings
from . import golden, hrc
from .hu_reference import engine_hu_pushfold, solve_hu_pushfold


def equity_section() -> dict:
    data = json.loads((golden.DATA.parent / "exact_equity.json").read_text())
    win, tie = E.equity_tables()
    rows = []
    for m in data["matchups"]:
        i, j = cards.INDEX[m["hero"]], cards.INDEX[m["villain"]]
        ex = m["win"] + m["tie"] / 2
        tab = float(win[i, j] + tie[i, j] / 2)
        rows.append((m["hero"], m["villain"], ex, tab))
    worst = max(abs(r[3] - r[2]) for r in rows)
    print(f"1. Equity table vs exact enumeration ({len(rows)} matchups)")
    print(f"   worst difference {worst * 100:.4f} equity points")
    return {"matchups": len(rows), "worst_pts": worst * 100}


def hu_section(stacks=(2, 3, 5, 8, 10, 13, 15, 20)) -> dict:
    print("2. Heads-up push/fold (chip EV, no ante)")
    out = {"engine_vs_reference": [], "hrc": None}
    for S in stacks:
        rp, rc, _ = solve_hu_pushfold(S)
        t0 = time.perf_counter()
        ep, ec, _ = engine_hu_pushfold(S)
        dt = time.perf_counter() - t0
        row = {"stack": S, "ref_push": cards.range_pct(rp), "eng_push": cards.range_pct(ep),
               "ref_call": cards.range_pct(rc), "eng_call": cards.range_pct(ec),
               "hands_off": int(((np.abs(rp - ep) > 0.5) | (np.abs(rc - ec) > 0.5)).sum()), "seconds": dt}
        out["engine_vs_reference"].append(row)
        print(f"   {S:>4}bb  push {row['eng_push']:6.2f}% (ref {row['ref_push']:6.2f}%)  call {row['eng_call']:6.2f}% "
              f"(ref {row['ref_call']:6.2f}%)  hands that differ: {row['hands_off']}  {dt:.2f}s")
    out["hrc"] = hrc.compare_report()
    return out


def golden_section(quick: bool, solve: SolveSettings) -> dict:
    print("3. Golden multiway spots (regression vs stored high-precision solves)")
    out = {}
    for name, spec in golden.spots().items():
        if quick and not spec["quick"]:
            continue
        g = golden.load(name)
        s, r, dt = golden.solve_spot(spec, solve)
        snap = golden.snapshot(s, r)
        row = {"seconds": round(dt, 2), "iterations": r.iterations, "nodes": len(s.tree.nodes),
               "nash_distance_pct": snap["nash_distance_pct"]}
        if g:
            row.update(golden.compare(g, snap))
        out[name] = row
        extra = (f"\n      {row['nodes_matched']} nodes compared · EV cost of differences: worst "
                 f"{row['worst_ev_gap_pct_pool']:.3f}% pool, mean {row['mean_ev_gap_pct_pool']:.4f}% · range diff "
                 f"≤ {row['worst_range_diff_pts']:.1f} pts, avg {row['avg_strategy_diff_pct']:.2f}%") if g else \
            "  (no golden file yet)"
        print(f"   {name:<22} {row['nodes']:>7,} nodes  {r.iterations:>5} its  {dt:7.1f}s  "
              f"Nash dist {row['nash_distance_pct']:.4f}%{extra}")
    return out


def update_golden(names):
    for name, spec in golden.spots().items():
        if names and name not in names:
            continue
        print(f"solving {name} at golden precision...", flush=True)
        solve = spec.get("golden", golden.GOLDEN_SOLVE)
        s, r, dt = golden.solve_spot(spec, solve)
        golden.save(name, spec, golden.snapshot(s, r), dt, solve)
        print(f"   {r.iterations} iterations, {dt:.0f}s, Nash distance {s.distance_pct(r):.4f}%")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m icmbrahzzer.validation")
    ap.add_argument("--quick", action="store_true", help="skip the big multiway spots")
    ap.add_argument("--json", help="write the report to this file")
    ap.add_argument("--update-golden", nargs="*", metavar="NAME", help="re-solve and store golden spots")
    ap.add_argument("--accuracy", default="Normal", choices=["Fast", "Normal", "Precise"])
    a = ap.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):  # Windows consoles default to a code page without ≤ or →
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    if a.update_golden is not None:
        update_golden(a.update_golden)
        return 0
    from ..solver.solve import ACCURACY
    solve = SolveSettings(**ACCURACY[a.accuracy])
    t0 = time.perf_counter()
    report = {"version": __import__("icmbrahzzer").__version__, "accuracy": a.accuracy}
    report["equity"] = equity_section()
    report["heads_up"] = hu_section()
    report["golden"] = golden_section(a.quick, solve)
    report["seconds"] = round(time.perf_counter() - t0, 1)
    print(f"done in {report['seconds']}s")
    if a.json:
        with open(a.json, "w") as f:
            json.dump(report, f, indent=1, default=float)
    return 0


if __name__ == "__main__":
    sys.exit(main())
