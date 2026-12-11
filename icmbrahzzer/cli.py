"""Bare-bones command line ICM calculator.

Examples
--------
    python -m icmbrahzzer.cli --stacks 50 30 20 --payouts 50 30 20
    python -m icmbrahzzer.cli --stacks 3.9m 1.1m 2.6m --payouts 18000 8600 5600 --bf
    python -m icmbrahzzer.cli --spot my_spot.icmb --bf
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from .core.analysis import analyze
from .core.tournament import Player, Tournament


def _num(tok: str) -> float:
    t = tok.lower().replace(",", "")
    mult = 1.0
    if t.endswith("k"):
        mult, t = 1e3, t[:-1]
    elif t.endswith("m"):
        mult, t = 1e6, t[:-1]
    return float(t) * mult


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="icmbrahzzer", description="ICM calculator for NLH tournaments")
    ap.add_argument("--stacks", nargs="+", help="chip stacks of the players at the table")
    ap.add_argument("--payouts", nargs="+", help="payouts for 1st, 2nd, ... (remaining places)")
    ap.add_argument("--left", type=int, help="players left in the tournament (default: table size)")
    ap.add_argument("--total-chips", help="total chips in play (needed when --left > table size)")
    ap.add_argument("--bb", default="1", help="big blind, to show stacks in bb")
    ap.add_argument("--spot", help="load an .icmb file saved by the app instead")
    ap.add_argument("--bf", action="store_true", help="print bubble factor and risk premium matrices")
    ap.add_argument("--trials", type=int, default=200_000, help="Monte Carlo trials for big fields")
    args = ap.parse_args(argv)

    if args.spot:
        t = Tournament.from_json(Path(args.spot).read_text(encoding="utf-8"))
    else:
        if not args.stacks or not args.payouts:
            ap.error("give --stacks and --payouts, or --spot")
        stacks = [_num(s) for s in args.stacks]
        t = Tournament(
            name="cli",
            entrants=max(len(stacks), args.left or 0),
            payouts=[_num(p) for p in args.payouts],
            players_left=args.left or len(stacks),
            sb=_num(args.bb) / 2,
            bb=_num(args.bb),
            ante=0,
            button=0,
            table=[Player(f"P{i + 1}", s) for i, s in enumerate(stacks)],
        )
        if args.total_chips:
            t.total_chips_override = _num(args.total_chips)
    try:
        a = analyze(t, trials=args.trials, pressure=args.bf)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    engine = "exact" if a.method == "exact" else f"Monte Carlo ({a.trials:,} trials)"
    print(f"ICM {engine} - {a.players_left} players left - ${a.remaining_pool:,.2f} to be paid\n")
    print(f"{'Pos':<5}{'Name':<12}{'Stack':>14}{'bb':>9}{'Chips%':>9}{'ICM $EV':>14}{'EQ%':>8}{'vs chipEV':>12}")
    for i in range(len(a.ev)):
        se = "" if a.method == "exact" else f" ±{a.ev_se[i]:.2f}"
        print(f"{a.positions[i]:<5}{a.names[i]:<12}{a.stacks[i]:>14,.0f}{a.stacks_bb[i]:>9.1f}"
              f"{a.chip_pct[i]:>8.2f}%{a.ev[i]:>14,.2f}{a.eq_pct[i]:>7.2f}%{a.ev[i] - a.chip_ev[i]:>+12,.2f}{se}")
    if args.bf and a.bf is not None:
        labels = [p or n for p, n in zip(a.positions, a.names)]
        for title, m, fmt in (("Bubble factors", a.bf, "{:>7.2f}"), ("Risk premium", a.rp * 100, "{:>6.1f}%")):
            print(f"\n{title} (row = hero, column = villain)")
            print("      " + "".join(f"{x:>7}" for x in labels))
            for i, lab in enumerate(labels):
                cells = "".join("      -" if i == j else fmt.format(m[i, j]) if np.isfinite(m[i, j]) else "    inf"
                                for j in range(len(labels)))
                print(f"{lab:<6}{cells}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
