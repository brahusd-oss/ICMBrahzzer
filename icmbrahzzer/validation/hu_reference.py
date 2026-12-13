"""Independent heads-up push/fold Nash solver (pure numpy, chip EV).

Shares nothing with the C engine except the equity table: the game is written
out by hand and solved by fictitious play, so it checks the engine's tree,
pot resolution, card removal and CFR code from the outside.

Game: both players have ``stack`` big blinds before posting; SB posts 0.5,
BB posts 1 (plus an optional ante per player, dead money).  SB shoves or
folds; BB calls or folds.
"""

from __future__ import annotations

import numpy as np

from ..solver import cards, engine as E


def _tables():
    win, tie = E.equity_tables()
    cnt = E.compat_matrix().astype(float)
    return win.astype(float), tie.astype(float), cnt


def solve_hu_pushfold(stack: float, ante: float = 0.0, iters: int = 4000):
    """Returns (push freq per class, call freq per class, SB push EV - fold EV per class)."""
    win, tie, cnt = _tables()
    lose = 1 - win - tie
    S = stack
    combos = cards.COMBOS
    # final stacks (in bb) for SB / BB in each outcome
    sb_fold, bb_fold_sb = S - 0.5 - ante, S + 1 + ante  # SB folds / SB shoves and BB folds
    bb_after_sb_fold = S + 0.5 + ante
    bb_fold = S - 1 - ante
    pot_win = 2 * S  # both all-in: winner has 2S
    tie_stack = S
    push = np.full(169, 0.5)
    call = np.full(169, 0.5)
    avg_push = np.zeros(169)
    avg_call = np.zeros(169)
    for t in range(1, iters + 1):
        # SB best response to the BB's current calling range
        m = cnt @ call  # compatible combos that call, per SB combo
        tot = cnt.sum(axis=1)
        p_call = m / tot
        eq_vs_call = ((cnt * (win * pot_win + tie * tie_stack)) @ call) / np.maximum(m, 1e-12)
        ev_push = (1 - p_call) * bb_fold_sb + p_call * eq_vs_call
        br_push = (ev_push > sb_fold).astype(float)
        # BB best response to the SB's current pushing range
        mp = cnt @ push
        eq_bb = ((cnt * (win * pot_win + tie * tie_stack)) @ push) / np.maximum(mp, 1e-12)
        br_call = (eq_bb > bb_fold).astype(float)
        push += (br_push - push) / (t + 1)
        call += (br_call - call) / (t + 1)
        if t > iters // 2:
            avg_push += push
            avg_call += call
    push = avg_push / (iters - iters // 2)
    call = avg_call / (iters - iters // 2)
    _ = (lose, combos, bb_after_sb_fold)
    m = cnt @ call
    p_call = m / cnt.sum(axis=1)
    eq_vs_call = ((cnt * (win * pot_win + tie * tie_stack)) @ call) / np.maximum(m, 1e-12)
    gain = (1 - p_call) * bb_fold_sb + p_call * eq_vs_call - sb_fold
    return push, call, gain


def engine_hu_pushfold(stack: float, ante: float = 0.0, iterations: int = 1500):
    """The same spot solved by the app's engine.  Returns (push freq, call freq, solver)."""
    from ..core.tournament import Player, Tournament
    from ..solver.solve import PreflopSolver, SolveSettings
    from ..solver.tree import preset_settings

    chips = 1000.0
    t = Tournament(entrants=2, players_left=2, payouts=[100, 0], sb=chips / 2, bb=chips, ante=ante * chips,
                   ante_type="each", button=0, table=[Player("SB", stack * chips), Player("BB", stack * chips)])
    st = preset_settings("Push / fold")
    st.model = "chipev"
    st.ante_type = "each"
    s = PreflopSolver(t, st, SolveSettings(iterations=iterations, target_pct=0.0005, threads=1))
    s.build()
    r = s.run()
    root = s.tree.nodes[0]
    ia = root.actions.index("All-in")
    node = s.tree.nodes[root.children[ia]]
    ic = next(i for i, a in enumerate(node.actions) if a.startswith("Call"))
    return r.strategy[0][ia].astype(float), r.strategy[node.id][ic].astype(float), s
