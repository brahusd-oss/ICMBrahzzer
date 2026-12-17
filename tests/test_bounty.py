import numpy as np
import pytest

from icmbrahzzer.core.tournament import Player, Tournament
from icmbrahzzer.solver import cards
from icmbrahzzer.solver.bounty import BountyUtility
from icmbrahzzer.solver.solve import PreflopSolver, SolveSettings
from icmbrahzzer.solver.tree import bust_winners, preset_settings, resolve


def test_bust_winners_covers_side_pots_and_splits():
    stacks, dead, live = [1000, 3000, 5000], [0, 0, 0], [1000, 3000, 3000]
    # player 0 (short) loses to 2, player 1 loses to 2: both busted? 1 has 0 left only if he bet everything
    g = [[2], [1], [0]]
    f = resolve(stacks, dead, live, g)
    assert bust_winners(stacks, dead, live, g, f) == {0: [2], 1: [2]}
    # short stack's chips go to whoever wins the main pot, even if the side pot goes elsewhere
    g = [[1], [2], [0]]
    f = resolve(stacks, dead, live, g)
    assert bust_winners(stacks, dead, live, g, f) == {0: [1]}            # 2 still has 2000 behind
    # a split of the main pot means nobody busts the short stack... unless both beat him
    g = [[1, 2], [0]]
    f = resolve(stacks, dead, live, g)
    assert bust_winners(stacks, dead, live, g, f) == {0: [1, 2]}
    g = [[0, 1], [2]]
    f = resolve(stacks, dead, live, g)
    assert bust_winners(stacks, dead, live, g, f) == {}


def test_bounty_money_is_conserved_when_everyone_left_is_at_the_table():
    pay = [60.0, 40.0]

    def icm(final):
        from icmbrahzzer.core.icm import icm_exact
        return icm_exact(np.asarray(final, float), pay)

    b = [3.0, 2.0, 1.0]
    for cash in (0.5, 1.0):
        u = BountyUtility(icm, b, sum(b), cash, 9000.0)
        for final, busts in (([3000, 3000, 3000], {}), ([6000, 3000, 0], {2: [0]}), ([4500, 4500, 0], {2: [0, 1]})):
            v = u(final, busts)
            assert v.sum() == pytest.approx(100.0 + sum(b))
        v = u([6000, 3000, 0], {2: [0]})
        assert v[2] == pytest.approx(0.0)                  # busted: nothing left
        assert v[0] - v[1] > 0


def solve(t, preset="Push / fold"):
    s = PreflopSolver(t, preset_settings(preset),
                      SolveSettings(iterations=800, min_iterations=800, threads=2, min_seconds=0, library=False))
    s.build()
    s.run()
    return s, s.results(samples=64)


def call_pct(s, r, path):
    nid = s.find_path(path)
    nd = s.tree.nodes[nid]
    i = [k for k, a in enumerate(nd.actions) if a != "Fold"][0]
    w = cards.COMBOS * r.reach[nid]
    return float((r.strategy[nid][i] * w).sum() / w.sum())


def table(ko, b=1.0):
    t = Tournament(entrants=100, payouts=[30, 20, 14, 10, 8, 6, 5, 4, 3], players_left=40, sb=500, bb=1000,
                   ante=125, ante_type="each", button=0,
                   table=[Player("BU", 30000, b), Player("SB", 25000, b), Player("BB", 20000, b)])
    t.starting_stack = 20000
    t.total_chips_override = 40 * 20000
    t.ko, t.field_bounty = ko, b
    return t


def test_pko_bounties_widen_calls_against_a_short_stack():
    t = table("none")
    t.table[0].stack = 6000            # short button
    s0, r0 = solve(t)
    t = table("pko", b=2.5)
    t.table[0].stack = 6000
    s1, r1 = solve(t)
    plain = call_pct(s0, r0, ["All-in", "Fold"])
    pko = call_pct(s1, r1, ["All-in", "Fold"])
    assert pko > plain + 0.15, (plain, pko)
    assert s1.pool == pytest.approx(100 + 40 * 2.5)
