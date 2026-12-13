import numpy as np
import pytest

from icmbrahzzer.core.icm import icm_exact
from icmbrahzzer.core.tournament import Player, Tournament, example_final_table
from icmbrahzzer.solver import cards
from icmbrahzzer.solver import engine as E
from icmbrahzzer.solver.solve import PreflopSolver, SolveSettings
from icmbrahzzer.solver.table_icm import TableICM
from icmbrahzzer.solver.tree import Spot, Tree, preset_settings, resolve

RK = "23456789TJQKA"


def card(s):
    return RK.index(s[0]) * 4 + "cdhs".index(s[1])


def hv(text):
    return E.evaluate_hand([card(x) for x in text.split()])


def test_evaluator_order():
    ladder = ["As Ks Qs Js Ts 2c 3d", "Ah Ad Ac As Kd 2c 3c", "Kh Kd Kc Qs Qd 2c 3c", "2h 4h 6h 8h Th Ac Ad",
              "5c 6d 7h 8s 9c Ac Ad", "Ac 2d 3h 4s 5c Kc Kd", "Qc Qd Qh 2s 5c 9c Td", "Jc Jd 9h 9s 5c 2c 3d",
              "Ac Ad 9h 8s 5c 2c 3d", "Ac Kd 9h 8s 5c 2c 3d"]
    vals = [hv(x) for x in ladder]
    assert vals == sorted(vals, reverse=True)
    assert hv("Jc Jd 9h 9s 5c 5d Ad") > hv("Jc Jd 9h 9s 5c 5d Kd")  # best kicker with three pairs
    assert hv("Ac 2d 3h 4s 5c Kc Kd") < hv("2c 3d 4h 5s 6c Kd Kh")  # wheel < six-high straight


def test_equity_table():
    win, tie = E.equity_tables()
    eq = win + tie / 2
    I = cards.INDEX
    assert eq[I["AA"], I["KK"]] == pytest.approx(0.82, abs=0.005)
    assert eq[I["AKs"], I["QQ"]] == pytest.approx(0.46, abs=0.006)
    assert np.allclose(eq + eq.T, 1, atol=1e-5)
    from icmbrahzzer.solver.solve import hand_ranking
    r = hand_ranking()
    assert r[I["AA"]] == pytest.approx(0.852, abs=0.003)
    assert r[I["72o"]] == pytest.approx(0.346, abs=0.004)


def test_card_removal_mass_matches_matrix():
    cnt = E.compat_matrix()
    assert cnt[cards.INDEX["AA"], cards.INDEX["AA"]] == pytest.approx(1.0)
    assert cnt[cards.INDEX["AKs"], cards.INDEX["AKo"]] == pytest.approx(6.0)
    assert cnt.sum(axis=1) == pytest.approx(np.full(169, 1225.0))


def test_range_text_roundtrip():
    f = cards.parse_range("22+, A2s+, KTo+, QJs:50%")
    assert f[cards.INDEX["22"]] == 1 and f[cards.INDEX["A5s"]] == 1 and f[cards.INDEX["KJo"]] == 1
    assert f[cards.INDEX["QJs"]] == pytest.approx(0.5)
    assert f[cards.INDEX["K9o"]] == 0
    back = cards.parse_range(cards.range_text(f))
    assert np.allclose(back, f, atol=0.01)


def test_side_pots_and_antes():
    # A all-in 100, B and C call; C covers B who had 300; B best, then A, then C
    stacks = [100, 300, 500]
    live = [100, 300, 300]
    dead = [0, 0, 30]
    final = resolve(stacks, dead, live, [[1], [0], [2]])
    assert sum(final) == pytest.approx(sum(stacks))
    assert final[1] == pytest.approx(330 + 400)  # main pot 3 x 100 + 30 ante, side pot 2 x 200
    assert final[2] == pytest.approx(500 - 300 - 30)
    assert final[0] == 0
    # split pot
    final = resolve([100, 100], [0, 10], [100, 90], [[0, 1]])
    assert final == pytest.approx([105, 95])  # 10 uncalled returned, 190 chopped


def test_table_icm_matches_exact():
    s = [50, 30, 20, 10, 5]
    pay = [50, 30, 20]
    t = TableICM(s, pay, 3)
    assert t([50, 30, 20]) == pytest.approx(icm_exact(s, pay)[:3])
    assert t([80, 0, 20]) == pytest.approx(icm_exact([80, 0, 20, 10, 5], pay)[:3])


def _spot(t, settings):
    return Tree(Spot([p.name for p in t.table], t.positions(), [p.stack for p in t.table], t.sb, t.bb, t.ante), settings)


def _walk(tr, labels):
    nid = 0
    for a in labels:
        nd = tr.nodes[nid]
        nid = nd.children[nd.actions.index(a)]
    return tr.nodes[nid]


def test_tree_has_every_action():
    t = example_final_table()  # 9-handed, BB ante
    tr = _spot(t, preset_settings("Deep (open, 3-bet, 4-bet)"))
    assert _walk(tr, []).actions == ["Fold", "Raise 2.2", "All-in"]
    sb = _walk(tr, ["Fold"] * 7)
    assert sb.actions == ["Fold", "Limp", "Raise 3", "All-in"]
    assert _walk(tr, ["Fold"] * 7 + ["Limp"]).actions == ["Check", "Raise 4.5", "All-in"]  # iso 3.5bb + 1 per limper
    assert _walk(tr, ["Fold"] * 7 + ["Limp", "Raise 4.5"]).actions == ["Fold", "Call", "All-in"]  # limp-call / limp-shove
    bb = _walk(tr, ["Fold"] * 6 + ["Raise 2.2", "Call"])
    assert "Raise 10.45" in bb.actions  # 3-bet OOP 3.75x + 1x per caller
    utg = _walk(tr, ["Raise 2.2"] + ["Fold"] * 4 + ["Raise 6.6", "Fold", "Fold", "Fold"])
    assert "Raise 14.52" in utg.actions  # 4-bet 2.2x
    # every terminal conserves chips
    total = sum(p.stack for p in t.table)
    for term in tr.terms:
        for out in term.outcomes:
            assert sum(out) == pytest.approx(total)


def test_incomplete_allin_does_not_reopen():
    t = Tournament(entrants=3, players_left=3, payouts=[50, 30, 20], sb=50, bb=100, ante=0, button=0,
                   table=[Player("BU", 5000), Player("SB", 5000), Player("BB", 260)])
    st = preset_settings("Min-raise / shove")
    tr = _spot(t, st)
    # BU min-raises to 200, SB folds, BB shoves 260 (raise of 60 < 100): BU may only call or fold
    nd = _walk(tr, ["Raise 2", "Fold", "All-in"])
    assert nd.actions == ["Fold", "Call"]


def _hu(bb_eff):
    t = Tournament(entrants=2, players_left=2, payouts=[100, 0], sb=50, bb=100, ante=0, button=0,
                   table=[Player("A", bb_eff * 100), Player("B", bb_eff * 100)])
    st = preset_settings("Push / fold")
    st.model = "chipev"
    s = PreflopSolver(t, st, SolveSettings(iterations=600, target_pct=0.001))
    s.build()
    r = s.run()
    root = s.tree.nodes[0]
    ia = root.actions.index("All-in")
    cn = s.tree.nodes[root.children[ia]]
    return s, r, cards.range_pct(r.strategy[0][ia]), cards.range_pct(r.strategy[cn.id][1])


def test_heads_up_push_fold_nash():
    # Published heads-up push/fold Nash (no ante): 10bb push ~58%, call ~37%
    s, r, push, call = _hu(10)
    assert push == pytest.approx(58, abs=1.5)
    assert call == pytest.approx(37, abs=1.5)
    assert s.distance_pct(r) < 0.01
    _, _, push20, call20 = _hu(20)
    assert push20 == pytest.approx(40, abs=1.5)
    assert call20 == pytest.approx(22, abs=1.5)


def _three_handed():
    t = Tournament(entrants=3, players_left=3, payouts=[50, 30, 20], sb=50, bb=100, ante=100, button=0,
                   table=[Player(f"P{i}", 1200) for i in range(3)])
    s = PreflopSolver(t, preset_settings("Push / fold"), SolveSettings(iterations=300, target_pct=0.002, threads=2))
    s.build()
    return t, s


def test_icm_three_handed_and_locks():
    t, s = _three_handed()
    r = s.run()
    assert r.root_ev.sum() == pytest.approx(t.remaining_pool, rel=0.003)
    assert s.distance_pct(r) < 0.05
    root = s.tree.nodes[0]
    ia = root.actions.index("All-in")
    call_node = root.children[ia]
    bu = cards.range_pct(r.strategy[0][ia])
    sb_call = cards.range_pct(r.strategy[call_node][1], r.reach[call_node])
    assert 20 < bu < 50
    # lock the button to shove 70%: the small blind must call wider
    s.lock_top_percent(0, ia, 70)
    s.reset()
    r2 = s.run()
    assert cards.range_pct(r2.strategy[0][ia]) == pytest.approx(70, abs=0.5)
    assert cards.range_pct(r2.strategy[call_node][1], r2.reach[call_node]) > sb_call + 2
    # export / import locks by action path
    saved = s.export_locks()
    s.clear_all_locks()
    assert s.import_locks(saved) == 1


def test_tighter_lock_and_ev_loss():
    t, s = _three_handed()
    r = s.run()
    root = s.tree.nodes[0]
    ia = root.actions.index("All-in")
    node = root.children[ia]
    before = cards.range_pct(r.strategy[node][1], r.reach[node])
    s.lock_relative(node, 1, -50)
    strat = s.locks[node][0]
    after = cards.range_pct(strat[1], r.reach[node])
    assert after == pytest.approx(before / 2, rel=0.02)
    # EVs: AA should prefer shoving, 72o folding at the root
    ev = r.ev[0]
    assert ev[ia, cards.INDEX["AA"]] > ev[0, cards.INDEX["AA"]]
    assert ev[0, cards.INDEX["72o"]] > ev[ia, cards.INDEX["72o"]]


def test_every_player_antes():
    t = example_final_table()
    t.ante_type = "each"
    t.ante = t.bb / 8
    st = preset_settings("Standard (open, 3-bet, shove)")
    st.ante_type = "each"
    tr = _spot(t, st)
    assert tr.nodes[0].pot == pytest.approx(t.sb + t.bb + 9 * t.ante)
    total = sum(p.stack for p in t.table)
    for term in tr.terms:
        for out in term.outcomes:
            assert sum(out) == pytest.approx(total)
    # everyone folds to the big blind: BB wins both blinds and all 9 antes
    nd = _walk(tr, ["Fold"] * 8)
    term = tr.terms[nd.terminal]
    bb_seat = t.positions().index("BB")
    assert term.outcomes[0][bb_seat] == pytest.approx(t.table[bb_seat].stack + t.sb + 8 * t.ante)


def test_ante_type_comes_from_the_tournament():
    t = Tournament(entrants=3, players_left=3, payouts=[50, 30, 20], sb=50, bb=100, ante=12.5, ante_type="each",
                   button=0, table=[Player(f"P{i}", 1500) for i in range(3)])
    s = PreflopSolver(t, preset_settings("Push / fold"), SolveSettings(iterations=50, threads=1))
    tr = s.build()
    assert s.settings.ante_type == "each"
    assert tr.nodes[0].pot == pytest.approx(150 + 3 * 12.5)


def test_library_exact_repeat_loads_instantly(tmp_path):
    import copy

    from icmbrahzzer.solver.library import Library
    t, s = _three_handed()
    r = s.run()
    lib = Library(tmp_path)
    lib.save(s, r)
    assert lib.stats()[0] == 1
    # the same spot again: found and loaded with the same strategies
    s2 = PreflopSolver(copy.deepcopy(t), preset_settings("Push / fold"), SolveSettings(threads=2))
    s2.build()
    e = lib.find(s2)
    assert e is not None and lib.load_into(s2, e) == pytest.approx(1.0)
    r2 = s2.results()
    for a, b in zip(r.strategy, r2.strategy):
        if a is not None:
            assert np.abs(a - b).max() < 1e-3
    # a different stack is a different spot
    t3 = copy.deepcopy(t)
    t3.table[0].stack += 100
    s3 = PreflopSolver(t3, preset_settings("Push / fold"), SolveSettings(threads=2))
    s3.build()
    assert lib.find(s3) is None
    lib.clear()
    assert lib.stats()[0] == 0


def test_adaptive_stop_waits_until_the_strategy_settles():
    from icmbrahzzer.solver.solve import ACCURACY
    t, s = _three_handed()
    s.solve_settings = SolveSettings(**{**ACCURACY["Normal"], "min_seconds": 0, "threads": 2})
    s.run()
    assert s.iterations < ACCURACY["Normal"]["iterations"]   # stopped early ...
    mean, worst = s.last_stability                            # ... because nothing was moving
    assert mean <= ACCURACY["Normal"]["stable_mean"] and worst <= ACCURACY["Normal"]["stable_worst"]
