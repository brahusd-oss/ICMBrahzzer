"""Reference checks: exact equities, an independent heads-up solver, HRC's
published thresholds and golden multiway solves."""

import json

import numpy as np
import pytest

from icmbrahzzer.solver import cards
from icmbrahzzer.solver import engine as E
from icmbrahzzer.solver.solve import SolveSettings
from icmbrahzzer.validation import golden
from icmbrahzzer.validation.exact_equity import exact_class_equity
from icmbrahzzer.validation.hu_reference import engine_hu_pushfold, solve_hu_pushfold


def test_exact_enumeration_known_value():
    w, t = exact_class_equity("AA", "KK")
    assert w + t / 2 == pytest.approx(0.81946, abs=2e-5)


def test_equity_table_matches_exact_enumeration():
    data = json.loads((golden.DATA.parent / "exact_equity.json").read_text())
    win, tie = E.equity_tables()
    for m in data["matchups"]:
        i, j = cards.INDEX[m["hero"]], cards.INDEX[m["villain"]]
        assert win[i, j] + tie[i, j] / 2 == pytest.approx(m["win"] + m["tie"] / 2, abs=1e-5), m


@pytest.mark.parametrize("stack", [2.5, 7, 12, 20])
def test_engine_matches_independent_heads_up_solver(stack):
    rp, rc, _ = solve_hu_pushfold(stack, iters=3000)
    ep, ec, _ = engine_hu_pushfold(stack)
    assert cards.range_pct(ep) == pytest.approx(cards.range_pct(rp), abs=0.3)
    assert cards.range_pct(ec) == pytest.approx(cards.range_pct(rc), abs=0.3)
    # no hand played differently (beyond mixing at its threshold)
    assert ((np.abs(rp - ep) > 0.6) | (np.abs(rc - ec) > 0.6)).sum() == 0


@pytest.mark.parametrize("stack", [6, 12])
def test_engine_matches_independent_solver_with_antes(stack):
    rp, rc, _ = solve_hu_pushfold(stack, ante=0.125, iters=3000)   # 1/8 bb from each player
    ep, ec, _ = engine_hu_pushfold(stack, ante=0.125)
    assert cards.range_pct(ep) == pytest.approx(cards.range_pct(rp), abs=0.3)
    assert cards.range_pct(ec) == pytest.approx(cards.range_pct(rc), abs=0.3)
    assert cards.range_pct(ep) > cards.range_pct(solve_hu_pushfold(stack, iters=3000)[0])  # antes: wider shoves


@pytest.mark.parametrize("hand, action, stack, plays", [
    ("T3s", "push", 7.4, True), ("T3s", "push", 8.0, False),    # HRC: shove up to 7.7bb
    ("Q2o", "call", 5.3, True), ("Q2o", "call", 5.9, False),    # HRC: call up to 5.6bb
    ("53s", "push", 2.1, True), ("53s", "push", 3.1, False),    # HRC: 53s shoves <= 2.4, folds 2.4-3.8,
    ("53s", "push", 4.4, True),                                 # shoves 3.8-12.9
])
def test_hrc_published_thresholds(hand, action, stack, plays):
    push, call, _ = engine_hu_pushfold(stack, iterations=1500)
    f = (push if action == "push" else call)[cards.INDEX[hand]]
    assert (f > 0.5) == plays, f


@pytest.mark.parametrize("name", [n for n, s in golden.spots().items() if s["quick"]])
def test_golden_multiway_spots(name):
    """Normal accuracy vs the stored reference (unbiased Monte Carlo, every blocker exact)."""
    from icmbrahzzer.solver.solve import ACCURACY
    g = golden.load(name)
    if g is None:
        pytest.skip("golden file not generated")
    spec = golden.spots()[name]
    s, r, _ = golden.solve_spot(spec, SolveSettings(**ACCURACY["Normal"]))
    d = golden.compare(g, golden.snapshot(s, r))
    assert d["nodes_matched"] >= 0.9 * d["nodes_golden"]
    assert d["worst_ev_gap_pct_pool"] < 0.06, d
    assert d["mean_ev_gap_pct_pool"] < 0.01, d
    assert d["max_ev_diff_pct_pool"] < 0.05, d


def test_exact_multiway_matches_monte_carlo():
    """One 3-way all-in pot: exact-over-ranges + card-removal correction vs plain Monte Carlo."""
    import ctypes as C

    from icmbrahzzer.solver.solve import PreflopSolver, hand_ranking
    from icmbrahzzer.solver.tree import preset_settings

    spec = golden.spots()["3max_icm_pushfold"]
    s = PreflopSolver(spec["t"], preset_settings("Push / fold"), SolveSettings(threads=1))
    s.build()
    t = next(i for i, tm in enumerate(s.tree.terms) if len(tm.active) == 3 and tm.kind == 1)
    order = np.argsort(-hand_ranking())
    reach = np.zeros((3, 169), np.float32)
    for i, pct in enumerate((40, 20, 15)):
        acc, tgt = 0.0, pct / 100 * 1326
        for h in order:
            if acc >= tgt:
                break
            take = min(cards.COMBOS[h], tgt - acc)
            reach[i, h] = take / cards.COMBOS[h]
            acc += take

    def run(mode, samples):
        out = np.zeros(3 * 169)
        s.lib.sv_debug_terminal(s.handle, t, E.ptr(reach, C.c_float), mode, samples, E.ptr(out, C.c_double))
        return out.reshape(3, 169)

    exact, mc, corr = run(0, 8192), run(1, 40000), run(2, 60000)
    for i in range(3):
        err = np.average(np.abs(exact[i] + corr[i] - mc[i]), weights=cards.COMBOS)
        assert err < 0.12, (i, err)   # $ per hand on a $100 pool; the Monte Carlo reference itself is noisy by ~0.06


@pytest.mark.parametrize("stack", [2.5, 5, 8, 12, 20])
def test_matches_hrc_full_dataset(stack):
    from icmbrahzzer.validation import hrc, hrc_dataset
    data = hrc.load_dataset()
    if data is None:
        pytest.skip("HRC data set not installed")
    r = hrc_dataset.compare_stack(data, stack)
    assert r["eng_push"] == pytest.approx(r["hrc_push"], abs=0.5)
    assert r["eng_call"] == pytest.approx(r["hrc_call"], abs=0.5)
    assert r["push_diff_pct"] < 1.0 and r["call_diff_pct"] < 1.0, r
