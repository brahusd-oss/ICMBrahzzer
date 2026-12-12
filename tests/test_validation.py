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
    g = golden.load(name)
    if g is None:
        pytest.skip("golden file not generated")
    spec = golden.spots()[name]
    s, r, _ = golden.solve_spot(spec, SolveSettings(iterations=800, target_pct=0.005, samples=48, eval_samples=800))
    d = golden.compare(g, golden.snapshot(s, r))
    assert d["nodes_matched"] == d["nodes_golden"]
    assert d["worst_range_diff_pts"] < 2.0, d
    assert d["avg_strategy_diff_pct"] < 2.0, d
    assert d["max_ev_diff_pct_pool"] < 0.1, d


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
