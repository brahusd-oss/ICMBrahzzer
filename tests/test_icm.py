import numpy as np
import pytest

from icmbrahzzer.core.analysis import analyze
from icmbrahzzer.core.icm import MonteCarloICM, finish_probabilities, icm_equity, icm_exact
from icmbrahzzer.core.payouts import format_payouts, generate_payouts, parse_payouts
from icmbrahzzer.core.pressure import pressure_matrices
from icmbrahzzer.core.tournament import (
    PRESETS, Player, Tournament, example_final_table, generate_field, preset_players_left, seat_positions,
)


def test_known_three_player_values():
    # classic textbook example: stacks 50/30/20, payouts 50/30/20
    ev = icm_exact([50, 30, 20], [50, 30, 20])
    assert ev == pytest.approx([38.392857, 32.75, 28.857143], abs=1e-5)


def test_heads_up_closed_form():
    ev = icm_exact([60, 40], [70, 30])
    assert ev == pytest.approx([30 + 40 * 0.6, 30 + 40 * 0.4])


def test_equal_stacks_split_evenly_and_sum_matches():
    pays = [40, 25, 15, 10, 6, 4]
    ev = icm_exact([100] * 6, pays)
    assert ev == pytest.approx([sum(pays) / 6] * 6)
    s = np.random.default_rng(3).uniform(5, 100, 9)
    assert icm_exact(s, [30, 20, 13, 10, 8, 6, 5, 4, 4]).sum() == pytest.approx(100)


def test_more_chips_more_equity_but_less_than_chip_ev():
    ev = icm_exact([500, 300, 200, 100], [50, 30, 20])
    assert np.all(np.diff(ev) < 0)
    assert ev[0] < 500 / 1100 * 100  # big stack is worth less than its chip share


def test_finish_probabilities_rows_and_cols_sum_to_one():
    p = finish_probabilities([5, 4, 3, 2, 1])
    assert p.sum(axis=1) == pytest.approx(np.ones(5))
    assert p.sum(axis=0) == pytest.approx(np.ones(5))
    assert p[0, 0] == pytest.approx(5 / 15)


def test_busted_player_gets_last_place():
    ev = icm_exact([10, 0, 20], [50, 30, 20])
    assert ev[1] == pytest.approx(20)
    assert ev.sum() == pytest.approx(100)


def test_monte_carlo_matches_exact():
    s = np.random.default_rng(1).integers(10, 100, 9)
    p = [30, 20, 13, 10, 8, 6, 5, 4, 4]
    exact = icm_exact(s, p)
    mc = MonteCarloICM(trials=300_000).equity(s, p)
    assert np.all(np.abs(mc.ev - exact) < 5 * mc.stderr + 1e-9)
    hero = MonteCarloICM(trials=300_000).hero_equity(s, p, 2)
    assert hero == pytest.approx(exact[2], abs=0.1)


def test_monte_carlo_is_reproducible():
    s, p = [5, 4, 3, 2, 1] * 10, list(range(20, 0, -1))
    a = MonteCarloICM(20_000, seed=7).equity(s, p).ev
    b = MonteCarloICM(20_000, seed=7).equity(s, p).ev
    assert np.array_equal(a, b)


def test_auto_picks_engine():
    assert icm_equity([1, 2, 3], [3, 2, 1]).trials == 0
    assert icm_equity(list(range(1, 30)), [10, 5], trials=10_000).trials == 10_000


def test_bubble_factors():
    # chip EV (winner takes all) -> every bubble factor is exactly 1
    bf, rp = pressure_matrices([30, 20, 10], [60])
    off = ~np.eye(3, dtype=bool)
    assert bf[off] == pytest.approx(np.ones(6))
    assert rp[off] == pytest.approx(np.zeros(6), abs=1e-12)
    # on the bubble (3 left, 2 paid) bubble factors are well above 1
    bf, _ = pressure_matrices([30, 20, 10], [60, 40])
    assert np.all(bf[off] > 1.0)


def test_payout_parsing():
    assert parse_payouts("1: 25,000\n2 14500\n3-5: 10%", 100_000) == [25000, 14500, 10000, 10000, 10000]
    assert parse_payouts("25000, 14500, 9000") == [25000, 14500, 9000]
    assert parse_payouts("1st $1.234,50\n2nd 900") == [1234.5, 900]
    assert parse_payouts("1. 30\n2. 21") == [30, 21]
    assert parse_payouts("1) 30\n2) 21") == [30, 21]
    assert parse_payouts("30, 21") == [30, 21]
    assert parse_payouts("30 21") == [30, 21]
    assert parse_payouts("1.30\n2.21") == [1.30, 2.21]
    pays = generate_payouts(500, 50_000, 15, 20, min_cash=180)
    assert parse_payouts(format_payouts(pays)) == pytest.approx(pays)


def test_payout_generator():
    pays = generate_payouts(1000, 100_000, 15, 18, min_cash=180)
    assert len(pays) == 150
    assert sum(pays) == pytest.approx(100_000, abs=0.01)
    assert pays[0] == pytest.approx(18_000, rel=0.01)
    assert pays[-1] == pytest.approx(180, rel=0.05)
    assert all(a >= b for a, b in zip(pays, pays[1:]))


def test_generated_field():
    st = generate_field(200, 2_000_000)
    assert len(st) == 200 and st.sum() == pytest.approx(2_000_000)
    assert st.min() > 0 and st.max() > 2 * st.mean()  # right-skewed


def test_positions():
    assert seat_positions(6, 0) == ["BU", "SB", "BB", "UTG", "HJ", "CO"]
    assert seat_positions(2, 1) == ["BB", "SB"]
    assert sorted(seat_positions(9, 4)) == sorted(["UTG", "UTG1", "UTG2", "LJ", "HJ", "CO", "BU", "SB", "BB"])


def test_presets_and_big_field_analysis():
    t = example_final_table()
    for name in PRESETS:
        assert 2 <= preset_players_left(t, name) <= t.total_entries
    assert preset_players_left(t, "Bubble") == 151
    t.table = [Player(f"P{i}", s) for i, s in enumerate([210e3, 95e3, 150e3, 40e3, 320e3, 120e3])]
    t.players_left = 40
    a = analyze(t, trials=20_000, pressure=False)
    assert a.method == "montecarlo" and len(a.ev) == 6
    assert np.all(a.ev > 0)


def test_spot_round_trip():
    t = example_final_table()
    t2 = Tournament.from_json(t.to_json())
    assert t2.to_json() == t.to_json()
    a = analyze(t2)
    assert a.ev.sum() == pytest.approx(t.remaining_pool)
