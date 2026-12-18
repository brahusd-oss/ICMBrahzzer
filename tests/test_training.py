import pytest
import numpy as np

from icmbrahzzer.solver.solve import PreflopSolver, SolveSettings
from icmbrahzzer.solver.tree import preset_settings
from icmbrahzzer.training import dataset
from icmbrahzzer.training.generate import Generator
from icmbrahzzer.training.spots import DEFAULT_STAGES, SAT_STAGES, STAGES, random_spot, satellite_payouts


def test_random_spots_are_valid():
    rng = np.random.default_rng(0)
    kinds = set()
    for _ in range(200):
        t, preset, info = random_spot(rng)
        kinds.add(info["kind"])
        s = PreflopSolver(t, preset_settings(preset), SolveSettings())
        assert s.validate() == [], (info, s.validate())
        assert 3 <= len(t.table) <= 9 and t.players_left >= len(t.table)
    assert kinds == set(DEFAULT_STAGES)


def test_every_table_size_range_works():
    rng = np.random.default_rng(1)
    for lo in range(3, 10):
        for hi in range(lo, 10):
            for _ in range(30):
                t, preset, info = random_spot(rng, lo, hi)
                assert lo <= len(t.table) <= hi, (lo, hi, info)
                assert PreflopSolver(t, preset_settings(preset), SolveSettings()).validate() == []


def test_each_stage_is_what_it_says():
    rng = np.random.default_rng(2)
    for stage in STAGES:
        for _ in range(40):
            t, preset, info = random_spot(rng, 3, 9, [stage])
            n, left, paid, ft = len(t.table), t.players_left, info["paid"], info["table_max"]
            assert info["stage"] == stage and 3 <= n <= 9 and left >= n
            if stage == "bubble":
                assert paid < left <= paid + 3
            elif stage == "near_bubble":
                assert left > paid + 3
            elif stage == "in_the_money":
                assert 2 * ft < left <= paid
            elif stage == "near_ft_bubble":
                assert ft + 2 <= left <= 2 * ft and left <= paid
            elif stage == "ft_bubble":
                assert left == ft + 1
            elif stage == "satellite":
                seats = info["seats"]
                pay = t.payouts
                assert seats >= 2 and left > seats and all(p == pay[0] for p in pay[:seats])
                assert len(pay) in (seats, seats + 1) and (len(pay) == seats or 0 < pay[seats] < pay[0])
            elif stage in ("final_table", "sit_and_go"):
                assert left == n
            assert PreflopSolver(t, preset_settings(preset), SolveSettings()).validate() == []


def test_satellite_payouts_follow_site_rules():
    # 38 x $10 into $110 seats: 3 seats, $50 to 4th (the classic lobby example)
    assert satellite_payouts(38, 11.0) == [11.0, 11.0, 11.0, 5.0]
    assert satellite_payouts(40, 10.0) == [10.0] * 4            # exact: no leftover
    assert satellite_payouts(30, 10.0, guaranteed=5) == [10.0] * 5   # overlay


def test_satellite_toggle_separates_spot_types():
    rng = np.random.default_rng(4)
    for stage in SAT_STAGES:
        for _ in range(60):
            t, preset, info = random_spot(rng, 3, 9, [stage], satellite=True)
            pay = t.payouts
            seats = info["seats"]
            assert info["satellite"] and info["stage"] in SAT_STAGES
            assert all(p == pay[0] for p in pay[:seats])
            assert len(pay) - seats in (0, 1) and (len(pay) == seats or 0 < pay[-1] < pay[0])
            assert t.players_left > seats and 3 <= len(t.table) <= 9
            assert len(pay) > 1, "winner-take-all has no ICM"
            if stage == "sat_bubble":
                assert t.players_left <= seats + 3
            if stage in ("sat_last_table", "sat_single_table"):
                assert t.players_left == len(t.table)
            assert PreflopSolver(t, preset_settings(preset), SolveSettings()).validate() == []
    for lo in range(3, 10):
        for hi in range(lo, 10):
            t, _, info = random_spot(rng, lo, hi, satellite=True)
            assert lo <= len(t.table) <= hi and info["satellite"]
    for _ in range(100):   # regular mode never draws a satellite
        _, _, info = random_spot(rng, satellite=False)
        assert not info["satellite"] and info["stage"] in STAGES


def test_no_stack_above_75bb():
    rng = np.random.default_rng(9)
    top = 0.0
    for sat in (False, True):
        for _ in range(500):
            t, _, _ = random_spot(rng, satellite=sat)
            stacks = [p.stack / t.bb for p in t.table] + [x / t.bb for x in (t.field_explicit or [])]
            assert 1.2 <= min(stacks) and max(stacks) <= 75.0
            top = max(top, max(stacks))
    assert top > 60   # deep spots still happen


def test_generator_writes_readable_spots(tmp_path):
    g = Generator(tmp_path, accuracy="Fast", threads=2, min_players=3, max_players=4, seed=3)
    g.run(spots=2)
    n, mb = dataset.stats(tmp_path)
    assert n == 2 and mb > 0
    f = sorted(tmp_path.glob("spot_*.npz"))[0]
    m = dataset.read(f)
    assert m["spot"]["players"] in (3, 4) and m["nodes"]
    nd = m["nodes"][0]
    assert nd["path"] == [] and nd["strategy"].shape == (len(nd["actions"]), 169)
    assert np.allclose(nd["strategy"].sum(axis=0), 1, atol=0.01)



def test_pko_spots_have_bounties_and_stay_separate(tmp_path):
    from icmbrahzzer.training.spots import pko_bounty
    rng = np.random.default_rng(11)
    for _ in range(120):
        t, preset, info = random_spot(rng, pko=True)
        assert info["pko"] and not info["satellite"] and t.ko == "pko"
        b0 = info["bounty_start"]
        assert all(p.bounty >= b0 - 1e-9 for p in t.table)
        assert (t.field_bounty > 0) == (t.players_left > len(t.table))
        assert PreflopSolver(t, preset_settings(preset), SolveSettings()).validate() == []
    for _ in range(60):
        t, _, info = random_spot(rng)
        assert t.ko == "none" and not info["pko"]
    assert pko_bounty(10, 1000, 1000) == 10 and pko_bounty(10, 3000, 1000) == 20 and pko_bounty(10, 100, 1000) == 10
    with pytest.raises(ValueError):
        random_spot(rng, satellite=True, pko=True)
    g = Generator(tmp_path, accuracy="Fast", threads=2, min_players=3, max_players=4, seed=5, pko=True)
    g.run(spots=1)
    m = dataset.read(sorted(tmp_path.glob("spot_*.npz"))[0])
    assert m["spot"]["ko"] == "pko" and len(m["spot"]["bounties_share"]) == m["spot"]["players"]
    assert m["extra"]["pko"]



def test_parallel_spots_share_the_count_and_stop(tmp_path):
    g = Generator(tmp_path, accuracy="Fast", threads=2, min_players=3, max_players=3, seed=9, parallel=2)
    seen = []
    g.run(spots=3, on_spot=lambda n, p, d: seen.append(p))
    assert g.done == 3 and len([p for p in seen if p]) == 3
    assert dataset.stats(tmp_path)[0] == 3 and g._threads_each() == 1
    g2 = Generator(tmp_path / "b", accuracy="Normal", threads=2, min_players=8, max_players=9, seed=1, parallel=2)
    import threading
    th = threading.Thread(target=g2.run)
    th.start()
    import time
    time.sleep(3)
    g2.stop()
    th.join(timeout=60)
    assert not th.is_alive()
