import time

import numpy as np
import pytest

from icmbrahzzer.solver.solve import PreflopSolver, SolveSettings
from icmbrahzzer.solver.tree import preset_settings
from icmbrahzzer.training import dataset
from icmbrahzzer.training.generate import Generator
from icmbrahzzer.training.spots import random_spot


def test_random_spots_are_valid():
    rng = np.random.default_rng(0)
    kinds = set()
    for _ in range(200):
        t, preset, info = random_spot(rng)
        kinds.add(info["kind"])
        s = PreflopSolver(t, preset_settings(preset), SolveSettings())
        assert s.validate() == [], (info, s.validate())
        assert 3 <= len(t.table) <= 9 and t.players_left >= len(t.table)
    assert kinds == {"final_table", "bubble", "sit_and_go"}


def test_every_table_size_range_works():
    rng = np.random.default_rng(1)
    for lo in range(3, 10):
        for hi in range(lo, 10):
            for _ in range(30):
                t, preset, info = random_spot(rng, lo, hi)
                assert lo <= len(t.table) <= hi, (lo, hi, info)
                assert PreflopSolver(t, preset_settings(preset), SolveSettings()).validate() == []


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
