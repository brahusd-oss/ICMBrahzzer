"""Batch solving for training data.

    python -m icmbrahzzer.training.generate --out FOLDER [--spots N] [--accuracy Normal]

Runs until N spots are done (or forever) or it is stopped; each solved spot is
written to FOLDER.  In the app: Tools > Generate training data.
"""

from __future__ import annotations

import argparse
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np

from ..solver.solve import ACCURACY, PreflopSolver, SolveSettings, Stopped
from ..solver.tree import TreeTooBig, preset_settings
from . import dataset
from .spots import DEFAULT_SAT_STAGES, DEFAULT_STAGES, SAT_STAGES, STAGES, random_spot


def default_folder() -> Path:
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
        return base / "ICMBrahzzer" / "training data"
    return Path.home() / ".local" / "share" / "icmbrahzzer" / "training-data"


def _set_execution_state(flags: int) -> None:
    if sys.platform != "win32":
        return
    try:
        import ctypes
        f = ctypes.windll.kernel32.SetThreadExecutionState
        f.argtypes = [ctypes.c_uint32]
        f.restype = ctypes.c_uint32
        f(flags)
    except Exception:  # never let power management stop the run
        pass


class KeepAwake:
    """Stops Windows from sleeping while the batch runs (the screen may still turn off)."""

    def __enter__(self):
        _set_execution_state(0x80000000 | 0x00000001)  # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
        return self

    def __exit__(self, *exc):
        _set_execution_state(0x80000000)


class Generator:
    def __init__(self, folder: Path, accuracy: str = "Normal", threads: int = 0, min_players: int = 3,
                 max_players: int = 9, seed: int | None = None, max_nodes: int = 120_000,
                 stages: list[str] | None = None, satellite: bool = False, pko: bool = False,
                 parallel: int = 1):
        if satellite and pko:
            raise ValueError("satellite and PKO spots are separate runs")
        self.satellite = satellite
        self.pko = pko
        self.stages = list(stages or (DEFAULT_SAT_STAGES if satellite else DEFAULT_STAGES))
        self.folder = Path(folder)
        self.accuracy = accuracy
        self.threads = threads
        self.min_players, self.max_players = min_players, max_players
        self.rng = np.random.default_rng(seed)
        self.seed = seed
        self.max_nodes = max_nodes
        self.parallel = max(1, int(parallel))
        self.stop_event = threading.Event()
        self.lock = threading.Lock()
        self.solvers: set = set()
        self.solver = None
        self.claimed = 0
        self.done = 0
        self.skipped = 0
        self.seconds = 0.0

    def stop(self):
        self.stop_event.set()
        with self.lock:
            for s in list(self.solvers):
                s.stop()

    def _threads_each(self) -> int:
        if self.parallel == 1:
            return self.threads
        total = self.threads or os.cpu_count() or 2
        return max(1, total // self.parallel)

    def one(self, rng=None):
        """Solve one random spot.  Returns (path or None, description)."""
        rng = rng if rng is not None else self.rng
        t, preset, info = random_spot(rng, self.min_players, self.max_players, self.stages, self.satellite,
                                     self.pko)
        st = preset_settings(preset)
        st.max_nodes = self.max_nodes
        ss = SolveSettings(**{**ACCURACY[self.accuracy], "threads": self._threads_each(), "min_seconds": 0.0,
                              "seed": int(rng.integers(1 << 30))})
        s = PreflopSolver(t, st, ss)
        self.solver = s
        with self.lock:
            self.solvers.add(s)
        if self.satellite:
            extra = " + leftover" if info["leftover_share"] else ""
            desc = (f"Satellite ({SAT_STAGES[info['stage']][0].lower()}), {len(t.table)}-handed, "
                    f"{info['players_left']} left / {info['seats']} seats{extra}, avg {info['avg_bb']:.0f}bb, {preset}")
        else:
            desc = ("PKO " if self.pko else "") + (
                    f"{STAGES[info['stage']][0]}, {len(t.table)}-handed, {info['players_left']} left / "
                    f"{info['paid']} paid, avg {info['avg_bb']:.0f}bb, {preset}")
        try:
            try:
                s.build()
            except Stopped:
                return None, "stopped"
            except (TreeTooBig, ValueError) as exc:
                with self.lock:
                    self.skipped += 1
                return None, f"skipped ({desc}): {exc}"
            if self.stop_event.is_set():       # pressed Stop while the spot was being set up
                return None, "stopped"
            t0 = time.perf_counter()
            res = s.run()
            el = time.perf_counter() - t0
            if self.stop_event.is_set():
                return None, "stopped"
            path = dataset.write(self.folder, s, res, preset, {**info, "accuracy": self.accuracy})
            with self.lock:
                self.seconds += el
                self.done += 1
            return path, f"{desc}: {res.iterations} iterations, {el:.0f}s"
        finally:
            with self.lock:
                self.solvers.discard(s)

    def _claim(self, spots) -> bool:
        with self.lock:
            if self.stop_event.is_set() or (spots is not None and self.claimed >= spots):
                return False
            self.claimed += 1
            return True

    def run(self, spots: int | None = None, on_spot=None):
        """Solve spots until ``spots`` are done or stop(); ``parallel`` spots at a time, each with
        its share of the cores (often more spots per hour on CPUs with many cores)."""
        seeds = np.random.SeedSequence(self.seed).spawn(self.parallel)

        def worker(k):
            rng = self.rng if self.parallel == 1 else np.random.default_rng(seeds[k])
            while self._claim(spots):
                path, desc = self.one(rng)
                if path is None and desc != "stopped":
                    with self.lock:
                        self.claimed -= 1      # skipped spots don't count
                if on_spot:
                    on_spot(self.done, path, desc)

        with KeepAwake():
            if self.parallel == 1:
                worker(0)
                return
            ts = [threading.Thread(target=worker, args=(k,), daemon=True) for k in range(self.parallel)]
            for t in ts:
                t.start()
            for t in ts:
                t.join()


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m icmbrahzzer.training.generate")
    ap.add_argument("--out", default=str(default_folder()))
    ap.add_argument("--spots", type=int, default=None, help="stop after this many (default: until Ctrl+C)")
    ap.add_argument("--accuracy", default="Normal", choices=list(ACCURACY))
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--min-players", type=int, default=3)
    ap.add_argument("--max-players", type=int, default=9)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--parallel", type=int, default=1, help="spots solved at the same time (cores are shared)")
    ap.add_argument("--satellite", action="store_true", help="satellite spots only (otherwise regular ICM only)")
    ap.add_argument("--pko", action="store_true", help="PKO (bounty) spots only")
    ap.add_argument("--stages", default="", help="comma list of: " + ", ".join(STAGES) + " (regular) or "
                    + ", ".join(SAT_STAGES) + " (satellite); default all except sit_and_go")
    a = ap.parse_args(argv)
    g = Generator(Path(a.out), a.accuracy, a.threads, a.min_players, a.max_players, a.seed,
                  stages=[x.strip() for x in a.stages.split(',') if x.strip()] or None, satellite=a.satellite, pko=a.pko,
                  parallel=a.parallel)
    print(f"Writing to {g.folder}. Ctrl+C to stop.")
    try:
        g.run(a.spots, lambda n, p, d: print(f"[{n}] {d}", flush=True))
    except KeyboardInterrupt:
        g.stop()
    n, mb = dataset.stats(g.folder)
    print(f"{n} spots in the folder ({mb:.0f} MB).")


if __name__ == "__main__":
    main()
