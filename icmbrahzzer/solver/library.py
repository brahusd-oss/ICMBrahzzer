"""Library of past solves.

Every finished solve is saved (compressed regrets and average strategy).  When
exactly the same spot is solved again (same stacks, payouts, antes, tree,
locks and settings) the saved solution loads instantly and can be continued.

Starting a *different* spot from a similar saved solve was measured and is
not used: it reaches a decent average sooner, but a few deep nodes keep
swinging and the solve takes longer to settle than from scratch (see
README, "Solve speed").
"""

from __future__ import annotations

import ctypes as C
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from . import engine as E

NCLS = 169


def default_dir() -> Path:
    if os.environ.get("ICMBRAHZZER_LIBRARY"):
        return Path(os.environ["ICMBRAHZZER_LIBRARY"])
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
        return base / "ICMBrahzzer" / "solves"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "ICMBrahzzer" / "solves"
    return Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share") / "icmbrahzzer" / "solves"


def _order(t) -> list[int]:
    from ..core.tournament import position_names
    pos = t.positions()
    n = len(t.table)
    return [pos.index(p) for p in position_names(n)] if 2 <= n <= 9 else list(range(n))


def tree_id(solver) -> str:
    """Spots with the same tree id can warm-start each other."""
    t = solver.t
    d = {"n": len(t.table), "tree": solver.settings.to_dict(), "er": getattr(solver, "er_factors", None) or {},
         "ante_type": t.ante_type, "players_left": t.players_left, "paid": len(t.remaining_payouts),
         "engine": 1}
    return hashlib.sha1(json.dumps(d, sort_keys=True, default=str).encode()).hexdigest()[:16]


def features(solver) -> dict:
    t = solver.t
    order = _order(t)
    pay = np.asarray(t.remaining_payouts, dtype=float)
    pool = pay.sum() or 1.0
    return {
        "stacks_bb": [t.table[i].stack / t.bb for i in order],
        "payouts": list(pay / pool),
        "ante_bb": t.ante / t.bb if t.bb else 0.0,
        "field_bb": sorted((s / t.bb for s in t.field_stacks()[len(t.table):]), reverse=True)[:20],
        **({"ko": t.ko, "bounties": [t.table[i].bounty / pool for i in order], "field_bounty": t.field_bounty / pool}
           if getattr(t, "has_bounties", False) else {}),
    }


def spot_key(solver) -> str:
    """Exactly the same spot, settings and locks."""
    d = {"tree": tree_id(solver), "f": features(solver), "locks": solver.export_locks(),
         "samples": solver.solve_settings.samples}
    return hashlib.sha1(json.dumps(d, sort_keys=True, default=lambda x: round(float(x), 6)).encode()).hexdigest()


class Library:
    def __init__(self, path: Path | None = None, max_mb: float = 1000):
        self.dir = Path(path or default_dir())
        self.max_bytes = max_mb * 1e6
        self.index_path = self.dir / "index.json"
        self._index = None

    # ---- index --------------------------------------------------------------
    def index(self) -> list[dict]:
        if self._index is None:
            try:
                self._index = json.loads(self.index_path.read_text())
            except (OSError, ValueError):
                self._index = []
        return self._index

    def _write_index(self):
        self.dir.mkdir(parents=True, exist_ok=True)
        tmp = self.index_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._index))
        tmp.replace(self.index_path)

    def stats(self) -> tuple[int, float]:
        idx = self.index()
        return len(idx), sum(e.get("bytes", 0) for e in idx) / 1e6

    def clear(self):
        for e in self.index():
            try:
                (self.dir / e["file"]).unlink()
            except OSError:
                pass
        self._index = []
        self._write_index()

    # ---- save ---------------------------------------------------------------
    def save(self, solver, res=None):
        if solver.iterations < 50:
            return None
        S = solver.n_slots
        reg = np.zeros(S * NCLS, np.float32)
        ssum = np.zeros(S * NCLS, np.float32)
        solver.lib.sv_get_regrets(solver.handle, E.ptr(reg, C.c_float))
        solver.lib.sv_get_ssum(solver.handle, E.ptr(ssum, C.c_float))
        reg = reg.reshape(S, NCLS)
        ssum = ssum.reshape(S, NCLS)
        paths, actions, rows_r, rows_s = [], [], [], []
        for nd in solver.tree.nodes:
            if nd.terminal >= 0:
                continue
            b = solver.slot[nd.id]
            A = len(nd.children)
            r, sm = reg[b:b + A], ssum[b:b + A]
            if not r.any() and not sm.any():
                continue
            tot = sm.sum(axis=0, keepdims=True)
            avg = np.divide(sm, tot, out=np.zeros_like(sm), where=tot > 0)
            paths.append("|".join(solver.node_path(nd.id)))
            actions.append("|".join(nd.actions))
            rows_r.append(r)
            rows_s.append(avg)
        key = spot_key(solver)
        name = f"{key[:20]}.npz"
        self.dir.mkdir(parents=True, exist_ok=True)
        meta = {"paths": paths, "actions": actions}
        np.savez_compressed(self.dir / name, meta=np.array(json.dumps(meta)),
                            regret=np.concatenate(rows_r).astype(np.float16) if rows_r else np.zeros((0, NCLS), np.float16),
                            avg=np.concatenate(rows_s).astype(np.float16) if rows_s else np.zeros((0, NCLS), np.float16))
        size = (self.dir / name).stat().st_size
        idx = [e for e in self.index() if e["key"] != key]
        res_dist = solver.distance_pct(res) if res is not None else None
        idx.append({"key": key, "file": name, "tree": tree_id(solver), "features": features(solver),
                    "iterations": solver.iterations, "nash_pct": res_dist, "bytes": size,
                    "saved": time.time(), "used": time.time()})
        self._index = idx
        self._evict()
        self._write_index()
        return name

    def _evict(self):
        idx = sorted(self.index(), key=lambda e: e.get("used", 0))
        total = sum(e.get("bytes", 0) for e in idx)
        while idx and total > self.max_bytes:
            e = idx.pop(0)
            total -= e.get("bytes", 0)
            try:
                (self.dir / e["file"]).unlink()
            except OSError:
                pass
        self._index = idx

    # ---- find / load ----------------------------------------------------------
    def find(self, solver) -> dict | None:
        """The saved solve of exactly this spot, if there is one."""
        key = spot_key(solver)
        for e in self.index():
            if e["key"] == key and (self.dir / e["file"]).exists():
                return e
        return None

    def load_into(self, solver, entry: dict) -> float:
        """Load a saved solve.  Returns the share of the tree's nodes that matched."""
        z = np.load(self.dir / entry["file"], allow_pickle=False)
        meta = json.loads(str(z["meta"]))
        reg_rows = z["regret"].astype(np.float32)
        avg_rows = z["avg"].astype(np.float32)
        saved = {}
        pos = 0
        for p, a in zip(meta["paths"], meta["actions"]):
            A = a.count("|") + 1
            saved[p] = (a, pos, A)
            pos += A
        S = solver.n_slots
        reg = np.zeros((S, NCLS), np.float32)
        ssum = np.zeros((S, NCLS), np.float32)
        hit = tot = 0
        for nd in solver.tree.nodes:
            if nd.terminal >= 0:
                continue
            tot += 1
            m = saved.get("|".join(solver.node_path(nd.id)))
            if not m or m[0] != "|".join(nd.actions):
                continue
            b = solver.slot[nd.id]
            A = len(nd.children)
            reg[b:b + A] = reg_rows[m[1]:m[1] + A]
            ssum[b:b + A] = avg_rows[m[1]:m[1] + A]
            hit += 1
        reg = np.ascontiguousarray(reg.reshape(-1))
        solver.lib.sv_set_state(solver.handle, E.ptr(reg, C.c_float),
                                E.ptr(np.ascontiguousarray(ssum.reshape(-1)), C.c_float), int(entry["iterations"]))
        solver.iterations = int(entry["iterations"])
        for k in list(solver.locks):  # locks stay as they are
            solver._push_lock(k)
        entry["used"] = time.time()
        self._write_index()
        return hit / tot if tot else 0.0
