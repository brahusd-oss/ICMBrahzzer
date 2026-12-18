"""Preflop solver: builds the tree for a spot, runs the C engine, exposes results.

Typical use::

    sol = PreflopSolver(tournament, TreeSettings())
    sol.build()
    sol.run(iterations=500)
    res = sol.results()               # strategies, EVs, ranges per node
    sol.lock_top_percent(node, "All-in", 30)   # node locking
    sol.run(...)                      # re-solve around the lock
"""

from __future__ import annotations

import ctypes as C
import threading
import time
from dataclasses import dataclass

import numpy as np

from ..core.tournament import Tournament
from . import cards, engine as E
from .table_icm import TableICM
from .tree import Spot, Tree, TreeSettings

NCLS = cards.NCLS
MAXK = 7


class Stopped(Exception):
    """stop() was called while the spot was still being set up."""


@dataclass
class SolveSettings:
    iterations: int = 2000
    min_iterations: int = 200        # never stop on the distance target before this many
    stable_mean: float = 0.001       # and only once the strategy has stopped moving: mean ...
    stable_worst: float = 0.15       # ... and worst node change since the last check (% of the pool)
    min_seconds: float = 3.0         # small spots: keep improving for at least this long (it's free)
    library: bool = True             # remember solves; solving exactly the same spot again loads instantly
    target_pct: float = 0.02     # stop when Nash distance <= this % of the pool (ICM) / of a big blind x100 (chip EV)
    samples: int = 8             # boards per multiway pot per iteration
    eval_samples: int = 128      # boards per multiway pot when computing final EVs
    multiway: str = "exact"      # "exact": exact over every range on each board; "mc": sampled deals
    blockers: bool = True        # exact mode: add the card-removal correction between players
    blocker_deals: int = 32
    # after iteration 128: refresh the card-removal corrections every Nth iteration.  16 measured
    # 5-27% faster than 4 with the same accuracy against the 6- and 9-max references; 32 was slower
    # (needs more iterations to settle).
    blocker_every: int = 16
    # after iteration 32: recompute 3-5 way pot values every Nth iteration.  Reusing them (>1) was
    # measured slower AND less accurate (stale values make CFR wobble), so it stays off.
    multiway_every: int = 1      # deals per card-removal refresh
    dcfr: tuple = (1.5, 0.0, 2.0)  # Discounted CFR alpha, beta, gamma
    regret_norm: bool = True     # scale regret updates by 1 / opponents' reach of the node
    check_every: int = 50
    icm_trials: int = 12_000     # big-field ICM trials
    threads: int = 0             # 0 = all CPU cores
    seed: int = 12345            # Monte Carlo seed


# min_iterations: the overall Nash distance gets tiny long before rarely reached
# nodes (e.g. a 3-way all-in) settle, so never stop before this many iterations.
# Measured against the golden references (icmbrahzzer.validation).
# The solve stops when the Nash distance is under target_pct AND the strategy has stopped
# moving: since the last check, the average node changed by at most stable_mean and the worst
# by at most stable_worst (both as the EV the old strategy would lose, % of the pool).
# Calibrated against the reference solves (icmbrahzzer.validation).
ACCURACY = {
    "Fast": dict(iterations=600, target_pct=0.1, samples=4, eval_samples=64, min_iterations=100,
                 stable_mean=0.004, stable_worst=1.0, blocker_deals=16, min_seconds=0.5),
    "Normal": dict(iterations=2000, target_pct=0.02, samples=8, eval_samples=128, min_iterations=200,
                   stable_mean=0.001, stable_worst=0.15, blocker_deals=32, min_seconds=3.0),
    "Precise": dict(iterations=5000, target_pct=0.005, samples=16, eval_samples=256, min_iterations=400,
                    stable_mean=0.0004, stable_worst=0.05, blocker_deals=64, min_seconds=10.0),
}


@dataclass
class Results:
    strategy: list[np.ndarray]   # per node: (nact, 169) average strategy (None at terminals)
    ev: list[np.ndarray]         # per node: (nact, 169) EV of each action for the player to act
    reach: list[np.ndarray]      # per node: (169,) probability the player to act holds each hand here
    root_ev: np.ndarray          # per seat, EV of the solved strategies
    br_ev: np.ndarray            # per seat, EV of a best response
    iterations: int
    seconds: float
    units: str                   # "$" or "bb"

    @property
    def nash_distance(self) -> np.ndarray:
        return np.maximum(self.br_ev - self.root_ev, 0.0)


class PreflopSolver:
    def __init__(self, t: Tournament, settings: TreeSettings | None = None, solve: SolveSettings | None = None):
        self.t = t
        self.settings = settings or TreeSettings()
        self.solve_settings = solve or SolveSettings()
        self.tree: Tree | None = None
        self.handle = None
        self.locks: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self.results_: Results | None = None
        self._stop = C.c_int(0)
        self.lib = None
        self.iterations = 0
        self.seconds = 0.0
        self.history: list[tuple[int, float]] = []

    # ---- setup ---------------------------------------------------------------
    def spot(self) -> Spot:
        t = self.t
        return Spot(
            names=[p.name for p in t.table],
            positions=t.positions(),
            stacks=[float(p.stack) for p in t.table],
            sb=float(t.sb),
            bb=float(t.bb),
            ante=float(t.ante),
        )

    def validate(self) -> list[str]:
        errs = self.t.validate()
        if any(p.stack <= 0 for p in self.t.table):
            errs.append("Every player at the table needs chips.")
        if self.t.bb <= 0:
            errs.append("The big blind must be above 0.")
        if len(self.t.table) > 9:
            errs.append("The solver handles tables of 2-9 players.")
        if self.t.ante > 0:
            payers = self.t.table if self.t.ante_type == "each" else [
                p for p, pos in zip(self.t.table, self.t.positions()) if pos == "BB"]
            for p in payers:
                if p.stack <= self.t.ante:
                    errs.append(f"{p.name} has no more chips than the ante; give them a bigger stack.")
        return errs

    def build(self, progress=None) -> Tree:
        errs = self.validate()
        if errs:
            raise ValueError("\n".join(errs))
        self.lib = E.init_tables()
        self.settings.ante_type = self.t.ante_type  # the tournament decides who pays the ante
        ip, oop = cards.er_vectors(getattr(self, "er_factors", None))
        E.set_er(ip, oop)
        tree = Tree(self.spot(), self.settings)
        if progress:
            progress(f"Tree: {len(tree.nodes):,} nodes, {len(tree.terms):,} terminals. Computing ICM for every outcome…")
        self.tree = tree
        self._make_engine()
        self.locks = {}
        self.results_ = None
        self.iterations = 0
        self.seconds = 0.0
        self.history = []
        return tree

    def _utility(self):
        t = self.t
        n = len(t.table)
        if self.settings.model == "chipev":
            bb = float(t.bb)
            return lambda final: np.asarray(final, dtype=float) / bb
        icm = TableICM(t.field_stacks(), t.remaining_payouts, n, trials=self.solve_settings.icm_trials)
        if t.has_bounties:
            from .bounty import BountyUtility
            return BountyUtility(icm, [p.bounty for p in t.table], t.bounty_total, t.bounty_cash_share,
                                 float(np.sum(t.field_stacks())))
        return icm

    def _make_engine(self):
        tree = self.tree
        n = tree.spot.n
        util = self._utility()
        N = len(tree.nodes)
        typ = np.zeros(N, np.int32)
        player = np.full(N, -1, np.int32)
        nact = np.zeros(N, np.int32)
        child0 = np.zeros(N, np.int32)
        term = np.full(N, -1, np.int32)
        children = []
        for nd in tree.nodes:
            if nd.terminal >= 0:
                typ[nd.id] = 1
                term[nd.id] = nd.terminal
            else:
                player[nd.id] = nd.player
                nact[nd.id] = len(nd.children)
                child0[nd.id] = len(children)
                children.extend(nd.children)
        children = np.asarray(children or [0], np.int32)
        T = len(tree.terms)
        t_kind = np.zeros(T, np.int32)
        t_k = np.zeros(T, np.int32)
        t_act = np.full(T * E.MAXP, -1, np.int32)
        t_ip = np.zeros(T * E.MAXP, np.int32)
        t_off = np.zeros(T, np.int32)
        outv = []
        off = 0
        for i, tm in enumerate(tree.terms):
            if i % 256 == 0 and self._stop.value:
                raise Stopped("stopped while setting up")
            if len(tm.active) > MAXK:
                raise ValueError("Too many players in one pot; lower 'max players per pot'.")
            t_kind[i] = tm.kind
            t_k[i] = len(tm.active)
            t_act[i * E.MAXP: i * E.MAXP + len(tm.active)] = tm.active
            t_ip[i * E.MAXP: i * E.MAXP + len(tm.active)] = tm.ip
            t_off[i] = off
            bounty = hasattr(util, "total_bounty")
            for oi, final in enumerate(tm.outcomes):
                if bounty:
                    outv.append(util(final, tm.busts[oi] if oi < len(tm.busts) else None))
                else:
                    outv.append(util(final))
            off += len(tm.outcomes) * n
        outv = np.ascontiguousarray(np.concatenate(outv) if outv else np.zeros(1), dtype=np.float64)
        self._arrays = (typ, player, nact, child0, children, term, t_kind, t_k, t_act, t_ip, t_off, outv)
        if self.handle:
            self.lib.sv_free(self.handle)
        P = lambda a: E.ptr(a, C.c_int)  # noqa: E731
        self.handle = self.lib.sv_create(
            n, N, P(typ), P(player), P(nact), P(child0), len(children), P(children), P(term),
            T, P(t_kind), P(t_k), P(t_act), P(t_ip), P(t_off), len(outv), E.ptr(outv, C.c_double),
            int(self.solve_settings.samples), int(self.solve_settings.seed),
        )
        if not self.handle:
            raise MemoryError("Could not create the solver (out of memory?)")
        import os
        th = self.solve_settings.threads or (os.cpu_count() or 1)
        self.threads = int(self.lib.sv_set_threads(self.handle, int(th)))
        ss = self.solve_settings
        self.lib.sv_set_multiway(self.handle, 1 if ss.multiway == "exact" else 0, 1 if ss.blockers else 0,
                                 int(ss.blocker_deals))
        self.lib.sv_set_dcfr(self.handle, *[float(x) for x in ss.dcfr], 1 if ss.regret_norm else 0)
        if hasattr(self.lib, "sv_set_speed"):
            self.lib.sv_set_speed(self.handle, int(ss.blocker_every), int(ss.multiway_every))
        self.n_slots = int(self.lib.sv_slots(self.handle))
        self.slot = np.full(N, -1, np.int64)
        s = 0
        for nd in tree.nodes:
            if nd.terminal < 0:
                self.slot[nd.id] = s
                s += len(nd.children)
        self.pool = float(self.t.remaining_pool + self.t.bounty_total) if self.settings.model == "icm" else 100.0

    def __del__(self):
        try:
            if self.handle and self.lib:
                self.lib.sv_free(self.handle)
        except Exception:
            pass

    # ---- solving ---------------------------------------------------------------
    def stop(self):
        self._stop.value = 1

    def run(self, iterations: int | None = None, progress=None, target_pct: float | None = None) -> Results:
        """Run DCFR.

        ``progress(iteration, total, nash_distance_pct or None, results or None)`` is
        called periodically; every ``check_every`` iterations it gets the
        current results and Nash distance.
        """
        if self.handle is None:
            self.build()
        ss = self.solve_settings
        total = iterations or ss.iterations
        target = ss.target_pct if target_pct is None else target_pct
        self._stop.value = 0
        done = 0
        start = time.perf_counter()
        chunk = 5
        last_check = 0
        prev = None
        self.last_stability = None
        while done < total and not self._stop.value:
            step = min(chunk, total - done)
            k = self.lib.sv_run(self.handle, step, C.byref(self._stop))
            done += k
            self.iterations += k
            dist = None
            res = None
            if done - last_check >= ss.check_every or done >= total or self._stop.value:
                last_check = done
                res = self.results(samples=max(ss.samples * 4, 32), keep=False)
                dist = self.distance_pct(res)
                stab = self.stability(prev, res) if prev is not None else None
                prev = self._strategies(res)
                self.last_stability = stab
                self.history.append((self.iterations, dist, stab))
                settled = stab is not None and stab[0] <= ss.stable_mean and stab[1] <= ss.stable_worst
                long_enough = time.perf_counter() - start >= ss.min_seconds
                if dist <= target and settled and long_enough and self.iterations >= min(total, ss.min_iterations):
                    if progress:
                        progress(done, total, dist, res)
                    break
            if progress:
                progress(done, total, dist, res)
        self.seconds += time.perf_counter() - start
        return self.results()

    def _strategies(self, res: Results, min_mass: float = 0.01) -> dict:
        out = {}
        for nd in self.tree.nodes:
            if nd.terminal >= 0:
                continue
            r = res.reach[nd.id]
            if float((cards.COMBOS * r).sum()) < min_mass * 1326:
                continue
            out[nd.id] = res.strategy[nd.id].copy()
        return out

    def stability(self, prev: dict, res: Results) -> tuple[float, float]:
        """How much the strategy still moved since the last check, judged by what the
        old strategy would lose with the current EVs (per hand reaching a node, % of the
        pool, or bb x 100 in chip EV): (mean over nodes, worst node)."""
        if self.settings.model == "icm":
            scale = 100.0 / self.pool
        else:  # chip EV: % of all chips at the table (in bb), comparable to % of the pool
            scale = 100.0 * self.t.bb / max(sum(p.stack for p in self.t.table), 1e-9)
        gaps = []
        for nid, old in prev.items():
            ev = res.ev[nid]
            w = cards.COMBOS * res.reach[nid]
            tot = float(w.sum())
            if tot <= 0 or not np.isfinite(ev).any():
                continue
            ev = np.nan_to_num(ev, nan=-1e9)
            best = ev.max(axis=0)
            lo = float((w * (best - (old * ev).sum(axis=0))).sum()) / tot
            ln = float((w * (best - (res.strategy[nid] * ev).sum(axis=0))).sum()) / tot
            gaps.append(max(0.0, lo - ln) * scale)
        if not gaps:
            return (0.0, 0.0)
        return (float(np.mean(gaps)), float(np.max(gaps)))

    def distance_pct(self, res: Results) -> float:
        """Largest gain any player could get by deviating, as % of the prize pool (ICM) or in bb/100 hands (chip EV)."""
        d = float(res.nash_distance.max())
        return d / self.pool * 100 if self.settings.model == "icm" else d * 100

    def results(self, samples: int | None = None, keep: bool = True) -> Results:
        tree = self.tree
        S = self.n_slots
        N = len(tree.nodes)
        n = tree.spot.n
        strat = np.zeros(S * NCLS, np.float32)
        ev = np.full(S * NCLS, np.nan, np.float32)
        reach = np.zeros(N * NCLS, np.float32)
        root = np.zeros(n)
        br = np.zeros(n)
        self.lib.sv_evaluate(self.handle, int(samples or self.solve_settings.eval_samples),
                             E.ptr(strat, C.c_float), E.ptr(ev, C.c_float), E.ptr(reach, C.c_float),
                             E.ptr(root, C.c_double), E.ptr(br, C.c_double))
        strat = strat.reshape(S, NCLS)
        ev = ev.reshape(S, NCLS)
        reach = reach.reshape(N, NCLS)
        st_l, ev_l, re_l = [], [], []
        for nd in tree.nodes:
            if nd.terminal >= 0:
                st_l.append(None)
                ev_l.append(None)
                re_l.append(None)
                continue
            b = self.slot[nd.id]
            A = len(nd.children)
            st_l.append(strat[b: b + A])
            ev_l.append(ev[b: b + A])
            re_l.append(reach[nd.id])
        res = Results(st_l, ev_l, re_l, root, br, self.iterations, self.seconds,
                      "$" if self.settings.model == "icm" else "bb")
        if keep:
            self.results_ = res
        return res

    # ---- node locking ------------------------------------------------------------
    def _push_lock(self, nid: int):
        strat, mask = self.locks[nid]
        s = np.ascontiguousarray(strat, dtype=np.float32)
        m = np.ascontiguousarray(mask, dtype=np.uint8)
        self.lib.sv_set_lock(self.handle, nid, E.ptr(s, C.c_float), E.ptr(m, C.c_ubyte))

    def set_lock(self, nid: int, strat: np.ndarray, mask: np.ndarray):
        """Lock hands at a node: ``strat`` (nact, 169) frequencies, ``mask`` (169,) True = locked."""
        nd = self.tree.nodes[nid]
        A = len(nd.children)
        strat = np.asarray(strat, dtype=float).reshape(A, NCLS).copy()
        tot = strat.sum(axis=0)
        mask = np.asarray(mask, dtype=bool) & (tot > 0)
        strat[:, mask] /= tot[mask]
        if not mask.any():
            self.clear_lock(nid)
            return
        self.locks[nid] = (strat, mask)
        self._push_lock(nid)

    def clear_lock(self, nid: int):
        self.locks.pop(nid, None)
        self.lib.sv_clear_locks(self.handle)
        for k in list(self.locks):
            self._push_lock(k)

    def clear_all_locks(self):
        self.locks.clear()
        self.lib.sv_clear_locks(self.handle)

    def reset(self):
        """Forget the solution (keeps locks)."""
        self.lib.sv_reset(self.handle)
        self.iterations = 0
        self.seconds = 0.0
        self.history = []
        self.results_ = None

    def node_path(self, nid: int) -> list[str]:
        tr = self.tree
        p = tr.path(nid)
        return [tr.nodes[b].label for b in p[1:]]

    def find_path(self, labels: list[str]) -> int | None:
        nid = 0
        for lab in labels:
            nd = self.tree.nodes[nid]
            if lab not in nd.actions:
                return None
            nid = nd.children[nd.actions.index(lab)]
        return nid

    def export_locks(self) -> list[dict]:
        out = []
        for nid, (strat, mask) in self.locks.items():
            nd = self.tree.nodes[nid]
            out.append({"path": self.node_path(nid), "actions": list(nd.actions),
                        "strategy": np.round(strat, 5).tolist(), "mask": mask.astype(int).tolist()})
        return out

    def import_locks(self, locks: list[dict]) -> int:
        """Re-apply exported locks; returns how many matched this tree."""
        ok = 0
        for lk in locks or []:
            nid = self.find_path(lk.get("path", []))
            if nid is None or self.tree.nodes[nid].actions != lk.get("actions"):
                continue
            self.set_lock(nid, np.asarray(lk["strategy"], dtype=float), np.asarray(lk["mask"], dtype=bool))
            ok += 1
        return ok

    def current_lock(self, nid: int):
        return self.locks.get(nid)

    def action_index(self, nid: int, action: str) -> int:
        return self.tree.nodes[nid].actions.index(action)

    def _fallback_action(self, nid: int, exclude: int) -> int:
        nd = self.tree.nodes[nid]
        for i, k in enumerate(nd.kinds):
            if k in ("F", "X") and i != exclude:
                return i
        return 0 if exclude != 0 else 1

    def lock_hands(self, nid: int, hands: np.ndarray, action: int, freq: float = 1.0):
        """Paint: lock the given classes to play ``action`` with ``freq`` (rest of those hands -> fold/check)."""
        nd = self.tree.nodes[nid]
        A = len(nd.children)
        cur = self.locks.get(nid)
        strat = cur[0].copy() if cur else np.zeros((A, NCLS))
        mask = cur[1].copy() if cur else np.zeros(NCLS, bool)
        hands = np.asarray(hands, dtype=bool)
        fb = self._fallback_action(nid, action)
        strat[:, hands] = 0.0
        strat[action, hands] = freq
        strat[fb, hands] += 1.0 - freq
        mask |= hands
        self.set_lock(nid, strat, mask)

    def unlock_hands(self, nid: int, hands: np.ndarray):
        cur = self.locks.get(nid)
        if not cur:
            return
        strat, mask = cur
        mask = mask & ~np.asarray(hands, dtype=bool)
        self.set_lock(nid, strat, mask)

    def lock_top_percent(self, nid: int, action: int, pct: float, rest: str = "fold", ranking: np.ndarray | None = None):
        """Lock ``action`` with the top ``pct``% of hands (by ``ranking``, default equity vs a random hand).

        rest = "fold": every other hand folds (or checks); "free": the other hands are left to the solver.
        """
        nd = self.tree.nodes[nid]
        A = len(nd.children)
        order = np.argsort(-(hand_ranking() if ranking is None else ranking))
        target = pct / 100.0 * cards.COMBOS.sum()
        freq = np.zeros(NCLS)
        acc = 0.0
        for h in order:
            if acc >= target - 1e-9:
                break
            take = min(cards.COMBOS[h], target - acc)
            freq[h] = take / cards.COMBOS[h]
            acc += take
        fb = self._fallback_action(nid, action)
        strat = np.zeros((A, NCLS))
        strat[action] = freq
        strat[fb] = 1.0 - freq
        if rest == "fold":
            mask = np.ones(NCLS, bool)
        else:
            mask = freq > 0
        self.set_lock(nid, strat, mask)

    def lock_relative(self, nid: int, action: int, change_pct: float):
        """Make ``action`` at this node tighter (negative) or looser (positive) than the solved strategy.

        ``change_pct = -30`` plays the action with 30% fewer combos than the
        solution.  Hands are removed (or added) in order of how close they are
        to indifferent, using the solved EVs, so the player deviates the
        "least wrong" way.  The whole node is locked.
        """
        res = self.results_ or self.results()
        nd = self.tree.nodes[nid]
        A = len(nd.children)
        strat = np.array(res.strategy[nid], dtype=float)
        ev = np.array(res.ev[nid], dtype=float)
        reach = np.array(res.reach[nid], dtype=float)
        w = cards.COMBOS * reach
        if w.sum() <= 0:
            raise ValueError("No hands reach this node in the solution, so there is nothing to scale.")
        cur = (w * strat[action]).sum()
        target = max(0.0, min(w.sum(), cur * (1 + change_pct / 100.0)))
        evn = np.nan_to_num(ev, nan=-1e18)
        others = np.delete(evn, action, axis=0)
        best_other = others.max(axis=0)
        best_other_idx = np.array([[i for i in range(A) if i != action][j] for j in others.argmax(axis=0)])
        margin = evn[action] - best_other
        new = strat.copy()
        if target < cur:  # remove the least profitable hands first
            need = cur - target
            for h in np.argsort(margin):
                if need <= 1e-12:
                    break
                have = w[h] * new[action, h]
                if have <= 0:
                    continue
                take = min(have, need)
                f = take / w[h]
                new[action, h] -= f
                new[best_other_idx[h], h] += f
                need -= take
        else:  # add the hands that lose the least first
            need = target - cur
            for h in np.argsort(-margin):
                if need <= 1e-12:
                    break
                room = w[h] * (1 - new[action, h])
                if room <= 0:
                    continue
                take = min(room, need)
                f = take / w[h]
                scale = new[:, h].copy()
                scale[action] = 0
                tot = scale.sum()
                if tot > 0:
                    new[:, h] -= scale / tot * f
                new[action, h] += f
                need -= take
        new = np.clip(new, 0, None)
        self.set_lock(nid, new, np.ones(NCLS, bool))


_ranking = None


def hand_ranking() -> np.ndarray:
    """Equity of each class against a random hand (used for 'top X%')."""
    global _ranking
    if _ranking is None:
        win, tie = E.equity_tables()
        cnt = E.compat_matrix()
        eq = win + 0.5 * tie
        _ranking = (cnt * eq).sum(axis=1) / cnt.sum(axis=1)
    return _ranking


def run_in_thread(solver: PreflopSolver, iterations: int, progress, done):
    """Start ``solver.run`` in a background thread; ``done(result_or_exception)`` at the end."""

    def work():
        try:
            res = solver.run(iterations, progress)
            done(res)
        except Exception as e:  # pragma: no cover - surfaced to the UI
            done(e)

    th = threading.Thread(target=work, daemon=True)
    th.start()
    return th
