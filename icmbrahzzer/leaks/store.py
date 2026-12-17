"""Leak finder data folder: imported hands, tournament info, grading results."""

from __future__ import annotations

import json
import os
import sys
import threading
from collections import defaultdict
from pathlib import Path

from .context import TourneyContext
from .grade import VERSION, GradeOptions, HandResult, grade_hand
from .model import Hand, TourneyInfo
from .readers import read_any


def default_dir() -> Path:
    env = os.environ.get("ICMBRAHZZER_LEAKS")
    if env:
        return Path(env)
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
        return base / "ICMBrahzzer" / "leak finder"
    return Path.home() / ".local" / "share" / "icmbrahzzer" / "leak-finder"


def tkey(site: str, tid: str) -> str:
    return f"{site}:{tid}"


class Store:
    def __init__(self, folder: Path | None = None):
        self.dir = Path(folder or default_dir())
        (self.dir / "hands").mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.info: dict[str, TourneyInfo] = {}
        self.results: dict[str, dict] = {}
        self.hands: dict[str, list[Hand]] = {}
        self._load()

    # ---------------------------------------------------------------- files
    def _load(self):
        p = self.dir / "tournaments.json"
        if p.exists():
            for k, d in json.loads(p.read_text(encoding="utf-8")).items():
                self.info[k] = TourneyInfo.from_dict(d)
        p = self.dir / "results.json"
        if p.exists():
            self.results = json.loads(p.read_text(encoding="utf-8"))
        for f in (self.dir / "hands").glob("*.json"):
            data = json.loads(f.read_text(encoding="utf-8"))
            hs = [Hand.from_dict(d) for d in data]
            if hs:
                self.hands[tkey(hs[0].site, hs[0].tournament_id)] = hs

    def _write(self, name: str, obj):
        p = self.dir / name
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(obj), encoding="utf-8")
        os.replace(tmp, p)

    def save_info(self):
        with self.lock:
            self._write("tournaments.json", {k: v.to_dict() for k, v in self.info.items()})

    def save_results(self):
        with self.lock:
            self._write("results.json", self.results)

    def _save_hands(self, key: str):
        site, tid = key.split(":", 1)
        safe = "".join(c if c.isalnum() else "_" for c in f"{site}_{tid}")
        self._write(f"hands/{safe}.json", [h.to_dict() for h in self.hands[key]])

    # ---------------------------------------------------------------- import
    def import_files(self, paths) -> dict:
        added_h, added_t, errors = 0, 0, []
        touched = set()          # tournaments with new hands or changed info
        seen = set()
        changed_info = set()     # tournaments whose summary changed: their hands get graded again
        for path in paths:
            try:
                hands, infos = read_any(path)
            except Exception as exc:
                errors.append(str(exc) if isinstance(exc, ValueError) else f"{Path(path).name}: {exc}")
                continue
            with self.lock:
                for h in hands:
                    k = tkey(h.site, h.tournament_id)
                    seen.add(k)
                    cur = self.hands.setdefault(k, [])
                    have = {x.hand_id for x in cur}
                    if h.hand_id not in have:
                        cur.append(h)
                        added_h += 1
                        touched.add(k)
                for i in infos:
                    k = tkey(i.site, i.tournament_id)
                    seen.add(k)
                    old = self.info.get(k)
                    if old is not None:
                        i.rebuy_minutes = old.rebuy_minutes
                        if old.to_dict() == i.to_dict():
                            continue                 # the same summary again: keep the grades
                    self.info[k] = i
                    added_t += 1
                    touched.add(k)
                    changed_info.add(k)
        with self.lock:
            for k in touched:
                if k in self.hands:
                    self.hands[k].sort(key=lambda h: h.time)
                    self._save_hands(k)
            for k in changed_info:
                # tournament info changed: grade its hands again
                for hk in [h.key for h in self.hands.get(k, [])]:
                    self.results.pop(hk, None)
            self.save_info()
            self.save_results()
        return {"hands": added_h, "summaries": added_t, "errors": errors, "tournaments": sorted(seen)}

    def set_info(self, key: str, info: TourneyInfo):
        with self.lock:
            self.info[key] = info
            for h in self.hands.get(key, []):
                self.results.pop(h.key, None)
            self.save_info()
            self.save_results()

    def remove(self, key: str):
        with self.lock:
            for h in self.hands.pop(key, []):
                self.results.pop(h.key, None)
            self.info.pop(key, None)
            site, tid = key.split(":", 1)
            safe = "".join(c if c.isalnum() else "_" for c in f"{site}_{tid}")
            (self.dir / "hands" / f"{safe}.json").unlink(missing_ok=True)
            self.save_info()
            self.save_results()

    # ---------------------------------------------------------------- views
    def context(self, key: str) -> TourneyContext | None:
        hs = self.hands.get(key)
        if not hs:
            return None
        return TourneyContext(hs, self.info.get(key))

    def tournaments(self) -> list[dict]:
        rows = []
        for k, hs in self.hands.items():
            ctx = self.context(k)
            res = [self.results.get(h.key) for h in hs]
            graded = sum(1 for r in res if r and r["status"] == "graded")
            done = sum(1 for r in res if r and r.get("version") == VERSION)
            loss = sum(d["ev_loss"] for r in res if r for d in r.get("decisions", []))
            lossbi = sum(d["loss_buyins"] for r in res if r for d in r.get("decisions", []))
            rows.append({
                "key": k, "site": ctx.site, "id": ctx.tid, "name": ctx.name, "start": hs[0].time,
                "hands": len(hs), "graded": graded, "done": done, "buyin": ctx.buyin_cost,
                "entries": ctx.entries, "finish": ctx.hero_finish, "payouts": ctx.payout_source,
                "players_left": ctx.left_quality, "problem": ctx.problem() or "", "ev_loss": loss,
                "loss_buyins": lossbi, "notes": " ".join(ctx.notes),
            })
        rows.sort(key=lambda r: r["start"], reverse=True)
        return rows

    def decisions(self) -> list[dict]:
        out = []
        for r in self.results.values():
            out.extend(r.get("decisions", []))
        return out

    def skip_reasons(self) -> dict[str, int]:
        c: dict[str, int] = defaultdict(int)
        for r in self.results.values():
            if r["status"] != "graded":
                c[r.get("reason") or r["status"]] += 1
        return dict(c)

    # ---------------------------------------------------------------- grading
    def pending(self, keys=None) -> list[tuple[str, Hand]]:
        out = []
        for k in (keys or list(self.hands)):
            for h in self.hands.get(k, []):
                r = self.results.get(h.key)
                if not r or r.get("version") != VERSION or r.get("reason") == "stopped":
                    out.append((k, h))
        return out

    def grade(self, opt: GradeOptions, keys=None, progress=None, stop: threading.Event | None = None):
        todo = self.pending(keys)
        ctxs: dict[str, TourneyContext] = {}
        for i, (k, h) in enumerate(todo):
            if stop is not None and stop.is_set():
                break
            if k not in ctxs:
                ctxs[k] = self.context(k)
            try:
                r = grade_hand(h, ctxs[k], opt, stop)
            except Exception as exc:  # keep going; show the problem on that hand
                r = HandResult(h.key, VERSION, "failed", f"{type(exc).__name__}: {exc}")
            if r.reason == "stopped":
                break
            with self.lock:
                self.results[h.key] = {"key": r.key, "version": r.version, "status": r.status,
                                       "reason": r.reason, "decisions": r.decisions,
                                       "seconds": round(r.seconds, 2)}
                if i % 5 == 4 or i == len(todo) - 1:
                    self.save_results()
            if progress:
                progress(i + 1, len(todo), h, r)
        self.save_results()
