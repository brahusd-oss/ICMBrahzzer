"""Per-tournament context the hand histories don't carry: payouts, players left at
each hand, rebuy period, bounty / satellite."""

from __future__ import annotations

import bisect
from collections import Counter
from dataclasses import dataclass

from ..core.payouts import generate_payouts
from .model import Hand, TourneyInfo
from .readers import BOUNTY_WORDS, SAT_WORDS, parse_time

DEFAULT_REBUY_MINUTES = 60.0


@dataclass
class Anchor:
    seconds: float     # since the tournament start
    left: int          # players left after this moment
    exact: bool


class TourneyContext:
    def __init__(self, hands: list[Hand], info: TourneyInfo | None = None):
        self.hands = sorted(hands, key=lambda h: h.time)
        h0 = self.hands[0]
        self.site = h0.site
        self.tid = h0.tournament_id
        self.info = info
        self.name = (info.name if info and info.name else "") or h0.tournament_name
        self.hero = Counter(h.hero for h in self.hands).most_common(1)[0][0]
        start = info.start if info and info.start else ""
        self.t0 = parse_time(start or h0.time)
        if parse_time(h0.time) < self.t0:
            self.t0 = parse_time(h0.time)
        self.notes: list[str] = []
        self._payouts()
        self._flags()
        self._rebuy()
        self._anchors()

    # ---------------------------------------------------------------- helpers
    def secs(self, h: Hand) -> float:
        return (parse_time(h.time) - self.t0).total_seconds()

    @property
    def buyin_cost(self) -> float:
        """What one entry costs (buy-in + fee), for 'EV lost in buy-ins'."""
        i = self.info
        if i and i.buyin + i.fee > 0:
            return i.buyin + i.fee
        if self.prize_pool and self.entries:
            return self.prize_pool / self.entries
        return 0.0

    # ---------------------------------------------------------------- payouts
    def _payouts(self):
        i = self.info
        self.entries = (i.entries or i.players) if i else 0
        self.players_at_start = (i.players or i.entries) if i else 0
        self.prize_pool = i.prize_pool if i else 0.0
        self.payouts: list[float] = []
        self.payout_source = "missing"
        if i and i.payouts:
            self.payouts = list(i.payouts)
            self.payout_source = "summary" if i.source == "summary" else "entered"
            if not self.prize_pool:
                self.prize_pool = sum(self.payouts)
        elif self.entries >= 2:
            pool = self.prize_pool or (i.buyin * self.entries if i and i.buyin else float(self.entries))
            self.prize_pool = pool
            self.payouts = [p for p in generate_payouts(self.entries, pool) if p > 0]
            self.payout_source = "estimated"
        self.paid = len(self.payouts)

    def _flags(self):
        i = self.info
        self.bounty = bool(i and i.bounty) or any(h.bounty for h in self.hands) or bool(BOUNTY_WORDS.search(self.name))
        sat_name = bool(SAT_WORDS.search(self.name))
        self.satellite = bool(i and i.satellite) or sat_name
        self.rebuy = bool(i and i.rebuy) or "rebuy" in self.name.lower()

    # ---------------------------------------------------------------- rebuy period
    def _rebuy(self):
        self.rebuy_end = 0.0
        if not self.rebuy:
            return
        i = self.info
        if i and i.rebuy_minutes is not None:
            self.rebuy_end = float(i.rebuy_minutes) * 60
            self.notes.append(f"Rebuys close {i.rebuy_minutes:g} min in (entered).")
            return
        # someone who lost all their chips and came back = they rebought
        last = 0.0
        gone: dict[str, float] = {}
        for h in self.hands:
            t = self.secs(h)
            for s in h.seats:
                if s.name in gone and s.name != self.hero:
                    last = max(last, t)
                    del gone[s.name]
            for nm in h.busted:
                gone[nm] = t
        if last > 0:
            self.rebuy_end = max(last, DEFAULT_REBUY_MINUTES * 60)
            self.notes.append(f"Rebuys seen until {last / 60:.0f} min; graded from {self.rebuy_end / 60:.0f} min.")
        else:
            self.rebuy_end = DEFAULT_REBUY_MINUTES * 60
            self.notes.append(f"Rebuy tournament: assuming rebuys close {DEFAULT_REBUY_MINUTES:g} min in.")

    # ---------------------------------------------------------------- players left
    def _anchors(self):
        i = self.info
        anchors: list[Anchor] = []
        fin = dict(i.finishes) if i else {}
        self.hero_finish = (i.hero_finish if i else 0) or int(fin.get(self.hero, 0))
        if self.players_at_start:
            anchors.append(Anchor(0.0, self.players_at_start, False))
        # busts at hero's tables whose finishing place we know
        appear: dict[str, float] = {}
        for h in self.hands:
            t = self.secs(h)
            for s in h.seats:
                appear[s.name] = t
        n_exact = 0
        for h in self.hands:
            t = self.secs(h)
            if t < self.rebuy_end:
                continue
            for nm in h.busted:
                if nm == self.hero or nm not in fin:
                    continue
                if appear.get(nm, t) > t + 1:      # seen again later: moved or rebought, not a bust
                    continue
                anchors.append(Anchor(t, int(fin[nm]) - 1, True))
                n_exact += 1
        if self.hero_finish and self.hands:
            last = self.secs(self.hands[-1])
            anchors.append(Anchor(last, self.hero_finish - 1, True))
        anchors.sort(key=lambda a: a.seconds)
        # players left only goes down: drop anchors that contradict an earlier exact one
        clean: list[Anchor] = []
        for a in anchors:
            if clean and a.left > clean[-1].left:
                if a.exact and not clean[-1].exact:
                    clean.pop()
                else:
                    continue
            clean.append(a)
        self.anchors = clean
        self.n_exact = n_exact
        if not self.players_at_start and not self.hero_finish:
            self.left_quality = "unknown"
        elif n_exact >= 3:
            self.left_quality = "from busts"
        else:
            self.left_quality = "estimated"

    def players_left(self, h: Hand) -> tuple[int, str]:
        """Players left when hand ``h`` was dealt, and how sure we are: 'exact', 'close', 'estimated', 'unknown'."""
        n = len(h.seats)
        if not self.anchors:
            return n, "unknown"
        t = self.secs(h)
        times = [a.seconds for a in self.anchors]
        k = bisect.bisect_left(times, t - 0.5)      # anchors at or after this hand
        if k == 0:
            left = self.anchors[0].left
            q = "estimated"
        elif k >= len(self.anchors):
            left = self.anchors[-1].left
            q = "estimated"
        else:
            a, b = self.anchors[k - 1], self.anchors[k]
            # players left *before* the hand: the bust at b happens during b's hand
            hi_left = b.left + (1 if b.exact and abs(b.seconds - t) < 1 else 0)
            if b.seconds - a.seconds <= 1e-9:
                left = hi_left
            else:
                f = (t - a.seconds) / (b.seconds - a.seconds)
                left = round(a.left + (hi_left - a.left) * f)
            gap = min(t - a.seconds, b.seconds - t)
            q = "exact" if gap < 1 and (a.exact or b.exact) else ("close" if gap < 300 and (a.exact and b.exact)
                                                                     else "estimated")
        left = max(int(left), n)
        if self.entries:
            left = min(left, max(self.entries, n))
        return left, q

    # ---------------------------------------------------------------- status
    def problem(self) -> str | None:
        """Why this tournament can't be graded, or None."""
        if self.bounty:
            return "Bounty tournament: not graded yet"
        if not self.payouts:
            return "Needs tournament info (entries or payouts)"
        return None

    def stage(self, left: int, table_size: int) -> str:
        p = self.paid
        if left <= max(table_size, 2):
            return "Final table"
        if p and left <= p:
            return "In the money"
        if p and left <= p + max(3, round(0.03 * p)):
            return "Bubble"
        if p and left <= p * 1.25 + 3:
            return "Near the bubble"
        return "Early / middle"
