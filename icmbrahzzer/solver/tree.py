"""Preflop betting tree (HRC-style settings) and pot resolution.

Every action is in the tree: fold, check, limp / complete, overlimp, open
raises with any number of sizes (per position), iso-raises over limpers,
limp-raises, 3-bets (in and out of position), 4-bets and beyond, all-ins,
calls of all-ins, incomplete all-in raises that do not reopen the action,
and side pots.

Amounts are in chips.  Raise sizes in the settings are in big blinds
("raise to") for opens and multiples of the current bet for re-raises.
"""

from __future__ import annotations

import itertools
from dataclasses import asdict, dataclass, field

from ..core.tournament import position_names

T_FOLD, T_SHOWDOWN, T_ER = 0, 1, 2


@dataclass
class TreeSettings:
    model: str = "icm"            # "icm" or "chipev"
    postflop: str = "er"          # "er" (equity realisation), "raw" (check down), "allin" (all-in on the flop)
    ante_type: str = "bb"         # "bb" (big blind ante, the amount is the BB's total) or "each"
    limp: str = "sb"              # who may open-limp: "none", "sb", "all"
    open_sizes: list[float] = field(default_factory=lambda: [2.0])
    sb_open_sizes: list[float] = field(default_factory=lambda: [3.0])
    position_opens: dict[str, list[float]] = field(default_factory=dict)
    iso_sizes: list[float] = field(default_factory=lambda: [3.0])
    iso_per_limper: float = 1.0
    threebet_ip: list[float] = field(default_factory=lambda: [3.0])
    threebet_oop: list[float] = field(default_factory=lambda: [3.75])
    threebet_per_caller: float = 1.0
    fourbet: list[float] = field(default_factory=lambda: [2.2])
    allow_limp_raise: bool = True
    limp_raise: list[float] = field(default_factory=lambda: [3.5])
    allow_cold_call: bool = True
    allin: bool = True
    max_raises: int = 3           # sized raises (the open counts as one); after that only all-in
    allin_threshold: float = 0.40  # a raise putting in this share of the stack or more becomes all-in
    max_players: int = 3          # most players allowed to flat / limp into one pot
    max_nodes: int = 400_000
    # positions that fold before anyone enters the pot (hand review): their other options are
    # left out of the tree, which doesn't change anything that happens after they fold
    fold_first: list[str] = field(default_factory=list)

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "TreeSettings":
        known = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in (d or {}).items() if k in known})


PRESETS = {
    "Push / fold": dict(limp="none", open_sizes=[], sb_open_sizes=[], iso_sizes=[], threebet_ip=[],
                        threebet_oop=[], fourbet=[], limp_raise=[], allow_limp_raise=False, allin=True,
                        max_raises=0, max_players=3, postflop="raw"),
    "Push / fold + SB limp": dict(limp="sb", open_sizes=[], sb_open_sizes=[], iso_sizes=[], threebet_ip=[],
                                  threebet_oop=[], fourbet=[], limp_raise=[], allow_limp_raise=True,
                                  allin=True, max_raises=0, max_players=3, postflop="er"),
    "Min-raise / shove": dict(limp="sb", open_sizes=[2.0], sb_open_sizes=[2.0], iso_sizes=[3.0],
                              threebet_ip=[], threebet_oop=[], fourbet=[], limp_raise=[], allow_limp_raise=True,
                              allin=True, max_raises=1, max_players=3, postflop="er"),
    "Standard (open, 3-bet, shove)": dict(limp="sb", open_sizes=[2.0], sb_open_sizes=[3.0], iso_sizes=[3.0],
                                          threebet_ip=[3.0], threebet_oop=[3.75], fourbet=[], limp_raise=[3.5],
                                          allow_limp_raise=True, allin=True, max_raises=2, max_players=3,
                                          postflop="er"),
    "Deep (open, 3-bet, 4-bet)": dict(limp="sb", open_sizes=[2.2], sb_open_sizes=[3.0], iso_sizes=[3.5],
                                      threebet_ip=[3.0], threebet_oop=[3.75], fourbet=[2.2], limp_raise=[3.5],
                                      allow_limp_raise=True, allin=True, max_raises=3, max_players=3,
                                      postflop="er"),
}


def preset_settings(name: str, base: TreeSettings | None = None) -> TreeSettings:
    d = (base or TreeSettings()).to_dict()
    d.update(PRESETS[name])
    return TreeSettings.from_dict(d)


# ---------------------------------------------------------------------------

@dataclass
class Spot:
    """The hand being solved: seats in table order."""
    names: list[str]
    positions: list[str]
    stacks: list[float]
    sb: float
    bb: float
    ante: float

    @property
    def n(self):
        return len(self.stacks)

    def preflop_order(self) -> list[int]:
        order = position_names(self.n)
        return [self.positions.index(p) for p in order]

    def postflop_order(self) -> list[int]:
        pre = self.preflop_order()
        if self.n == 2:
            return [pre[1], pre[0]]  # BB acts first postflop heads-up
        return pre[-2:] + pre[:-2]  # SB, BB, UTG ... BU


@dataclass
class Terminal:
    kind: int
    active: list[int]           # seats still in, preflop action order
    ip: list[int]               # 1 if that active player is in position postflop
    outcomes: list[list[float]]  # final stacks per outcome
    # per outcome: {busted seat: [seats that won their last chips]} (knockout bounties)
    busts: list[dict] = field(default_factory=list)


@dataclass
class TreeNode:
    id: int
    parent: int
    label: str                  # action that led here ("" at the root)
    player: int = -1            # seat to act (-1 terminal)
    actions: list[str] = field(default_factory=list)
    amounts: list[float] = field(default_factory=list)  # raise-to / call-to in chips, 0 for fold/check
    kinds: list[str] = field(default_factory=list)      # F X C L R A
    children: list[int] = field(default_factory=list)
    terminal: int = -1
    pot: float = 0.0
    bets: list[float] = field(default_factory=list)
    behind: list[float] = field(default_factory=list)
    to_call: float = 0.0


class _State:
    __slots__ = ("bet", "dead", "folded", "acted", "vol", "limped", "max_bet", "last_inc", "raises",
                 "last_raiser", "callers", "limpers", "idx")

    def copy(self):
        s = _State()
        s.bet = self.bet[:]
        s.dead = self.dead[:]
        s.folded = self.folded[:]
        s.acted = self.acted[:]
        s.vol = self.vol[:]
        s.limped = self.limped[:]
        s.max_bet = self.max_bet
        s.last_inc = self.last_inc
        s.raises = self.raises
        s.last_raiser = self.last_raiser
        s.callers = self.callers
        s.limpers = self.limpers
        s.idx = self.idx
        return s


class TreeTooBig(Exception):
    pass


class Tree:
    def __init__(self, spot: Spot, settings: TreeSettings):
        self.spot = spot
        self.st = settings
        self.nodes: list[TreeNode] = []
        self.terms: list[Terminal] = []
        self.order = spot.preflop_order()
        self.post = spot.postflop_order()
        self.post_rank = {seat: i for i, seat in enumerate(self.post)}
        self._build()

    # ---- helpers ---------------------------------------------------------
    def behind(self, s: _State, p: int) -> float:
        return self.spot.stacks[p] - s.dead[p] - s.bet[p]

    def _fmt(self, chips: float) -> str:
        bb = chips / self.spot.bb
        return f"{bb:.2f}".rstrip("0").rstrip(".")

    def _initial(self) -> _State:
        sp = self.spot
        n = sp.n
        s = _State()
        s.bet = [0.0] * n
        s.dead = [0.0] * n
        s.folded = [False] * n
        s.acted = [False] * n
        s.vol = [False] * n
        s.limped = [False] * n
        order = self.order
        sb_seat, bb_seat = order[-2], order[-1]
        if n == 2:
            sb_seat, bb_seat = order[0], order[1]
        if sp.ante > 0:
            if self.st.ante_type == "each":
                for p in range(n):
                    s.dead[p] = min(sp.ante, sp.stacks[p])
            else:
                s.dead[bb_seat] = min(sp.ante, sp.stacks[bb_seat])
        s.bet[sb_seat] = min(sp.sb, sp.stacks[sb_seat] - s.dead[sb_seat])
        s.bet[bb_seat] = min(sp.bb, sp.stacks[bb_seat] - s.dead[bb_seat])
        s.max_bet = max(s.bet)
        s.last_inc = sp.bb
        s.raises = 0
        s.last_raiser = -1
        s.callers = 0
        s.limpers = 0
        s.idx = 0
        self.sb_seat, self.bb_seat = sb_seat, bb_seat
        return s

    def _next(self, s: _State, start: int):
        n = self.spot.n
        for k in range(n):
            i = (start + k) % n
            p = self.order[i]
            if s.folded[p] or self.behind(s, p) <= 1e-9:
                continue
            if not s.acted[p] or s.bet[p] < s.max_bet - 1e-9:
                return i, p
        return None, None

    def _in_count(self, s: _State) -> int:
        return sum(1 for p in range(self.spot.n) if s.vol[p] and not s.folded[p])

    def _actions(self, s: _State, p: int):
        st, sp = self.st, self.spot
        if st.fold_first and s.raises == 0 and s.limpers == 0 and not s.acted[p] \
                and sp.positions[p] in st.fold_first and p != self.bb_seat:
            return [("F", "Fold", 0.0)]
        bb = sp.bb
        to_call = s.max_bet - s.bet[p]
        behind = self.behind(s, p)
        level = s.bet[p] + behind  # p's all-in "to" amount
        acts = []  # (kind, label, to)
        if to_call > 1e-9:
            acts.append(("F", "Fold", 0.0))
        else:
            acts.append(("X", "Check", 0.0))
        n_in = self._in_count(s)
        can_flat = s.vol[p] or n_in + 1 <= st.max_players
        if to_call > 1e-9:
            call_to = min(s.max_bet, level)
            allin_call = call_to >= level - 1e-9
            if s.raises == 0:
                ok = st.limp == "all" or (st.limp == "sb" and p == self.sb_seat)
                ok = ok or allin_call
                if ok and can_flat:
                    acts.append(("L" if not allin_call else "C", "Limp" if not allin_call else "Call (all-in)", call_to))
            else:
                ok = st.allow_cold_call or s.vol[p] or p in (self.sb_seat, self.bb_seat)
                if ok and can_flat:
                    acts.append(("C", "Call (all-in)" if allin_call else "Call", call_to))
        # raises
        others = [j for j in range(sp.n) if j != p and not s.folded[j] and self.behind(s, j) > 1e-9]
        reopened = not s.acted[p]
        can_raise_new = s.vol[p] or n_in + 1 <= st.max_players + 1
        if others and reopened and level > s.max_bet + 1e-9 and can_raise_new:
            cover = max(s.bet[j] + self.behind(s, j) for j in others)
            sizes: list[float] = []
            if s.raises < st.max_raises:
                if s.raises == 0:
                    if s.limpers == 0:
                        pos = sp.positions[p]
                        if pos in st.position_opens:
                            base = st.position_opens[pos]
                        elif p == self.sb_seat and sp.n > 2:
                            base = st.sb_open_sizes
                        elif p == self.sb_seat and sp.n == 2:
                            base = st.sb_open_sizes or st.open_sizes
                        else:
                            base = st.open_sizes
                        sizes = [x * bb for x in base]
                    else:
                        sizes = [(x + st.iso_per_limper * s.limpers) * bb for x in st.iso_sizes]
                elif s.limped[p] and s.raises == 1:
                    sizes = [m * s.max_bet for m in st.limp_raise] if st.allow_limp_raise else []
                elif s.raises == 1:
                    ip = s.last_raiser >= 0 and self.post_rank[p] > self.post_rank[s.last_raiser]
                    mults = st.threebet_ip if ip else st.threebet_oop
                    sizes = [m * s.max_bet + st.threebet_per_caller * s.max_bet * s.callers for m in mults]
                else:
                    sizes = [m * s.max_bet for m in st.fourbet]
            limp_shove_ok = not (s.limped[p] and s.raises == 1) or st.allow_limp_raise
            tos = []
            for to in sizes:
                to = max(to, s.max_bet + max(s.last_inc, bb))
                if to >= st.allin_threshold * level or to >= cover - 1e-9 or to >= level - 1e-9:
                    to = level
                tos.append(round(to, 6))
            if st.allin and limp_shove_ok:
                tos.append(round(level, 6))
            for to in sorted(set(tos)):
                if to <= s.max_bet + 1e-9:
                    continue
                if abs(to - level) < 1e-6:
                    acts.append(("A", "All-in", level))
                else:
                    acts.append(("R", f"Raise {self._fmt(to)}", to))
        return acts

    def _apply(self, s: _State, p: int, kind: str, to: float) -> _State:
        s = s.copy()
        if kind == "F":
            s.folded[p] = True
        elif kind == "X":
            s.acted[p] = True
        elif kind in ("C", "L") and to <= s.max_bet + 1e-9:
            if s.raises == 0:
                if not s.limped[p] and p != self.bb_seat:
                    s.limped[p] = True
                    s.limpers += 1
            elif not s.vol[p]:
                s.callers += 1
            s.bet[p] = to
            s.vol[p] = True
            s.acted[p] = True
        else:  # raise or all-in (including an all-in "call" that raises)
            inc = to - s.max_bet
            s.bet[p] = to
            s.vol[p] = True
            if inc >= s.last_inc - 1e-9:
                s.last_inc = inc
                s.acted = [False] * self.spot.n
                s.raises += 1
                s.last_raiser = p
                s.callers = 0
            s.max_bet = max(s.max_bet, to)
            s.acted[p] = True
        return s

    # ---- build -------------------------------------------------------------
    def _new_node(self, parent: int, label: str, s: _State) -> TreeNode:
        if len(self.nodes) >= self.st.max_nodes:
            raise TreeTooBig(
                f"The tree has more than {self.st.max_nodes:,} nodes. Use fewer raise sizes, "
                "allow fewer players per pot or lower the raise cap."
            )
        node = TreeNode(id=len(self.nodes), parent=parent, label=label)
        node.pot = sum(s.bet) + sum(s.dead)
        node.bets = s.bet[:]
        node.behind = [self.behind(s, p) for p in range(self.spot.n)]
        self.nodes.append(node)
        return node

    def _build(self):
        s = self._initial()
        root = self._new_node(-1, "", s)
        stack = [(root.id, s, 0)]
        while stack:
            nid, s, start = stack.pop()
            node = self.nodes[nid]
            live = [p for p in range(self.spot.n) if not s.folded[p]]
            if len(live) == 1:
                node.terminal = self._terminal(s, T_FOLD)
                continue
            i, p = self._next(s, start)
            if p is None:
                node.terminal = self._round_end(s)
                continue
            node.player = p
            node.to_call = s.max_bet - s.bet[p]
            for kind, label, to in self._actions(s, p):
                ns = self._apply(s, p, kind, to)
                child = self._new_node(nid, label, ns)
                node.actions.append(label)
                node.kinds.append(kind)
                node.amounts.append(to)
                node.children.append(child.id)
                stack.append((child.id, ns, i + 1))

    def _round_end(self, s: _State) -> int:
        live = [p for p in range(self.spot.n) if not s.folded[p]]
        with_chips = [p for p in live if self.behind(s, p) > 1e-9]
        if len(with_chips) <= 1:
            return self._terminal(s, T_SHOWDOWN)
        model = self.st.postflop
        if model == "allin":
            s2 = s.copy()
            for p in with_chips:
                s2.bet[p] = self.spot.stacks[p] - s2.dead[p]
            return self._terminal(s2, T_SHOWDOWN)
        if model == "er" and len(with_chips) == len(live):
            return self._terminal(s, T_ER)
        return self._terminal(s, T_SHOWDOWN)

    def _terminal(self, s: _State, kind: int) -> int:
        sp = self.spot
        n = sp.n
        live = [p for p in self.order if not s.folded[p]]
        last_post = max(live, key=lambda q: self.post_rank[q])
        ip = [1 if p == last_post else 0 for p in live]
        base = [sp.stacks[p] - s.dead[p] - s.bet[p] for p in range(n)]
        pot = sum(s.bet) + sum(s.dead)
        outcomes = []
        if kind == T_FOLD or len(live) == 1:
            w = live[0]
            f = base[:]
            f[w] += pot
            outcomes.append(f)
            kind = T_FOLD
        elif kind == T_ER:
            for w in live:
                f = base[:]
                f[w] += pot
                outcomes.append(f)
        busts = [{} for _ in outcomes]
        if kind not in (T_FOLD, T_ER) and len(live) >= 2:
            if len(live) == 2:
                a, b = live
                rankings = [[[a], [b]], [[b], [a]], [[a, b]]]
            else:
                rankings = [[[live[i]] for i in perm] for perm in itertools.permutations(range(len(live)))]
            outcomes = [resolve(sp.stacks, s.dead, s.bet, g) for g in rankings]
            busts = [bust_winners(sp.stacks, s.dead, s.bet, g, f) for g, f in zip(rankings, outcomes)]
        self.terms.append(Terminal(kind, live, ip, outcomes, busts))
        return len(self.terms) - 1

    # ---- navigation ----------------------------------------------------------
    def path(self, nid: int) -> list[int]:
        out = []
        while nid >= 0:
            out.append(nid)
            nid = self.nodes[nid].parent
        return out[::-1]

    def describe(self, nid: int) -> str:
        """e.g. 'UTG Raise 2 · BU Call · SB Fold'"""
        parts = []
        for a, b in zip(self.path(nid), self.path(nid)[1:]):
            parts.append(f"{self.spot.positions[self.nodes[a].player]} {self.nodes[b].label}")
        return " · ".join(parts)

    @property
    def n_decisions(self):
        return sum(1 for x in self.nodes if x.terminal < 0)


def bust_winners(stacks, dead, live, groups, final) -> dict:
    """Who knocked out whom: {busted player: [players who won their last chips]}."""
    out = {}
    contenders = {p for g in groups for p in g}
    for j in contenders:
        if stacks[j] > 0 and final[j] <= 1e-9:
            top = live[j]
            elig = {k for k in contenders if k != j and live[k] >= top - 1e-9}
            for g in groups:
                win = [k for k in g if k in elig]
                if win:
                    out[j] = win
                    break
    return out


def resolve(stacks, dead, live, groups) -> list[float]:
    """Final stacks after a showdown.

    ``groups`` lists the players still in, best hand first; players in the
    same group split.  Antes (``dead``) go to the main pot, live bets are
    split into side pots by contribution level.
    """
    n = len(stacks)
    final = [stacks[j] - dead[j] - live[j] for j in range(n)]
    contenders = {p for g in groups for p in g}
    levels = sorted({live[j] for j in range(n) if live[j] > 0})
    prev = 0.0
    dead_total = sum(dead)
    for li, L in enumerate(levels):
        layer = sum(max(0.0, min(live[j], L) - prev) for j in range(n))
        if li == 0:
            layer += dead_total
        elig = {j for j in contenders if live[j] >= L - 1e-9}
        if not elig:  # chips nobody still in can win: back to who put them in
            for j in range(n):
                final[j] += max(0.0, min(live[j], L) - prev)
            prev = L
            continue
        for g in groups:
            win = [j for j in g if j in elig]
            if win:
                share = layer / len(win)
                for w in win:
                    final[w] += share
                break
        prev = L
    if not levels:
        g = [j for j in groups[0]]
        for w in g:
            final[w] += dead_total / len(g)
    return final
