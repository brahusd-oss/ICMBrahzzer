"""Rebuild a hand as a solver spot, follow the real action through the tree and
score hero's preflop decisions."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

import numpy as np

from ..core.tournament import Player, Tournament, position_names
from ..solver import cards
from ..solver.solve import ACCURACY, PreflopSolver, SolveSettings
from ..solver.tree import TreeSettings, TreeTooBig, preset_settings
from .context import TourneyContext
from .model import Hand

VERSION = 1           # bump when grading changes so old results get redone
RANKS = "AKQJT98765432"


def hand_class(cards2: list[str]) -> int:
    a, b = cards2
    ra, rb = RANKS.index(a[0].upper()), RANKS.index(b[0].upper())
    hi, lo = min(ra, rb), max(ra, rb)
    if hi == lo:
        return hi * 13 + hi
    suited = a[1].lower() == b[1].lower()
    return hi * 13 + lo if suited else lo * 13 + hi


@dataclass
class Decision:
    key: str                 # hand key
    tournament: str          # site:id
    site: str
    time: str
    hand_id: str
    hand: str                # e.g. AJs
    cards: str
    position: str
    players: int             # at the table
    stack_bb: float
    eff_bb: float
    players_left: int
    left_quality: str
    paid: int
    stage: str
    satellite: bool
    situation: str
    line: str                # action before hero, e.g. "CO Raise 2 · BU Fold"
    chosen: str
    best: str
    options: list            # [(label, freq, ev)]
    chosen_freq: float
    ev_loss: float           # $ (prize money)
    loss_buyins: float       # ev_loss / buy-in cost
    mistake_kind: str        # "", "Too tight", "Too loose", "Wrong action"
    node_path: list = field(default_factory=list)
    ko: str = ""             # "", "pko", "ko"
    bounties: str = ""       # e.g. "you $0.75 · CO $0.50 (estimated)"

    def to_dict(self):
        return asdict(self)


@dataclass
class HandResult:
    key: str
    version: int
    status: str              # "graded", "skipped", "failed"
    reason: str = ""
    decisions: list = field(default_factory=list)
    seconds: float = 0.0


# ---------------------------------------------------------------- spot
def action_order(h: Hand) -> list[str] | None:
    """Player names in preflop action order (BB last)."""
    names = [s.name for s in sorted(h.seats, key=lambda s: s.seat)]
    n = len(names)
    if n < 2 or not h.bb_player or h.bb_player not in names:
        return None
    if n == 2:
        sb = h.sb_player if h.sb_player in names else [x for x in names if x != h.bb_player][0]
        return [sb, h.bb_player]
    if not h.sb_posted or h.sb_player not in names:
        return None
    k = names.index(h.bb_player)
    order = names[k + 1:] + names[: k + 1]     # UTG ... BB
    if order[-2] != h.sb_player:
        return None
    return order


def build_tournament(h: Hand, ctx: TourneyContext, left: int) -> Tournament:
    order = action_order(h)
    stack = {s.name: s.stack for s in h.seats}
    n = len(order)
    ko = ctx.ko if ctx.ko in ("pko", "ko") else ""
    table = [Player(nm, float(stack[nm]), ctx.bounty_of(h, nm) if ko else 0.0) for nm in order]
    avg = sum(p.stack for p in table) / n
    pay = list(ctx.payouts)
    t = Tournament(
        name=ctx.name or "Tournament", entrants=max(left, ctx.entries or left, len(pay)),
        payouts=pay, players_left=left, sb=h.sb, bb=h.bb, ante=h.ante, ante_type=h.ante_type,
        button=n - 3 if n >= 3 else 0, table=table, buy_in=ctx.buyin_cost or 1.0,
        prize_pool_override=ctx.prize_pool or sum(pay),
    )
    t.starting_stack = avg
    t.total_chips_override = avg * left if left > n else None
    if ko:
        t.ko = ko
        t.field_bounty = sum(p.bounty for p in table) / n      # rest of the field: like this table
    return t


MAX_MULTIWAY = 1500      # 4- and 5-way pots in a tree before it gets trimmed (they're slow to evaluate)


def multiway_pots(solver) -> int:
    return sum(1 for tm in solver.tree.terms if len(tm.active) >= 4)


def _bounty_text(t: Tournament, pos_of: dict, hero: str, ctx: TourneyContext) -> str:
    parts = [("you" if p.name == hero else pos_of.get(p.name, p.name)) + f" ${p.bounty:,.2f}" for p in t.table]
    est = "" if getattr(ctx, "seen_bounties", False) else " (estimated from stacks)"
    return " · ".join(parts) + est


def score(kinds: list[str], freq, ev, ci: int) -> tuple[float, int, str]:
    """EV lost by playing action ``ci`` instead of the solver's strategy for this hand:
    EV(solver mix) - EV(chosen).  Measuring against the mix (not the single best action)
    keeps solver noise out: an action the solver plays often costs ~nothing, one it never
    plays costs the full difference.  Returns (loss, solver's main action, mistake kind)."""
    fr = np.asarray(freq, dtype=float)
    ev = np.asarray(ev, dtype=float)
    ok = ~np.isnan(ev)
    if not ok[ci]:
        return 0.0, int(np.argmax(fr)), ""
    w = np.where(ok, fr, 0.0)
    w = w / w.sum() if w.sum() > 0 else ok / ok.sum()
    ev_mix = float(np.nansum(w * np.where(ok, ev, 0.0)))
    loss = max(0.0, ev_mix - float(ev[ci]))
    main = int(np.argmax(np.where(ok, fr, -1)))
    fold = sum(fr[i] for i, k in enumerate(kinds) if k == "F")
    kind = ""
    if loss > 1e-12:
        if kinds[ci] == "F" and fold < 0.5:
            kind = "Too tight"
        elif kinds[ci] != "F" and fold > 0.5:
            kind = "Too loose"
        else:
            kind = "Wrong action / size"
    return loss, main, kind


def _bb_mult(x: float, nd=2) -> float:
    return round(x, nd)


def tree_for(h: Hand, t: Tournament, until: int, minimal: bool = False) -> TreeSettings:
    """Tree settings that contain the real line: the actual sizes plus the usual alternatives
    (minimal: only the sizes actually used, plus all-in, at most 3 players per pot)."""
    order = [p.name for p in t.table]
    pos = dict(zip(order, position_names(len(order))))
    bb = h.bb
    eff = sorted((p.stack for p in t.table), reverse=True)
    deep = (eff[1] if len(eff) > 1 else eff[0]) / bb
    st = preset_settings("Standard (open, 3-bet, shove)" if deep < 40 else "Deep (open, 3-bet, 4-bet)")
    st.max_nodes = 600_000
    if minimal:
        st.open_sizes, st.sb_open_sizes, st.iso_sizes = [], [], []
        st.threebet_ip, st.threebet_oop, st.fourbet, st.limp_raise = [], [], [], []
    max_bet, raises, limpers, callers = bb, 0, 0, 0
    limped: set[str] = set()
    vol: set[str] = set()
    opens: dict[str, list[float]] = {}
    for a in h.actions[:until]:
        if a.kind == "F" or a.kind == "X":
            continue
        if a.to <= max_bet + 1e-6:                     # call / limp
            if raises == 0 and a.player != h.bb_player:
                limpers += 1
                limped.add(a.player)
                if pos.get(a.player) != "SB":
                    st.limp = "all"
            elif a.player not in vol:
                callers += 1
            vol.add(a.player)
            continue
        is_allin = a.allin
        if not is_allin:
            if raises == 0 and limpers == 0:
                opens.setdefault(pos.get(a.player, ""), []).append(_bb_mult(a.to / bb))
            elif raises == 0:
                st.iso_sizes = sorted(set(st.iso_sizes + [_bb_mult(a.to / bb - st.iso_per_limper * limpers)]))
            elif a.player in limped and raises == 1:
                st.limp_raise = sorted(set(st.limp_raise + [_bb_mult(a.to / max_bet)]))
                st.allow_limp_raise = True
            elif raises == 1:
                m = (a.to - st.threebet_per_caller * max_bet * callers) / max_bet
                m = _bb_mult(max(m, 1.5))
                st.threebet_ip = sorted(set(st.threebet_ip + [m]))
                st.threebet_oop = sorted(set(st.threebet_oop + [m]))
            else:
                st.fourbet = sorted(set(st.fourbet + [_bb_mult(a.to / max_bet)]))
        raises += 1
        callers = 0
        vol.add(a.player)
        max_bet = a.to
    lead = []
    for a in h.actions[:until]:
        if a.kind != "F":
            break
        lead.append(pos.get(a.player, ""))
    st.fold_first = [x for x in lead if x]
    for p, sizes in opens.items():
        base = st.sb_open_sizes if p == "SB" else st.open_sizes
        st.position_opens[p] = sorted(set(base + sizes))
    st.max_raises = max(st.max_raises, min(raises + 1, 4))
    hero_in = h.hero in vol
    st.max_players = 3 if minimal else int(min(5, max(3, len(vol) + (0 if hero_in else 1))))
    if any(a.kind in ("C",) and a.to <= bb + 1e-6 for a in h.actions[:until]):
        st.allow_cold_call = True
    return st


# ---------------------------------------------------------------- follow the line
def _pick(nd, a, max_bet_now: float, level: float) -> int | None:
    kinds = nd.kinds
    if a.kind == "F":
        return kinds.index("F") if "F" in kinds else None
    if a.kind == "X":
        return kinds.index("X") if "X" in kinds else None
    if a.to <= max_bet_now + 1e-6:                     # call (maybe all-in)
        for k in ("C", "L"):
            if k in kinds:
                return kinds.index(k)
        if "A" in kinds:
            return kinds.index("A")
        return None
    # raise / all-in: nearest raise size, all-in when the player shoved or nearly did
    cand = [i for i, k in enumerate(kinds) if k in ("R", "A")]
    if not cand:
        return None
    if a.allin or a.to >= level - 1e-6:
        return next((i for i in cand if kinds[i] == "A"), cand[-1])
    return min(cand, key=lambda i: abs(math.log(max(nd.amounts[i], 1e-9) / max(a.to, 1e-9))))


def follow(solver: PreflopSolver, h: Hand, last: int):
    """Walk the real actions up to index ``last``; yield (action index, node id, child index)."""
    tree = solver.tree
    names = tree.spot.names
    nid = 0
    out = []
    for ai, a in enumerate(h.actions[: last + 1]):
        nd = tree.nodes[nid]
        if nd.terminal >= 0:
            return out, f"the hand ended in the tree before {a.player} acted"
        if names[nd.player] != a.player:
            return out, f"expected {names[nd.player]} to act, the hand has {a.player}"
        seat = nd.player
        max_bet_now = max(nd.bets)
        level = nd.bets[seat] + nd.behind[seat]
        ci = _pick(nd, a, max_bet_now, level)
        if ci is None:
            return out, f"{a.player}'s action ({a.kind} {a.to / h.bb:.2f}bb) isn't in the tree"
        out.append((ai, nid, ci))
        nid = nd.children[ci]
    return out, None


# ---------------------------------------------------------------- situation labels
def situation(h: Hand, upto: int, hero: str, pos: str) -> str:
    raises, limps, allin_raise, hero_vol, hero_raised = 0, 0, False, False, False
    max_bet = h.bb
    for a in h.actions[:upto]:
        if a.kind in ("F", "X"):
            continue
        if a.to <= max_bet + 1e-6:
            if raises == 0 and a.player != h.bb_player:
                limps += 1
            if a.player == hero:
                hero_vol = True
            continue
        raises += 1
        allin_raise = a.allin
        max_bet = a.to
        if a.player == hero:
            hero_raised = True
            hero_vol = True
    if raises == 0 and limps == 0:
        return "SB unopened (blind vs blind)" if pos == "SB" else "Unopened"
    if raises == 0:
        return "Facing limp(s)"
    if hero_raised:
        return "Facing a 3-bet shove" if allin_raise else "Facing a 3-bet"
    if hero_vol:
        return "Limped, facing a raise"
    if raises == 1:
        return "Facing a shove" if allin_raise else "Facing an open"
    return "Facing a 3-bet shove (cold)" if allin_raise else "Facing a 3-bet (cold)"


# ---------------------------------------------------------------- grading
@dataclass
class GradeOptions:
    accuracy: str = "Fast"
    threads: int = 0
    max_depth_bb: float = 60.0
    library: bool = False          # don't fill the solve library with every graded hand


def grade_hand(h: Hand, ctx: TourneyContext, opt: GradeOptions, stop=None) -> HandResult:
    import time as _time
    t0 = _time.perf_counter()
    R = lambda status, reason="", d=None: HandResult(h.key, VERSION, status, reason, d or [],  # noqa: E731
                                                     _time.perf_counter() - t0)
    hero = h.hero
    hero_idx = [i for i, a in enumerate(h.actions) if a.player == hero]
    if not hero_idx:
        return R("skipped", "No decision (walk or all-in from the blinds)")
    if len(h.hero_cards) != 2:
        return R("skipped", "Hero's cards aren't in the hand history")
    p = ctx.problem()
    if p:
        return R("skipped", p)
    if ctx.secs(h) < ctx.rebuy_end:
        return R("skipped", "Rebuy period (busting costs a rebuy, not your tournament)")
    order = action_order(h)
    if order is None:
        return R("skipped", "No small blind posted (dead blind); not supported yet")
    if len(order) > 9:
        return R("skipped", "More than 9 players")
    bb = h.bb
    stack = {s.name: s.stack for s in h.seats}
    others = sorted((stack[n] for n in order if n != hero), reverse=True)
    eff = min(stack[hero], others[0]) / bb
    if eff > opt.max_depth_bb:
        return R("skipped", f"Deeper than {opt.max_depth_bb:g}bb effective ({eff:.0f}bb)")
    left, q = ctx.players_left(h)
    t = build_tournament(h, ctx, left)
    last = hero_idx[-1]
    st = tree_for(h, t, last + 1)
    ss = SolveSettings(**{**ACCURACY[opt.accuracy], "threads": opt.threads, "library": opt.library,
                          "min_seconds": 0.0})
    solver = PreflopSolver(t, st, ss)
    try:
        solver.build()
    except TreeTooBig:
        st.max_players = 3
        st.fourbet = st.fourbet[-1:]
        solver = PreflopSolver(t, st, ss)
        try:
            solver.build()
        except (TreeTooBig, ValueError) as exc:
            return R("skipped", f"Spot too big for the tree: {exc}")
    except ValueError as exc:
        return R("skipped", str(exc).splitlines()[0])
    if multiway_pots(solver) > MAX_MULTIWAY:
        st = tree_for(h, t, last + 1, minimal=True)
        solver = PreflopSolver(t, st, ss)
        try:
            solver.build()
        except (TreeTooBig, ValueError) as exc:
            return R("skipped", f"Spot too big for the tree: {exc}")
        if multiway_pots(solver) > MAX_MULTIWAY:
            return R("skipped", "Too many multiway pots to solve quickly (limped / multiway spot)")
    path, err = follow(solver, h, last)
    if err:
        return R("failed", f"Couldn't follow the action: {err}")
    if stop is not None and stop.is_set():
        return R("failed", "stopped")
    solver.run()
    if stop is not None and stop.is_set():
        return R("failed", "stopped")
    res = solver.results_ or solver.results()
    hc = hand_class(h.hero_cards)
    names = solver.tree.spot.names
    pos_of = dict(zip(names, solver.tree.spot.positions))
    pos = pos_of[hero]
    decisions = []
    cost = ctx.buyin_cost or 1.0
    for ai, nid, ci in path:
        if h.actions[ai].player != hero:
            continue
        nd = solver.tree.nodes[nid]
        ev = np.asarray(res.ev[nid][:, hc], dtype=float)
        fr = np.asarray(res.strategy[nid][:, hc], dtype=float)
        ok = ~np.isnan(ev)
        if not ok.any():
            continue
        loss, best, kind = score(nd.kinds, fr, ev, ci)
        line = solver.tree.describe(nid)
        decisions.append(Decision(
            key=h.key, tournament=f"{h.site}:{h.tournament_id}", site=h.site, time=h.time, hand_id=h.hand_id,
            hand=cards.NAMES[hc], cards=" ".join(h.hero_cards), position=pos, players=len(order),
            stack_bb=round(stack[hero] / bb, 2), eff_bb=round(eff, 2), players_left=left, left_quality=q,
            paid=ctx.paid, stage=ctx.stage(left, h.table_size), satellite=ctx.satellite,
            situation=situation(h, ai, hero, pos), line=line or "(first to act)",
            chosen=nd.actions[ci], best=nd.actions[best],
            options=[(nd.actions[i], round(float(fr[i]), 4), round(float(ev[i]), 6) if ok[i] else None)
                     for i in range(len(nd.actions))],
            chosen_freq=round(float(fr[ci]), 4), ev_loss=round(loss, 6), loss_buyins=round(loss / cost, 6),
            mistake_kind=kind, node_path=solver.node_path(nid), ko=t.ko if t.has_bounties else "",
            bounties=_bounty_text(t, pos_of, hero, ctx) if t.has_bounties else "",
        ))
    return R("graded", "", [d.to_dict() for d in decisions])
