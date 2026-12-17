"""Hand history and tournament summary readers.

* OHH (Open Hand History, JSON; PokerTracker exports it for every site)
* OTS (Open Tournament Summary, JSON)
* CoinPoker's own text hand histories
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

from .model import Act, Hand, Seat, TourneyInfo

BOUNTY_WORDS = re.compile(r"\b(pko|ko|bounty|bounties|knockout|mystery)\b", re.I)
SAT_WORDS = re.compile(r"\b(satellite|sat|qualifier|ticket|step)\b", re.I)


def _json_objects(text: str):
    dec = json.JSONDecoder()
    i, n = 0, len(text)
    while i < n:
        while i < n and text[i].isspace():
            i += 1
        if i >= n:
            break
        obj, i = dec.raw_decode(text, i)
        yield obj


def _read(path) -> str:
    return Path(path).read_text(encoding="utf-8-sig", errors="replace")


def _site_name(site: str, network: str = "") -> str:
    s = f"{site} {network}".lower()
    if "yatahay" in s or "winning" in s or "wpn" in s or "americas" in s or "acr" in s:
        return "ACR"
    if "coin" in s:
        return "CoinPoker"
    return site or network or "Unknown"


# ---------------------------------------------------------------- OHH
def read_ohh(path) -> list[Hand]:
    hands = []
    for obj in _json_objects(_read(path)):
        h = obj.get("ohh", obj)
        if h.get("game_type", "Holdem") != "Holdem" or h.get("bet_limit", {}).get("bet_type", "NL") != "NL":
            continue
        ti = h.get("tournament_info") or {}
        tid = str(ti.get("tournament_number") or "")
        if not tid:
            continue  # cash game
        pl = {p["id"]: p for p in h["players"]}
        name = {i: p["name"] for i, p in pl.items()}
        hero_id = h.get("hero_player_id")
        if hero_id not in pl:
            continue
        rounds = h.get("rounds") or []
        pre = next((r for r in rounds if r.get("street") == "Preflop"), {"actions": []})
        bet = {i: 0.0 for i in pl}
        stack_left = {i: float(pl[i]["starting_stack"]) for i in pl}
        ante_payers, ante_amt, sb_posted = [], 0.0, False
        sb_player = bb_player = ""
        acts: list[Act] = []
        hero_cards: list[str] = []
        max_bet = 0.0
        for a in pre.get("actions", []):
            k = a["action"]
            pid = a.get("player_id")
            amt = float(a.get("amount") or 0.0)
            if k == "Post Ante":
                ante_payers.append(pid)
                ante_amt = max(ante_amt, amt)
                stack_left[pid] -= amt
                continue
            if k in ("Post SB", "Post BB", "Post Dead", "Straddle", "Post Extra Blind"):
                if k == "Post SB":
                    sb_posted, sb_player = True, name[pid]
                elif k == "Post BB" and not bb_player:
                    bb_player = name[pid]
                bet[pid] += amt
                stack_left[pid] -= amt
                max_bet = max(max_bet, bet[pid])
                continue
            if k == "Dealt Cards":
                if pid == hero_id:
                    hero_cards = list(a.get("cards") or [])
                continue
            allin = bool(a.get("is_allin"))
            if k == "Fold":
                acts.append(Act(name[pid], "F"))
            elif k == "Check":
                acts.append(Act(name[pid], "X"))
            elif k in ("Call", "Bet", "Raise"):
                bet[pid] += amt
                stack_left[pid] -= amt
                allin = allin or stack_left[pid] <= 1e-6
                to = bet[pid]
                if to <= max_bet + 1e-6:
                    acts.append(Act(name[pid], "A" if allin else "C", to, allin))
                else:
                    acts.append(Act(name[pid], "A" if allin else "R", to, allin))
                    max_bet = to
        # busts: chips after the hand = start - everything put in + everything won
        final = {i: float(pl[i]["starting_stack"]) for i in pl}
        for r in rounds:
            for a in r.get("actions", []):
                if a.get("player_id") in final and a["action"] in (
                        "Post Ante", "Post SB", "Post BB", "Post Dead", "Straddle", "Post Extra Blind",
                        "Call", "Bet", "Raise"):
                    final[a["player_id"]] -= float(a.get("amount") or 0)
        put = {i: float(pl[i]["starting_stack"]) - final[i] for i in pl}
        if len(put) >= 2:      # OHH doesn't list the uncalled part of the last bet coming back
            top = sorted(put.items(), key=lambda kv: -kv[1])
            final[top[0][0]] += max(0.0, top[0][1] - top[1][1])
        for pot in h.get("pots", []):
            for w in pot.get("player_wins", []):
                if w.get("player_id") in final:
                    final[w["player_id"]] += float(w.get("win_amount") or 0)
        busted = [name[i] for i, v in final.items() if v <= 1e-6]
        each = len(ante_payers) > 1
        bounty = bool(h.get("tournament_bounties")) or any(float(p.get("player_bounty") or 0) > 0
                                                           for p in h["players"])
        site = _site_name(h.get("site_name", ""), h.get("network_name", ""))
        hands.append(Hand(
            site=site, tournament_id=tid, tournament_name=str(ti.get("name") or ""),
            hand_id=str(h.get("game_number")), time=str(h.get("start_date_utc", ""))[:19],
            table=str(h.get("table_name", "")), table_size=int(h.get("table_size") or len(pl)),
            sb=float(h.get("small_blind_amount") or 0), bb=float(h.get("big_blind_amount") or 0),
            ante=float(h.get("ante_amount") or ante_amt or 0), ante_type="each" if each or not ante_payers else "bb",
            button_seat=int(h.get("dealer_seat") or 0),
            seats=[Seat(p["name"], int(p["seat"]), float(p["starting_stack"]), float(p.get("player_bounty") or 0))
                   for p in h["players"]],
            hero=name[hero_id], hero_cards=hero_cards, actions=acts, sb_posted=sb_posted, bounty=bounty,
            sb_player=sb_player, bb_player=bb_player,
            busted=busted,
        ))
    return hands


# ---------------------------------------------------------------- OTS
def read_ots(path) -> list[TourneyInfo]:
    out = []
    for obj in _json_objects(_read(path)):
        o = obj.get("ots", obj)
        fins = o.get("tournament_finishes_and_winnings") or []
        fins = sorted(fins, key=lambda f: f.get("finish_position") or 10 ** 9)
        payouts = []
        for f in fins:
            v = float(f.get("prize") or 0) + float(f.get("ticket_value") or 0)
            if v <= 0:
                break
            payouts.append(v)
        flags = [str(x).lower() for x in (o.get("flags") or [])]
        name = str(o.get("tournament_name") or "")
        hero = str(o.get("hero_player_name") or "")
        finishes = {str(f["player_name"]): int(f["finish_position"]) for f in fins
                    if f.get("player_name") and f.get("finish_position")}
        tickets = any(float(f.get("ticket_value") or 0) > 0 for f in fins)
        equal_top = len(payouts) >= 2 and len({round(p, 2) for p in payouts[: max(2, len(payouts) - 1)]}) == 1
        out.append(TourneyInfo(
            site=_site_name(o.get("site_name", ""), o.get("network_name", "")),
            tournament_id=str(o.get("tournament_number") or ""), name=name,
            start=str(o.get("start_date_utc") or "")[:19],
            buyin=float(o.get("buyin_amount") or 0), fee=float(o.get("fee_amount") or 0),
            entries=int(o.get("player_count") or 0), players=len(finishes),
            prize_pool=float(o.get("prize_pool") or sum(payouts)), payouts=payouts, finishes=finishes,
            hero_finish=int(finishes.get(hero, 0)) if hero in finishes else 0,
            rebuy=any("rebuy" in f or "addon" in f or "add-on" in f for f in flags) or "rebuy" in name.lower(),
            bounty=float(o.get("bounty_value_amount") or 0) > 0 or any("bounty" in f or "knockout" in f for f in flags)
            or bool(BOUNTY_WORDS.search(name)),
            satellite=tickets or equal_top or bool(SAT_WORDS.search(name)),
            ko_type=("mystery" if re.search(r"mystery", name, re.I) else
                     ("pko" if float(o.get("bounty_value_amount") or 0) > 0 or BOUNTY_WORDS.search(name) else "")),
            bounty_start=float(o.get("bounty_value_amount") or 0),
            starting_stack=float(o.get("initial_stack") or 0),
            source="summary",
        ))
    return [x for x in out if x.tournament_id]


# ---------------------------------------------------------------- CoinPoker text
_CP_HEAD = re.compile(r"CoinPoker Hand #(\d+): NLH \(([\d.,]+)/([\d.,]+)(?:/([\d.,]+))?\) "
                      r"(\d{4}/\d\d/\d\d \d\d:\d\d:\d\d) ?(\w+)?")
_CP_TOUR = re.compile(r"Tournament '(.*)' '(\d+)' (\d+)-max Seat #(\d+) is the button")
_CP_SEAT = re.compile(r"Seat (\d+): (.+?) \(([\d.,]+) in chips\)")
TZ = {"CST": -6, "CDT": -5, "EST": -5, "EDT": -4, "MST": -7, "MDT": -6, "PST": -8, "PDT": -7, "UTC": 0, "GMT": 0,
      "CET": 1, "CEST": 2}


def _num(s: str) -> float:
    return float(s.replace(",", ""))


def read_coinpoker(path) -> list[Hand]:
    text = _read(path)
    blocks = [b for b in re.split(r"\n\s*\n(?=CoinPoker Hand)", text.strip()) if b.startswith("CoinPoker Hand")]
    hands = []
    for b in blocks:
        lines = b.splitlines()
        m = _CP_HEAD.match(lines[0])
        t = _CP_TOUR.match(lines[1]) if len(lines) > 1 else None
        if not m or not t:
            continue
        sb, bb = _num(m.group(2)), _num(m.group(3))
        ante = _num(m.group(4)) if m.group(4) else 0.0
        local = datetime.strptime(m.group(5), "%Y/%m/%d %H:%M:%S")
        utc = local - timedelta(hours=TZ.get((m.group(6) or "UTC").upper(), 0))
        seats = []
        i = 2
        while i < len(lines) and (sm := _CP_SEAT.match(lines[i])):
            seats.append(Seat(sm.group(2), int(sm.group(1)), _num(sm.group(3))))
            i += 1
        stack = {s.name: s.stack for s in seats}
        bet = {s.name: 0.0 for s in seats}
        ante_payers, sb_posted, hero_cards = [], False, []
        sb_player = bb_player = ""
        acts: list[Act] = []
        max_bet = 0.0
        hero = "Hero"
        pre = True
        for ln in lines[i:]:
            if ln.startswith("*** FLOP") or ln.startswith("*** SUMMARY") or ln.startswith("*** SHOWDOWN"):
                pre = False
                if not ln.startswith("*** FLOP"):
                    break
                continue
            if ln.startswith("Dealt to "):
                dm = re.match(r"Dealt to (.+?) \[(.+)\]", ln)
                if dm:
                    hero = dm.group(1)
                    hero_cards = dm.group(2).split()
                continue
            am = re.match(r"(.+?): (posts ante|posts small blind|posts big blind|folds|checks|calls|bets|raises|ALLIN|RETURN)"
                          r"(?: ([\d.,]+))?(?: to ([\d.,]+))?", ln)
            if not am or not pre:
                continue
            who, verb = am.group(1), am.group(2)
            amt = _num(am.group(3)) if am.group(3) else 0.0
            if who not in stack:
                continue
            if verb == "posts ante":
                ante_payers.append(who)
                stack[who] -= amt
            elif verb in ("posts small blind", "posts big blind"):
                if verb == "posts small blind":
                    sb_posted, sb_player = True, who
                elif not bb_player:
                    bb_player = who
                bet[who] += amt
                stack[who] -= amt
                max_bet = max(max_bet, bet[who])
            elif verb == "folds":
                acts.append(Act(who, "F"))
            elif verb == "checks":
                acts.append(Act(who, "X"))
            elif verb in ("calls", "bets", "raises", "ALLIN"):
                if verb == "raises" and am.group(4):
                    to = _num(am.group(4))
                    add = to - bet[who]
                else:
                    add = amt          # calls X / ALLIN X: X more chips
                    to = bet[who] + add
                bet[who] = to
                stack[who] -= add
                allin = verb == "ALLIN" or stack[who] <= 1e-6
                if to <= max_bet + 1e-6:
                    acts.append(Act(who, "A" if allin else "C", to, allin))
                else:
                    acts.append(Act(who, "A" if allin else "R", to, allin))
                    max_bet = to
            elif verb == "RETURN":
                pass
        # busts: chips after the hand from every street
        final = {s.name: s.stack for s in seats}
        tot = {s.name: 0.0 for s in seats}       # total bet this street
        for ln in lines[i:]:
            if ln.startswith("*** "):
                tot = {k: 0.0 for k in tot}
                continue
            am = re.match(r"(.+?): (posts ante|posts small blind|posts big blind|calls|bets|raises|ALLIN|RETURN)"
                          r"(?: ([\d.,]+))?(?: to ([\d.,]+))?", ln)
            cm = re.match(r"(.+?) collected ([\d.,]+) from", ln)
            if cm and cm.group(1) in final:
                final[cm.group(1)] += _num(cm.group(2))
                continue
            if not am or am.group(1) not in final:
                continue
            who, verb = am.group(1), am.group(2)
            amt = _num(am.group(3)) if am.group(3) else 0.0
            if verb == "posts ante":
                final[who] -= amt
            elif verb == "RETURN":
                final[who] += amt
            elif verb == "raises" and am.group(4):
                add = _num(am.group(4)) - tot[who]
                final[who] -= add
                tot[who] += add
            else:
                final[who] -= amt
                if verb != "posts ante":
                    tot[who] += amt
        busted = [k for k, v in final.items() if v <= 1e-6]
        name = t.group(1)
        hands.append(Hand(
            site="CoinPoker", tournament_id=t.group(2), tournament_name=name, hand_id=m.group(1),
            time=utc.replace(tzinfo=None).isoformat(timespec="seconds"), table=t.group(2),
            table_size=int(t.group(3)), sb=sb, bb=bb, ante=ante,
            ante_type="each" if len(ante_payers) > 1 or not ante_payers else "bb",
            button_seat=int(t.group(4)), seats=seats, hero=hero, hero_cards=hero_cards, actions=acts,
            sb_posted=sb_posted, bounty=bool(BOUNTY_WORDS.search(name)), busted=busted,
            sb_player=sb_player, bb_player=bb_player,
        ))
    return hands


# ---------------------------------------------------------------- any file
def sniff(path) -> str:
    head = _read(path)[:4000]
    if '"ots"' in head:
        return "ots"
    if '"ohh"' in head:
        return "ohh"
    if head.lstrip().startswith("CoinPoker Hand"):
        return "coinpoker"
    return "unknown"


def read_any(path) -> tuple[list[Hand], list[TourneyInfo]]:
    kind = sniff(path)
    if kind == "ohh":
        return read_ohh(path), []
    if kind == "ots":
        return [], read_ots(path)
    if kind == "coinpoker":
        return read_coinpoker(path), []
    raise ValueError(f"{Path(path).name}: not a hand history or tournament summary this version can read "
                     "(OHH, OTS or CoinPoker text).")


def parse_time(s: str) -> datetime:
    return datetime.fromisoformat(s[:19]).replace(tzinfo=timezone.utc)
