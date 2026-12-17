import json
import threading

import pytest

from icmbrahzzer.leaks import report
from icmbrahzzer.leaks.context import TourneyContext
from icmbrahzzer.leaks.grade import GradeOptions, action_order, grade_hand, hand_class
from icmbrahzzer.leaks.readers import read_any, read_coinpoker, read_ohh, read_ots, sniff
from icmbrahzzer.leaks.store import Store
from icmbrahzzer.solver import cards


# ------------------------------------------------------------------ fixtures (made-up hands)
def ohh_hand(num, time, players, actions, hero_id, dealer, sb=500, bb=1000, ante=125, pots=None, tid="9001"):
    pre = [{"action_number": i + 1, "player_id": p, "action": a, "amount": float(amt), "is_allin": bool(al),
            **({"cards": c} if c else {})} for i, (p, a, amt, al, c) in enumerate(actions)]
    return {"ohh": {
        "spec_version": "1.2.2", "site_name": "Yatahay Network", "network_name": "Yatahay Network",
        "game_type": "Holdem", "bet_limit": {"bet_type": "NL", "bet_cap": 0}, "table_size": 6,
        "game_number": str(num), "start_date_utc": time, "table_name": "Table '1'", "dealer_seat": dealer,
        "small_blind_amount": sb, "big_blind_amount": bb, "ante_amount": ante, "hero_player_id": hero_id,
        "tournament_bounties": [], "tournament_rebuys": [],
        "tournament_info": {"tournament_number": tid, "name": "", "type": "STT", "buyin_amount": 0.0},
        "players": [{"id": i, "seat": s, "name": n, "starting_stack": float(st), "player_bounty": 0.0}
                    for i, (s, n, st) in enumerate(players)],
        "rounds": [{"id": 0, "street": "Preflop", "cards": [], "actions": pre}],
        "pots": pots or [],
    }}


def ante_and_blinds(n, sbp, bbp, ante=125, sb=500, bb=1000):
    out = [(i, "Post Ante", ante, False, None) for i in range(n)]
    return out + [(sbp, "Post SB", sb, False, None), (bbp, "Post BB", bb, False, None)]


PLAYERS3 = [(1, "Alice", 5000), (3, "Hero1", 6000), (5, "Bob", 9000)]   # dealer seat 1: Alice BU, Hero1 SB, Bob BB


def write_fixture(tmp_path):
    hands = []
    # 1) Alice (BU) shoves, Hero1 (SB) folds AA: a huge mistake
    hands.append(ohh_hand(1, "2026-12-01T20:00:00", PLAYERS3, ante_and_blinds(3, 1, 2) + [
        (1, "Dealt Cards", 0, False, ["Ah", "Ad"]),
        (0, "Raise", 4875, True, None), (1, "Fold", 0, False, None), (2, "Fold", 0, False, None)],
        hero_id=1, dealer=1,
        pots=[{"number": 0, "amount": 7375, "player_wins": [{"player_id": 0, "win_amount": 7375}]}]))
    # 2) Alice shoves, Hero1 calls with AA and Bob busts later? keep simple: Hero1 calls, wins
    hands.append(ohh_hand(2, "2026-12-01T20:01:00", PLAYERS3, ante_and_blinds(3, 1, 2) + [
        (1, "Dealt Cards", 0, False, ["Kh", "Kd"]),
        (0, "Raise", 4875, True, None), (1, "Call", 4375, False, None), (2, "Fold", 0, False, None)],
        hero_id=1, dealer=1,
        pots=[{"number": 0, "amount": 11125, "player_wins": [{"player_id": 1, "win_amount": 11125}]}]))
    p = tmp_path / "hands.ohh"
    p.write_text("\n".join(json.dumps(h, indent=1) for h in hands), encoding="utf-8")
    ots = {"ots": {"tournament_number": "9001", "tournament_name": "Test 4-max", "site_name": "Yatahay Network",
                   "start_date_utc": "2026-12-01T19:00:00", "hero_player_name": "Hero", "player_count": 4,
                   "buyin_amount": 10.0, "fee_amount": 1.0, "prize_pool": 40.0, "flags": [],
                   "bounty_value_amount": 0.0,
                   "tournament_finishes_and_winnings": [
                       {"finish_position": 1, "player_name": "Bob", "prize": 26.0, "ticket_value": 0},
                       {"finish_position": 2, "player_name": "Hero1", "prize": 14.0, "ticket_value": 0},
                       {"finish_position": 3, "player_name": "Alice", "prize": 0.0, "ticket_value": 0},
                       {"finish_position": 4, "player_name": "Zed", "prize": 0.0, "ticket_value": 0}]}}
    q = tmp_path / "sum.ots"
    q.write_text(json.dumps(ots), encoding="utf-8")
    return p, q


CP = """CoinPoker Hand #1001: NLH (100/200/25) 2026/12/10 17:55:00 CST
Tournament '₮1.10 Hyper' '555' 6-max Seat #1 is the button
Seat 1: aaaa1111 (3,000 in chips)
Seat 2: bbbb2222 (4,000.50 in chips)
Seat 3: Hero (5,000 in chips)
aaaa1111: posts ante 25
bbbb2222: posts ante 25
Hero: posts ante 25
bbbb2222: posts small blind 100
Hero: posts big blind 200
*** HOLE CARDS ***
Dealt to aaaa1111
Dealt to bbbb2222
Dealt to Hero [Js Ks]
aaaa1111: raises 200 to 400
bbbb2222: folds
Hero: raises 700 to 1,100
aaaa1111: ALLIN 2,575
Hero: calls 1,875
*** FLOP *** [7c 7d 4s]
*** TURN *** [7c 7d 4s] [Ac]
*** RIVER *** [7c 7d 4s Ac] [9h]
*** SHOWDOWN ***
aaaa1111: shows [Ad Kc] (Two Pair)
aaaa1111 collected 6,075 from pot
Hero: shows [Js Ks] (One Pair)
*** SUMMARY ***
Total pot 6,075
Seat 1: aaaa1111 showed [Ad Kc] and won (6,075) with Two Pair
Seat 3: Hero showed [Js Ks] and lost with One Pair


CoinPoker Hand #1002: NLH (100/200/25) 2026/12/10 17:56:00 CST
Tournament '₮1.10 Collision 6-Max PKO' '556' 6-max Seat #3 is the button
Seat 1: cccc (3,000 in chips)
Seat 3: Hero (5,000 in chips)
cccc: posts ante 25
Hero: posts ante 25
Hero: posts small blind 100
cccc: posts big blind 200
*** HOLE CARDS ***
Dealt to cccc
Dealt to Hero [2c 7d]
Hero: folds
cccc: RETURN 100
*** SHOWDOWN ***
cccc collected 250 from pot
*** SUMMARY ***
"""


# ------------------------------------------------------------------ readers
def test_ohh_amounts_are_chips_added_and_busts_count_uncalled_chips(tmp_path):
    p, q = write_fixture(tmp_path)
    assert sniff(p) == "ohh" and sniff(q) == "ots"
    hs = read_ohh(p)
    assert len(hs) == 2 and hs[0].site == "ACR"
    h = hs[1]
    assert h.ante_type == "each" and h.sb_player == "Hero1" and h.bb_player == "Bob"
    assert [(a.player, a.kind) for a in h.actions] == [("Alice", "A"), ("Hero1", "C"), ("Bob", "F")]
    assert h.actions[0].to == 4875 and h.actions[1].to == 4875
    assert h.busted == ["Alice"]               # Hero1 covered Alice
    assert hs[0].busted == []                  # nobody went broke when Alice's shove got folds


def test_ots_reads_payouts_and_finishes(tmp_path):
    _, q = write_fixture(tmp_path)
    t = read_ots(q)[0]
    assert t.payouts == [26.0, 14.0] and t.entries == 4 and t.buyin == 10 and t.fee == 1
    assert t.finishes["Hero1"] == 2 and not t.bounty and not t.satellite


def test_coinpoker_allin_is_extra_chips_and_time_is_utc(tmp_path):
    f = tmp_path / "cp.txt"
    f.write_text(CP, encoding="utf-8")
    assert sniff(f) == "coinpoker"
    hs = read_coinpoker(f)
    assert len(hs) == 2
    h = hs[0]
    assert h.time == "2026-12-10T23:55:00" and h.ante == 25 and h.ante_type == "each"
    assert [(a.player, a.kind, a.to) for a in h.actions] == [
        ("aaaa1111", "R", 400), ("bbbb2222", "F", 0), ("Hero", "R", 1100), ("aaaa1111", "A", 2975),
        ("Hero", "C", 2975)]
    assert h.hero_cards == ["Js", "Ks"] and h.busted == []
    assert not h.bounty and hs[1].bounty     # "PKO" in the name
    assert action_order(h) == ["aaaa1111", "bbbb2222", "Hero"]


def test_unknown_file_is_refused(tmp_path):
    f = tmp_path / "x.txt"
    f.write_text("hello", encoding="utf-8")
    with pytest.raises(ValueError):
        read_any(f)


# ------------------------------------------------------------------ context
def test_players_left_from_finishes(tmp_path):
    p, q = write_fixture(tmp_path)
    ctx = TourneyContext(read_ohh(p), read_ots(q)[0])
    assert ctx.hero == "Hero1" and ctx.hero_finish == 2 and ctx.paid == 2
    # Alice busted in hand 2 finishing 3rd, so 3 were left at hands 1 and 2
    assert ctx.players_left(ctx.hands[1])[0] == 3
    assert ctx.problem() is None and ctx.stage(3, 6) == "Final table"


# ------------------------------------------------------------------ grading
def test_hand_class_matches_solver_names():
    assert cards.NAMES[hand_class(["Ah", "Ad"])] == "AA"
    assert cards.NAMES[hand_class(["Ks", "Js"])] == "KJs"
    assert cards.NAMES[hand_class(["7d", "2c"])] == "72o"


def test_folding_aces_to_a_shove_is_a_big_mistake(tmp_path):
    p, q = write_fixture(tmp_path)
    ctx = TourneyContext(read_ohh(p), read_ots(q)[0])
    opt = GradeOptions(accuracy="Fast", threads=2)
    r = grade_hand(ctx.hands[0], ctx, opt)
    assert r.status == "graded", r.reason
    d = r.decisions[0]
    assert d["hand"] == "AA" and d["position"] == "SB" and d["situation"] == "Facing a shove"
    assert d["chosen"] == "Fold" and d["best"] != "Fold" and d["mistake_kind"] == "Too tight"
    assert d["loss_buyins"] > 0.2
    r2 = grade_hand(ctx.hands[1], ctx, opt)
    d2 = r2.decisions[0]
    assert r2.status == "graded" and d2["chosen"].startswith("Call") and d2["loss_buyins"] < 0.01  # KK calls


def test_pko_is_graded_with_bounties_and_mystery_is_skipped(tmp_path):
    from icmbrahzzer.leaks.model import TourneyInfo
    f = tmp_path / "cp.txt"
    f.write_text(CP, encoding="utf-8")
    hs = read_coinpoker(f)
    ctx0 = TourneyContext([hs[0]])          # no summary: needs entries / payouts
    assert "Needs tournament info" in grade_hand(hs[0], ctx0, GradeOptions()).reason
    pko = TourneyContext([hs[1]])
    assert pko.ko == "pko" and pko.bounty_start == pytest.approx(0.5)     # ₮1.10 -> $0.50 bounty
    assert "Needs tournament info" in pko.problem()
    info = TourneyInfo(site="CoinPoker", tournament_id="556", name="₮1.10 Collision 6-Max PKO", entries=60,
                       hero_finish=40, source="user")
    pko = TourneyContext([hs[1]], info)
    assert pko.problem() is None and pko.prize_pool == pytest.approx(30.0)   # 60 x $0.50 to the prize pool
    r = grade_hand(hs[1], pko, GradeOptions(threads=2))
    assert r.status == "graded", r.reason
    d = r.decisions[0]
    assert d["ko"] == "pko" and "you $0.50" in d["bounties"]
    info.ko_type = "mystery"
    assert "Mystery" in TourneyContext([hs[1]], info).problem()


# ------------------------------------------------------------------ store + report
def test_store_imports_grades_and_reports(tmp_path):
    p, q = write_fixture(tmp_path)
    f = tmp_path / "cp.txt"
    f.write_text(CP, encoding="utf-8")
    st = Store(tmp_path / "data")
    r = st.import_files([p, q, f])
    assert r["hands"] == 4 and r["summaries"] == 1 and not r["errors"]
    assert st.import_files([p])["hands"] == 0            # no duplicates
    st.grade(GradeOptions(accuracy="Fast", threads=2), stop=threading.Event())
    ds = st.decisions()
    assert len(ds) == 2
    s = report.summary(ds)
    assert s["mistakes"] == 1 and s["loss_buyins"] > 0.2
    g = report.groups(ds, "Situation")
    assert g[0]["group"] == "Facing a shove" and g[0]["lean"] == "Too tight"
    reasons = st.skip_reasons()
    assert any("Needs tournament info" in k for k in reasons)
    # importing the same files again keeps the grades
    again = st.import_files([p, q, f])
    assert again["hands"] == 0 and again["summaries"] == 0 and not st.pending()
    # results survive a restart
    st2 = Store(tmp_path / "data")
    assert len(st2.decisions()) == 2 and not st2.pending()
    # entering info for the CoinPoker hyper makes it gradeable
    from icmbrahzzer.leaks.model import TourneyInfo
    key = "CoinPoker:555"
    st2.set_info(key, TourneyInfo(site="CoinPoker", tournament_id="555", entries=6, buyin=1.0, fee=0.1,
                                  prize_pool=6.0, payouts=[4.0, 2.0], hero_finish=3, source="user"))
    assert len(st2.pending([key])) == 1
    ctx = st2.context(key)
    assert ctx.problem() is None and ctx.payout_source == "entered"
