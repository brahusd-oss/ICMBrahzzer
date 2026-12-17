"""Turn graded decisions into leak reports."""

from __future__ import annotations

from collections import defaultdict

MISTAKE_BUYINS = 0.01      # a decision costing at least 1% of a buy-in counts as a mistake

DEPTHS = [(0, 8, "<8bb"), (8, 12, "8-12bb"), (12, 16, "12-16bb"), (16, 20, "16-20bb"), (20, 30, "20-30bb"),
          (30, 45, "30-45bb"), (45, 1e9, "45bb+")]


def depth(bb: float) -> str:
    for lo, hi, name in DEPTHS:
        if lo <= bb < hi:
            return name
    return DEPTHS[-1][2]


def depth_order(name: str) -> int:
    return [d[2] for d in DEPTHS].index(name) if name in [d[2] for d in DEPTHS] else 99


GROUPS = {
    "Situation": lambda d: d["situation"],
    "Position": lambda d: d["position"],
    "Stack depth": lambda d: depth(d["eff_bb"]),
    "Stage": lambda d: ("Satellite · " if d.get("satellite") else "") + d["stage"],
    "Situation + position": lambda d: f"{d['situation']} · {d['position']}",
    "Situation + depth": lambda d: f"{d['situation']} · {depth(d['eff_bb'])}",
    "Mistake type": lambda d: d["mistake_kind"] or "No mistake",
    "Tournament type": lambda d: {"pko": "PKO", "ko": "Knockout"}.get(d.get("ko", ""), "")
    or ("Satellite" if d.get("satellite") else "Regular"),
    "Site": lambda d: d["site"],
}


def filt(decisions: list[dict], site="All", stage="All", sat="All") -> list[dict]:
    out = []
    for d in decisions:
        if site != "All" and d["site"] != site:
            continue
        if stage != "All" and d["stage"] != stage:
            continue
        if sat == "Satellites only" and not d.get("satellite"):
            continue
        if sat == "No satellites" and d.get("satellite"):
            continue
        out.append(d)
    return out


def summary(decisions: list[dict]) -> dict:
    n = len(decisions)
    lossbi = sum(d["loss_buyins"] for d in decisions)
    loss = sum(d["ev_loss"] for d in decisions)
    mistakes = [d for d in decisions if d["loss_buyins"] >= MISTAKE_BUYINS]
    tours = {d["tournament"] for d in decisions}
    return {"decisions": n, "loss": loss, "loss_buyins": lossbi, "mistakes": len(mistakes),
            "per100": lossbi / n * 100 if n else 0.0, "tournaments": len(tours),
            "per_tournament": lossbi / len(tours) if tours else 0.0}


def groups(decisions: list[dict], by: str) -> list[dict]:
    f = GROUPS[by]
    agg: dict[str, dict] = defaultdict(lambda: {"n": 0, "loss": 0.0, "lossbi": 0.0, "mistakes": 0,
                                                 "tight": 0.0, "loose": 0.0, "other": 0.0})
    for d in decisions:
        g = agg[f(d)]
        g["n"] += 1
        g["loss"] += d["ev_loss"]
        g["lossbi"] += d["loss_buyins"]
        if d["loss_buyins"] >= MISTAKE_BUYINS:
            g["mistakes"] += 1
        k = d["mistake_kind"]
        if k == "Too tight":
            g["tight"] += d["loss_buyins"]
        elif k == "Too loose":
            g["loose"] += d["loss_buyins"]
        elif k:
            g["other"] += d["loss_buyins"]
    rows = []
    for name, g in agg.items():
        lean = ""
        if g["lossbi"] > 0:
            if g["tight"] >= 0.6 * g["lossbi"]:
                lean = "Too tight"
            elif g["loose"] >= 0.6 * g["lossbi"]:
                lean = "Too loose"
            elif g["other"] >= 0.6 * g["lossbi"]:
                lean = "Wrong action / size"
            else:
                lean = "Mixed"
        rows.append({"group": name, "n": g["n"], "loss": g["loss"], "loss_buyins": g["lossbi"],
                     "per_decision": g["lossbi"] / g["n"], "mistakes": g["mistakes"], "lean": lean})
    rows.sort(key=lambda r: -r["loss_buyins"])
    return rows


def mistakes(decisions: list[dict], min_buyins: float = MISTAKE_BUYINS) -> list[dict]:
    return sorted([d for d in decisions if d["loss_buyins"] >= min_buyins], key=lambda d: -d["loss_buyins"])
