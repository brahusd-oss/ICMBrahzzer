"""Tournament state: structure, the hero's table and the rest of the field."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field

import numpy as np

POSITIONS_EARLY = ["UTG", "UTG1", "UTG2", "LJ", "HJ", "CO"]
_EARLY_BY_COUNT = {
    0: [],
    1: ["CO"],
    2: ["HJ", "CO"],
    3: ["UTG", "HJ", "CO"],
    4: ["UTG", "LJ", "HJ", "CO"],
    5: ["UTG", "UTG1", "LJ", "HJ", "CO"],
    6: ["UTG", "UTG1", "UTG2", "LJ", "HJ", "CO"],
}


def position_names(n: int) -> list[str]:
    """Position names in action order preflop, then SB, BB (button last of the early list)."""
    if n == 2:
        return ["SB", "BB"]  # heads-up: button posts the small blind
    if n < 2 or n > 9:
        raise ValueError("tables of 2-9 players are supported")
    return _EARLY_BY_COUNT[n - 3] + ["BU", "SB", "BB"]


def seat_positions(n: int, button: int) -> list[str]:
    """Position name for each seat index (0-based), given the button's seat index."""
    names = position_names(n)
    out = [""] * n
    if n == 2:
        out[button % n] = "SB"
        out[(button + 1) % n] = "BB"
        return out
    # action order: UTG ... CO, BU, SB, BB ; seat after BB is first to act
    first = (button + 3) % n
    for k, name in enumerate(names):
        out[(first + k) % n] = name
    return out


def _ordinal(k: int) -> str:
    suf = "th" if 10 <= k % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(k % 10, "th")
    return f"{k}{suf}"


@dataclass
class Player:
    name: str
    stack: float
    bounty: float = 0.0  # reserved for PKO support


@dataclass
class Tournament:
    name: str = "New tournament"
    entrants: int = 9
    reentries: int = 0
    starting_stack: float = 20000
    total_chips_override: float | None = None
    buy_in: float = 100.0
    prize_pool_override: float | None = None
    payouts: list[float] = field(default_factory=lambda: [300.0, 200.0, 130.0, 100.0, 80.0, 60.0, 50.0, 40.0, 40.0])
    players_left: int = 9
    sb: float = 500
    bb: float = 1000
    ante: float = 1000  # chips; see ante_type
    ante_type: str = "bb"  # "bb": the big blind pays the whole ante; "each": every player pays it
    button: int = 6
    table: list[Player] = field(default_factory=list)
    hero: int = -1
    # rest of field
    field_mode: str = "generated"  # "generated" (avg/min/max) or "explicit"
    field_min: float | None = None
    field_max: float | None = None
    field_explicit: list[float] = field(default_factory=list)
    # knockouts: "none", "pko" (progressive: half of a bounty is paid in cash, half goes on the
    # winner's head) or "ko" (the whole bounty is paid in cash).  Table bounties are Player.bounty ($).
    ko: str = "none"
    field_bounty: float = 0.0     # average bounty of the players at other tables ($)

    # ---- derived values -------------------------------------------------
    @property
    def has_bounties(self) -> bool:
        return self.ko in ("pko", "ko")

    @property
    def bounty_cash_share(self) -> float:
        """Part of a bounty paid in cash when you bust its owner."""
        return 0.5 if self.ko == "pko" else 1.0

    @property
    def bounty_total(self) -> float:
        """All bounty money still in play: on the heads at this table and in the rest of the field."""
        if not self.has_bounties:
            return 0.0
        rest = max(0, self.players_left - len(self.table))
        return float(sum(p.bounty for p in self.table) + self.field_bounty * rest)

    @property
    def total_entries(self) -> int:
        return self.entrants + self.reentries

    @property
    def total_chips(self) -> float:
        if self.total_chips_override:
            return float(self.total_chips_override)
        return float(self.total_entries * self.starting_stack)

    @property
    def prize_pool(self) -> float:
        if self.prize_pool_override:
            return float(self.prize_pool_override)
        return float(self.total_entries * self.buy_in)

    @property
    def paid_places(self) -> int:
        nz = np.flatnonzero(np.asarray(self.payouts) > 0)
        return int(nz[-1]) + 1 if len(nz) else 0

    @property
    def remaining_payouts(self) -> list[float]:
        return list(self.payouts[: self.players_left])

    @property
    def remaining_pool(self) -> float:
        return float(sum(self.remaining_payouts))

    @property
    def table_chips(self) -> float:
        return float(sum(p.stack for p in self.table))

    @property
    def rest_count(self) -> int:
        return max(0, self.players_left - len(self.table))

    @property
    def rest_chips(self) -> float:
        if self.field_mode == "explicit" and self.field_explicit:
            return float(sum(self.field_explicit))
        return max(0.0, self.total_chips - self.table_chips)

    @property
    def rest_average(self) -> float:
        return self.rest_chips / self.rest_count if self.rest_count else 0.0

    def positions(self) -> list[str]:
        n = len(self.table)
        if n < 2:
            return [""] * n
        return seat_positions(n, self.button % n)

    def ante_total(self) -> float:
        """Dead money from antes put in the pot each hand."""
        return self.ante * (len(self.table) if self.ante_type == "each" else 1)

    def positions_in_order(self) -> list[str]:
        """Position names of this table in preflop action order."""
        n = len(self.table)
        return position_names(n) if 2 <= n <= 9 else []

    def validate(self) -> list[str]:
        """Human-readable problems that block a calculation."""
        errs = []
        if len(self.table) < 2:
            errs.append("Add at least 2 players to the table.")
        if self.players_left < len(self.table):
            errs.append(
                f"Players left ({self.players_left}) is less than players at the table ({len(self.table)})."
            )
        if any(p.stack < 0 for p in self.table):
            errs.append("Stacks can't be negative.")
        if not any(x > 0 for x in self.payouts):
            errs.append("The payout structure is empty.")
        if self.ante_type not in ("bb", "each"):
            errs.append("The ante type must be a big blind ante or an ante from every player.")
        for k in range(1, len(self.payouts)):
            if self.payouts[k] > self.payouts[k - 1] + 1e-9:
                errs.append(f"Payouts: {_ordinal(k + 1)} place pays more than {_ordinal(k)} "
                            f"({self.payouts[k]:,.2f} vs {self.payouts[k - 1]:,.2f}). Check the payout list.")
                break
        if self.rest_count > 0:
            if self.field_mode == "explicit":
                if len(self.field_explicit) != self.rest_count:
                    errs.append(
                        f"The rest of the field needs {self.rest_count} stacks, "
                        f"{len(self.field_explicit)} were entered."
                    )
            elif self.rest_chips <= 0:
                errs.append(
                    f"Your table already holds {self.table_chips:,.0f} of the {self.total_chips:,.0f} total chips, "
                    f"so none are left for the other {self.rest_count:,} players. "
                    "Lower the table stacks or raise the total chips."
                )
        return errs

    def field_stacks(self) -> np.ndarray:
        """Stacks of every player left: table players first, then the rest of the field."""
        table = np.array([p.stack for p in self.table], dtype=float)
        n = self.rest_count
        if n == 0:
            return table
        if self.field_mode == "explicit":
            rest = np.asarray(self.field_explicit[:n], dtype=float)
        else:
            rest = generate_field(n, self.rest_chips, self.field_min, self.field_max)
        return np.concatenate([table, rest])

    # ---- persistence ------------------------------------------------------
    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)

    @classmethod
    def from_json(cls, text: str) -> "Tournament":
        data = json.loads(text)
        table = [Player(**p) for p in data.pop("table", [])]
        known = {f for f in cls.__dataclass_fields__}
        t = cls(**{k: v for k, v in data.items() if k in known})
        t.table = table
        return t


def generate_field(n: int, total: float, lo: float | None = None, hi: float | None = None) -> np.ndarray:
    """Deterministic, realistic-looking stacks for ``n`` players summing to ``total``.

    Uses quantiles of an exponential distribution truncated to [lo, hi] whose
    mean equals the average stack.  Tournament stack distributions are
    right-skewed (many short and medium stacks, a few big ones), which this
    reproduces.  Defaults: lo = 15% of average, hi = 4x average.
    """
    if n <= 0:
        return np.zeros(0)
    avg = total / n
    lo = avg * 0.15 if lo is None else float(lo)
    hi = avg * 4.0 if hi is None else float(hi)
    lo = min(lo, avg * 0.999)
    hi = max(hi, avg * 1.001)
    width = hi - lo
    target = (avg - lo) / width  # mean of the truncated distribution on [0, 1]
    q = (np.arange(n) + 0.5) / n

    def mean_for(lam):
        if abs(lam) < 1e-9:
            return 0.5
        return 1.0 / lam - 1.0 / np.expm1(lam)

    # mean_for is decreasing in lam; solve mean_for(lam) == target
    a, b = -60.0, 60.0
    for _ in range(200):
        mid = (a + b) / 2
        if mean_for(mid) > target:
            a = mid
        else:
            b = mid
    lam = (a + b) / 2
    if abs(lam) < 1e-9:
        x = q
    else:
        x = -np.log1p(-q * -np.expm1(-lam)) / lam
    stacks = lo + width * x
    stacks *= total / stacks.sum()
    return stacks[::-1].copy()


def example_final_table() -> Tournament:
    """A 1,000-entrant $100 MTT at a 9-handed final table (sample spot)."""
    from .payouts import generate_payouts

    pays = generate_payouts(1000, 100_000, 15, 18, min_cash=180)
    stacks = [3_900_000, 1_100_000, 2_600_000, 650_000, 4_400_000, 1_600_000, 2_200_000, 950_000, 2_600_000]
    return Tournament(
        name="Sample $100 MTT final table",
        entrants=1000,
        starting_stack=20_000,
        buy_in=100,
        payouts=pays,
        players_left=9,
        sb=30_000,
        bb=60_000,
        ante=60_000,
        button=6,
        table=[Player(f"Player {i + 1}", s) for i, s in enumerate(stacks)],
    )


# ---- presets ----------------------------------------------------------------

PRESETS = [
    "Final table",
    "FT bubble",
    "Two tables left",
    "25% of pool left",
    "50% of pool left",
    "75% of pool left",
    "Just in the money",
    "Bubble",
    "Near bubble",
]


def preset_players_left(t: Tournament, preset: str, table_size: int = 9) -> int:
    """Players left for a named ICM situation, based on the payout structure."""
    paid = t.paid_places
    pays = np.asarray(t.payouts[:paid], dtype=float)
    total = pays.sum()
    entries = t.total_entries
    if preset == "Final table":
        n = table_size
    elif preset == "FT bubble":
        n = table_size + 1
    elif preset == "Two tables left":
        n = table_size * 2
    elif preset.endswith("% of pool left"):
        frac = float(preset.split("%")[0]) / 100.0
        # remaining money when n players are left = sum of payouts for places 1..n
        cum = np.cumsum(pays)
        n = int(np.searchsorted(cum, frac * total - 1e-9) + 1)
    elif preset == "Just in the money":
        n = paid
    elif preset == "Bubble":
        n = paid + 1
    elif preset == "Near bubble":
        n = paid + max(2, int(round(paid * 0.10)))
    else:
        raise ValueError(f"unknown preset {preset!r}")
    return int(max(2, min(n, entries)))
