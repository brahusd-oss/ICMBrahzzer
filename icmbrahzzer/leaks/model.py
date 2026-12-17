"""Site-independent hand and tournament records."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass
class Act:
    """One preflop action.  ``to`` is the player's total bet after the action (chips)."""
    player: str
    kind: str            # "F" fold, "X" check, "C" call, "R" raise/bet, "A" all-in (any amount)
    to: float = 0.0
    allin: bool = False


@dataclass
class Seat:
    name: str
    seat: int
    stack: float
    bounty: float = 0.0            # $ on this player's head, when the hand history shows it


@dataclass
class Hand:
    site: str                      # "ACR", "CoinPoker", ...
    tournament_id: str
    tournament_name: str
    hand_id: str
    time: str                      # ISO UTC, e.g. 2026-12-11T03:29:19
    table: str
    table_size: int
    sb: float
    bb: float
    ante: float                    # per player when ante_type == "each", else the BB's ante
    ante_type: str                 # "each" or "bb"
    button_seat: int
    seats: list[Seat]
    hero: str
    hero_cards: list[str]
    actions: list[Act]             # preflop, blinds/antes excluded
    sb_posted: bool = True
    sb_player: str = ""
    bb_player: str = ""
    bounty: bool = False
    # who left the table for good after this hand (lost every chip): filled by the reader when it can tell
    busted: list[str] = field(default_factory=list)

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Hand":
        d = dict(d)
        d["seats"] = [Seat(**s) for s in d["seats"]]
        d["actions"] = [Act(**a) for a in d["actions"]]
        return cls(**d)

    @property
    def key(self) -> str:
        return f"{self.site}:{self.hand_id}"


@dataclass
class TourneyInfo:
    """What a tournament summary (or the user) tells us."""
    site: str
    tournament_id: str
    name: str = ""
    start: str = ""                # ISO UTC
    buyin: float = 0.0             # to the prize pool
    fee: float = 0.0
    entries: int = 0               # entries including re-entries / rebuys when the site counts them so
    players: int = 0               # unique players, when known
    prize_pool: float = 0.0
    payouts: list[float] = field(default_factory=list)   # by finishing place
    finishes: dict = field(default_factory=dict)         # player name -> finishing place
    hero_finish: int = 0
    rebuy: bool = False
    bounty: bool = False
    satellite: bool = False
    rebuy_minutes: float | None = None   # user override: rebuys close this many minutes after the start
    ko_type: str = ""              # "", "pko", "ko", "mystery"
    bounty_start: float = 0.0      # starting bounty ($)
    starting_stack: float = 0.0    # chips everyone starts with (to estimate bounties from stacks)
    source: str = "summary"        # "summary", "user", "estimate"

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "TourneyInfo":
        known = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in d.items() if k in known})
