"""Knockout bounties on top of ICM.

A player's $ value at the end of a hand =

    ICM equity of the prize pool (stacks)            -- the regular payouts
  + bounty cash collected in this hand               -- busting someone pays (PKO: half of) their bounty now
  + share of the bounty money still in play          -- valued in proportion to chips

Bounty money still in play is every bounty on a head (at this table and in the rest of the
field) minus what was just paid out in cash.  In a PKO the other half of a collected bounty
goes on the winner's head, so it stays in play; in a regular KO all of it is paid.  How that
money gets won later is modelled the simple, standard way: in proportion to chips (a
"chip-EV" model for future bounties), the same idea HRC and ICMIZER offer as their basic
bounty model.  It is what makes calling short stacks you cover worth more, and busting
worth more than just the chips.
"""

from __future__ import annotations

import numpy as np


class BountyUtility:
    def __init__(self, icm, bounties, total_bounty: float, cash_share: float, total_chips: float):
        self.icm = icm                                    # final stacks -> $ per table player
        self.b = np.asarray(bounties, dtype=float)        # $ on each table player's head
        self.total_bounty = float(total_bounty)           # table + field
        self.cash = float(cash_share)                     # 0.5 PKO, 1.0 KO
        self.total_chips = float(total_chips)             # table + field (constant through a hand)

    def __call__(self, final, busts: dict | None = None) -> np.ndarray:
        final = np.asarray(final, dtype=float)
        v = np.asarray(self.icm(final), dtype=float).copy()
        paid = 0.0
        for j, winners in (busts or {}).items():
            amt = self.cash * self.b[j] / len(winners)
            for w in winners:
                v[w] += amt
            paid += self.cash * self.b[j]
        left = max(0.0, self.total_bounty - paid)
        if self.total_chips > 0:
            v += left * final / self.total_chips
        return v
