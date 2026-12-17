# ICMBrahzzer

ICM calculator and preflop solver for No-Limit Hold'em tournaments, in the style of HoldemResources (HRC) and ICMizer. Personal project by Brah Studios.

## Download

Every push to `main` builds a Windows app automatically. Go to the repo's **Releases** page and open **Latest build**. Download `ICMBrahzzer-windows.zip`, unzip it, and run `ICMBrahzzer.exe` inside the folder (opens fastest). A single-file `ICMBrahzzer.exe` is also there; it opens more slowly because it unpacks itself each launch. Windows SmartScreen may warn about an unknown publisher. Click **More info → Run anyway**.

## What it does (v0.3)

- **ICM $EV** for every player at the table (exact Malmuth-Harville up to 14 players left).
- **Big fields** (bubble, near bubble, two tables left, % of pool left). Every player still in the tournament is included. Players not at your table are either generated from the average stack or entered one by one. Monte Carlo ICM handles hundreds or thousands of players.
- **Bubble factors and risk premiums** for every hero/villain pair.
- **Tournament setup**: entrants, re-entries, starting stack, total chips, buy-in, prize pool, blinds and ante, and players left, plus presets for common ICM situations.
- **Payouts**: paste them in almost any format, or generate a typical MTT structure (places paid, 1st place share, min cash, banded places).
- Save and open spots (`.icmb` files).
- Plain, lightweight Windows interface (Tkinter, which ships with Python), so the download stays small.

### Preflop solver (new in v0.3)

- **Every action**: fold, check, open limp / SB complete, overlimp, open raises with as many sizes as you like (per position), iso-raises over limpers (base + per limper), limp-call / limp-raise / limp-shove, 3-bets (separate in- and out-of-position sizes, plus extra per cold caller), 4-bets and beyond, shoves at every node, calls of all-ins, incomplete all-ins that do not reopen the betting, side pots and antes (BB ante or every player).
- **Tree presets**: Push / fold, Push / fold + SB limp, Min-raise / shove, Standard (open, 3-bet, shove), Deep (open, 3-bet, 4-bet), or fully custom. Raises that commit too much of a stack turn into all-ins (threshold adjustable), and you can cap sized raises and how many players may flat into one pot.
- **Range calculation**: 13×13 grid per node with each hand's action mix (bar height = how much of that hand is still in the player's range). Click through the action line like HRC. Range % and combos per action, and range text you can copy (`AA, AKs, AQo:55%`).
- **EVs**: the $EV (ICM) or bb EV (chip EV) of every action for every hand, the EV of the solver's mix, and the **EV loss** of each mistake. Heat maps for EV and EV loss.
- **Node locking**: paint hands and frequencies on the grid, lock "top X%" of hands to an action, or make a player tighter / looser than the solution by a percentage (the hands closest to indifferent change first). Re-solve and everyone else adapts to the tendency. Locks are saved in `.icmb` files.
- **Postflop models** (when a pot is not all-in): equity realisation (editable in/out of position factors per hand category), raw equity (check down) or all-in on the flop.
- **Models**: ICM $EV (exact for up to 13 players left, Monte Carlo with common random numbers for big fields) or chip EV.
- **Accuracy**: Nash distance (the most any player could gain by deviating, % of the prize pool) is shown while solving; heads-up push/fold matches the published Nash charts (10bb: shove 58%, call 37%).
- **Speed**: C engine, multi-threaded over all CPU cores.

## Roadmap

1. ~~ICM core, big-field ICM, bubble factors, Windows app~~ (v0.2: switched from Qt to Tkinter for a smaller download)
2. ~~Push/fold Nash ranges (HU to 9-handed) with a 13×13 range grid, in a C engine~~ (v0.3)
3. ~~Full preflop solver: raise sizes, multiway Monte Carlo, equity realisation postflop, node locking~~ (v0.3)
4. Card bunching, Future Game Simulation (FGS), PKO bounties, hand history import, trainer/quiz mode.

## Run from source

```
pip install -r requirements.txt
python -m icmbrahzzer            # the app
python -m icmbrahzzer.cli --stacks 50 30 20 --payouts 50 30 20 --bf   # bare-bones CLI
python -m icmbrahzzer.solver.engine   # compile the C solver engine (needs a C compiler; done automatically on first use)
python -m pytest                 # tests (needs requirements-dev.txt)
```

## How the math works

- **Exact ICM**: dynamic programming over the sets of players already placed, about `2^n · n` steps.
- **Monte Carlo ICM**: each player gets a random exponential "finishing time" with rate equal to their stack. Sorting the times gives a finishing order with exactly the Malmuth-Harville probabilities. Draws are seeded and reused between scenarios ("common random numbers"), so bubble factors, which are differences of equities, carry very little noise.
- **Bubble factor** = equity lost when losing an all-in ÷ equity gained when winning it (effective stack, no dead money). **Risk premium** = BF/(1+BF) − 50%.

### The preflop solver

- **Algorithm**: Discounted CFR (α = 1.5, β = 0, γ = 2) over the 169 starting-hand classes, every player updated each iteration. The reported strategy is the weighted average. With 3+ players CFR has no Nash guarantee, so the app reports the Nash distance (each player's best-response gain against the others' solved strategies) so you can see how close it is.
- **Card removal**: exact against the hero's hand for every opponent's range (blockers), including folded players.
- **Showdowns**: heads-up all-ins use an exact 169×169 win/tie table (`tools/gen_equity_exact.py`: every board for every combo pair). Pots with 3-5 players are computed exactly over every player's whole range on each sampled board (the probability of every finishing order, with exact side pots), averaged over all of a hand's combos. A card-removal correction (blockers between your hand and theirs, and between opponents) is measured on coupled sampled deals every few iterations and added on; 6+ player pots fall back to Monte Carlo deals.
- **Deep, rarely reached nodes**: regret updates are scaled by how often the opponents reach the node, so lines like "open, 3-bet, 4-bet shove, call" are not frozen by the random play of the first iterations. Measured on the 6-handed final table, this made two independent solves agree 11× more closely at deep nodes.
- **ICM**: every outcome of every terminal (who wins which pot) is valued with ICM once, before solving.
- **Equity realisation**: in a pot that is not all-in, each player's share is equity × ER factor (in or out of position, by hand category), normalised. These factors are simple editable approximations, not HRC's own postflop model.

### Validation (how we know the solves are right)

`python -m icmbrahzzer.validation` prints an accuracy and speed report (`--quick` skips the big spots, `--json file` saves it, `--update-golden` re-solves the stored references). The same checks run as tests on every build.

1. **Equities**: the 169×169 all-in equity table is exact (every board enumerated for every combo pair). It is checked against independent full enumerations, e.g. AA vs KK = 81.946%.
2. **Heads-up push/fold**: the engine is compared with a separate pure-numpy solver that shares none of its tree or CFR code, and with HoldemResources' full published equilibrium (`icmbrahzzer/validation/data/hrc/`). From 1.5 to 30bb the engine plays at most 0.34% of hands differently from HRC, usually under 0.02%.
3. **Multiway spots**: the 3-handed and bubble references are solved with plain Monte Carlo deals (every blocker exact, no shortcuts) at very high sample counts; the 6- and 9-handed final tables at very high precision with the app's own method. Every node any player reaches with at least 1% of their hands is compared, at any depth, and differences are judged by what they cost: the EV the new strategy loses against the reference's EVs, in % of the prize pool. Equally good alternatives (e.g. calling vs shoving when both put you in the same pot) cost nothing.

### Solve speed

- **When it stops**: every 50 iterations the solver measures how much its strategy still moved (the EV the previous strategy would lose with the current EVs, at every node any player reaches with at least 1% of hands). It stops once the Nash distance target is met *and* nothing is still moving (Fast / Normal / Precise set the thresholds, calibrated against the reference solves). Easy spots stop early, hard ones (deep 9-handed lines) keep going until they settle; small spots keep improving for a few seconds since it costs nothing.
- **Saved solves**: every finished solve is remembered (about 1 MB for a 6-handed standard tree, in `%LOCALAPPDATA%\ICMBrahzzer\solves` on Windows). Solving exactly the same spot again (same stacks, payouts, antes, tree, locks and settings) loads it instantly; press Solve again to keep improving it. Solver settings has the switch and a Clear button.
- **Warm starts were measured and are not used**: starting a new spot (or a re-solve after a node lock) from a similar solved spot gets a decent average sooner, but a few deep nodes keep swinging, so the solve takes longer to settle (6-handed lock re-solve: 1,400 iterations warm vs 500 cold, with a worse worst node).

## Training data (for the strategy network)

**Tools → Generate training data...** solves random, realistic late-game MTT spots one after another:
near the bubble, bubble (1–3 from the money), in the money, near the final-table bubble
(two tables), final-table bubble and final table, plus optional sit-and-gos. 3–9 players at
the table (balanced tables for multi-table stages), 9-, 8- or 6-handed final tables,
60–3000 entrants with 10–20% paid, 6–45bb average stacks (every player 1.2–75bb, hard limit), no ante / BB ante / 1/8bb each,
tree preset chosen by depth. Stages and the table-size range are selectable.

The **Satellites** switch makes a run satellite-only (off = regular ICM only, never mixed):
near the bubble, bubble, last table and single-table satellites. Payouts follow how
sites and casinos pay satellites: seats = floor(prize pool / seat value), every seat
worth the same, and any leftover paid in cash to the next player out; seat values of
5–50× the buy-in (typical 8–12×), 1–300 seats, and some guaranteed-seat overlays
(no leftover). Satellite files are marked `"satellite": true`.

**PKO (bounties)** is the third switch (again never mixed with the others): the regular stages and
payout ladders, plus a bounty on every head. The starting bounty is usually as big as the prize-pool
part of a buy-in (50/50 split; sometimes 60/40 or 40/60), and each player's bounty follows their
stack: start x (1 + (stack / starting stack - 1) / 2), with some random spread. PKO files carry
`ko`, `bounties_share` and `field_bounty_share` (bounty $ per prize-pool $)
and writes one compressed file per spot to
`%LOCALAPPDATA%\ICMBrahzzer\training data` (changeable). Each file holds the
spot's features and, for every decision node within 8 actions that the player to
act reaches with at least 1% of hands, the strategy, range and EV per action
for all 169 hands. It keeps Windows from sleeping while it runs and stops after
the current spot when you press Stop. Typical cost at Normal: 10s–3 min per spot,
0.2–5 MB each.

From source: `python -m icmbrahzzer.training.generate --out FOLDER [--spots N] [--accuracy Fast|Normal|Precise] [--threads N] [--satellite | --pko] [--stages near_bubble,bubble,in_the_money,near_ft_bubble,ft_bubble,final_table,sit_and_go]`.

## Leak Finder (separate program)

`ICMBrahzzer-LeakFinder.exe` (or `python -m icmbrahzzer.leaks`) grades your preflop tournament
decisions against ICM solves from the same engine.

1. **Import** hand histories and tournament summaries:
   * PokerTracker exports: **OHH** (Open Hand History) hands plus **OTS** (Open Tournament Summary)
     summaries, any site. The summary gives exact payouts, entries and everyone's finishing place.
   * CoinPoker's own text hand histories (no summary: enter entries, payouts and your finish with
     **Edit tournament info**, or leave payouts blank to estimate a typical structure).
2. **Grade new hands.** Each hand is rebuilt as a solver spot: real stacks, blinds, antes, positions,
   players left and payouts. The real action is followed through a tree that contains the sizes
   actually used, and every decision of yours is scored: EV of what you did against the best action,
   in prize money and in buy-ins. Players who folded before anyone entered the pot are folded in the
   tree too (their other options can't change anything after they fold), which makes most spots
   several times faster.
3. **Leaks** groups the EV you lost by situation (unopened, facing an open, facing a shove, facing a
   3-bet, blind vs blind...), position, stack depth, stage and mistake type (too tight / too loose /
   wrong action). **Mistakes** lists every decision costing 1% of a buy-in or more, with the solver's
   frequencies and EVs for your hand.

Players left at each hand: exact when someone at your table busts and the summary has their
finishing place; between busts it is interpolated by time. Without a summary it is estimated from
the start (all entries) and your finishing place.

Not graded yet: bounty / PKO tournaments, the rebuy period of rebuy tournaments (detected from
players coming back, or set it in Edit tournament info), hands with a dead small blind, and
stacks deeper than the "Deepest stack graded" setting (default 60bb).
Data lives in `%LOCALAPPDATA%\ICMBrahzzer\leak finder` (override with `ICMBRAHZZER_LEAKS`).

## Bounties (PKO / knockout)

Set **Bounties** to *PKO (half in cash)* or *Knockout (all in cash)* in the Tournament box, then
enter the bounty on each player's head and the average bounty in the rest of the field. The solver
then values every pot ending as: ICM equity of the prize pool + bounty cash collected in the hand
(busting someone pays half of their bounty in a PKO, all of it in a KO, split if the pot is split)
+ a share of the bounty money still in play, in proportion to chips. Calls against stacks you
cover get wider, and big bounties attract action, as they should.

The Leak Finder grades PKO and knockout tournaments the same way. Bounties on heads come from the
hand history when it shows them; otherwise they are estimated from stacks (a PKO bounty grows by
half of each bounty won, so bounty ~ start x (1 + (stack / starting stack - 1) / 2)). The starting
bounty comes from the summary, or is estimated as half of the buy-in after a ~10% fee; check it in
**Edit tournament info**. Mystery bounties are not graded yet.
