# ICMBrahzzer

ICM calculator and (soon) solver for No-Limit Hold'em tournaments, in the style of HRC. Personal project by Brah Studios.

## Download

Every push to `main` builds a Windows app automatically. Go to the repo's **Releases** page and open **Latest build**. Download `ICMBrahzzer-windows.zip`, unzip it, and run `ICMBrahzzer.exe` inside the folder (opens fastest). A single-file `ICMBrahzzer.exe` is also there; it opens more slowly because it unpacks itself each launch. Windows SmartScreen may warn about an unknown publisher. Click **More info → Run anyway**.

## What it does (v0.2)

- **ICM $EV** for every player at the table (exact Malmuth-Harville up to 14 players left).
- **Big fields** (bubble, near bubble, two tables left, % of pool left). Every player still in the tournament is included. Players not at your table are either generated from the average stack or entered one by one. Monte Carlo ICM handles hundreds or thousands of players.
- **Bubble factors and risk premiums** for every hero/villain pair.
- **Tournament setup**: entrants, re-entries, starting stack, total chips, buy-in, prize pool, blinds and ante, and players left, plus presets for common ICM situations.
- **Payouts**: paste them in almost any format, or generate a typical MTT structure (places paid, 1st place share, min cash, banded places).
- Save and open spots (`.icmb` files).
- Plain, lightweight Windows interface (Tkinter, which ships with Python), so the download stays small.

## Roadmap

1. ~~ICM core, big-field ICM, bubble factors, Windows app~~ (v0.2: switched from Qt to Tkinter for a smaller download)
2. Push/fold Nash ranges (HU to 9-handed) with a 13×13 range grid, in a C++ engine.
3. Full preflop solver: raise sizes, multiway Monte Carlo, card bunching, equity realization postflop.
4. Future Game Simulation (FGS), PKO bounties, hand history import, trainer/quiz mode.

## Run from source

```
pip install -r requirements.txt
python -m icmbrahzzer            # the app
python -m icmbrahzzer.cli --stacks 50 30 20 --payouts 50 30 20 --bf   # bare-bones CLI
python -m pytest                 # tests (needs requirements-dev.txt)
```

## How the math works

- **Exact ICM**: dynamic programming over the sets of players already placed, about `2^n · n` steps.
- **Monte Carlo ICM**: each player gets a random exponential "finishing time" with rate equal to their stack. Sorting the times gives a finishing order with exactly the Malmuth-Harville probabilities. Draws are seeded and reused between scenarios ("common random numbers"), so bubble factors, which are differences of equities, carry very little noise.
- **Bubble factor** = equity lost when losing an all-in ÷ equity gained when winning it (effective stack, no dead money). **Risk premium** = BF/(1+BF) − 50%.
