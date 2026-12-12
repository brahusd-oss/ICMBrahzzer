"""Generate icmbrahzzer/solver/data/eq169.npz with EXACT all-in equities.

Every class matchup is enumerated over every board for every card-compatible
combo pair (grouped by suit symmetry).  ~14,400 matchups; run once:
    python tools/gen_equity_exact.py [processes]
"""

import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, ".")
from icmbrahzzer.solver import cards, engine as E  # noqa: E402
from icmbrahzzer.validation.exact_equity import exact_class_equity  # noqa: E402


def work(pair):
    i, j = pair
    w, t = exact_class_equity(cards.NAMES[i], cards.NAMES[j])
    return i, j, w, t


def main():
    procs = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    E.load()
    pairs = [(i, j) for i in range(169) for j in range(i, 169)]
    W = np.zeros((169, 169))
    T = np.zeros((169, 169))
    t0 = time.time()
    with Pool(procs) as pool:
        for k, (i, j, w, t) in enumerate(pool.imap_unordered(work, pairs, chunksize=8)):
            W[i, j], T[i, j] = w, t
            W[j, i], T[j, i] = 1 - w - t, t
            if k % 500 == 0:
                print(f"{k}/{len(pairs)} ({time.time() - t0:.0f}s)", flush=True)
    np.savez_compressed(E.EQ_FILE, win=W.astype(np.float32), tie=T.astype(np.float32), samples=0, exact=1)
    print("saved", E.EQ_FILE, f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
