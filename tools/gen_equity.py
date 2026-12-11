"""Generate icmbrahzzer/solver/data/eq169.npz (all-in preflop win/tie tables).

Every class pair is sampled with SAMPLES random boards spread evenly over all
card-compatible combo pairs; the table is then symmetrised
(win[h, v] averaged with 1 - win[v, h] - tie[v, h]), which doubles the
effective sample size.  Run once: python tools/gen_equity.py [samples] [procs]
"""

import ctypes as C
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, ".")
from icmbrahzzer.solver import engine as E  # noqa: E402


def work(args):
    lo, hi, samples, seed = args
    lib = E.load()
    w = np.zeros(169 * 169, np.float32)
    t = np.zeros(169 * 169, np.float32)
    lib.eng_equity_table(samples, seed, lo, hi, E.ptr(w, C.c_float), E.ptr(t, C.c_float))
    return lo, hi, w.reshape(169, 169)[lo:hi].copy(), t.reshape(169, 169)[lo:hi].copy()


def main():
    samples = int(sys.argv[1]) if len(sys.argv) > 1 else 100_000
    procs = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    E.load()
    chunks = [(i, min(169, i + 4), samples, 1000 + i) for i in range(0, 169, 4)]
    W = np.zeros((169, 169))
    T = np.zeros((169, 169))
    t0 = time.time()
    with Pool(procs) as pool:
        for lo, hi, w, t in pool.imap_unordered(work, chunks):
            W[lo:hi] = w
            T[lo:hi] = t
            print(f"rows {lo}-{hi} done ({time.time() - t0:.0f}s)", flush=True)
    Ws = 0.5 * (W + (1 - W.T - T.T))
    Ts = 0.5 * (T + T.T)
    E.DATA.mkdir(exist_ok=True)
    np.savez_compressed(E.EQ_FILE, win=Ws.astype(np.float32), tie=Ts.astype(np.float32), samples=samples * 2)
    print("saved", E.EQ_FILE)


if __name__ == "__main__":
    main()
