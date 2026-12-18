"""Loads the C engine (``csrc/engine.c``) with ctypes, compiling it if needed.

The Windows build compiles the engine once in CI and bundles the DLL.  When
running from source the library is built on first use with whatever C
compiler setuptools finds (MSVC on Windows, gcc/clang elsewhere).
"""

from __future__ import annotations

import ctypes as C
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SRC = HERE / "csrc" / "engine.c"
DATA = HERE / "data"
EQ_FILE = DATA / "eq169.npz"

if sys.platform == "win32":
    LIB_NAME = "icmb_engine.dll"
elif sys.platform == "darwin":
    LIB_NAME = "libicmb_engine.dylib"
else:
    LIB_NAME = "libicmb_engine.so"

NCLS = 169
MAXP = 9
N_BOARDS = 4096
BOARD_SEED = 0xB0A2D5EED

_lib = None


def _search_dirs():
    dirs = []
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        dirs.append(Path(meipass) / "icmbrahzzer" / "solver")
        dirs.append(Path(meipass))
    dirs.append(HERE)
    return dirs


def build(out_dir: Path | None = None, quiet: bool = True) -> Path:
    """Compile the engine into a shared library and return its path."""
    from setuptools._distutils.ccompiler import new_compiler
    from setuptools._distutils.sysconfig import customize_compiler

    out_dir = Path(out_dir or HERE)
    cc = new_compiler()
    if cc.compiler_type != "msvc":
        customize_compiler(cc)
        pre = ["-O3", "-fPIC", "-std=c99", "-fvisibility=hidden", "-pthread"]
        post = ["-lm", "-pthread"]
    else:
        pre = ["/O2", "/fp:precise"]
        post = []
    with tempfile.TemporaryDirectory() as tmp:
        objs = cc.compile([str(SRC)], output_dir=tmp, extra_preargs=pre)
        target = out_dir / LIB_NAME
        cc.link_shared_object(objs, str(target), extra_postargs=post, build_temp=tmp)
    return target


def _bind(lib):
    i, u64, f, d, vp = C.c_int, C.c_uint64, C.POINTER(C.c_float), C.POINTER(C.c_double), C.c_void_p
    ip, ub = C.POINTER(C.c_int), C.POINTER(C.c_ubyte)
    sig = {
        "eng_eval": (C.c_uint32, [ip, i]),
        "eng_class_info": (None, [ip, ip, ip, ip]),
        "eng_equity_table": (None, [i, u64, i, i, f, f]),
        "eng_exact_pair": (None, [i, i, i, i, d, d, d]),
        "icm_exact_c": (i, [i, d, i, d, d]),
        "icm_table_mc": (None, [i, i, d, d, i, d, i, d, d]),
        "eng_init": (i, [f, f, i, u64]),
        "eng_set_er": (None, [f, f]),
        "eng_get_cnt": (None, [f]),
        "sv_create": (vp, [i, i, ip, ip, ip, ip, i, ip, ip, i, ip, ip, ip, ip, ip, i, d, i, u64]),
        "sv_slots": (C.c_size_t, [vp]),
        "sv_set_multiway": (None, [vp, i, i, i]),
        "sv_set_speed": (None, [vp, i, i]),
        "sv_set_dcfr": (None, [vp, C.c_double, C.c_double, C.c_double, i]),
        "sv_free": (None, [vp]),
        "sv_set_lock": (None, [vp, i, f, ub]),
        "sv_clear_locks": (None, [vp]),
        "sv_reset": (None, [vp]),
        "sv_run": (i, [vp, i, ip]),
        "sv_evaluate": (None, [vp, i, f, f, f, d, d]),
        "sv_iterations": (i, [vp]),
        "sv_get_regrets": (None, [vp, f]),
        "sv_set_regrets": (None, [vp, f, i]),
        "sv_set_warm": (None, [vp, f, C.c_float, i]),
        "sv_set_state": (None, [vp, f, f, i]),
        "sv_get_ssum": (None, [vp, f]),
        "sv_set_threads": (i, [vp, i]),
        "sv_debug_terminal": (None, [vp, i, f, i, i, d]),
    }
    for name, (res, args) in sig.items():
        fn = getattr(lib, name)
        fn.restype = res
        fn.argtypes = args
    return lib


def load(auto_build: bool = True):
    """The loaded engine library (built on first use when running from source)."""
    global _lib
    if _lib is not None:
        return _lib
    path = None
    for d in _search_dirs():
        p = d / LIB_NAME
        if p.exists():
            path = p
            break
    stale = path is not None and path.parent == HERE and SRC.exists() and SRC.stat().st_mtime > path.stat().st_mtime
    if (path is None or stale) and auto_build and SRC.exists() and not getattr(sys, "frozen", False):
        path = build()
    if path is None:
        raise RuntimeError(
            "The ICMBrahzzer solver engine is missing and could not be built. "
            "Install a C compiler (Visual Studio Build Tools on Windows) and run "
            "`python -m icmbrahzzer.solver.engine`."
        )
    if sys.platform == "win32":
        os.add_dll_directory(str(path.parent))
    _lib = _bind(C.CDLL(str(path)))
    return _lib


def ptr(a: np.ndarray, kind):
    return a.ctypes.data_as(C.POINTER(kind))


_tables_ready = False
_eq = None


def equity_tables() -> tuple[np.ndarray, np.ndarray]:
    """(win, tie) 169x169 probabilities for hero class vs villain class, all-in preflop."""
    global _eq
    if _eq is None:
        z = np.load(_data_path(EQ_FILE.name))
        _eq = (z["win"].astype(np.float32), z["tie"].astype(np.float32))
    return _eq


def _data_path(name: str) -> Path:
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        p = Path(meipass) / "icmbrahzzer" / "solver" / "data" / name
        if p.exists():
            return p
    return DATA / name


def init_tables():
    """Load the equity tables into the engine and build the board pool (once)."""
    global _tables_ready
    lib = load()
    if not _tables_ready:
        win, tie = equity_tables()
        win = np.ascontiguousarray(win, dtype=np.float32)
        tie = np.ascontiguousarray(tie, dtype=np.float32)
        if lib.eng_init(ptr(win, C.c_float), ptr(tie, C.c_float), N_BOARDS, BOARD_SEED) != 0:
            raise MemoryError("engine init failed")
        _tables_ready = True
    return lib


def compat_matrix() -> np.ndarray:
    lib = init_tables()
    out = np.zeros((NCLS, NCLS), dtype=np.float32)
    lib.eng_get_cnt(ptr(out, C.c_float))
    return out


def set_er(er_ip: np.ndarray, er_oop: np.ndarray):
    lib = init_tables()
    a = np.ascontiguousarray(er_ip, dtype=np.float32)
    b = np.ascontiguousarray(er_oop, dtype=np.float32)
    lib.eng_set_er(ptr(a, C.c_float), ptr(b, C.c_float))


def evaluate_hand(cards: list[int]) -> int:
    lib = load()
    a = (C.c_int * len(cards))(*cards)
    return int(lib.eng_eval(a, len(cards)))


def icm_exact_c(stacks, payouts) -> np.ndarray:
    lib = load()
    s = np.ascontiguousarray(stacks, dtype=float)
    p = np.ascontiguousarray(payouts, dtype=float)
    out = np.zeros(len(s))
    if len(p) == 0:
        return out
    rc = lib.icm_exact_c(len(s), ptr(s, C.c_double), len(p), ptr(p, C.c_double), ptr(out, C.c_double))
    if rc != 0:
        raise ValueError("exact ICM failed")
    return out


if __name__ == "__main__":
    print(build(quiet=False))
