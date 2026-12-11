"""Solver tab: HRC-style preflop solver UI (tree settings, action browser,
13x13 range grid, EVs, EV loss and node locking)."""

from __future__ import annotations

import json
import queue
import sys
import threading
import time
import tkinter as tk
import tkinter.font as tkfont
from tkinter import messagebox, ttk

import numpy as np

from ..solver import cards
from ..solver.solve import PreflopSolver, SolveSettings
from ..solver.tree import PRESETS as TREE_PRESETS, TreeSettings, TreeTooBig, preset_settings

FOLD_COL = "#7aa6e0"
CHECK_COL = "#8fca7a"
CALL_COL = "#5aa845"
RAISE_COLS = ["#f4b860", "#e8913a", "#d0652a", "#b8452a"]
ALLIN_COL = "#8b1a1a"
EMPTY_COL = "#e9e9e9"


def action_colors(kinds: list[str]) -> list[str]:
    out, r = [], 0
    for k in kinds:
        if k == "F":
            out.append(FOLD_COL)
        elif k == "X":
            out.append(CHECK_COL)
        elif k in ("C", "L"):
            out.append(CALL_COL)
        elif k == "A":
            out.append(ALLIN_COL)
        else:
            out.append(RAISE_COLS[min(r, len(RAISE_COLS) - 1)])
            r += 1
    return out


def _floats(text: str) -> list[float]:
    return [float(x) for x in text.replace(";", ",").replace(" ", ",").split(",") if x.strip()]


def _fmt_list(xs) -> str:
    return ", ".join(f"{x:g}" for x in xs)


# ---------------------------------------------------------------- grid widget

class RangeGrid(tk.Canvas):
    """13x13 hand grid.  Each cell shows the action mix as coloured bars; the
    bar height is the share of that hand still in the player's range here."""

    def __init__(self, master, on_hand=None):
        super().__init__(master, background="#ffffff", highlightthickness=0, width=520, height=520)
        self.on_hand = on_hand
        self.strategy = None
        self.reach = None
        self.colors: list[str] = []
        self.locked = np.zeros(169, bool)
        self.selected = -1
        self.heat = None   # optional (values, lo, hi) heat map instead of strategy
        self.font = tkfont.Font(family="Segoe UI" if sys.platform == "win32" else "TkDefaultFont", size=9)
        self.small = tkfont.Font(family=self.font.cget("family"), size=7)
        self.bind("<Configure>", lambda e: self.redraw())
        self.bind("<Button-1>", lambda e: self._click(e, "press"))
        self.bind("<B1-Motion>", lambda e: self._click(e, "drag"))
        self.bind("<ButtonRelease-1>", lambda e: self._click(e, "release"))
        self.bind("<Button-3>", lambda e: self._click(e, "right"))

    def set(self, strategy, reach, colors, locked=None, heat=None, selected=-1):
        self.strategy, self.reach, self.colors = strategy, reach, colors
        self.locked = np.zeros(169, bool) if locked is None else locked
        self.heat = heat
        self.selected = selected
        self.redraw()

    def cell_at(self, x, y) -> int:
        w, h = self.winfo_width(), self.winfo_height()
        size = min(w, h) / 13
        c, r = int(x // size), int(y // size)
        if 0 <= r < 13 and 0 <= c < 13:
            return r * 13 + c
        return -1

    def _click(self, e, kind):
        h = self.cell_at(e.x, e.y)
        if self.on_hand:
            self.on_hand(h, kind)

    def redraw(self):
        self.delete("all")
        w, h = self.winfo_width(), self.winfo_height()
        size = min(w, h) / 13
        for hid in range(169):
            r, c = divmod(hid, 13)
            x0, y0 = c * size, r * size
            x1, y1 = x0 + size, y0 + size
            self.create_rectangle(x0, y0, x1, y1, fill=EMPTY_COL, outline="")
            reach = 1.0 if self.reach is None else float(self.reach[hid])
            if self.heat is not None:
                vals, lo, hi = self.heat[:3]
                v = vals[hid]
                if np.isfinite(v):
                    t = 1.0 if hi - lo < 1e-9 else min(1.0, max(0.0, (v - lo) / (hi - lo)))
                    rr = int(220 - 180 * t)
                    gg = int(90 + 140 * t)
                    self.create_rectangle(x0, y0, x1, y1, fill=f"#{rr:02x}{gg:02x}70", outline="")
            elif self.strategy is not None and reach > 1e-6:
                top = y1 - (y1 - y0) * min(1.0, reach)
                xx = x0
                for a, col in enumerate(self.colors):
                    f = float(self.strategy[a][hid])
                    if f <= 1e-4:
                        continue
                    xe = xx + (x1 - x0) * f
                    self.create_rectangle(xx, top, xe, y1, fill=col, outline="")
                    xx = xe
            self.create_rectangle(x0, y0, x1, y1, outline="#ffffff", width=1)
            name = cards.NAMES[hid]
            dim = self.strategy is not None and reach <= 1e-6 and self.heat is None
            self.create_text((x0 + x1) / 2, y0 + size * 0.36, text=name, font=self.font,
                             fill="#9a9a9a" if dim else "#111111")
            if self.heat is not None:
                v = self.heat[0][hid]
                if np.isfinite(v):
                    self.create_text((x0 + x1) / 2, y0 + size * 0.72, text=self.heat[3](v) if len(self.heat) > 3 else f"{v:.2f}",
                                     font=self.small, fill="#111111")
            if self.locked[hid]:
                self.create_polygon(x1 - 9, y0 + 1, x1 - 1, y0 + 1, x1 - 1, y0 + 9, fill="#111111", outline="")
            if hid == self.selected:
                self.create_rectangle(x0 + 1, y0 + 1, x1 - 1, y1 - 1, outline="#000000", width=2)


# ---------------------------------------------------------------- dialogs

class TreeDialog(tk.Toplevel):
    def __init__(self, master, settings: TreeSettings, on_ok):
        super().__init__(master)
        self.title("Tree settings")
        self.transient(master)
        self.resizable(False, False)
        self.on_ok = on_ok
        self.s = TreeSettings.from_dict(settings.to_dict())
        fr = ttk.Frame(self, padding=12)
        fr.pack(fill="both", expand=True)
        self.v = {}
        row = 0

        def line(label, key, value, hint=""):
            nonlocal row
            ttk.Label(fr, text=label).grid(row=row, column=0, sticky="w", pady=2)
            var = tk.StringVar(value=value)
            ttk.Entry(fr, textvariable=var, width=22).grid(row=row, column=1, sticky="w", pady=2, padx=(8, 0))
            if hint:
                ttk.Label(fr, text=hint, foreground="#666666").grid(row=row, column=2, sticky="w", padx=(8, 0))
            self.v[key] = var
            row += 1

        def combo(label, key, value, values, hint=""):
            nonlocal row
            ttk.Label(fr, text=label).grid(row=row, column=0, sticky="w", pady=2)
            var = tk.StringVar(value=value)
            ttk.Combobox(fr, textvariable=var, values=values, state="readonly", width=20).grid(
                row=row, column=1, sticky="w", pady=2, padx=(8, 0))
            if hint:
                ttk.Label(fr, text=hint, foreground="#666666").grid(row=row, column=2, sticky="w", padx=(8, 0))
            self.v[key] = var
            row += 1

        def check(label, key, value):
            nonlocal row
            var = tk.BooleanVar(value=value)
            ttk.Checkbutton(fr, text=label, variable=var).grid(row=row, column=0, columnspan=3, sticky="w", pady=2)
            self.v[key] = var
            row += 1

        s = self.s
        ttk.Label(fr, text="Start from preset").grid(row=row, column=0, sticky="w", pady=(0, 6))
        self.v_preset = tk.StringVar(value="")
        cb = ttk.Combobox(fr, textvariable=self.v_preset, values=list(TREE_PRESETS), state="readonly", width=28)
        cb.grid(row=row, column=1, columnspan=2, sticky="w", pady=(0, 6), padx=(8, 0))
        cb.bind("<<ComboboxSelected>>", self._preset)
        row += 1
        self.limp_names = {"none": "Nobody", "sb": "Small blind only", "all": "Every position"}
        combo("Open limps allowed for", "limp", self.limp_names[s.limp], list(self.limp_names.values()))
        line("Open raise sizes (bb)", "open_sizes", _fmt_list(s.open_sizes), "raise to, e.g. 2, 2.5 · empty = shove only")
        line("SB open sizes (bb)", "sb_open_sizes", _fmt_list(s.sb_open_sizes))
        line("Per position", "position_opens",
             "; ".join(f"{k}={_fmt_list(v)}" for k, v in s.position_opens.items()), "e.g. BU=2.2,2.5; CO=2.3")
        line("Iso-raise vs limpers (bb)", "iso_sizes", _fmt_list(s.iso_sizes))
        line("  + per limper (bb)", "iso_per_limper", f"{s.iso_per_limper:g}")
        line("3-bet in position (x raise)", "threebet_ip", _fmt_list(s.threebet_ip))
        line("3-bet out of position (x raise)", "threebet_oop", _fmt_list(s.threebet_oop))
        line("  + per cold caller (x raise)", "threebet_per_caller", f"{s.threebet_per_caller:g}")
        line("4-bet and later (x raise)", "fourbet", _fmt_list(s.fourbet))
        check("Limpers may limp-raise", "allow_limp_raise", s.allow_limp_raise)
        line("Limp-raise sizes (x raise)", "limp_raise", _fmt_list(s.limp_raise), "empty = limp-shove only")
        check("Cold calls allowed", "allow_cold_call", s.allow_cold_call)
        check("All-in is always an option", "allin", s.allin)
        line("Sized raises per hand", "max_raises", str(s.max_raises), "after this only all-in")
        line("All-in when a raise uses (% of stack)", "allin_threshold", f"{s.allin_threshold * 100:g}")
        line("Max players flatting into a pot", "max_players", str(s.max_players), "2-5; more = much bigger tree")
        self.post_names = {"er": "Equity realisation", "raw": "Raw equity (check down)", "allin": "All-in on the flop"}
        combo("Postflop model", "postflop", self.post_names[s.postflop], list(self.post_names.values()))
        self.model_names = {"icm": "ICM ($EV)", "chipev": "Chip EV"}
        combo("Model", "model", self.model_names[s.model], list(self.model_names.values()))
        self.ante_names = {"bb": "Big blind ante (BB pays it all)", "each": "Every player pays it"}
        combo("Ante", "ante_type", self.ante_names[s.ante_type], list(self.ante_names.values()))
        bt = ttk.Frame(fr)
        bt.grid(row=row, column=0, columnspan=3, sticky="e", pady=(10, 0))
        ttk.Button(bt, text="OK", command=self._ok).pack(side="left")
        ttk.Button(bt, text="Cancel", command=self.destroy).pack(side="left", padx=(6, 0))
        self.grab_set()

    def _preset(self, _e=None):
        s = preset_settings(self.v_preset.get(), self.s)
        for k, var in self.v.items():
            val = getattr(s, k)
            if k == "limp":
                var.set(self.limp_names[val])
            elif k == "postflop":
                var.set(self.post_names[val])
            elif k == "model":
                var.set(self.model_names[val])
            elif k == "ante_type":
                var.set(self.ante_names[val])
            elif k == "allin_threshold":
                var.set(f"{val * 100:g}")
            elif k == "position_opens":
                var.set("; ".join(f"{a}={_fmt_list(b)}" for a, b in val.items()))
            elif isinstance(val, list):
                var.set(_fmt_list(val))
            elif isinstance(val, bool):
                var.set(val)
            else:
                var.set(f"{val:g}" if isinstance(val, float) else str(val))

    def _ok(self):
        v = self.v
        try:
            s = self.s
            inv = lambda d, x: next(k for k, y in d.items() if y == x)  # noqa: E731
            s.limp = inv(self.limp_names, v["limp"].get())
            s.postflop = inv(self.post_names, v["postflop"].get())
            s.model = inv(self.model_names, v["model"].get())
            s.ante_type = inv(self.ante_names, v["ante_type"].get())
            for k in ("open_sizes", "sb_open_sizes", "iso_sizes", "threebet_ip", "threebet_oop", "fourbet", "limp_raise"):
                setattr(s, k, _floats(v[k].get()))
            s.iso_per_limper = float(v["iso_per_limper"].get() or 0)
            s.threebet_per_caller = float(v["threebet_per_caller"].get() or 0)
            s.max_raises = int(v["max_raises"].get())
            s.allin_threshold = float(v["allin_threshold"].get()) / 100
            s.max_players = max(2, min(5, int(v["max_players"].get())))
            for k in ("allow_limp_raise", "allow_cold_call", "allin"):
                setattr(s, k, bool(v[k].get()))
            po = {}
            for part in v["position_opens"].get().split(";"):
                if "=" in part:
                    pos, sizes = part.split("=", 1)
                    po[pos.strip().upper()] = _floats(sizes)
            s.position_opens = po
        except (ValueError, StopIteration) as exc:
            messagebox.showwarning("Tree settings", f"Check the numbers: {exc}", parent=self)
            return
        self.destroy()
        self.on_ok(s)


class SolverDialog(tk.Toplevel):
    def __init__(self, master, ss: SolveSettings, er: dict, on_ok):
        super().__init__(master)
        self.title("Solver settings")
        self.transient(master)
        self.resizable(False, False)
        self.on_ok = on_ok
        fr = ttk.Frame(self, padding=12)
        fr.pack(fill="both", expand=True)
        self.v = {}
        rows = [("Max iterations", "iterations", ss.iterations, ""),
                ("Stop at Nash distance (% of pool)", "target_pct", ss.target_pct, "chip EV: bb per 100 hands"),
                ("Multiway deals per pot per iteration", "samples", ss.samples, "more = steadier 3-way spots"),
                ("Multiway deals for final EVs", "eval_samples", ss.eval_samples, ""),
                ("Check distance every (iterations)", "check_every", ss.check_every, ""),
                ("Big-field ICM trials", "icm_trials", ss.icm_trials, "only when > 13 players are left"),
                ("Threads (0 = all cores)", "threads", ss.threads, "")]
        for r, (label, key, val, hint) in enumerate(rows):
            ttk.Label(fr, text=label).grid(row=r, column=0, sticky="w", pady=2)
            var = tk.StringVar(value=f"{val:g}" if isinstance(val, float) else str(val))
            ttk.Entry(fr, textvariable=var, width=10).grid(row=r, column=1, sticky="w", padx=(8, 0), pady=2)
            if hint:
                ttk.Label(fr, text=hint, foreground="#666666").grid(row=r, column=2, sticky="w", padx=(8, 0))
            self.v[key] = var
        r = len(rows)
        lf = ttk.LabelFrame(fr, text="Equity realisation (share of raw equity realised postflop)", padding=8)
        lf.grid(row=r, column=0, columnspan=3, sticky="ew", pady=(10, 0))
        ttk.Label(lf, text="In position").grid(row=0, column=1)
        ttk.Label(lf, text="Out of position").grid(row=0, column=2)
        self.er = {}
        for i, cat in enumerate(cards.ER_CATEGORIES):
            ip, oop = er.get(cat, cards.ER_DEFAULTS[cat])
            ttk.Label(lf, text=cat).grid(row=i + 1, column=0, sticky="w", pady=1)
            a, b = tk.StringVar(value=f"{ip * 100:g}"), tk.StringVar(value=f"{oop * 100:g}")
            ttk.Entry(lf, textvariable=a, width=7).grid(row=i + 1, column=1, padx=6)
            ttk.Entry(lf, textvariable=b, width=7).grid(row=i + 1, column=2, padx=6)
            self.er[cat] = (a, b)
        ttk.Button(lf, text="Defaults", command=self._defaults).grid(row=len(cards.ER_CATEGORIES) + 1, column=0,
                                                                   sticky="w", pady=(6, 0))
        bt = ttk.Frame(fr)
        bt.grid(row=r + 1, column=0, columnspan=3, sticky="e", pady=(10, 0))
        ttk.Button(bt, text="OK", command=lambda: self._ok(ss)).pack(side="left")
        ttk.Button(bt, text="Cancel", command=self.destroy).pack(side="left", padx=(6, 0))
        self.grab_set()

    def _defaults(self):
        for cat, (a, b) in self.er.items():
            ip, oop = cards.ER_DEFAULTS[cat]
            a.set(f"{ip * 100:g}")
            b.set(f"{oop * 100:g}")

    def _ok(self, ss):
        try:
            new = SolveSettings(
                iterations=int(self.v["iterations"].get()), target_pct=float(self.v["target_pct"].get()),
                samples=max(4, int(self.v["samples"].get())), eval_samples=max(16, int(self.v["eval_samples"].get())),
                check_every=max(5, int(self.v["check_every"].get())), icm_trials=max(1000, int(self.v["icm_trials"].get())),
                threads=max(0, int(self.v["threads"].get())))
            er = {cat: (float(a.get()) / 100, float(b.get()) / 100) for cat, (a, b) in self.er.items()}
        except ValueError as exc:
            messagebox.showwarning("Solver settings", f"Check the numbers: {exc}", parent=self)
            return
        self.destroy()
        self.on_ok(new, er)


# ---------------------------------------------------------------- the tab

class SolverTab(ttk.Frame):
    def __init__(self, master, app):
        super().__init__(master, padding=6)
        self.app = app
        self.tree_settings = preset_settings("Standard (open, 3-bet, shove)")
        self.solve_settings = SolveSettings()
        self.er_factors: dict = {}
        self.solver: PreflopSolver | None = None
        self.sig = None
        self.res = None
        self.node = 0
        self.hand = -1
        self.busy = False
        self.dirty_locks = False
        self.saved_locks: list[dict] = []
        self.q: queue.Queue = queue.Queue()
        self.paint_set: set[int] = set()
        self._t0 = 0.0
        self._build()
        self.after(100, self._poll)

    # ---------------------------------------------------------- layout
    def _build(self):
        top = ttk.Frame(self)
        top.pack(fill="x", pady=(0, 6))
        ttk.Label(top, text="Tree").pack(side="left")
        self.v_preset = tk.StringVar(value="Standard (open, 3-bet, shove)")
        cb = ttk.Combobox(top, textvariable=self.v_preset, values=list(TREE_PRESETS) + ["Custom"], state="readonly",
                          width=28)
        cb.pack(side="left", padx=(4, 6))
        cb.bind("<<ComboboxSelected>>", self._preset_picked)
        ttk.Button(top, text="Tree settings...", command=self.edit_tree).pack(side="left")
        ttk.Button(top, text="Solver settings...", command=self.edit_solver).pack(side="left", padx=(6, 12))
        self.b_solve = ttk.Button(top, text="Solve", style="Big.TButton", command=self.solve)
        self.b_solve.pack(side="left")
        self.b_stop = ttk.Button(top, text="Stop", command=self.stop, state="disabled")
        self.b_stop.pack(side="left", padx=(6, 0))
        self.pb = ttk.Progressbar(top, length=160, maximum=1000)
        self.pb.pack(side="left", padx=(12, 6))
        self.l_prog = ttk.Label(top, text="", style="Hint.TLabel")
        self.l_prog.pack(side="left", fill="x", expand=True)

        # action line
        self.f_line = ttk.Frame(self)
        self.f_line.pack(fill="x", pady=(0, 4))
        self.f_next = ttk.Frame(self)
        self.f_next.pack(fill="x", pady=(0, 6))

        body = ttk.PanedWindow(self, orient="horizontal")
        body.pack(fill="both", expand=True)
        left = ttk.Frame(body)
        body.add(left, weight=3)
        bar = ttk.Frame(left)
        bar.pack(fill="x")
        self.l_node = ttk.Label(bar, text="Press Solve to build the tree and solve this spot.", wraplength=480,
                                justify="left")
        self.l_node.pack(side="left", fill="x", expand=True)
        vw = ttk.Frame(left)
        vw.pack(fill="x", pady=(4, 4))
        ttk.Label(vw, text="Show").pack(side="left")
        self.v_view = tk.StringVar(value="Strategy")
        cbv = ttk.Combobox(vw, textvariable=self.v_view, state="readonly", width=24,
                           values=["Strategy", "EV of best action", "EV of selected action", "EV loss of selected action"])
        cbv.pack(side="left", padx=(4, 8))
        cbv.bind("<<ComboboxSelected>>", lambda e: self.refresh())
        ttk.Label(vw, text="Action").pack(side="left")
        self.v_act = tk.StringVar()
        self.cb_act = ttk.Combobox(vw, textvariable=self.v_act, state="readonly", width=18)
        self.cb_act.pack(side="left", padx=(4, 0))
        self.cb_act.bind("<<ComboboxSelected>>", lambda e: self.refresh())
        self.grid_w = RangeGrid(left, on_hand=self._grid_event)
        self.grid_w.pack(fill="both", expand=True)

        right = ttk.Frame(body, padding=(8, 0, 0, 0))
        body.add(right, weight=2)
        self.g_legend = ttk.Treeview(right, columns=("pct", "combos", "ev"), show="tree headings", height=6)
        self.g_legend.heading("#0", text="Action")
        self.g_legend.heading("pct", text="Range %")
        self.g_legend.heading("combos", text="Combos")
        self.g_legend.heading("ev", text="Avg EV")
        self.g_legend.column("#0", width=130)
        for c, w in (("pct", 70), ("combos", 70), ("ev", 90)):
            self.g_legend.column(c, width=w, anchor="e")
        self.g_legend.pack(fill="x")
        self.g_legend.bind("<<TreeviewSelect>>", self._legend_pick)
        rt = ttk.Frame(right)
        rt.pack(fill="x", pady=(4, 0))
        ttk.Button(rt, text="Copy range of action", command=self.copy_range).pack(side="left")
        ttk.Button(rt, text="Copy all ranges", command=self.copy_all).pack(side="left", padx=(6, 0))

        side = ttk.Notebook(right)
        side.pack(fill="both", expand=True, pady=(8, 0))
        self.side = side
        lf = ttk.Frame(side, padding=6)
        side.add(lf, text="Selected hand")
        self.l_hand = ttk.Label(lf, text="Click a hand on the grid.", wraplength=330, justify="left")
        self.l_hand.pack(anchor="w")
        self.g_hand = ttk.Treeview(lf, columns=("freq", "ev", "loss"), show="tree headings", height=6)
        self.g_hand.heading("#0", text="Action")
        self.g_hand.heading("freq", text="Freq")
        self.g_hand.heading("ev", text="EV")
        self.g_hand.heading("loss", text="EV loss")
        self.g_hand.column("#0", width=120)
        for c, w in (("freq", 60), ("ev", 90), ("loss", 90)):
            self.g_hand.column(c, width=w, anchor="e")
        self.g_hand.pack(fill="x", pady=(4, 0))

        lk = ttk.Frame(side, padding=6)
        side.add(lk, text="Node lock")
        self.lock_tab = lk
        ttk.Label(lk, text="Lock how the player to act plays this node (an opponent tendency), then Re-solve: "
                           "everyone else adapts to it.", style="Hint.TLabel", wraplength=330,
                  justify="left").pack(anchor="w", pady=(0, 4))
        nb = ttk.Notebook(lk)
        nb.pack(fill="x")
        # paint
        p = ttk.Frame(nb, padding=6)
        nb.add(p, text="Paint hands")
        self.v_paint = tk.BooleanVar(value=False)
        ttk.Checkbutton(p, text="Paint on the grid (drag to paint, right-click to unlock a hand)",
                        variable=self.v_paint).grid(row=0, column=0, columnspan=3, sticky="w")
        ttk.Label(p, text="Action").grid(row=1, column=0, sticky="w", pady=2)
        self.v_paint_act = tk.StringVar()
        self.cb_paint = ttk.Combobox(p, textvariable=self.v_paint_act, state="readonly", width=16)
        self.cb_paint.grid(row=1, column=1, sticky="w", padx=4)
        ttk.Label(p, text="Frequency %").grid(row=2, column=0, sticky="w", pady=2)
        self.v_paint_freq = tk.StringVar(value="100")
        ttk.Spinbox(p, from_=0, to=100, increment=5, textvariable=self.v_paint_freq, width=6).grid(
            row=2, column=1, sticky="w", padx=4)
        ttk.Label(p, text="The rest of each painted hand folds (or checks).", style="Hint.TLabel").grid(
            row=3, column=0, columnspan=3, sticky="w")
        # top x
        p = ttk.Frame(nb, padding=6)
        nb.add(p, text="Top X%")
        ttk.Label(p, text="Action").grid(row=0, column=0, sticky="w", pady=2)
        self.v_top_act = tk.StringVar()
        self.cb_top = ttk.Combobox(p, textvariable=self.v_top_act, state="readonly", width=16)
        self.cb_top.grid(row=0, column=1, sticky="w", padx=4)
        ttk.Label(p, text="Top % of hands").grid(row=1, column=0, sticky="w", pady=2)
        self.v_top_pct = tk.StringVar(value="20")
        ttk.Entry(p, textvariable=self.v_top_pct, width=7).grid(row=1, column=1, sticky="w", padx=4)
        self.v_top_rest = tk.StringVar(value="fold")
        ttk.Radiobutton(p, text="Every other hand folds", value="fold", variable=self.v_top_rest).grid(
            row=2, column=0, columnspan=2, sticky="w")
        ttk.Radiobutton(p, text="Solver plays the other hands", value="free", variable=self.v_top_rest).grid(
            row=3, column=0, columnspan=2, sticky="w")
        ttk.Button(p, text="Lock", command=self.lock_top).grid(row=4, column=0, sticky="w", pady=(4, 0))
        ttk.Label(p, text="Ranking: equity against a random hand.", style="Hint.TLabel").grid(
            row=5, column=0, columnspan=3, sticky="w")
        # relative
        p = ttk.Frame(nb, padding=6)
        nb.add(p, text="Tighter / looser")
        ttk.Label(p, text="Action").grid(row=0, column=0, sticky="w", pady=2)
        self.v_rel_act = tk.StringVar()
        self.cb_rel = ttk.Combobox(p, textvariable=self.v_rel_act, state="readonly", width=16)
        self.cb_rel.grid(row=0, column=1, sticky="w", padx=4)
        ttk.Label(p, text="Change vs solution %").grid(row=1, column=0, sticky="w", pady=2)
        self.v_rel = tk.StringVar(value="-30")
        ttk.Entry(p, textvariable=self.v_rel, width=7).grid(row=1, column=1, sticky="w", padx=4)
        ttk.Label(p, text="−30 = plays it with 30% fewer combos (tighter), +50 = 50% more (looser).\n"
                          "Hands closest to indifferent change first.",
                  style="Hint.TLabel", justify="left").grid(row=2, column=0, columnspan=3, sticky="w")
        ttk.Button(p, text="Lock", command=self.lock_relative).grid(row=3, column=0, sticky="w", pady=(4, 0))

        st = ttk.Frame(lk)
        st.pack(fill="x", pady=(6, 0))
        self.l_lock = ttk.Label(st, text="No locks.", style="Hint.TLabel", wraplength=330, justify="left")
        self.l_lock.pack(anchor="w")
        bt = ttk.Frame(lk)
        bt.pack(fill="x", pady=(4, 0))
        ttk.Button(bt, text="Unlock this node", command=self.clear_lock).pack(side="left")
        ttk.Button(bt, text="Unlock all", command=self.clear_all).pack(side="left", padx=(6, 0))
        ttk.Button(bt, text="Re-solve with locks", command=self.solve).pack(side="right")

        pl = ttk.Frame(side, padding=6)
        side.add(pl, text="Players")
        self.l_players = ttk.Label(pl, text="Solve to see each player's EV.", wraplength=340, justify="left")
        self.l_players.pack(anchor="w")

    # ---------------------------------------------------------- settings
    def _preset_picked(self, _e=None):
        name = self.v_preset.get()
        if name in TREE_PRESETS:
            self.tree_settings = preset_settings(name, self.tree_settings)

    def edit_tree(self):
        def ok(s):
            self.tree_settings = s
            self.v_preset.set("Custom")
        TreeDialog(self.winfo_toplevel(), self.tree_settings, ok)

    def edit_solver(self):
        def ok(ss, er):
            self.solve_settings = ss
            self.er_factors = er
        SolverDialog(self.winfo_toplevel(), self.solve_settings, self.er_factors, ok)

    def signature(self) -> str:
        t = json.loads(self.app.t.to_json())
        ss = self.solve_settings
        return json.dumps([t, self.tree_settings.to_dict(), self.er_factors,
                           ss.icm_trials, ss.samples, ss.threads], sort_keys=True)

    # ---------------------------------------------------------- persistence
    def to_dict(self) -> dict:
        locks = self.solver.export_locks() if self.solver else self.saved_locks
        return {"tree": self.tree_settings.to_dict(), "preset": self.v_preset.get(),
                "er": {k: list(v) for k, v in self.er_factors.items()},
                "solve": self.solve_settings.__dict__.copy(), "locks": locks}

    def from_dict(self, d: dict | None):
        if self.busy:
            self.stop()
        self.solver = None
        self.res = None
        self.sig = None
        self.node = 0
        self.saved_locks = []
        if d:
            self.tree_settings = TreeSettings.from_dict(d.get("tree", {}))
            self.v_preset.set(d.get("preset", "Custom"))
            self.er_factors = {k: tuple(v) for k, v in (d.get("er") or {}).items()}
            ss = d.get("solve") or {}
            known = set(SolveSettings.__dataclass_fields__)
            self.solve_settings = SolveSettings(**{k: v for k, v in ss.items() if k in known})
            self.saved_locks = d.get("locks") or []
        self.refresh()

    # ---------------------------------------------------------- solving
    def solve(self):
        if self.busy:
            return
        errs = self.app.t.validate()
        if errs:
            self.app.status(" ".join(errs), error=True)
            return
        sig = self.signature()
        rebuild = self.solver is None or sig != self.sig
        if rebuild and self.solver is not None:
            self.saved_locks = self.solver.export_locks()
        solver = self.solver
        if rebuild:
            from ..core.tournament import Tournament
            solver = PreflopSolver(Tournament.from_json(self.app.t.to_json()),
                                   TreeSettings.from_dict(self.tree_settings.to_dict()), self.solve_settings)
            solver.er_factors = dict(self.er_factors)
        else:
            solver.solve_settings = self.solve_settings
        self.busy = True
        self.b_solve.configure(state="disabled")
        self.b_stop.configure(state="normal")
        self.pb["value"] = 0
        self.l_prog.configure(text="Building tree...")
        self._t0 = time.perf_counter()
        ss = self.solve_settings
        saved = self.saved_locks

        def work():
            try:
                if rebuild:
                    solver.build(progress=lambda m: self.q.put(("msg", m)))
                    n = solver.import_locks(saved)
                    self.q.put(("built", (solver, n, len(saved))))
                else:
                    solver.reset()

                def prog(i, total, dist, res):
                    self.q.put(("prog", (i, total, dist, res)))
                res = solver.run(ss.iterations, prog)
                self.q.put(("done", res))
            except TreeTooBig as exc:
                self.q.put(("error", str(exc)))
            except Exception as exc:  # pragma: no cover - shown to the user
                self.q.put(("error", f"{type(exc).__name__}: {exc}"))

        threading.Thread(target=work, daemon=True).start()

    def stop(self):
        if self.solver is not None:
            self.solver.stop()

    def _poll(self):
        try:
            while True:
                kind, payload = self.q.get_nowait()
                if kind == "msg":
                    self.l_prog.configure(text=payload)
                elif kind == "built":
                    solver, n, tot = payload
                    self.solver = solver
                    self.sig = self.signature()
                    self.node = 0
                    self.res = None
                    tr = solver.tree
                    msg = f"Tree: {len(tr.nodes):,} nodes · solving on {solver.threads} thread(s)"
                    if tot:
                        msg += f" · {n} of {tot} locks re-applied"
                    self.l_prog.configure(text=msg)
                    self.refresh()
                elif kind == "prog":
                    i, total, dist, res = payload
                    self.pb["value"] = int(1000 * i / max(total, 1))
                    el = time.perf_counter() - self._t0
                    txt = f"Iteration {i:,}/{total:,} · {el:.0f}s"
                    if dist is not None:
                        unit = "% of pool" if self.solver.settings.model == "icm" else " bb/100"
                        txt += f" · Nash distance {dist:.3f}{unit}"
                    self.l_prog.configure(text=txt)
                    if res is not None:
                        self.res = res
                        self.refresh()
                elif kind == "done":
                    self.res = payload
                    self.busy = False
                    self.dirty_locks = False
                    self.b_solve.configure(state="normal")
                    self.b_stop.configure(state="disabled")
                    self.pb["value"] = 1000
                    s = self.solver
                    dist = s.distance_pct(payload)
                    unit = "% of pool" if s.settings.model == "icm" else " bb/100"
                    self.l_prog.configure(text=f"Solved: {payload.iterations:,} iterations in {payload.seconds:.0f}s · "
                                               f"Nash distance {dist:.3f}{unit}")
                    self.app.status("Solve finished.")
                    self.refresh()
                elif kind == "error":
                    self.busy = False
                    self.b_solve.configure(state="normal")
                    self.b_stop.configure(state="disabled")
                    self.l_prog.configure(text="")
                    self.app.status(payload, error=True)
                    messagebox.showwarning("Solver", payload)
        except queue.Empty:
            pass
        self.after(100, self._poll)

    # ---------------------------------------------------------- navigation
    def goto(self, nid: int):
        self.node = nid
        self.hand = -1 if self.hand < 0 else self.hand
        self.refresh()

    def _line_buttons(self):
        for w in self.f_line.winfo_children():
            w.destroy()
        for w in self.f_next.winfo_children():
            w.destroy()
        s = self.solver
        if s is None:
            return
        tr = s.tree
        path = tr.path(self.node)
        ttk.Button(self.f_line, text="Start", width=6, command=lambda: self.goto(0)).pack(side="left")
        for a, b in zip(path, path[1:]):
            pos = tr.spot.positions[tr.nodes[a].player]
            ttk.Button(self.f_line, text=f"{pos} {tr.nodes[b].label}",
                       command=lambda b=b: self.goto(b)).pack(side="left", padx=(4, 0))
        nd = tr.nodes[self.node]
        if nd.terminal >= 0:
            ttk.Label(self.f_next, text="End of the hand.").pack(side="left")
            return
        pos = tr.spot.positions[nd.player]
        ttk.Label(self.f_next, text=f"{pos} to act:").pack(side="left")
        strat = self.res.strategy[self.node] if self.res else None
        reach = self.res.reach[self.node] if self.res else None
        for i, (lab, child) in enumerate(zip(nd.actions, nd.children)):
            txt = lab
            if strat is not None:
                txt += f"  {cards.range_pct(strat[i], reach):.1f}%"
            b = ttk.Button(self.f_next, text=txt, command=lambda c=child: self._next(c))
            b.pack(side="left", padx=(4, 0))

    def _next(self, child):
        tr = self.solver.tree
        nd = tr.nodes[child]
        if nd.terminal >= 0:
            self.app.status("That action ends the hand.")
            return
        self.goto(child)

    # ---------------------------------------------------------- display
    def _units(self, v: float) -> str:
        if not np.isfinite(v):
            return "–"
        if self.solver and self.solver.settings.model == "chipev":
            return f"{v:,.2f}bb"
        return f"${v:,.2f}"

    def refresh(self):
        self._line_buttons()
        s = self.solver
        if s is None:
            self.grid_w.set(None, None, [])
            self.l_node.configure(text="Press Solve to build the tree and solve this spot.")
            for g in (self.g_legend, self.g_hand):
                g.delete(*g.get_children())
            n = len(self.saved_locks)
            self.l_lock.configure(text=f"{n} saved lock(s) will be applied when you solve." if n else "No locks.")
            self.l_players.configure(text="Solve to see each player's EV.")
            return
        tr = s.tree
        nd = tr.nodes[self.node]
        if nd.terminal >= 0:
            return
        sp = tr.spot
        q = nd.player
        bb = sp.bb
        behind = nd.behind[q]
        stale = "" if self.busy or self.signature() == self.sig else \
            "\nThe spot or settings changed since this solve. Press Solve to update."
        self.l_node.configure(text=(
            f"{sp.positions[q]} ({sp.names[q]}) to act · stack {sp.stacks[q] / bb:.1f}bb\n"
            f"Pot {nd.pot / bb:.2f}bb · to call {nd.to_call / bb:.2f}bb · behind {behind / bb:.1f}bb" + stale))
        acts = nd.actions
        for cb in (self.cb_act, self.cb_paint, self.cb_top, self.cb_rel):
            cb.configure(values=acts)
        for var in (self.v_act, self.v_paint_act, self.v_top_act, self.v_rel_act):
            if var.get() not in acts:
                default = next((a for a in acts if a not in ("Fold", "Check")), acts[0])
                var.set(default)
        colors = action_colors(nd.kinds)
        lock = s.current_lock(self.node)
        locked = lock[1] if lock else None
        res = self.res
        strat = res.strategy[self.node] if res else None
        reach = res.reach[self.node] if res else None
        if strat is None and lock is not None:
            strat = lock[0]
        ev = res.ev[self.node] if res else None
        view = self.v_view.get()
        heat = None
        if ev is not None and view != "Strategy":
            ai = acts.index(self.v_act.get()) if self.v_act.get() in acts else 0
            best = np.nanmax(np.where(np.isfinite(ev), ev, -np.inf), axis=0)
            if view == "EV of best action":
                vals = best
            elif view == "EV of selected action":
                vals = ev[ai]
            else:
                vals = ev[ai] - best
            fin = vals[np.isfinite(vals)]
            if len(fin):
                lo, hi = float(fin.min()), float(fin.max())
                if view == "EV loss of selected action":
                    hi = 0.0
                fmt = (lambda v: f"{v:,.2f}") if s.settings.model == "chipev" else (
                    lambda v: f"{v:,.0f}" if abs(v) >= 100 else f"{v:,.2f}")
                heat = (vals, lo, hi, fmt)
        self.grid_w.set(strat, reach, colors, locked=locked, heat=heat, selected=self.hand)
        # legend
        self.g_legend.delete(*self.g_legend.get_children())
        for i, a in enumerate(acts):
            tag = f"c{i}"
            self.g_legend.tag_configure(tag, background=colors[i],
                                        foreground="#ffffff" if colors[i] in (ALLIN_COL, "#b8452a", "#d0652a") else "#000000")
            if strat is not None:
                w = cards.COMBOS * (reach if reach is not None else 1.0)
                combos = float((w * strat[i]).sum())
                pct = combos / w.sum() * 100 if w.sum() > 0 else 0
                avg = ""
                if ev is not None:
                    ww = w * strat[i]
                    e = ev[i]
                    ok = np.isfinite(e) & (ww > 1e-3 * w)
                    if ok.any():
                        avg = self._units(float((e[ok] * ww[ok]).sum() / ww[ok].sum()))
                self.g_legend.insert("", "end", text=a, values=(f"{pct:.1f}%", f"{combos:.1f}", avg), tags=(tag,))
            else:
                self.g_legend.insert("", "end", text=a, values=("", "", ""), tags=(tag,))
        # hand panel
        self._hand_panel()
        # locks
        n_locks = len(s.locks)
        txt = "No locks at this node."
        if lock is not None:
            txt = f"{int(lock[1].sum())} of 169 hands locked at this node."
        if n_locks:
            txt += f" {n_locks} node(s) locked in total."
        if self.dirty_locks:
            txt += " Locks changed: press Re-solve to update the solution."
        self.l_lock.configure(text=txt)
        self.side.tab(self.lock_tab, text=f"Node lock ({n_locks})" if n_locks else "Node lock")
        # players
        if res is not None:
            unit = s.settings.model
            lines = ["EV of each player with the solved strategies (and how much a perfect exploiter could add):"]
            for i in range(sp.n):
                lines.append(f"{sp.positions[i]:>4} {sp.names[i]}: {self._units(res.root_ev[i])} "
                             f"(+{self._units(max(0.0, res.br_ev[i] - res.root_ev[i]))})")
            if unit == "icm":
                lines.append(f"Total {self._units(res.root_ev.sum())} of {self._units(s.pool)} left to pay.")
            self.l_players.configure(text="\n".join(lines))
        else:
            self.l_players.configure(text="Solve to see each player's EV.")

    def _hand_panel(self):
        self.g_hand.delete(*self.g_hand.get_children())
        s, h = self.solver, self.hand
        if s is None or h < 0:
            self.l_hand.configure(text="Click a hand on the grid.")
            return
        nd = s.tree.nodes[self.node]
        res = self.res
        name = cards.NAMES[h]
        if res is None:
            self.l_hand.configure(text=f"{name}: solve first to see EVs.")
            return
        strat, ev, reach = res.strategy[self.node], res.ev[self.node], res.reach[self.node]
        r = float(reach[h])
        evh = ev[:, h]
        fin = np.isfinite(evh)
        best = float(np.max(evh[fin])) if fin.any() else float("nan")
        mix = float(np.nansum(strat[:, h] * np.where(fin, evh, 0)))
        self.l_hand.configure(text=(
            f"{name} · {int(cards.COMBOS[h])} combos · {r * 100:.0f}% of them reach this node"
            + (f"\nEV of the solver's mix: {self._units(mix)}" if fin.any() else "")))
        for i, a in enumerate(nd.actions):
            e = float(evh[i])
            loss = best - e if np.isfinite(e) else float("nan")
            self.g_hand.insert("", "end", text=a, values=(f"{strat[i, h] * 100:.0f}%", self._units(e),
                                                          "best" if np.isfinite(loss) and loss < 1e-9 else
                                                          ("–" if not np.isfinite(loss) else f"−{self._units(loss)}")))

    def _legend_pick(self, _e=None):
        sel = self.g_legend.selection()
        if sel:
            self.v_act.set(self.g_legend.item(sel[0], "text"))
            if self.v_view.get() != "Strategy":
                self.refresh()

    # ---------------------------------------------------------- grid / locks
    def _grid_event(self, h, kind):
        if self.solver is None:
            return
        nd = self.solver.tree.nodes[self.node]
        if nd.terminal >= 0:
            return
        if self.v_paint.get() and not self.busy:
            if kind == "right" and h >= 0:
                mask = np.zeros(169, bool)
                mask[h] = True
                self.solver.unlock_hands(self.node, mask)
                self.dirty_locks = True
                self.refresh()
                return
            if kind in ("press", "drag") and h >= 0:
                self.paint_set.add(h)
                return
            if kind == "release" and self.paint_set:
                try:
                    f = max(0.0, min(100.0, float(self.v_paint_freq.get()))) / 100
                except ValueError:
                    f = 1.0
                mask = np.zeros(169, bool)
                mask[list(self.paint_set)] = True
                self.paint_set.clear()
                ai = nd.actions.index(self.v_paint_act.get())
                self.solver.lock_hands(self.node, mask, ai, f)
                self.dirty_locks = True
                self.refresh()
            return
        if kind == "press" and h >= 0:
            self.hand = h
            self.grid_w.selected = h
            self.grid_w.redraw()
            self._hand_panel()

    def _need_tree(self) -> bool:
        if self.solver is None:
            messagebox.showinfo("Node lock", "Solve the spot once first, then browse to the node you want to lock.")
            return False
        if self.busy:
            messagebox.showinfo("Node lock", "Wait for the solve to finish (or press Stop).")
            return False
        return True

    def lock_top(self):
        if not self._need_tree():
            return
        nd = self.solver.tree.nodes[self.node]
        try:
            pct = float(self.v_top_pct.get())
        except ValueError:
            return
        self.solver.lock_top_percent(self.node, nd.actions.index(self.v_top_act.get()), pct, self.v_top_rest.get())
        self.dirty_locks = True
        self.refresh()

    def lock_relative(self):
        if not self._need_tree():
            return
        if self.res is None:
            messagebox.showinfo("Node lock", "Solve first: tighter/looser is measured against the solution.")
            return
        nd = self.solver.tree.nodes[self.node]
        try:
            ch = float(self.v_rel.get())
            self.solver.lock_relative(self.node, nd.actions.index(self.v_rel_act.get()), ch)
        except ValueError as exc:
            messagebox.showinfo("Node lock", str(exc))
            return
        self.dirty_locks = True
        self.refresh()

    def clear_lock(self):
        if self.solver and not self.busy:
            self.solver.clear_lock(self.node)
            self.dirty_locks = True
            self.refresh()

    def clear_all(self):
        if self.solver and not self.busy:
            self.solver.clear_all_locks()
            self.dirty_locks = True
            self.refresh()
        self.saved_locks = []

    # ---------------------------------------------------------- export
    def copy_range(self):
        if not self.res or self.solver is None:
            return
        nd = self.solver.tree.nodes[self.node]
        a = self.v_act.get()
        if a not in nd.actions:
            return
        txt = cards.range_text(self.res.strategy[self.node][nd.actions.index(a)])
        self.clipboard_clear()
        self.clipboard_append(txt)
        self.app.status(f"Copied the {a} range ({len(txt)} characters).")

    def copy_all(self):
        if not self.res or self.solver is None:
            return
        tr = self.solver.tree
        nd = tr.nodes[self.node]
        lines = [tr.describe(self.node) or "Start", f"{tr.spot.positions[nd.player]} to act"]
        for i, a in enumerate(nd.actions):
            lines.append(f"{a} ({cards.range_pct(self.res.strategy[self.node][i], self.res.reach[self.node]):.1f}%): "
                         + cards.range_text(self.res.strategy[self.node][i]))
        self.clipboard_clear()
        self.clipboard_append("\n".join(lines))
        self.app.status("Copied every action's range.")
