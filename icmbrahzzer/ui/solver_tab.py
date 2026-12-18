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
from ..solver.solve import Stopped, ACCURACY, PreflopSolver, SolveSettings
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

PRESET_INFO = {
    "Push / fold": "Every player can only fold or go all-in (ICMizer style). Smallest tree, fastest solve.",
    "Push / fold + SB limp": "Fold or all-in, but the small blind may also limp, and limp-call or limp-shove after.",
    "Min-raise / shove": "Opens are a 2bb min-raise or all-in; after a raise only all-in or call. SB may limp.",
    "Standard (open, 3-bet, shove)": "Open-raises, one 3-bet size, then all-in. SB may limp. Good default for 10-40bb.",
    "Deep (open, 3-bet, 4-bet)": "Open, 3-bet and 4-bet sizes before all-in. For deeper stacks; bigger tree.",
    "Custom": "Your own settings (Tree settings...).",
}

ACCURACY_INFO = {
    "Fast": "Quick look: stops as soon as the strategy roughly settles.",
    "Normal": "Good for study: stops once nothing is still moving (0.02% Nash distance).",
    "Precise": "Slow and exact: stops only when every line has settled (0.005% Nash distance).",
    "Custom": "Your own numbers (More...).",
}


def accuracy_name(ss: SolveSettings) -> str:
    for name, d in ACCURACY.items():
        if all(getattr(ss, k) == v for k, v in d.items()):
            return name
    return "Custom"


def _sizes(xs, unit):
    return " / ".join(f"{x:g}{unit}" for x in xs) if xs else "all-in only"


def tree_summary(s: TreeSettings) -> str:
    limp = {"none": "no limps", "sb": "SB may limp", "all": "anyone may limp"}[s.limp]
    parts = []
    if s.max_raises == 0 or (not s.open_sizes and not s.sb_open_sizes):
        parts.append("opens: all-in only")
    else:
        parts.append(f"open to {_sizes(s.open_sizes, 'bb')}")
        parts.append(f"SB open {_sizes(s.sb_open_sizes, 'bb')}")
        if s.max_raises >= 2:
            parts.append(f"3-bet {_sizes(s.threebet_ip, '×')} IP, {_sizes(s.threebet_oop, '×')} OOP")
        if s.max_raises >= 3:
            parts.append(f"4-bet {_sizes(s.fourbet, '×')}")
    parts.append(limp)
    model = "ICM $EV" if s.model == "icm" else "chip EV"
    post = {"er": "equity realisation", "raw": "raw equity", "allin": "all-in on the flop"}[s.postflop]
    return "Tree: " + " · ".join(parts) + f" · {model} · postflop: {post}"


class _Dialog(tk.Toplevel):
    def __init__(self, master, title):
        super().__init__(master)
        self.title(title)
        self.transient(master)
        self.resizable(False, False)
        self.body = ttk.Frame(self, padding=12)
        self.body.pack(fill="both", expand=True)

    def section(self, parent, title, row, col, **grid):
        lf = ttk.LabelFrame(parent, text=title, padding=(10, 6))
        lf.grid(row=row, column=col, sticky="nsew", padx=4, pady=4, **grid)
        lf.columnconfigure(1, weight=1)
        return lf

    @staticmethod
    def hint(parent, text, row, col=0, span=4, wrap=330):
        ttk.Label(parent, text=text, style="Hint.TLabel", wraplength=wrap, justify="left").grid(
            row=row, column=col, columnspan=span, sticky="w", pady=(0, 4))

    def finish(self, on_ok):
        bt = ttk.Frame(self, padding=(12, 0, 12, 12))
        bt.pack(fill="x")
        ttk.Button(bt, text="Cancel", command=self.destroy).pack(side="right")
        ttk.Button(bt, text="OK", style="Big.TButton", command=on_ok).pack(side="right", padx=(0, 6))
        self.grab_set()


class TreeDialog(_Dialog):
    """Tree settings, grouped and in plain words."""

    def __init__(self, master, settings: TreeSettings, er: dict, positions: list[str], on_ok, count_nodes=None):
        super().__init__(master, "Tree settings: which actions the solver considers")
        self.on_ok = on_ok
        self.count_nodes = count_nodes
        self.s = TreeSettings.from_dict(settings.to_dict())
        self.er = dict(er)
        self.positions = [p for p in positions if p not in ("SB", "BB")]
        self.v: dict[str, tk.Variable] = {}
        b = self.body
        left = ttk.Frame(b)
        left.grid(row=0, column=0, sticky="nsew")
        right = ttk.Frame(b)
        right.grid(row=0, column=1, sticky="nsew")

        # 1. preset
        f = self.section(left, "1. Start from a preset", 0, 0)
        self.v_preset = tk.StringVar(value="")
        cb = ttk.Combobox(f, textvariable=self.v_preset, values=list(TREE_PRESETS), state="readonly", width=32)
        cb.grid(row=0, column=0, columnspan=3, sticky="w")
        cb.bind("<<ComboboxSelected>>", self._preset)
        self.l_preset = ttk.Label(f, text="Pick one to fill in everything below, then adjust.", style="Hint.TLabel",
                                  wraplength=330, justify="left")
        self.l_preset.grid(row=1, column=0, columnspan=3, sticky="w", pady=(4, 0))

        # 2. actions
        f = self.section(left, "2. Which actions are allowed", 1, 0)
        ttk.Label(f, text="Open-limp (just call the big blind):").grid(row=0, column=0, columnspan=3, sticky="w")
        self.v["limp"] = tk.StringVar()
        rf = ttk.Frame(f)
        rf.grid(row=1, column=0, columnspan=3, sticky="w", pady=(0, 4))
        for val, txt in (("none", "Nobody"), ("sb", "Small blind only"), ("all", "Anyone")):
            ttk.Radiobutton(rf, text=txt, value=val, variable=self.v["limp"], command=self._update).pack(
                side="left", padx=(0, 10))
        r = 2
        for key, txt in (("allow_cold_call", "Players may call a raise without having put chips in first (cold call)"),
                         ("allow_limp_raise", "A limper may re-raise when someone raises behind (limp-raise)"),
                         ("allin", "All-in is always an option")):
            self.v[key] = tk.BooleanVar()
            ttk.Checkbutton(f, text=txt, variable=self.v[key], command=self._update).grid(
                row=r, column=0, columnspan=3, sticky="w")
            r += 1

        # 3. limits
        f = self.section(left, "3. Limits (keep the tree a sensible size)", 2, 0)
        self._num(f, 0, "Raises with a size per hand", "max_raises", "then only all-in")
        self.hint(f, "1 = open only, 2 = open + 3-bet, 3 = open + 3-bet + 4-bet. 0 = push/fold.", 1)
        self._num(f, 2, "Turn a raise into all-in at", "allin_threshold", "% of the stack")
        self.hint(f, "e.g. 40: a raise that would put in 40% or more of the stack becomes an all-in.", 3)
        self._num(f, 4, "Players who may call into one pot", "max_players", "(2-5)")
        self.hint(f, "Calls that would make the pot bigger than this are not in the tree. 3 is a good default.", 5)

        # 4. sizes
        f = self.section(right, "4. Raise sizes", 0, 0)
        self.hint(f, "Several sizes: separate with commas (2, 2.5); each extra size makes the tree bigger. "
                     "Leave a box empty to allow only all-in there.", 0)
        r = 1
        r = self._num(f, r, "Open raise to", "open_sizes", "bb")
        if self.positions:
            ttk.Label(f, text="  different size for:", style="Hint.TLabel").grid(row=r, column=0, sticky="w")
            pf = ttk.Frame(f)
            pf.grid(row=r, column=1, columnspan=3, sticky="w")
            self.v_pos = {}
            for i, pos in enumerate(self.positions):
                ttk.Label(pf, text=pos).grid(row=i // 4, column=(i % 4) * 2, sticky="e", padx=(4, 2))
                var = tk.StringVar(value=_fmt_list(self.s.position_opens.get(pos, [])))
                e = ttk.Entry(pf, textvariable=var, width=5)
                e.grid(row=i // 4, column=(i % 4) * 2 + 1, sticky="w")
                var.trace_add("write", lambda *a: self._update())
                self.v_pos[pos] = var
            r += 1
        else:
            self.v_pos = {}
        r = self._num(f, r, "Small blind open to", "sb_open_sizes", "bb")
        r = self._num(f, r, "Raise over limpers to", "iso_sizes", "bb")
        r = self._num(f, r, "  plus, per limper", "iso_per_limper", "bb")
        r = self._num(f, r, "3-bet in position", "threebet_ip", "× the raise")
        r = self._num(f, r, "3-bet out of position", "threebet_oop", "× the raise")
        r = self._num(f, r, "  plus, per caller", "threebet_per_caller", "× the raise")
        r = self._num(f, r, "4-bet and later", "fourbet", "× the raise")
        r = self._num(f, r, "Limp-raise", "limp_raise", "× the raise")

        # 5. valuation
        f = self.section(right, "5. How results are valued", 1, 0)
        self.v["model"] = tk.StringVar()
        ttk.Radiobutton(f, text="ICM ($EV, uses the payouts)", value="icm", variable=self.v["model"],
                        command=self._update).grid(row=0, column=0, columnspan=3, sticky="w")
        ttk.Radiobutton(f, text="Chip EV (chips only, like a cash game)", value="chipev", variable=self.v["model"],
                        command=self._update).grid(row=1, column=0, columnspan=3, sticky="w")
        ttk.Label(f, text="When a pot is not all-in preflop (players see a flop):").grid(
            row=2, column=0, columnspan=3, sticky="w", pady=(6, 0))
        self.v["postflop"] = tk.StringVar()
        for i, (val, txt) in enumerate((("er", "Equity realisation: in position realises more of its equity"),
                                        ("raw", "Raw equity: everyone checks it down"),
                                        ("allin", "All-in on the flop: the rest of the chips go in"))):
            ttk.Radiobutton(f, text=txt, value=val, variable=self.v["postflop"], command=self._update).grid(
                row=3 + i, column=0, columnspan=3, sticky="w")
        ttk.Button(f, text="Edit realisation %...", command=self._edit_er).grid(row=6, column=0, sticky="w", pady=(2, 4))
        ttk.Label(f, text="The ante (big blind ante or every player) is set with the tournament, on the left.",
                  style="Hint.TLabel", wraplength=330, justify="left").grid(row=7, column=0, columnspan=3, sticky="w")

        # example + size check
        ex = ttk.LabelFrame(b, text="What this tree looks like", padding=(10, 6))
        ex.grid(row=1, column=0, columnspan=2, sticky="ew", padx=4, pady=4)
        self.l_example = ttk.Label(ex, text="", wraplength=720, justify="left")
        self.l_example.pack(anchor="w")
        sz = ttk.Frame(ex)
        sz.pack(fill="x", pady=(6, 0))
        ttk.Button(sz, text="Check tree size", command=self._count).pack(side="left")
        self.l_count = ttk.Label(sz, text="", style="Hint.TLabel")
        self.l_count.pack(side="left", padx=(8, 0))

        self._load(self.s)
        self.finish(self._ok)

    def _num(self, parent, row, label, key, unit):
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", pady=2)
        var = tk.StringVar()
        ttk.Entry(parent, textvariable=var, width=12).grid(row=row, column=1, sticky="w", padx=(8, 4), pady=2)
        ttk.Label(parent, text=unit, style="Hint.TLabel").grid(row=row, column=2, sticky="w")
        var.trace_add("write", lambda *a: self._update())
        self.v[key] = var
        return row + 1

    def _load(self, s: TreeSettings):
        self._loading = True
        for k, var in self.v.items():
            val = getattr(s, k)
            if k == "allin_threshold":
                var.set(f"{val * 100:g}")
            elif isinstance(val, list):
                var.set(_fmt_list(val))
            elif isinstance(val, bool):
                var.set(val)
            elif isinstance(val, float):
                var.set(f"{val:g}")
            else:
                var.set(str(val))
        for pos, var in self.v_pos.items():
            var.set(_fmt_list(s.position_opens.get(pos, [])))
        self._loading = False
        self._update()

    def _preset(self, _e=None):
        name = self.v_preset.get()
        self.l_preset.configure(text=PRESET_INFO.get(name, ""))
        try:
            base = self._read()
        except ValueError:
            base = self.s
        self._load(preset_settings(name, base))

    def _read(self) -> TreeSettings:
        v = self.v
        s = TreeSettings.from_dict(self.s.to_dict())
        for k in ("limp", "postflop", "model"):
            setattr(s, k, v[k].get())
        for k in ("open_sizes", "sb_open_sizes", "iso_sizes", "threebet_ip", "threebet_oop", "fourbet", "limp_raise"):
            setattr(s, k, _floats(v[k].get()))
        s.iso_per_limper = float(v["iso_per_limper"].get() or 0)
        s.threebet_per_caller = float(v["threebet_per_caller"].get() or 0)
        s.max_raises = max(0, int(float(v["max_raises"].get())))
        s.allin_threshold = float(v["allin_threshold"].get()) / 100
        s.max_players = max(2, min(5, int(float(v["max_players"].get()))))
        for k in ("allow_limp_raise", "allow_cold_call", "allin"):
            setattr(s, k, bool(v[k].get()))
        s.position_opens = {pos: _floats(var.get()) for pos, var in self.v_pos.items() if var.get().strip()}
        return s

    def _update(self):
        if getattr(self, "_loading", False):
            return
        try:
            s = self._read()
        except ValueError:
            self.l_example.configure(text="Some numbers can't be read yet.")
            return
        self.l_count.configure(text="")
        lines = []
        if s.max_raises == 0:
            lines.append("Every player folds or goes all-in (calls of an all-in are allowed).")
        else:
            op = s.open_sizes[0] if s.open_sizes else None
            if op:
                line = f"A player opens to {op:g}bb"
                if s.max_raises >= 2:
                    tb = (s.threebet_ip or [None])[0]
                    tbo = (s.threebet_oop or [None])[0]
                    if tb:
                        line += f" → a player behind 3-bets to {tb * op:g}bb ({tb:g}×)"
                    if tbo:
                        line += f"; a blind 3-bets to {tbo * op:g}bb ({tbo:g}×)"
                    if s.max_raises >= 3 and s.fourbet and tb:
                        line += f" → the opener 4-bets to {s.fourbet[0] * tb * op:.1f}bb ({s.fourbet[0]:g}×)"
                lines.append(line + ".")
            else:
                lines.append("Opens are all-in only.")
            if s.limp != "none" and s.iso_sizes:
                lp = "The SB limps" if s.limp == "sb" else "A player limps"
                iso = s.iso_sizes[0] + s.iso_per_limper
                line = f"{lp} → the BB raises to {iso:g}bb ({s.iso_sizes[0]:g} + {s.iso_per_limper:g} per limper)"
                if s.allow_limp_raise and s.limp_raise:
                    line += f" → the limper limp-raises to {s.limp_raise[0] * iso:g}bb"
                lines.append(line + ".")
        lines.append(f"Any raise putting in {s.allin_threshold * 100:g}% or more of a stack becomes all-in"
                     + (", and all-in is always available." if s.allin else "."))
        lines.append(f"At most {s.max_players} players call into one pot.")
        self.l_example.configure(text="\n".join(lines))

    def _count(self):
        if not self.count_nodes:
            return
        try:
            s = self._read()
        except ValueError as exc:
            self.l_count.configure(text=f"Check the numbers: {exc}")
            return
        self.l_count.configure(text="Counting...")
        self.update_idletasks()
        self.l_count.configure(text=self.count_nodes(s))

    def _edit_er(self):
        ERDialog(self, self.er, lambda er: self.er.update(er))

    def _ok(self):
        try:
            s = self._read()
        except ValueError as exc:
            messagebox.showwarning("Tree settings", f"Check the numbers: {exc}", parent=self)
            return
        self.destroy()
        self.on_ok(s, self.er)


class ERDialog(_Dialog):
    def __init__(self, master, er: dict, on_ok):
        super().__init__(master, "Equity realisation")
        self.on_ok = on_ok
        f = self.section(self.body, "Share of raw equity each hand realises postflop", 0, 0)
        self.hint(f, "100 = gets its full equity. In position usually realises more (90-110), out of position "
                     "less (60-90). Only used when the postflop model is equity realisation.", 0, wrap=380)
        ttk.Label(f, text="In position %").grid(row=1, column=1)
        ttk.Label(f, text="Out of position %").grid(row=1, column=2)
        self.er = {}
        for i, cat in enumerate(cards.ER_CATEGORIES):
            ip, oop = er.get(cat, cards.ER_DEFAULTS[cat])
            ttk.Label(f, text=cat).grid(row=i + 2, column=0, sticky="w", pady=1)
            a, b = tk.StringVar(value=f"{ip * 100:g}"), tk.StringVar(value=f"{oop * 100:g}")
            ttk.Entry(f, textvariable=a, width=7).grid(row=i + 2, column=1, padx=6)
            ttk.Entry(f, textvariable=b, width=7).grid(row=i + 2, column=2, padx=6)
            self.er[cat] = (a, b)
        ttk.Button(f, text="Defaults", command=self._defaults).grid(row=len(cards.ER_CATEGORIES) + 2, column=0,
                                                                  sticky="w", pady=(6, 0))
        self.finish(self._ok)

    def _defaults(self):
        for cat, (a, b) in self.er.items():
            ip, oop = cards.ER_DEFAULTS[cat]
            a.set(f"{ip * 100:g}")
            b.set(f"{oop * 100:g}")

    def _ok(self):
        try:
            er = {cat: (float(a.get()) / 100, float(b.get()) / 100) for cat, (a, b) in self.er.items()}
        except ValueError as exc:
            messagebox.showwarning("Equity realisation", f"Check the numbers: {exc}", parent=self)
            return
        self.destroy()
        self.on_ok(er)


class SolverDialog(_Dialog):
    def __init__(self, master, ss: SolveSettings, on_ok, library=None):
        super().__init__(master, "Solver settings: accuracy and speed")
        self.on_ok = on_ok
        b = self.body
        f = self.section(b, "Accuracy", 0, 0)
        self.hint(f, "The solver plays the hand against itself over and over until nobody can gain much by "
                     "changing their strategy. \"Nash distance\" is the most any player could still gain, as a % "
                     "of the prize money left (chip EV: big blinds per 100 hands). Lower = more exact, slower.", 0,
                  wrap=420)
        self.v_mode = tk.StringVar(value=accuracy_name(ss))
        for i, name in enumerate(list(ACCURACY) + ["Custom"]):
            ttk.Radiobutton(f, text=name, value=name, variable=self.v_mode, command=self._mode).grid(
                row=1 + i, column=0, sticky="w")
            ttk.Label(f, text=ACCURACY_INFO[name], style="Hint.TLabel").grid(row=1 + i, column=1, sticky="w")
        f = self.section(b, "Speed", 1, 0)
        ttk.Label(f, text="CPU cores to use").grid(row=0, column=0, sticky="w")
        self.v_threads = tk.StringVar(value=str(ss.threads))
        ttk.Spinbox(f, from_=0, to=64, width=5, textvariable=self.v_threads).grid(row=0, column=1, sticky="w", padx=8)
        ttk.Label(f, text="0 = all cores", style="Hint.TLabel").grid(row=0, column=2, sticky="w")
        self.v_lib = tk.BooleanVar(value=ss.library)
        ttk.Checkbutton(f, text="Remember solves: solving exactly the same spot again loads instantly",
                        variable=self.v_lib).grid(row=1, column=0, columnspan=3, sticky="w", pady=(6, 0))
        if library is not None:
            lf = ttk.Frame(f)
            lf.grid(row=2, column=0, columnspan=3, sticky="w")
            n, mb = library.stats()
            self.l_lib = ttk.Label(lf, text=f"{n} saved solve(s), {mb:.1f} MB", style="Hint.TLabel")
            self.l_lib.pack(side="left")

            def clear():
                library.clear()
                self.l_lib.configure(text="0 saved solves")
            ttk.Button(lf, text="Clear", command=clear).pack(side="left", padx=(8, 0))
        self.v_adv = tk.BooleanVar(value=accuracy_name(ss) == "Custom")
        ttk.Checkbutton(b, text="Show advanced numbers", variable=self.v_adv, command=self._adv).grid(
            row=2, column=0, sticky="w", padx=4, pady=(4, 0))
        self.f_adv = self.section(b, "Advanced", 3, 0)
        self.v = {}
        rows = [("Max iterations", "iterations", ss.iterations, "upper limit; it usually stops earlier"),
                ("Min iterations", "min_iterations", ss.min_iterations, "never stops before this"),
                ("Stop when the average node moves less than", "stable_mean", ss.stable_mean, "% of pool per check"),
                ("... and the most-changing node less than", "stable_worst", ss.stable_worst, "% of pool per check"),
                ("Stop at Nash distance %", "target_pct", ss.target_pct, ""),
                ("Boards per 3+ player pot, per iteration", "samples", ss.samples,
                 "every range is counted exactly on each board"),
                ("Boards per 3+ player pot for the final EVs", "eval_samples", ss.eval_samples, ""),
                ("Deals per card-removal refresh", "blocker_deals", ss.blocker_deals,
                 "blockers between your hand and theirs"),
                ("Measure the distance every", "check_every", ss.check_every, "iterations"),
                ("Big-field ICM trials", "icm_trials", ss.icm_trials, "only when more than 13 players are left")]
        for r, (label, key, val, hint) in enumerate(rows):
            ttk.Label(self.f_adv, text=label).grid(row=r, column=0, sticky="w", pady=2)
            var = tk.StringVar(value=f"{val:g}" if isinstance(val, float) else str(val))
            ttk.Entry(self.f_adv, textvariable=var, width=10).grid(row=r, column=1, sticky="w", padx=8, pady=2)
            ttk.Label(self.f_adv, text=hint, style="Hint.TLabel").grid(row=r, column=2, sticky="w")
            var.trace_add("write", lambda *a: self._typed())
            self.v[key] = var
        self._adv()
        self.finish(self._ok)

    def _mode(self):
        d = ACCURACY.get(self.v_mode.get())
        if d:
            self._setting = True
            for k, val in d.items():
                self.v[k].set(f"{val:g}" if isinstance(val, float) else str(val))
            self._setting = False
        else:
            self.v_adv.set(True)
            self._adv()

    def _typed(self):
        if not getattr(self, "_setting", False):
            self.v_mode.set("Custom")

    def _adv(self):
        if self.v_adv.get():
            self.f_adv.grid()
        else:
            self.f_adv.grid_remove()

    def _ok(self):
        try:
            new = SolveSettings(
                iterations=int(float(self.v["iterations"].get())), target_pct=float(self.v["target_pct"].get()),
                min_iterations=max(0, int(float(self.v["min_iterations"].get()))),
                stable_mean=float(self.v["stable_mean"].get()), stable_worst=float(self.v["stable_worst"].get()),
                samples=max(2, int(float(self.v["samples"].get()))),
                eval_samples=max(16, int(float(self.v["eval_samples"].get()))),
                blocker_deals=max(4, int(float(self.v["blocker_deals"].get()))),
                check_every=max(5, int(float(self.v["check_every"].get()))),
                icm_trials=max(1000, int(float(self.v["icm_trials"].get()))),
                threads=max(0, int(float(self.v_threads.get() or 0))), library=bool(self.v_lib.get()))
            d = ACCURACY.get(self.v_mode.get())
            if d:  # presets also carry the stopping rule
                for k, val in d.items():
                    setattr(new, k, val)
        except ValueError as exc:
            messagebox.showwarning("Solver settings", f"Check the numbers: {exc}", parent=self)
            return
        self.destroy()
        self.on_ok(new)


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
        self._show_summary()
        self.after(100, self._poll)

    # ---------------------------------------------------------- layout
    def _build(self):
        top = ttk.Frame(self)
        top.pack(fill="x", pady=(0, 2))
        ttk.Label(top, text="Tree").pack(side="left")
        self.v_preset = tk.StringVar(value="Standard (open, 3-bet, shove)")
        cb = ttk.Combobox(top, textvariable=self.v_preset, values=list(TREE_PRESETS) + ["Custom"], state="readonly",
                          width=27)
        cb.pack(side="left", padx=(4, 4))
        cb.bind("<<ComboboxSelected>>", self._preset_picked)
        ttk.Button(top, text="Edit tree...", command=self.edit_tree).pack(side="left")
        ttk.Label(top, text="Accuracy").pack(side="left", padx=(12, 0))
        self.v_acc = tk.StringVar(value="Normal")
        cba = ttk.Combobox(top, textvariable=self.v_acc, values=list(ACCURACY) + ["Custom"], state="readonly", width=8)
        cba.pack(side="left", padx=(4, 4))
        cba.bind("<<ComboboxSelected>>", self._acc_picked)
        ttk.Button(top, text="More...", command=self.edit_solver).pack(side="left", padx=(0, 12))
        self.b_solve = ttk.Button(top, text="Solve", style="Big.TButton", command=self.solve)
        self.b_solve.pack(side="left")
        self.b_stop = ttk.Button(top, text="Stop", command=self.stop, state="disabled")
        self.b_stop.pack(side="left", padx=(6, 0))
        self.pb = ttk.Progressbar(top, length=140, maximum=1000)
        self.pb.pack(side="left", padx=(12, 0), fill="x", expand=True)
        self.l_summary = ttk.Label(self, text="", style="Hint.TLabel", wraplength=900, justify="left")
        self.l_summary.pack(fill="x", pady=(2, 0))
        self.l_prog = ttk.Label(self, text="")
        self.l_prog.pack(fill="x", pady=(0, 6))
        self.bind("<Configure>", lambda e: self.l_summary.configure(wraplength=max(300, e.width - 20)))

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
        self._show_summary()

    def _acc_picked(self, _e=None):
        d = ACCURACY.get(self.v_acc.get())
        if d:
            for k, v in d.items():
                setattr(self.solve_settings, k, v)
        else:
            self.edit_solver()
        self._show_summary()

    def _show_summary(self):
        self.l_summary.configure(text=tree_summary(self.tree_settings) + " · "
                                 + ACCURACY_INFO.get(accuracy_name(self.solve_settings), ""))
        self.v_acc.set(accuracy_name(self.solve_settings))

    def _count_nodes(self, settings: TreeSettings) -> str:
        from ..solver.tree import Spot, Tree
        t = self.app.t
        if t.validate():
            return "Fix the spot first: " + " ".join(t.validate())
        settings = TreeSettings.from_dict({**settings.to_dict(), "ante_type": t.ante_type})
        try:
            tr = Tree(Spot([p.name for p in t.table], t.positions(), [p.stack for p in t.table],
                           t.sb, t.bb, t.ante), settings)
        except TreeTooBig as exc:
            return str(exc)
        n = len(tr.nodes)
        size = "small: seconds" if n < 5_000 else ("medium: about a minute" if n < 60_000 else
                                                    "large: several minutes or more")
        return f"{n:,} decision points for this table ({size})."

    def edit_tree(self):
        def ok(s, er):
            self.tree_settings = s
            self.er_factors = er
            match = next((name for name in TREE_PRESETS
                          if preset_settings(name, s).to_dict() == s.to_dict()), "Custom")
            self.v_preset.set(match)
            self._show_summary()
        TreeDialog(self.winfo_toplevel(), self.tree_settings, self.er_factors, self.app.t.positions_in_order(),
                   ok, count_nodes=self._count_nodes)

    def edit_solver(self):
        def ok(ss):
            self.solve_settings = ss
            self._show_summary()
        SolverDialog(self.winfo_toplevel(), self.solve_settings, ok, library=self.library())
        self._show_summary()

    def library(self):
        from ..solver.library import Library
        if getattr(self, "_library", None) is None:
            self._library = Library()
        return self._library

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
        self._show_summary()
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

        lib = self.library() if ss.library else None
        locks_changed = self.dirty_locks

        self._pending = solver if rebuild else None

        def work():
            try:
                if rebuild:
                    solver.build(progress=lambda m: self.q.put(("msg", m)))
                    n = solver.import_locks(saved)
                    self.q.put(("built", (solver, n, len(saved))))
                    entry = lib.find(solver) if lib else None
                    if entry:
                        lib.load_into(solver, entry)
                        res = solver.results()
                        self.q.put(("loaded", (res, entry)))
                        return
                elif locks_changed:
                    solver.reset()  # locks changed: solve again from scratch (measured faster than warm starts)
                # otherwise: keep improving the current solution

                def prog(i, total, dist, res):
                    self.q.put(("prog", (i, total, dist, res)))
                res = solver.run(ss.iterations, prog)
                if lib:
                    try:
                        lib.save(solver, res)
                    except OSError:
                        pass
                self.q.put(("done", res))
            except TreeTooBig as exc:
                self.q.put(("error", str(exc)))
            except Stopped:
                self.q.put(("error", "Stopped while setting up the tree."))
            except Exception as exc:  # pragma: no cover - shown to the user
                self.q.put(("error", f"{type(exc).__name__}: {exc}"))

        threading.Thread(target=work, daemon=True).start()

    def stop(self):
        if self.solver is not None:
            self.solver.stop()
        pending = getattr(self, "_pending", None)
        if pending is not None and pending is not self.solver:
            pending.stop()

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
                        st = getattr(self.solver, "last_stability", None)
                        if st is not None:
                            txt += f" · still moving: avg {st[0]:.4f}%, most {st[1]:.3f}%"
                    self.l_prog.configure(text=txt)
                    if res is not None:
                        self.res = res
                        self.refresh()
                elif kind == "loaded":
                    res, entry = payload
                    self.res = res
                    self.busy = False
                    self.dirty_locks = False
                    self.b_solve.configure(state="normal")
                    self.b_stop.configure(state="disabled")
                    self.pb["value"] = 1000
                    self.l_prog.configure(text=(
                        f"Loaded your saved solve of this exact spot ({entry['iterations']:,} iterations). "
                        "Press Solve again to keep improving it."))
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
