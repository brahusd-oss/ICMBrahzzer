"""ICMBrahzzer desktop app (Tkinter: ships with Python, keeps the download small)."""

from __future__ import annotations

import json
import math
import queue
import re
import sys
import threading
import tkinter as tk
import tkinter.font as tkfont
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import numpy as np

from .. import __version__
from ..core.analysis import Analysis, analyze
from ..core.icm import EXACT_MAX_PLAYERS
from ..core.payouts import format_payouts, generate_payouts, parse_payouts
from ..core.tournament import PRESETS, Player, position_names, Tournament, example_final_table, preset_players_left

APP = "ICMBrahzzer"
FILETYPES = [("ICMBrahzzer spot", "*.icmb"), ("JSON", "*.json"), ("All files", "*.*")]
GREEN = "#13662f"
RED = "#a8231a"
FELT = "#3f9a1a"
WINDOW_BG = "#f0f0f0"


# ------------------------------------------------------------------ helpers

def parse_num(text: str, bb: float = 0.0) -> float:
    """'1,250,000' / '1.25m' / '850k' / '25bb' / '1/8bb' -> chips."""
    t = text.strip().lower().replace(",", "").replace("$", "").replace(" ", "")
    if not t:
        raise ValueError("empty")
    mult = 1.0
    if t.endswith("bb"):
        if bb <= 0:
            raise ValueError("set the big blind to use bb")
        mult, t = bb, t[:-2]
    elif t.endswith("k"):
        mult, t = 1e3, t[:-1]
    elif t.endswith("m"):
        mult, t = 1e6, t[:-1]
    if "/" in t:  # a fraction, e.g. 1/8bb
        a, b = t.split("/", 1)
        if float(b) == 0:
            raise ValueError("division by zero")
        return float(a) / float(b) * mult
    return float(t) * mult


KO_CHOICES = {"none": "None", "pko": "PKO (half in cash)", "ko": "Knockout (all in cash)"}
KO_FROM_LABEL = {v: k for k, v in KO_CHOICES.items()}


def fmt_bb(x: float) -> str:
    """Big blinds for a stack box: 25, 12.5, 7.25 (no thousands separators)."""
    return f"{round(x, 2):.2f}".rstrip("0").rstrip(".")


def has_unit(text: str) -> bool:
    t = text.strip().lower()
    return t.endswith(("bb", "k", "m"))


def fmt_num(x: float) -> str:
    return f"{x:,.0f}" if abs(x - round(x)) < 1e-9 else f"{x:,.2f}"


def money(x: float) -> str:
    return f"${x:,.2f}"


def heat(v: float, lo: float, hi: float) -> str:
    if v is None or not np.isfinite(v):
        return "#ff5050"
    t = min(1.0, max(0.0, (v - lo) / (hi - lo)))
    g = int(255 - 175 * t)
    return f"#ff{g:02x}{g:02x}"


class _Cancelled(Exception):
    pass


# ------------------------------------------------------------------ widgets

class Grid(tk.Canvas):
    """A plain table drawn on a canvas so every cell can have its own colours."""

    def __init__(self, master, row_h: int = 22):
        super().__init__(master, background="#ffffff", highlightthickness=1,
                         highlightbackground="#8a8a8a", height=60)
        self.row_h = row_h
        self.headers: list[str] = []
        self.rows: list[list[dict]] = []
        self.weights: list[float] = []
        self.aligns: list[str] = []
        self.empty_text = ""
        self.font = tkfont.nametofont("TkDefaultFont")
        self.bold = self.font.copy()
        self.bold.configure(weight="bold")
        self.bind("<Configure>", lambda e: self.redraw())

    def set(self, headers, rows, weights, aligns, empty_text=""):
        self.headers, self.rows, self.weights, self.aligns = headers, rows, weights, aligns
        self.empty_text = empty_text
        n = max(len(rows), 1)
        self.configure(height=self.row_h * (n + 1) + 2)
        self.redraw()

    def redraw(self):
        self.delete("all")
        w = max(self.winfo_width(), 50)
        if not self.headers:
            return
        tot = sum(self.weights)
        xs = [0.0]
        for wt in self.weights:
            xs.append(xs[-1] + w * wt / tot)
        rh = self.row_h
        self.create_rectangle(0, 0, w, rh, fill="#f0f0f0", outline="")
        self.create_line(0, rh, w, rh, fill="#b9b9b9")
        for c, h in enumerate(self.headers):
            self._text(xs[c], xs[c + 1], 0, h, self.aligns[c], "#1e1e1e", self.font)
            if c:
                self.create_line(xs[c], 0, xs[c], rh, fill="#d0d0d0")
        if not self.rows and self.empty_text:
            self.create_text(w / 2, rh * 1.5, text=self.empty_text, fill="#777777", font=self.font)
        for r, row in enumerate(self.rows):
            y = rh * (r + 1)
            for c, cell in enumerate(row):
                if cell.get("bg"):
                    self.create_rectangle(xs[c] + 1, y + 1, xs[c + 1] - 1, y + rh - 1, fill=cell["bg"], outline="")
                self._text(xs[c], xs[c + 1], y, cell.get("text", ""), cell.get("align", self.aligns[c]),
                           cell.get("fg", "#1e1e1e"), self.bold if cell.get("bold") else self.font)
            self.create_line(0, y + rh, w, y + rh, fill="#ececec")

    def _text(self, x0, x1, y, text, align, fg, font):
        cy = y + self.row_h / 2
        if align == "e":
            self.create_text(x1 - 6, cy, text=text, anchor="e", fill=fg, font=font)
        elif align == "w":
            self.create_text(x0 + 6, cy, text=text, anchor="w", fill=fg, font=font)
        else:
            self.create_text((x0 + x1) / 2, cy, text=text, fill=fg, font=font)


class TableView(tk.Canvas):
    """Oval poker table with a box per seat."""

    def __init__(self, master):
        super().__init__(master, background="#ffffff", highlightthickness=0)
        self.seats: list[dict] = []
        self.button = 0
        self.center = ""
        self.font = tkfont.nametofont("TkDefaultFont")
        self.bold = self.font.copy()
        self.bold.configure(weight="bold")
        self.bind("<Configure>", lambda e: self.redraw())

    def set(self, seats, button, center):
        self.seats, self.button, self.center = seats, button, center
        self.redraw()

    def redraw(self):
        self.delete("all")
        w, h = max(self.winfo_width(), 200), max(self.winfo_height(), 200)
        bw, bh = 116, 54
        cx, cy = w / 2, h / 2
        srx = max((w - bw) / 2 - 8, 80)
        sry = max(min((h - bh) / 2 - 8, srx * 0.75), 60)
        rx, ry = srx * 0.78, min(srx * 0.78 * 0.55, sry * 0.70)
        self.create_oval(cx - rx - 7, cy - ry - 7, cx + rx + 7, cy + ry + 7, fill="#c8c8c8", outline="")
        self.create_oval(cx - rx, cy - ry, cx + rx, cy + ry, fill=FELT, outline="")
        if self.center:
            self.create_text(cx, cy, text=self.center, fill="white", font=self.font, justify="center")
        n = len(self.seats)
        for i, s in enumerate(self.seats):
            ang = math.pi / 2 + 2 * math.pi * i / max(n, 1)
            sx, sy = cx + srx * math.cos(ang), cy + sry * math.sin(ang)
            x0 = min(max(sx - bw / 2, 4), w - bw - 4)
            y0 = min(max(sy - bh / 2, 4), h - bh - 4)
            self.create_rectangle(x0, y0, x0 + bw, y0 + bh, fill="#ffffff", outline="#7a7a7a")
            self.create_text(x0 + bw / 2, y0 + 10, text=f"{s['pos']}  {s['name']}", font=self.bold)
            self.create_text(x0 + bw / 2, y0 + 27, text=f"{s['bb']:.2f}bb", font=self.font)
            if s.get("ev") is not None:
                col = GREEN if s.get("diff", 0) >= 0 else RED
                self.create_text(x0 + bw / 2, y0 + 44, text=money(s["ev"]), fill=col, font=self.font)
            if i == self.button:
                dx = cx + (rx - 18) * math.cos(ang + 0.25)
                dy = cy + (ry - 14) * math.sin(ang + 0.25)
                self.create_oval(dx - 9, dy - 9, dx + 9, dy + 9, fill="#ffffff", outline="#b35a00", width=2)
                self.create_text(dx, dy, text="D", fill="#b35a00", font=self.bold)


class ScrollFrame(ttk.Frame):
    """A vertically scrolling frame for the settings column."""

    def __init__(self, master):
        super().__init__(master)
        self.canvas = tk.Canvas(self, highlightthickness=0, background=WINDOW_BG, width=400)
        self.bar = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.inner = ttk.Frame(self.canvas)
        self.inner.bind("<Configure>", lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all")))
        self._win = self.canvas.create_window((0, 0), window=self.inner, anchor="nw")
        self.canvas.bind("<Configure>", lambda e: self.canvas.itemconfigure(self._win, width=e.width))
        self.canvas.configure(yscrollcommand=self.bar.set)
        self.canvas.pack(side="left", fill="both", expand=True)
        self.bar.pack(side="right", fill="y")
        self.bind_all("<MouseWheel>", self._wheel, add="+")
        self.bind_all("<Button-4>", lambda e: self._scroll(-1), add="+")
        self.bind_all("<Button-5>", lambda e: self._scroll(1), add="+")

    def _over(self):
        w = self.winfo_containing(*self.winfo_pointerxy())
        while w is not None:
            if w is self:
                return True
            w = w.master
        return False

    def _wheel(self, e):
        if self._over():
            self._scroll(-1 if e.delta > 0 else 1)

    def _scroll(self, d):
        if self._over():
            self.canvas.yview_scroll(d * 3, "units")


_POS_ALIASES = {"BTN": "BU", "BUTTON": "BU", "D": "BU", "DEALER": "BU", "UTG+1": "UTG1", "UTG+2": "UTG2",
                "MP": "LJ", "MP1": "LJ", "MP2": "HJ", "SMALL": "SB", "BIG": "BB"}


def parse_seat_lines(text: str, bb: float) -> list[tuple[str, str]]:
    """Pasted players -> (name, stack text) in action order.

    Lines look like ``BU: 8bb``, ``SB Hero 1.25m`` or ``2200000``.  When every
    line starts with a position the rows are put in action order.
    """
    rows = []
    for raw in text.splitlines():
        ln = raw.strip()
        if not ln:
            continue
        toks = ln.replace(":", " ").replace(";", " ").replace("=", " ").split()
        pos = None
        first = toks[0].upper()
        first = _POS_ALIASES.get(first, first)
        if first in ("UTG", "UTG1", "UTG2", "LJ", "HJ", "CO", "BU", "SB", "BB") and len(toks) > 1:
            pos = first
            toks = toks[1:]
        stack = toks[-1]
        parse_num(stack, bb)  # raises ValueError if unreadable
        name = " ".join(toks[:-1])
        rows.append((pos, name, stack))
    if not 2 <= len(rows) <= 9:
        raise ValueError("Paste 2 to 9 players.")
    names = position_names(len(rows))
    if all(r[0] for r in rows):
        missing = set(names) - {r[0] for r in rows}
        if missing:
            raise ValueError(f"With {len(rows)} players the positions are {', '.join(names)}; "
                             f"missing {', '.join(sorted(missing))}.")
        rows.sort(key=lambda r: names.index(r[0]))
    out = []
    for i, (_pos, name, stack) in enumerate(rows):
        out.append((name or f"Player {i + 1}", stack))
    return out


# ------------------------------------------------------------------ main app

class App:
    def __init__(self, root: tk.Tk):
        self.root = root
        root.title(APP)
        root.geometry("1280x820")
        root.minsize(980, 620)
        self.t: Tournament = example_final_table()
        self.path: Path | None = None
        self.analysis: Analysis | None = None
        self.job_id = 0
        self.job_flag: dict | None = None
        self.q: queue.Queue = queue.Queue()
        self._loading = False
        self._calc_after = None
        self._text_after = None
        self._style()
        self._menu()
        self._layout()
        self.load_model_into_ui()
        root.after(50, self._poll)

    # ---------------------------------------------------------- look
    def _style(self):
        st = ttk.Style(self.root)
        if sys.platform == "win32" and "vista" in st.theme_names():
            st.theme_use("vista")
        elif "clam" in st.theme_names():
            st.theme_use("clam")
        base = tkfont.nametofont("TkDefaultFont")
        base.configure(family="Segoe UI" if sys.platform == "win32" else base.cget("family"), size=9)
        tkfont.nametofont("TkTextFont").configure(family=base.cget("family"), size=9)
        self.root.configure(background=WINDOW_BG)
        st.configure("Hint.TLabel", foreground="#555555")
        st.configure("Error.TLabel", foreground=RED)
        st.configure("Big.TButton", padding=(10, 4))

    def _menu(self):
        m = tk.Menu(self.root)
        f = tk.Menu(m, tearoff=False)
        f.add_command(label="New spot", accelerator="Ctrl+N", command=self.new_spot)
        f.add_command(label="Load sample final table", command=self.load_example)
        f.add_separator()
        f.add_command(label="Open...", accelerator="Ctrl+O", command=self.open_file)
        f.add_command(label="Save", accelerator="Ctrl+S", command=self.save_file)
        f.add_command(label="Save as...", command=self.save_file_as)
        f.add_separator()
        f.add_command(label="Exit", command=self.root.destroy)
        m.add_cascade(label="File", menu=f)
        tl = tk.Menu(m, tearoff=False)
        tl.add_command(label="Calculate", accelerator="F5", command=self.calculate)
        tl.add_command(label="Generate payouts...", command=self.payout_dialog)
        tl.add_separator()
        tl.add_command(label="Preflop solver", command=lambda: self.notebook.select(self.solver_tab))
        tl.add_command(label="Generate training data...", command=self.training_dialog)
        m.add_cascade(label="Tools", menu=tl)
        hp = tk.Menu(m, tearoff=False)
        hp.add_command(label="How to read the results", command=self.show_help)
        hp.add_command(label=f"About {APP}", command=self.show_about)
        m.add_cascade(label="Help", menu=hp)
        self.root.configure(menu=m)
        self.root.bind("<F5>", lambda e: self.calculate())
        self.root.bind("<Control-n>", lambda e: self.new_spot())
        self.root.bind("<Control-o>", lambda e: self.open_file())
        self.root.bind("<Control-s>", lambda e: self.save_file())

    def _entry(self, parent, row, label, var, width=16, extra=None):
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", pady=2)
        e = ttk.Entry(parent, textvariable=var, width=width)
        e.grid(row=row, column=1, sticky="ew", pady=2)
        e.bind("<Return>", self.on_setup_changed)
        e.bind("<FocusOut>", self.on_setup_changed)
        if extra is not None:
            extra.grid(row=row, column=2, sticky="w", padx=(6, 0))
        return e

    def _text(self, parent, height):
        t = tk.Text(parent, height=height, width=30, font=("Consolas", 9) if sys.platform == "win32" else "TkFixedFont",
                    relief="solid", borderwidth=1, wrap="none", undo=True)
        t.bind("<KeyRelease>", self._text_changed)
        t.bind("<FocusOut>", self.on_setup_changed)
        return t

    def _layout(self):
        # ---- status bar (packed first so it always stays visible)
        sb = ttk.Frame(self.root, padding=(8, 3))
        sb.pack(side="bottom", fill="x")
        self.l_status = ttk.Label(sb, text="Ready")
        self.l_status.pack(side="left", fill="x", expand=True)
        ttk.Label(sb, text=f"v{__version__}").pack(side="right")
        self.progress = ttk.Progressbar(sb, length=200, maximum=1000)

        pw = ttk.PanedWindow(self.root, orient="horizontal")
        pw.pack(fill="both", expand=True, padx=8, pady=(8, 0))

        # ---- left column
        left = ttk.Frame(pw)
        pw.add(left, weight=0)
        sf = ScrollFrame(left)
        sf.pack(fill="both", expand=True)
        col = sf.inner
        col.columnconfigure(0, weight=1)
        V = tk.StringVar
        self.v = {k: V() for k in ("entrants", "left", "pool", "sb", "bb", "ante", "button", "preset",
                                    "table_size", "reentries", "start", "chips", "buyin", "fmode", "fmin", "fmax")}
        self._exact = {}
        self.v_pool_auto = tk.BooleanVar(value=True)
        self.v_chips_auto = tk.BooleanVar(value=True)

        lf = ttk.LabelFrame(col, text="Tournament", padding=(10, 6))
        lf.grid(row=0, column=0, sticky="ew", padx=(0, 6), pady=(0, 8))
        lf.columnconfigure(1, weight=1)
        self._entry(lf, 0, "Entrants", self.v["entrants"])
        self._entry(lf, 1, "Players left", self.v["left"])
        self.e_pool = self._entry(lf, 2, "Prize pool $", self.v["pool"],
                                  extra=ttk.Checkbutton(lf, text="Auto", variable=self.v_pool_auto,
                                                        command=self.on_setup_changed))
        self._entry(lf, 3, "Small blind", self.v["sb"])
        self._entry(lf, 4, "Big blind", self.v["bb"])
        self.v_ante_type = tk.StringVar(value="Big blind ante")
        cb_ante = ttk.Combobox(lf, textvariable=self.v_ante_type, values=["Big blind ante", "Every player"],
                               state="readonly", width=13)
        cb_ante.bind("<<ComboboxSelected>>", self.on_setup_changed)
        self._entry(lf, 5, "Ante", self.v["ante"], extra=cb_ante)
        ttk.Label(lf, text="Bounties").grid(row=6, column=0, sticky="w", pady=2)
        kf = ttk.Frame(lf)
        kf.grid(row=6, column=1, columnspan=2, sticky="ew")
        self.v_ko = tk.StringVar(value=KO_CHOICES["none"])
        cb_ko = ttk.Combobox(kf, textvariable=self.v_ko, values=list(KO_CHOICES.values()), state="readonly", width=20)
        cb_ko.pack(side="left")
        cb_ko.bind("<<ComboboxSelected>>", self._ko_changed)
        self.l_fbounty = ttk.Label(kf, text="Field avg $")
        self.v_fbounty = tk.StringVar(value="")
        self.e_fbounty = ttk.Entry(kf, textvariable=self.v_fbounty, width=7)
        self.e_fbounty.bind("<FocusOut>", self.on_setup_changed)
        self.e_fbounty.bind("<Return>", self.on_setup_changed)
        ttk.Label(lf, text="Preset").grid(row=7, column=0, sticky="w", pady=2)
        pr = ttk.Frame(lf)
        pr.grid(row=7, column=1, columnspan=2, sticky="ew")
        self.cb_preset = ttk.Combobox(pr, textvariable=self.v["preset"], values=PRESETS, state="readonly", width=15)
        self.cb_preset.pack(side="left", fill="x", expand=True)
        ttk.Button(pr, text="Apply", command=self.apply_preset).pack(side="left", padx=(4, 0))
        self.l_situation = ttk.Label(lf, style="Hint.TLabel", wraplength=300, justify="left")
        self.l_situation.grid(row=8, column=0, columnspan=3, sticky="w", pady=(6, 0))

        lf = ttk.LabelFrame(col, text="Players at the table", padding=(10, 6))
        lf.grid(row=1, column=0, sticky="ew", padx=(0, 6), pady=(0, 8))
        lf.columnconfigure(0, weight=1)
        top = ttk.Frame(lf)
        top.grid(row=0, column=0, sticky="ew")
        ttk.Label(top, text="Players").pack(side="left")
        self.v_nplayers = tk.StringVar(value="9")
        ttk.Spinbox(top, from_=2, to=9, width=3, textvariable=self.v_nplayers, state="readonly",
                    command=self._players_count_changed).pack(side="left", padx=(6, 10))
        ttk.Button(top, text="Paste a list...", command=self.paste_stacks_dialog).pack(side="left")
        ttk.Label(top, text="Stacks in").pack(side="left", padx=(12, 4))
        self.v_unit = tk.StringVar(value="Big blinds")
        self._unit = "Big blinds"
        cb_unit = ttk.Combobox(top, textvariable=self.v_unit, values=["Big blinds", "Chips"], state="readonly", width=10)
        cb_unit.pack(side="left")
        cb_unit.bind("<<ComboboxSelected>>", self._unit_changed)
        self.l_order = ttk.Label(lf, style="Hint.TLabel", wraplength=300, justify="left")
        self.l_order.grid(row=1, column=0, sticky="w", pady=(4, 4))
        self.f_seats = ttk.Frame(lf)
        self.f_seats.grid(row=2, column=0, sticky="ew")
        self.f_seats.columnconfigure(1, weight=1)
        self.f_seats.columnconfigure(2, weight=1)
        self.seat_rows: list[dict] = []
        self.l_stack_hint = ttk.Label(lf, text="", style="Hint.TLabel", wraplength=300)
        self.l_stack_hint.grid(row=3, column=0, sticky="w", pady=(4, 0))

        lf = ttk.LabelFrame(col, text="Payouts", padding=(10, 6))
        lf.grid(row=2, column=0, sticky="ew", padx=(0, 6), pady=(0, 8))
        lf.columnconfigure(0, weight=1)
        self.tx_pay = self._text(lf, 6)
        self.tx_pay.grid(row=0, column=0, sticky="ew")
        ttk.Label(lf, text="“1: 18000”, “10-12: 1467.30”, “3: 6%” or a plain list.",
                  style="Hint.TLabel", wraplength=300).grid(row=1, column=0, sticky="w", pady=(4, 0))
        ttk.Button(lf, text="Generate typical structure...", command=self.payout_dialog).grid(
            row=2, column=0, sticky="w", pady=(4, 0))
        self.l_payouts = ttk.Label(lf, style="Hint.TLabel", wraplength=300, justify="left")
        self.l_payouts.grid(row=3, column=0, sticky="w", pady=(4, 0))

        lf = ttk.LabelFrame(col, text="More settings", padding=(10, 6))
        lf.grid(row=3, column=0, sticky="ew", padx=(0, 6), pady=(0, 8))
        lf.columnconfigure(1, weight=1)
        self._entry(lf, 0, "Re-entries", self.v["reentries"])
        self._entry(lf, 1, "Starting stack", self.v["start"])
        self.e_chips = self._entry(lf, 2, "Total chips", self.v["chips"],
                                   extra=ttk.Checkbutton(lf, text="Auto", variable=self.v_chips_auto,
                                                         command=self.on_setup_changed))
        self.l_total = lf.grid_slaves(row=2, column=0)[0]
        self._entry(lf, 3, "Buy-in $ (to pool)", self.v["buyin"])

        lf = ttk.LabelFrame(col, text="Rest of the field (players not at this table)", padding=(10, 6))
        lf.grid(row=4, column=0, sticky="ew", padx=(0, 6), pady=(0, 8))
        lf.columnconfigure(1, weight=1)
        ttk.Label(lf, text="Mode").grid(row=0, column=0, sticky="w", pady=2)
        self.cb_fmode = ttk.Combobox(lf, textvariable=self.v["fmode"], state="readonly",
                                     values=["Generate from average stack", "Enter every stack"])
        self.cb_fmode.grid(row=0, column=1, columnspan=2, sticky="ew", pady=2)
        self.cb_fmode.bind("<<ComboboxSelected>>", self.on_setup_changed)
        self.e_fmin = self._entry(lf, 1, "Smallest stack", self.v["fmin"], extra=ttk.Label(lf, text="blank = auto"))
        self.e_fmax = self._entry(lf, 2, "Biggest stack", self.v["fmax"], extra=ttk.Label(lf, text="blank = auto"))
        ttk.Label(lf, text="Every stack").grid(row=3, column=0, sticky="nw", pady=2)
        self.tx_field = self._text(lf, 4)
        self.tx_field.grid(row=3, column=1, columnspan=2, sticky="ew", pady=2)
        self.l_field = ttk.Label(lf, style="Hint.TLabel", wraplength=300, justify="left")
        self.l_field.grid(row=4, column=0, columnspan=3, sticky="w", pady=(4, 0))

        bt = ttk.Frame(left)
        bt.pack(fill="x", pady=(6, 0))
        ttk.Button(bt, text="Calculate (F5)", style="Big.TButton", command=self.calculate).pack(
            side="left", fill="x", expand=True)
        ttk.Button(bt, text="Open...", command=self.open_file).pack(side="left", padx=(6, 0))
        ttk.Button(bt, text="Save...", command=self.save_file).pack(side="left", padx=(6, 6))

        # ---- right side
        right = ttk.Frame(pw)
        pw.add(right, weight=1)
        top = ttk.Frame(right)
        top.pack(fill="x", pady=(0, 6))
        self.v_method = tk.StringVar(value="Auto")
        self.v_trials = tk.StringVar(value="200000")
        self.v_bftrials = tk.StringVar(value="60000")
        self.v_pressure = tk.BooleanVar(value=True)
        self.v_auto = tk.BooleanVar(value=True)
        ttk.Label(top, text="Engine").pack(side="left")
        cb = ttk.Combobox(top, textvariable=self.v_method, values=["Auto", "Exact", "Monte Carlo"],
                          state="readonly", width=12)
        cb.pack(side="left", padx=(4, 12))
        cb.bind("<<ComboboxSelected>>", self.on_setup_changed)
        ttk.Label(top, text="Trials").pack(side="left")
        ttk.Entry(top, textvariable=self.v_trials, width=10).pack(side="left", padx=(4, 12))
        ttk.Label(top, text="BF trials").pack(side="left")
        ttk.Entry(top, textvariable=self.v_bftrials, width=9).pack(side="left", padx=(4, 12))
        ttk.Checkbutton(top, text="Bubble factors", variable=self.v_pressure,
                        command=self.on_setup_changed).pack(side="left", padx=(0, 10))
        ttk.Checkbutton(top, text="Auto-calculate", variable=self.v_auto).pack(side="left")

        nb = ttk.Notebook(right)
        nb.pack(fill="both", expand=True)
        tab = ttk.Frame(nb, padding=8)
        nb.add(tab, text="Equity")
        self.l_summary = ttk.Label(tab, text="", wraplength=800)
        self.l_summary.pack(anchor="w", pady=(0, 6))
        self.g_equity = Grid(tab)
        self.g_equity.pack(fill="x")
        lf = ttk.LabelFrame(tab, text="Bubble factors (row = hero, column = villain)", padding=(8, 6))
        lf.pack(fill="x", pady=(10, 0))
        self.g_bf = Grid(lf)
        self.g_bf.pack(fill="x")
        ttk.Label(lf, text="Equity lost when losing an all-in of the smaller stack (no dead money) for every $1 "
                           "gained when winning it. 1.00 = no ICM pressure.",
                  style="Hint.TLabel", wraplength=800).pack(anchor="w", pady=(4, 0))

        tab = ttk.Frame(nb, padding=8)
        nb.add(tab, text="Risk premium")
        ttk.Label(tab, text="Extra equity above 50% hero needs to call an all-in of the smaller stack "
                            "with no dead money (row = hero, column = villain).",
                  style="Hint.TLabel", wraplength=800).pack(anchor="w", pady=(0, 6))
        self.g_rp = Grid(tab)
        self.g_rp.pack(fill="x")

        tab = ttk.Frame(nb, padding=8)
        nb.add(tab, text="Table")
        self.table_view = TableView(tab)
        self.table_view.pack(fill="both", expand=True)

        from .solver_tab import SolverTab

        self.solver_tab = SolverTab(nb, self)
        nb.add(self.solver_tab, text="Preflop solver")
        self.notebook = nb


    # ---------------------------------------------------------- seats (action order)
    POS_COLORS = {"BU": ("#f2c14e", "#000000"), "SB": ("#8fb8e8", "#000000"), "BB": ("#3f72c4", "#ffffff")}

    def _order_hint(self, n: int) -> str:
        if n == 2:
            return "Heads-up: the small blind is on the button and acts first."
        if n == 3:
            return "In the order they act: the button acts first 3-handed, then SB, then BB."
        return f"In the order they act: {position_names(n)[0]} (first to act) at the top, BB last."

    def _build_seat_rows(self, rows):
        """rows: (name, stack text) or (name, stack text, exact chips) in action order.  The exact chips
        are used while the box still shows the text it was written with, so converting chips to big
        blinds and back never loses anything."""
        for w in self.f_seats.winfo_children():
            w.destroy()
        self.seat_rows = []
        n = len(rows)
        names = position_names(n) if 2 <= n <= 9 else [""] * n
        ko = self.ko_on
        heads = ("Pos", "Name", "Stack (bb)" if self.in_bb else "Stack", "Chips" if self.in_bb else "bb") + \
            (("Bounty $",) if ko else ())
        for c, h in enumerate(heads):
            ttk.Label(self.f_seats, text=h, style="Hint.TLabel").grid(row=0, column=c, sticky="w", padx=(0, 4))
        for i, row in enumerate(rows):
            name, stack = row[0], row[1]
            exact = row[2] if len(row) > 2 else None
            bounty = row[3] if len(row) > 3 else ""
            pos = names[i]
            bg, fg = self.POS_COLORS.get(pos, ("#dedede", "#000000"))
            badge = tk.Label(self.f_seats, text=pos, width=5, background=bg, foreground=fg,
                             font=("Segoe UI", 9, "bold") if sys.platform == "win32" else ("TkDefaultFont", 9, "bold"))
            badge.grid(row=i + 1, column=0, sticky="w", pady=1, padx=(0, 4))
            vn, vs = tk.StringVar(value=name), tk.StringVar(value=stack)
            en = ttk.Entry(self.f_seats, textvariable=vn, width=12)
            en.grid(row=i + 1, column=1, sticky="ew", pady=1, padx=(0, 4))
            es = ttk.Entry(self.f_seats, textvariable=vs, width=11)
            es.grid(row=i + 1, column=2, sticky="ew", pady=1, padx=(0, 4))
            lb = ttk.Label(self.f_seats, text="", style="Hint.TLabel", width=11)
            lb.grid(row=i + 1, column=3, sticky="w")
            vb = tk.StringVar(value=bounty)
            ents = [en, es]
            if ko:
                eb = ttk.Entry(self.f_seats, textvariable=vb, width=7)
                eb.grid(row=i + 1, column=4, sticky="w", pady=1)
                ents.append(eb)
            for e in ents:
                e.bind("<Return>", self.on_setup_changed)
                e.bind("<FocusOut>", self.on_setup_changed)
                e.bind("<KeyRelease>", self._text_changed)
            self.seat_rows.append({"pos": pos, "name": vn, "stack": vs, "bb": lb, "bounty": vb,
                                   "exact": (stack.strip(), exact) if exact is not None else None})
        self.l_order.configure(text=self._order_hint(n))
        self.v_nplayers.set(str(n))

    def _seat_values(self) -> list[tuple]:
        return [(r["name"].get(), r["stack"].get(), r["exact"][1] if r["exact"] else None, r["bounty"].get())
                for r in self.seat_rows]

    def _players_count_changed(self):
        try:
            n = max(2, min(9, int(self.v_nplayers.get())))
        except ValueError:
            return
        rows = self._seat_values()
        if n == len(rows):
            return
        if n < len(rows):
            rows = rows[len(rows) - n:]  # the early positions leave first; BU, SB, BB stay
        else:
            stacks = [p.stack for p in self.t.table] or [self.t.starting_stack]
            avg = self._stack_text(sum(stacks) / len(stacks))
            used = {r[0] for r in rows}
            new = []
            k = 1
            while len(new) < n - len(rows):
                nm = f"Player {k}"
                if nm not in used:
                    new.append((nm, avg, None, self.v_fbounty.get() if self.ko_on else ""))
                    used.add(nm)
                k += 1
            rows = new + rows
        self._build_seat_rows(rows)
        self.on_setup_changed()

    def paste_stacks_dialog(self):
        d = tk.Toplevel(self.root)
        d.title("Paste stacks")
        d.transient(self.root)
        fr = ttk.Frame(d, padding=12)
        fr.pack(fill="both", expand=True)
        ttk.Label(fr, text="One player per line, first to act at the top. A position, a name or both are optional:\n"
                           + ("  BU: 8.5\n  SB Hero 1.25m\n  22\n(plain numbers are big blinds; k or m means chips)\n"
                              if self.in_bb else "  BU: 8bb\n  SB Hero 1.25m\n  2200000\n")
                           + "If every line starts with a position (UTG, HJ, CO, BU, SB, BB...) the order is fixed for you.",
                  justify="left").pack(anchor="w")
        tx = tk.Text(d, height=10, width=40, relief="solid", borderwidth=1)
        tx.pack(fill="both", expand=True, padx=12)

        def ok():
            try:
                rows = parse_seat_lines(tx.get("1.0", "end"), self.t.bb)
            except ValueError as exc:
                messagebox.showwarning(APP, str(exc), parent=d)
                return
            d.destroy()
            self._build_seat_rows(rows)
            self.on_setup_changed()

        bt = ttk.Frame(d, padding=12)
        bt.pack(fill="x")
        ttk.Button(bt, text="OK", command=ok).pack(side="right")
        ttk.Button(bt, text="Cancel", command=d.destroy).pack(side="right", padx=(0, 6))
        tx.focus_set()

    # ---------------------------------------------------------- knockouts
    @property
    def ko_on(self) -> bool:
        return hasattr(self, "v_ko") and KO_FROM_LABEL.get(self.v_ko.get(), "none") != "none"

    def _show_ko_field(self):
        if self.ko_on:
            self.l_fbounty.pack(side="left", padx=(8, 4))
            self.e_fbounty.pack(side="left")
        else:
            self.l_fbounty.pack_forget()
            self.e_fbounty.pack_forget()

    def _ko_changed(self, _e=None):
        rows = self._seat_values()
        self._show_ko_field()
        if self.ko_on:
            default = self.v_fbounty.get()
            rows = [r[:3] + (r[3] or default,) for r in rows]
        self._build_seat_rows(rows)
        self.on_setup_changed()

    # ---------------------------------------------------------- stack units
    @property
    def in_bb(self) -> bool:
        return self._unit == "Big blinds" and self.t.bb > 0

    def _stack_text(self, chips: float) -> str:
        """A stack for a stack box, in the unit the boxes are in."""
        if self.in_bb:
            return fmt_bb(chips / self.t.bb)
        return fmt_num(chips).replace(",", "")

    def _parse_stack(self, text: str, exact=None) -> float:
        """Stack box text -> chips.  A plain number is in the boxes' unit; 850k, 1.25m and 25bb always work.
        exact: (text, chips) the box was filled with; while the text is unchanged those chips are used."""
        if exact and exact[1] is not None and text.strip() == exact[0]:
            return float(exact[1])
        bb = self.t.bb
        if self.in_bb and not has_unit(text):
            return parse_num(text) * bb
        return parse_num(text, bb)

    def _put(self, key: str, chips):
        """Fill a stack box from chips (None = blank) and remember the exact value."""
        if chips is None or (key in ("fmin", "fmax") and not chips):
            self.v[key].set("")
            self._exact.pop(key, None)
            return
        txt = self._stack_text(chips)
        self.v[key].set(txt)
        self._exact[key] = (txt, chips)

    def _check_stack(self, text: str, chips: float, where: str, errs: list):
        if self.in_bb and not has_unit(text) and chips / self.t.bb > 5000:
            errs.append(f"{where}: {text} big blinds looks like a chip count. Switch “Stacks in” to Chips, "
                        f"or write it as {fmt_num(chips / self.t.bb / 1e3)}k")

    def _unit_changed(self, _e=None):
        new = self.v_unit.get()
        if new == self._unit:
            return
        self.on_setup_changed()        # read the boxes in the old unit first
        self._unit = new
        self.load_model_into_ui()      # then write them back in the new one

    def _stack_hint(self) -> str:
        if self.in_bb:
            return ("Stacks in big blinds: 25 or 12.5. Chips still work with k or m (850k, 1.25m). "
                    "Changing the big blind keeps the stacks in big blinds.")
        return "Stacks in chips: 1250000, 1.25m, 850k, or 25bb."

    # ---------------------------------------------------------- model <-> UI
    def load_model_into_ui(self):
        t = self.t
        self._loading = True
        try:
            v = self.v
            v["entrants"].set(fmt_num(t.entrants))
            v["left"].set(fmt_num(t.players_left))
            self.v_pool_auto.set(not t.prize_pool_override)
            v["pool"].set(fmt_num(t.prize_pool))
            v["sb"].set(fmt_num(t.sb))
            v["bb"].set(fmt_num(t.bb))
            v["ante"].set(fmt_num(t.ante))
            self.v_ante_type.set("Every player" if t.ante_type == "each" else "Big blind ante")
            if not v["preset"].get():
                v["preset"].set(PRESETS[0])
            v["reentries"].set(fmt_num(t.reentries))
            self._exact = {}
            self._put("start", t.starting_stack)
            self.v_chips_auto.set(not t.total_chips_override)
            self._put("chips", t.total_chips)
            v["buyin"].set(fmt_num(t.buy_in))
            v["fmode"].set("Enter every stack" if t.field_mode == "explicit" else "Generate from average stack")
            self._put("fmin", t.field_min)
            self._put("fmax", t.field_max)
            n = len(t.table)
            pos = t.positions()
            order = [pos.index(name) for name in position_names(n)] if 2 <= n <= 9 else list(range(n))
            self.v_ko.set(KO_CHOICES.get(t.ko, KO_CHOICES["none"]))
            self.v_fbounty.set(fmt_bb(t.field_bounty) if t.field_bounty else "")
            self._show_ko_field()
            self._build_seat_rows([(t.table[i].name, self._stack_text(t.table[i].stack), t.table[i].stack,
                                    fmt_bb(t.table[i].bounty) if t.table[i].bounty else "")
                                   for i in order])
            self._set_text(self.tx_pay, format_payouts(t.payouts))
            field_txt = [self._stack_text(x) for x in t.field_explicit]
            self._field_exact_list = (field_txt, list(t.field_explicit))
            self._set_text(self.tx_field, "\n".join(field_txt))
            self.l_stack_hint.configure(text=self._stack_hint())
        finally:
            self._loading = False
        self.model_changed()

    @staticmethod
    def _set_text(w: tk.Text, s: str):
        w.delete("1.0", "end")
        w.insert("1.0", s)
        w.edit_modified(False)

    def _text_changed(self, _e=None):
        if self._text_after:
            self.root.after_cancel(self._text_after)
        self._text_after = self.root.after(500, self.on_setup_changed)

    def on_setup_changed(self, *_):
        if self._loading:
            return
        t = self.t
        v = self.v
        errs = []
        before = t.to_json()

        def num(key, label, cast=float, allow_blank=False, bb=0.0):
            s = v[key].get()
            if allow_blank and not s.strip():
                return None
            try:
                return cast(parse_num(s, bb))
            except ValueError:
                errs.append(f"{label}: “{s}” isn't a number")
                return None

        for key, label, attr, cast in (("entrants", "Entrants", "entrants", int), ("left", "Players left", "players_left", int),
                                       ("sb", "Small blind", "sb", float), ("bb", "Big blind", "bb", float),
                                       ("reentries", "Re-entries", "reentries", int),
                                       ("buyin", "Buy-in", "buy_in", float)):
            x = num(key, label, cast)
            if x is not None:
                setattr(t, attr, max(x, 0))
        def stack(key, label, allow_blank=False):
            s_ = v[key].get()
            if allow_blank and not s_.strip():
                return None
            try:
                x_ = self._parse_stack(s_, self._exact.get(key))
            except ValueError:
                errs.append(f"{label}: “{s_}” isn't a number")
                return None
            self._check_stack(s_, x_, label, errs)
            return x_

        x = stack("start", "Starting stack")   # stacks after the big blind: they can be in big blinds
        if x is not None:
            t.starting_stack = max(x, 0)
        x = num("ante", "Ante", float, bb=t.bb)  # after the big blind, so "1/8bb" works
        if x is not None:
            t.ante = max(x, 0)
        t.ante_type = "each" if self.v_ante_type.get() == "Every player" else "bb"
        t.ko = KO_FROM_LABEL.get(self.v_ko.get(), "none")
        fb = self.v_fbounty.get().strip().replace("$", "")
        try:
            t.field_bounty = float(fb) if fb and t.ko != "none" else 0.0
        except ValueError:
            errs.append(f"Field avg bounty: “{fb}” isn't a number")
        t.entrants = max(t.entrants, 2)
        t.players_left = max(t.players_left, 2)
        t.prize_pool_override = None if self.v_pool_auto.get() else num("pool", "Prize pool")
        t.total_chips_override = None if self.v_chips_auto.get() else stack("chips", "Total chips")
        t.field_mode = "explicit" if v["fmode"].get() == "Enter every stack" else "generated"
        t.field_min = stack("fmin", "Smallest stack", allow_blank=True)
        t.field_max = stack("fmax", "Biggest stack", allow_blank=True)

        # players, entered in action order (first to act at the top)
        players = []
        for k, r in enumerate(self.seat_rows):
            name = r["name"].get().strip() or f"Player {k + 1}"
            txt = r["stack"].get().strip()
            try:
                chips = self._parse_stack(txt, r["exact"])
                self._check_stack(txt, chips, r["pos"], errs)
            except ValueError:
                errs.append(f"{r['pos']}: can't read the stack “{txt}”")
                chips = 0.0
            bounty = 0.0
            if self.ko_on:
                bt = r["bounty"].get().strip().replace("$", "")
                try:
                    bounty = float(bt) if bt else 0.0
                except ValueError:
                    errs.append(f"{r['pos']}: can't read the bounty “{bt}”")
                if bounty < 0:
                    errs.append(f"{r['pos']}: a bounty can't be negative")
                    bounty = 0.0
            players.append(Player(name, chips, bounty))
        if not errs or players:
            t.table = players
            n = len(players)
            t.button = n - 3 if n >= 3 else 0  # table stored in action order: UTG ... BU, SB, BB

        # payouts
        txt = self.tx_pay.get("1.0", "end").strip()
        if txt:
            try:
                pays = parse_payouts(txt, t.prize_pool)
                if pays:
                    t.payouts = pays
            except Exception as exc:
                errs.append(f"Payouts: {exc}")

        # explicit field
        if t.field_mode == "explicit":
            vals = []
            toks = self.tx_field.get("1.0", "end").replace(";", " ").split()
            ftxt, fchips = getattr(self, "_field_exact_list", ([], []))
            same = toks == ftxt
            for k, tok in enumerate(toks):
                try:
                    vals.append(fchips[k] if same else self._parse_stack(tok))
                except ValueError:
                    errs.append(f"Rest of field: can't read “{tok}”")
                    break
            t.field_explicit = vals

        if not errs and t.to_json() == before:
            self._sync_derived()
            return  # nothing changed: keep the current results
        self._sync_derived()
        self.model_changed(errs)

    def _sync_derived(self):
        t = self.t
        self._loading = True
        try:
            if self.v_pool_auto.get():
                self.v["pool"].set(fmt_num(t.prize_pool))
            if self.v_chips_auto.get():
                self._put("chips", t.total_chips)
            self.l_stack_hint.configure(text=self._stack_hint())
            self.l_total.configure(text="Total in play (bb)" if self.in_bb else "Total chips")
            self.e_pool.state(["disabled"] if self.v_pool_auto.get() else ["!disabled"])
            self.e_chips.state(["disabled"] if self.v_chips_auto.get() else ["!disabled"])
            for r in self.seat_rows:
                try:
                    x = self._parse_stack(r["stack"].get(), r["exact"])
                    if self.in_bb:
                        r["bb"].configure(text=fmt_num(round(x)))
                    else:
                        r["bb"].configure(text=f"{x / t.bb:.1f} bb" if t.bb else "")
                except ValueError:
                    r["bb"].configure(text="?")
            explicit = t.field_mode == "explicit"
            for e in (self.e_fmin, self.e_fmax):
                e.state(["disabled"] if explicit else ["!disabled"])
            self.tx_field.configure(state="normal" if explicit else "disabled",
                                    background="#ffffff" if explicit else "#ececec")
        finally:
            self._loading = False

    def model_changed(self, errs=None):
        self._sync_derived()
        self.refresh_summaries()
        self.analysis = None
        self.refresh_results()
        if errs:
            self.status(" · ".join(errs), error=True)
            return
        self.schedule_calc()

    def refresh_summaries(self):
        t = self.t
        bb = t.bb or 1
        paid = t.paid_places
        itm = "in the money" if t.players_left <= paid else f"{t.players_left - paid:,} from the money"
        pool = t.prize_pool or 1
        avg = t.total_chips / max(t.players_left, 1)
        self.l_situation.configure(text=(
            f"{t.players_left:,} of {t.total_entries:,} entries left · {paid:,} paid · {itm}\n"
            f"Money still to be paid: {money(t.remaining_pool)} ({t.remaining_pool / pool * 100:.1f}% of pool)\n"
            f"Average stack: {fmt_num(round(avg))} ({avg / bb:.1f} bb)"
            + (f"\nAntes: {len(t.table)} × {t.ante / bb:g}bb = {t.ante_total() / bb:g}bb in the pot"
               if t.ante and t.ante_type == "each" and t.bb else
               (f"\nAnte: the big blind pays {t.ante / bb:g}bb" if t.ante and t.bb else ""))))
        total = sum(t.payouts)
        self.l_payouts.configure(text=f"{paid:,} places paid · total {money(total)} ({total / pool * 100:.1f}% of pool)")
        if t.rest_count == 0:
            self.l_field.configure(text="Everyone left is at this table, so no other stacks are needed.")
        else:
            txt = (f"{t.rest_count:,} other players · {fmt_num(round(t.rest_chips))} chips · "
                   f"average {fmt_num(round(t.rest_average))} ({t.rest_average / bb:.1f} bb)")
            if t.field_mode == "explicit":
                txt += f" · {len(t.field_explicit):,} stacks entered"
            self.l_field.configure(text=txt)

    def refresh_results(self):
        a = self.analysis
        t = self.t
        pos = t.positions()
        heads = ["Pos", "Name", "Stack", "bb", "Chips %", "ICM $EV", "± (MC)", "EQ %", "Chip EV $", "ICM − chip EV"]
        weights = [6, 12, 12, 7, 8, 11, 7, 8, 11, 12]
        aligns = ["w", "w", "e", "e", "e", "e", "e", "e", "e", "e"]
        labels = pos
        if a is None:
            rows = []
            for i, p in enumerate(t.table):
                rows.append([{"text": pos[i], "bold": True}, {"text": p.name}, {"text": fmt_num(p.stack)},
                             {"text": f"{p.stack / (t.bb or 1):.2f}"}] + [{"text": ""}] * 6)
            self.g_equity.set(heads, rows, weights, aligns)
            self.l_summary.configure(text="")
            self._matrix(self.g_bf, labels, None, "{:.2f}", 1.0, 2.0)
            self._matrix(self.g_rp, labels, None, "{:.1%}", 0.0, 0.17)
        else:
            rows = []
            for i in range(len(a.ev)):
                d = a.ev[i] - a.chip_ev[i]
                rows.append([
                    {"text": a.positions[i], "bold": True}, {"text": a.names[i]},
                    {"text": fmt_num(a.stacks[i])}, {"text": f"{a.stacks_bb[i]:.2f}"},
                    {"text": f"{a.chip_pct[i]:.2f}%"}, {"text": money(a.ev[i]), "bold": True},
                    {"text": "" if a.method == "exact" else f"±{a.ev_se[i]:.2f}"},
                    {"text": f"{a.eq_pct[i]:.2f}%"}, {"text": money(a.chip_ev[i])},
                    {"text": f"{'+' if d >= 0 else '−'}{money(abs(d))}", "fg": GREEN if d >= 0 else RED},
                ])
            self.g_equity.set(heads, rows, weights, aligns)
            engine = "Exact ICM" if a.method == "exact" else f"Monte Carlo ICM, {a.trials:,} trials"
            self.l_summary.configure(text=f"{engine} · {a.players_left:,} players · "
                                          f"{money(a.remaining_pool)} left to pay · {a.seconds:.2f} s")
            labels = a.positions if len(set(a.positions)) == len(a.positions) else a.names
            self._matrix(self.g_bf, labels, a.bf, "{:.2f}", 1.0, 2.0)
            self._matrix(self.g_rp, labels, a.rp, "{:.1%}", 0.0, 0.17)
        seats = []
        for i, p in enumerate(t.table):
            s = {"name": p.name, "pos": pos[i], "bb": p.stack / (t.bb or 1)}
            if a is not None and i < len(a.ev):
                s["ev"] = float(a.ev[i])
                s["diff"] = float(a.ev[i] - a.chip_ev[i])
            seats.append(s)
        center = f"{t.players_left:,} left · {money(t.remaining_pool)} to play for"
        if t.bb:
            center += f"\nBlinds {fmt_num(t.sb)}/{fmt_num(t.bb)}" + (
                (f" · ante {fmt_num(t.ante)} each" if t.ante_type == "each" else f" · BB ante {fmt_num(t.ante)}")
                if t.ante else "")
        self.table_view.set(seats, t.button % max(len(t.table), 1), center)

    @staticmethod
    def _matrix(grid: Grid, labels, m, fmt, lo, hi):
        n = len(labels)
        heads = [""] + list(labels)
        rows = []
        for i in range(n):
            row = [{"text": labels[i], "bold": True, "bg": "#f0f0f0"}]
            for j in range(n):
                if i == j:
                    row.append({"bg": "#e4e4e4"})
                elif m is None:
                    row.append({"text": ""})
                else:
                    x = m[i, j]
                    row.append({"text": fmt.format(x) if np.isfinite(x) else "∞", "bg": heat(x, lo, hi)})
            rows.append(row)
        grid.set(heads, rows, [1] * (n + 1), ["center"] * (n + 1),
                 empty_text="" if n else "Add players to see this table")

    # ---------------------------------------------------------- calculation
    def method_key(self):
        return {"Auto": "auto", "Exact": "exact", "Monte Carlo": "montecarlo"}[self.v_method.get()]

    def is_fast(self):
        m = self.method_key()
        return m == "exact" or (m == "auto" and self.t.players_left <= EXACT_MAX_PLAYERS)

    def schedule_calc(self):
        errs = self.t.validate()
        if errs:
            self.status(" ".join(errs), error=True)
            return
        if self.v_auto.get() and self.is_fast():
            if self._calc_after:
                self.root.after_cancel(self._calc_after)
            self._calc_after = self.root.after(150, self.calculate)
        else:
            self.status("Inputs changed. Press Calculate (F5) to run the Monte Carlo engine.")

    def calculate(self):
        self._calc_after = None
        errs = self.t.validate()
        if errs:
            self.status(" ".join(errs), error=True)
            return
        if self.method_key() == "exact" and self.t.players_left > EXACT_MAX_PLAYERS:
            self.status(f"Exact ICM handles up to {EXACT_MAX_PLAYERS} players left. Use Auto or Monte Carlo.",
                        error=True)
            return
        try:
            trials = max(1000, int(parse_num(self.v_trials.get())))
            bf_trials = max(1000, int(parse_num(self.v_bftrials.get())))
        except ValueError:
            self.status("Trials must be whole numbers.", error=True)
            return
        if self.job_flag is not None:
            self.job_flag["cancel"] = True
        self.job_id += 1
        jid = self.job_id
        flag = {"cancel": False}
        self.job_flag = flag
        data = self.t.to_json()
        opts = dict(method=self.method_key(), trials=trials, pressure=self.v_pressure.get(),
                    pressure_trials=bf_trials)

        def work():
            def prog(f):
                if flag["cancel"]:
                    raise _Cancelled()
                self.q.put(("progress", jid, f))

            try:
                res = analyze(Tournament.from_json(data), progress=prog, **opts)
            except _Cancelled:
                return
            except Exception as exc:
                self.q.put(("error", jid, str(exc)))
                return
            self.q.put(("done", jid, res))

        if not self.is_fast():
            self.progress["value"] = 0
            self.progress.pack(side="right", padx=(0, 10))
        self.status("Calculating...")
        threading.Thread(target=work, daemon=True).start()

    def _poll(self):
        try:
            while True:
                kind, jid, payload = self.q.get_nowait()
                if jid != self.job_id:
                    continue
                if kind == "progress":
                    self.progress["value"] = int(payload * 1000)
                elif kind == "done":
                    self.job_flag = None
                    self.progress.pack_forget()
                    self.analysis = payload
                    self.refresh_results()
                    self.status(f"Done in {payload.seconds:.2f} s.")
                elif kind == "error":
                    self.job_flag = None
                    self.progress.pack_forget()
                    self.status(f"Calculation failed: {payload}", error=True)
        except queue.Empty:
            pass
        self.root.after(50, self._poll)

    def status(self, msg, error=False):
        self.l_status.configure(text=msg, style="Error.TLabel" if error else "TLabel")

    # ---------------------------------------------------------- presets / payouts
    def apply_preset(self):
        size = max(2, min(9, len(self.t.table) or 9))
        n = preset_players_left(self.t, self.v["preset"].get(), size)
        self.t.players_left = n
        self.load_model_into_ui()

    def payout_dialog(self):
        d = tk.Toplevel(self.root)
        d.title("Generate payouts")
        d.transient(self.root)
        d.resizable(False, False)
        fr = ttk.Frame(d, padding=12)
        fr.pack(fill="both", expand=True)
        vals = {k: tk.StringVar(value=x) for k, x in (("paid", "15"), ("first", "18"), ("min", "1.8"))}
        band = tk.BooleanVar(value=True)
        for r, (k, label) in enumerate((("paid", "Places paid (%)"), ("first", "1st place share (%)"),
                                        ("min", "Min cash (x buy-in)"))):
            ttk.Label(fr, text=label).grid(row=r, column=0, sticky="w", pady=3)
            ttk.Entry(fr, textvariable=vals[k], width=10).grid(row=r, column=1, sticky="w", pady=3, padx=(8, 0))
        ttk.Checkbutton(fr, text="Group places into bands (10-12, 13-15, ...)", variable=band).grid(
            row=3, column=0, columnspan=2, sticky="w", pady=3)
        ttk.Label(fr, text=f"Uses {self.t.total_entries:,} entries and a {money(self.t.prize_pool)} prize pool.",
                  style="Hint.TLabel").grid(row=4, column=0, columnspan=2, sticky="w", pady=(6, 0))

        def ok():
            try:
                paid, first, mn = (float(vals[k].get()) for k in ("paid", "first", "min"))
            except ValueError:
                messagebox.showwarning(APP, "Enter numbers in every box.", parent=d)
                return
            t = self.t
            t.payouts = generate_payouts(t.total_entries, t.prize_pool, paid, first, band.get(), mn * t.buy_in)
            d.destroy()
            self._set_text(self.tx_pay, format_payouts(t.payouts))
            self.model_changed()

        bt = ttk.Frame(fr)
        bt.grid(row=5, column=0, columnspan=2, sticky="e", pady=(10, 0))
        ttk.Button(bt, text="Generate", command=ok).pack(side="left")
        ttk.Button(bt, text="Cancel", command=d.destroy).pack(side="left", padx=(6, 0))
        d.grab_set()

    # ---------------------------------------------------------- files
    def training_dialog(self):
        from .training_dialog import TrainingDialog

        if getattr(self, "_training", None) is not None and self._training.winfo_exists():
            self._training.lift()
            return
        self._training = TrainingDialog(self.root)

    def new_spot(self):
        self.t = Tournament(table=[Player(f"Player {i + 1}", 20000) for i in range(9)])
        self.path = None
        self.root.title(APP)
        self.load_model_into_ui()
        self.solver_tab.from_dict(None)

    def load_example(self):
        self.t = example_final_table()
        self.path = None
        self.root.title(APP)
        self.load_model_into_ui()
        self.solver_tab.from_dict(None)

    def open_file(self):
        fn = filedialog.askopenfilename(filetypes=FILETYPES)
        if not fn:
            return
        try:
            text = Path(fn).read_text(encoding="utf-8")
            self.t = Tournament.from_json(text)
            solver = json.loads(text).get("solver")
        except Exception as exc:
            messagebox.showwarning(APP, f"Couldn't open the file:\n{exc}")
            return
        self.path = Path(fn)
        self.root.title(f"{APP} - {self.path.name}")
        self.load_model_into_ui()
        self.solver_tab.from_dict(solver)

    def save_file(self):
        if self.path is None:
            return self.save_file_as()
        self.on_setup_changed()
        data = json.loads(self.t.to_json())
        data["solver"] = self.solver_tab.to_dict()
        self.path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        self.status(f"Saved {self.path.name}")

    def save_file_as(self):
        name = re.sub(r"[^\w .-]", "", self.t.name) or "spot"
        fn = filedialog.asksaveasfilename(defaultextension=".icmb", initialfile=f"{name}.icmb", filetypes=FILETYPES)
        if not fn:
            return
        self.path = Path(fn)
        self.root.title(f"{APP} - {self.path.name}")
        self.save_file()

    # ---------------------------------------------------------- help
    def show_help(self):
        messagebox.showinfo("How to read the results", (
            "ICM $EV: what each stack is worth in real money (Malmuth-Harville model).\n\n"
            "EQ %: ICM $EV as a share of the money still to be paid.\n\n"
            "Chip EV $: the stack's value if every chip were worth the same. ICM − chip EV shows how ICM "
            "shrinks big stacks and props up short ones.\n\n"
            "± (MC): standard error of the Monte Carlo estimate (big fields only).\n\n"
            "Bubble factor: equity lost when losing an all-in for every $1 won when winning it.\n"
            "Risk premium: extra equity above 50% needed to call an all-in with no dead money.\n\n"
            "Big fields: players not at your table are generated from the average stack or entered one by one, "
            "and Monte Carlo samples finishing orders. These spots are approximations.\n\n"
            "Preflop solver: builds every line of the hand from your tree settings (limps, raise sizes, "
            "3-bets, shoves) and solves it for ICM $EV. Click an action under the grid to step into it; the "
            "grid shows each hand's mix (bar height = share of that hand still in the range). Click a hand for "
            "the EV of every action and how much each mistake costs. Lock opponents' tendencies on the right, "
            "then Re-solve to see the best exploit."))

    def show_about(self):
        messagebox.showinfo(f"About {APP}", f"{APP} v{__version__}\nICM calculator and preflop solver for NLH tournaments.\nBrah Studios")


def run() -> int:
    root = tk.Tk()
    try:
        from ..app import _asset

        ico = _asset("icon.ico")
        if sys.platform == "win32" and ico.exists():
            root.iconbitmap(default=str(ico))
        else:
            png = _asset("icon.png")
            if png.exists():
                root.iconphoto(True, tk.PhotoImage(file=str(png)))
    except Exception:
        pass
    App(root)
    root.mainloop()
    return 0
