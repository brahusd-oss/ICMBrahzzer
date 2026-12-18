"""Tools > Generate training data: solves random spots in the background."""

from __future__ import annotations

import os
import queue
import subprocess
import sys
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from ..training import dataset
from ..training.generate import Generator, default_folder
from ..training.spots import DEFAULT_SAT_STAGES, DEFAULT_STAGES, SAT_STAGES, STAGES


class TrainingDialog(tk.Toplevel):
    def __init__(self, master):
        super().__init__(master)
        self.title("Generate training data")
        self.transient(master)
        self.resizable(False, False)
        self.gen: Generator | None = None
        self.q: queue.Queue = queue.Queue()
        self.t0 = 0.0
        f = ttk.Frame(self, padding=12)
        f.pack(fill="both", expand=True)
        ttk.Label(f, text="Solves random, realistic tournament spots one after another and saves each "
                          "solution. This is the training data for the strategy network. It runs until you press "
                          "Stop (or the number of spots below), keeps the PC from sleeping, and you can keep using "
                          "the app meanwhile, though it will be slower.",
                  wraplength=480, justify="left").grid(row=0, column=0, columnspan=4, sticky="w", pady=(0, 8))
        ttk.Label(f, text="Save to").grid(row=1, column=0, sticky="w")
        self.v_dir = tk.StringVar(value=str(default_folder()))
        ttk.Entry(f, textvariable=self.v_dir, width=46).grid(row=1, column=1, columnspan=2, sticky="ew", padx=6)
        bf = ttk.Frame(f)
        bf.grid(row=1, column=3, sticky="w")
        ttk.Button(bf, text="Browse...", command=self._browse).pack(side="left")
        ttk.Button(bf, text="Open", command=self._open).pack(side="left", padx=(4, 0))
        ttk.Label(f, text="Accuracy").grid(row=2, column=0, sticky="w", pady=(6, 0))
        self.v_acc = tk.StringVar(value="Normal")
        ttk.Combobox(f, textvariable=self.v_acc, values=["Fast", "Normal", "Precise"], state="readonly",
                     width=10).grid(row=2, column=1, sticky="w", padx=6, pady=(6, 0))
        ttk.Label(f, text="Normal: good labels. Fast: about twice as many spots, rougher.",
                  style="Hint.TLabel").grid(row=2, column=2, columnspan=2, sticky="w", pady=(6, 0))
        ttk.Label(f, text="Players at the table").grid(row=3, column=0, sticky="w", pady=(6, 0))
        pf = ttk.Frame(f)
        pf.grid(row=3, column=1, columnspan=3, sticky="w", padx=6, pady=(6, 0))
        self.v_min, self.v_max = tk.StringVar(value="3"), tk.StringVar(value="9")
        ttk.Spinbox(pf, from_=3, to=9, width=3, textvariable=self.v_min, state="readonly").pack(side="left")
        ttk.Label(pf, text=" to ").pack(side="left")
        ttk.Spinbox(pf, from_=3, to=9, width=3, textvariable=self.v_max, state="readonly").pack(side="left")
        ttk.Label(f, text="Tournament type").grid(row=6, column=0, sticky="w", pady=(6, 0))
        self.v_mode = tk.StringVar(value="regular")
        satf = ttk.Frame(f)
        satf.grid(row=6, column=1, columnspan=3, sticky="w", padx=6, pady=(6, 0))
        for val, lab in (("regular", "Regular ICM"), ("satellite", "Satellites"), ("pko", "PKO (bounties)")):
            ttk.Radiobutton(satf, text=lab, value=val, variable=self.v_mode,
                            command=self._show_stages).pack(side="left", padx=(0, 10))
        self.l_sat = ttk.Label(f, text="", style="Hint.TLabel", wraplength=460, justify="left")
        self.l_sat.grid(row=8, column=1, columnspan=3, sticky="w", padx=6)
        ttk.Label(f, text="Stages").grid(row=7, column=0, sticky="nw", pady=(6, 0))
        self.stage_frames = {}
        self.v_stages, self.v_sat_stages = {}, {}
        for sat, table, default, store in ((False, STAGES, DEFAULT_STAGES, self.v_stages),
                                           (True, SAT_STAGES, DEFAULT_SAT_STAGES, self.v_sat_stages)):
            stf = ttk.Frame(f)
            self.stage_frames[sat] = stf
            for i, (key, (label, _w)) in enumerate(table.items()):
                v = tk.BooleanVar(value=key in default)
                store[key] = v
                ttk.Checkbutton(stf, text=label, variable=v).grid(row=i // 3, column=i % 3, sticky="w",
                                                                   padx=(0, 12))
        self._show_stages()
        ttk.Label(f, text="CPU cores").grid(row=4, column=0, sticky="w", pady=(6, 0))
        cf = ttk.Frame(f)
        cf.grid(row=4, column=1, columnspan=3, sticky="w", padx=6, pady=(6, 0))
        self.v_threads = tk.StringVar(value="0")
        ttk.Spinbox(cf, from_=0, to=64, width=4, textvariable=self.v_threads).pack(side="left")
        ttk.Label(cf, text="0 = all", style="Hint.TLabel").pack(side="left", padx=(4, 12))
        ttk.Label(cf, text="Spots at once").pack(side="left")
        self.v_parallel = tk.StringVar(value="1")
        ttk.Spinbox(cf, from_=1, to=8, width=3, textvariable=self.v_parallel).pack(side="left", padx=(4, 0))
        ttk.Label(cf, text="(they share the cores; 2 is often faster on 8+ core CPUs)",
                  style="Hint.TLabel").pack(side="left", padx=(6, 0))
        ttk.Label(f, text="Stop after").grid(row=5, column=0, sticky="w", pady=(6, 0))
        sf = ttk.Frame(f)
        sf.grid(row=5, column=1, columnspan=3, sticky="w", padx=6, pady=(6, 0))
        self.v_spots = tk.StringVar(value="")
        ttk.Entry(sf, textvariable=self.v_spots, width=8).pack(side="left")
        ttk.Label(sf, text="spots (empty = until you press Stop)", style="Hint.TLabel").pack(side="left", padx=(6, 0))
        bt = ttk.Frame(f)
        bt.grid(row=10, column=0, columnspan=4, sticky="w", pady=(10, 4))
        self.b_start = ttk.Button(bt, text="Start", style="Big.TButton", command=self.start)
        self.b_start.pack(side="left")
        self.b_stop = ttk.Button(bt, text="Stop", command=self.stop, state="disabled")
        self.b_stop.pack(side="left", padx=(6, 0))
        self.l_status = ttk.Label(f, text="", wraplength=480, justify="left")
        self.l_status.grid(row=11, column=0, columnspan=4, sticky="w")
        self.log = tk.Listbox(f, height=8, width=80)
        self.log.grid(row=12, column=0, columnspan=4, sticky="ew", pady=(6, 0))
        self._update_stats()
        self.protocol("WM_DELETE_WINDOW", self._close)
        self.after(200, self._poll)

    def _show_stages(self):
        mode = self.v_mode.get()
        sat = mode == "satellite"
        self.stage_frames[not sat].grid_forget()
        self.stage_frames[sat].grid(row=7, column=1, columnspan=3, sticky="w", padx=6, pady=(6, 0))
        self.l_sat.configure(text={
            "regular": "Only regular ICM tournaments (paid ladders), no bounties.",
            "satellite": "Only satellites: every seat worth the same, leftover cash to the next place out.",
            "pko": "Only progressive knockouts: a paid ladder plus a bounty on every head (busting someone "
                   "pays half of it in cash, half goes on your head).",
        }[mode])

    def _browse(self):
        d = filedialog.askdirectory(parent=self, initialdir=self.v_dir.get())
        if d:
            self.v_dir.set(d)
            self._update_stats()

    def _open(self):
        d = Path(self.v_dir.get())
        d.mkdir(parents=True, exist_ok=True)
        if sys.platform == "win32":
            os.startfile(d)  # noqa: S606
        else:
            subprocess.Popen(["xdg-open" if sys.platform != "darwin" else "open", str(d)])

    def _update_stats(self, extra: str = ""):
        n, mb = dataset.stats(Path(self.v_dir.get()))
        txt = f"{n:,} spots saved in this folder ({mb:,.0f} MB)."
        if self.gen is not None and self.gen.done:
            el = time.perf_counter() - self.t0
            txt += f" This run: {self.gen.done} spots in {el / 60:.0f} min ({el / self.gen.done:.0f}s each)."
        self.l_status.configure(text=txt + extra)

    def start(self):
        if self.gen is not None:
            return
        try:
            lo, hi = int(self.v_min.get()), int(self.v_max.get())
            spots = int(self.v_spots.get()) if self.v_spots.get().strip() else None
            threads = int(self.v_threads.get() or 0)
            parallel = max(1, int(self.v_parallel.get() or 1))
        except ValueError:
            messagebox.showwarning("Training data", "Check the numbers.", parent=self)
            return
        if lo > hi:
            lo, hi = hi, lo
        mode = self.v_mode.get()
        sat = mode == "satellite"
        stages = [k for k, v in (self.v_sat_stages if sat else self.v_stages).items() if v.get()]
        if not stages:
            messagebox.showwarning("Training data", "Tick at least one stage.", parent=self)
            return
        self.gen = Generator(Path(self.v_dir.get()), self.v_acc.get(), threads, lo, hi, stages=stages,
                             satellite=sat, pko=mode == "pko", parallel=parallel)
        self.t0 = time.perf_counter()
        self.b_start.configure(state="disabled")
        self.b_stop.configure(state="normal")
        self._update_stats(" Running...")
        gen = self.gen

        def work():
            try:
                gen.run(spots, lambda n, p, d: self.q.put(("spot", d)))
            except Exception as exc:  # pragma: no cover - shown to the user
                self.q.put(("error", f"{type(exc).__name__}: {exc}"))
            self.q.put(("finished", None))

        threading.Thread(target=work, daemon=True).start()

    def stop(self):
        if self.gen is not None:
            self.gen.stop()
            self._update_stats(" Stopping after the current spot...")
            self.b_stop.configure(state="disabled")

    def _poll(self):
        try:
            while True:
                kind, payload = self.q.get_nowait()
                if kind == "spot":
                    self.log.insert(0, time.strftime("%H:%M ") + payload)
                    self.log.delete(200, "end")
                    self._update_stats(" Running...")
                elif kind == "error":
                    self.log.insert(0, "Error: " + payload)
                elif kind == "finished":
                    self._update_stats(" Stopped.")
                    self.gen = None
                    self.b_start.configure(state="normal")
                    self.b_stop.configure(state="disabled")
        except queue.Empty:
            pass
        if self.winfo_exists():
            self.after(500, self._poll)

    def _close(self):
        if self.gen is not None:
            if not messagebox.askyesno("Training data", "Stop generating and close?", parent=self):
                return
            self.gen.stop()
        self.destroy()
