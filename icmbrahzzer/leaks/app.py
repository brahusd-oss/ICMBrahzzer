"""ICMBrahzzer Leak Finder window."""

from __future__ import annotations

import os
import queue
import sys
import threading
import time
import tkinter as tk
import tkinter.font as tkfont
from tkinter import filedialog, messagebox, ttk

from ..core.payouts import format_payouts, parse_payouts
from ..solver.solve import ACCURACY
from . import report
from .grade import GradeOptions
from .model import TourneyInfo
from .store import Store

APP = "ICMBrahzzer Leak Finder"


def fmt_bi(x: float) -> str:
    return f"{x:+.2f}".replace("+", "") if abs(x) >= 0.995 else f"{x * 100:.1f}%"


def money(x: float) -> str:
    return f"${x:,.2f}" if abs(x) >= 1 else f"${x:,.4f}"


class Tree(ttk.Frame):
    """Treeview with scrollbar, sortable columns."""

    def __init__(self, master, cols, widths, height=12):
        super().__init__(master)
        self.cols = cols
        self.tv = ttk.Treeview(self, columns=[c for c in cols], show="headings", height=height,
                               selectmode="extended")
        for c, w in zip(cols, widths):
            self.tv.heading(c, text=c, command=lambda c=c: self.sort(c))
            self.tv.column(c, width=w, anchor="w" if w >= 120 else "e", stretch=w >= 120)
        sb = ttk.Scrollbar(self, orient="vertical", command=self.tv.yview)
        self.tv.configure(yscrollcommand=sb.set)
        self.tv.pack(side="left", fill="both", expand=True)
        sb.pack(side="left", fill="y")
        self._rev = {}
        self.sortkeys: dict[str, dict] = {}

    def fill(self, rows: list[tuple[str, list, dict | None]]):
        self.tv.delete(*self.tv.get_children())
        self.sortkeys = {}
        for iid, vals, keys in rows:
            self.tv.insert("", "end", iid=iid, values=vals)
            if keys:
                self.sortkeys[iid] = keys

    def sort(self, col):
        rev = self._rev.get(col, True)
        items = list(self.tv.get_children())

        def k(i):
            sk = self.sortkeys.get(i, {})
            if col in sk:
                return sk[col]
            v = self.tv.set(i, col)
            try:
                return float(str(v).replace("$", "").replace("%", "").replace(",", ""))
            except ValueError:
                return str(v)
        try:
            items.sort(key=k, reverse=rev)
        except TypeError:
            items.sort(key=lambda i: str(k(i)), reverse=rev)
        for n, i in enumerate(items):
            self.tv.move(i, "", n)
        self._rev[col] = not rev

    def selected(self) -> list[str]:
        return list(self.tv.selection())


class LeakApp:
    def __init__(self, root: tk.Tk, store: Store | None = None):
        self.root = root
        self.store = store or Store()
        self.q: queue.Queue = queue.Queue()
        self.worker: threading.Thread | None = None
        self.stop_event = threading.Event()
        root.title(APP)
        root.geometry("1250x780")
        self._style()
        self._layout()
        self.refresh()
        root.after(200, self._poll)

    # ---------------------------------------------------------------- look
    def _style(self):
        st = ttk.Style(self.root)
        if sys.platform == "win32" and "vista" in st.theme_names():
            st.theme_use("vista")
        elif "clam" in st.theme_names():
            st.theme_use("clam")
        base = tkfont.nametofont("TkDefaultFont")
        base.configure(family="Segoe UI" if sys.platform == "win32" else base.cget("family"), size=9)
        st.configure("Hint.TLabel", foreground="#555555")
        st.configure("Big.TButton", padding=(10, 4))
        st.configure("Head.TLabel", font=(base.cget("family"), 11, "bold"))

    def _layout(self):
        top = ttk.Frame(self.root, padding=(8, 8, 8, 4))
        top.pack(fill="x")
        ttk.Button(top, text="Import hands / summaries...", style="Big.TButton", command=self.import_dialog).pack(
            side="left")
        self.b_grade = ttk.Button(top, text="Grade new hands", style="Big.TButton", command=self.grade_all)
        self.b_grade.pack(side="left", padx=(6, 0))
        self.b_stop = ttk.Button(top, text="Stop", command=self.stop, state="disabled")
        self.b_stop.pack(side="left", padx=(6, 12))
        ttk.Label(top, text="Accuracy").pack(side="left")
        self.v_acc = tk.StringVar(value="Fast")
        ttk.Combobox(top, textvariable=self.v_acc, values=list(ACCURACY), state="readonly", width=8).pack(
            side="left", padx=(4, 10))
        ttk.Label(top, text="Deepest stack graded (bb)").pack(side="left")
        self.v_depth = tk.StringVar(value="60")
        ttk.Spinbox(top, from_=10, to=200, increment=5, width=5, textvariable=self.v_depth).pack(side="left",
                                                                                              padx=(4, 10))
        ttk.Label(top, text="CPU cores (0 = all)").pack(side="left")
        self.v_threads = tk.StringVar(value="0")
        ttk.Spinbox(top, from_=0, to=64, width=4, textvariable=self.v_threads).pack(side="left", padx=(4, 0))
        self.l_status = ttk.Label(self.root, text="", padding=(10, 0, 10, 4))
        self.l_status.pack(fill="x")

        self.nb = ttk.Notebook(self.root)
        self.nb.pack(fill="both", expand=True, padx=8, pady=(0, 8))
        self._tab_tournaments()
        self._tab_report()
        self._tab_mistakes()
        self._tab_skipped()

    def _tab_tournaments(self):
        f = ttk.Frame(self.nb, padding=8)
        self.nb.add(f, text="Tournaments")
        ttk.Label(f, text="Import PokerTracker OHH hand histories with their OTS tournament summaries, or "
                          "CoinPoker's text hand histories. Tournaments without a summary need their entries "
                          "and payouts (Edit info), otherwise they can't be graded. PKO / knockout tournaments "
                          "are graded with their bounties; check the starting bounty in Edit info.",
                  style="Hint.TLabel", wraplength=1150, justify="left").pack(anchor="w", pady=(0, 6))
        cols = ["Date", "Site", "Tournament", "Buy-in", "Entries", "Finish", "Hands", "Graded", "EV lost",
                "Payouts", "Players left", "Status"]
        self.t_tours = Tree(f, cols, [110, 75, 220, 60, 60, 50, 50, 55, 70, 80, 90, 260], height=18)
        self.t_tours.pack(fill="both", expand=True)
        self.t_tours.tv.bind("<Double-1>", lambda e: self.edit_info())
        bt = ttk.Frame(f)
        bt.pack(fill="x", pady=(6, 0))
        ttk.Button(bt, text="Edit tournament info...", command=self.edit_info).pack(side="left")
        ttk.Button(bt, text="Grade selected", command=self.grade_selected).pack(side="left", padx=(6, 0))
        ttk.Button(bt, text="Remove", command=self.remove).pack(side="left", padx=(6, 0))
        ttk.Button(bt, text="Open data folder", command=self.open_folder).pack(side="right")

    def _tab_report(self):
        f = ttk.Frame(self.nb, padding=8)
        self.nb.add(f, text="Leaks")
        flt = ttk.Frame(f)
        flt.pack(fill="x")
        self.v_site, self.v_stage, self.v_sat = tk.StringVar(value="All"), tk.StringVar(value="All"), \
            tk.StringVar(value="All")
        self.v_group = tk.StringVar(value="Situation")
        for lab, var, vals, w in (("Site", self.v_site, ["All"], 11), ("Stage", self.v_stage, ["All"], 16),
                                  ("Satellites", self.v_sat, ["All", "No satellites", "Satellites only"], 14),
                                  ("Group by", self.v_group, list(report.GROUPS), 22)):
            ttk.Label(flt, text=lab).pack(side="left", padx=(0, 4))
            cb = ttk.Combobox(flt, textvariable=var, values=vals, state="readonly", width=w)
            cb.pack(side="left", padx=(0, 12))
            cb.bind("<<ComboboxSelected>>", lambda e: self.refresh_report())
            setattr(self, f"cb_{lab.split()[0].lower()}", cb)
        self.l_summary = ttk.Label(f, text="", style="Head.TLabel", padding=(0, 8, 0, 4))
        self.l_summary.pack(anchor="w")
        self.l_summary2 = ttk.Label(f, text="", style="Hint.TLabel", wraplength=1150, justify="left")
        self.l_summary2.pack(anchor="w", pady=(0, 6))
        cols = ["Group", "Decisions", "Mistakes", "EV lost (buy-ins)", "Per 100 decisions", "EV lost $", "Leans"]
        self.t_groups = Tree(f, cols, [380, 75, 70, 120, 120, 90, 150], height=16)
        self.t_groups.pack(fill="both", expand=True)
        self.t_groups.tv.bind("<Double-1>", self.group_to_mistakes)
        ttk.Label(f, text="EV lost: how much tournament equity the decisions gave away against the ICM solution (the solver's mix for that hand), "
                          "in buy-ins (1.00 = one buy-in) and in prize money. A mistake is a decision costing at "
                          f"least {report.MISTAKE_BUYINS * 100:g}% of a buy-in. Double-click a row to see its "
                          "mistakes.", style="Hint.TLabel", wraplength=1150, justify="left").pack(anchor="w",
                                                                                                 pady=(6, 0))

    def _tab_mistakes(self):
        f = ttk.Frame(self.nb, padding=8)
        self.nb.add(f, text="Mistakes")
        top = ttk.Frame(f)
        top.pack(fill="x")
        self.l_mfilter = ttk.Label(top, text="All mistakes", style="Head.TLabel")
        self.l_mfilter.pack(side="left")
        ttk.Button(top, text="Show all", command=lambda: self.show_mistakes(None)).pack(side="left", padx=(10, 0))
        pw = ttk.PanedWindow(f, orient="vertical")
        pw.pack(fill="both", expand=True, pady=(6, 0))
        cols = ["Date", "Hand", "Pos", "Players", "Eff bb", "Left", "Stage", "Situation", "You", "Solver",
                "EV lost", "$"]
        self.t_mist = Tree(pw, cols, [110, 50, 45, 55, 55, 50, 110, 190, 110, 110, 70, 70], height=14)
        pw.add(self.t_mist, weight=3)
        self.t_mist.tv.bind("<<TreeviewSelect>>", self.show_detail)
        det = ttk.Frame(pw, padding=(0, 6, 0, 0))
        pw.add(det, weight=2)
        self.tx_detail = tk.Text(det, height=12, wrap="word", relief="solid", borderwidth=1,
                                 font=("Consolas", 10) if sys.platform == "win32" else "TkFixedFont")
        self.tx_detail.pack(fill="both", expand=True)
        self.group_filter = None

    def _tab_skipped(self):
        f = ttk.Frame(self.nb, padding=8)
        self.nb.add(f, text="Not graded")
        ttk.Label(f, text="Hands that weren't graded, and why.", style="Hint.TLabel").pack(anchor="w")
        self.t_skip = Tree(f, ["Reason", "Hands"], [700, 80], height=18)
        self.t_skip.pack(fill="both", expand=True, pady=(6, 0))

    # ---------------------------------------------------------------- data -> UI
    def refresh(self):
        self.refresh_tournaments()
        self.refresh_report()
        self.show_mistakes(self.group_filter)
        rows = sorted(self.store.skip_reasons().items(), key=lambda kv: -kv[1])
        self.t_skip.fill([(str(i), [r, n], None) for i, (r, n) in enumerate(rows)])

    def refresh_tournaments(self):
        rows = []
        for r in self.store.tournaments():
            status = r["problem"] or ("Graded" if r["done"] == r["hands"] else
                                      f"{r['hands'] - r['done']} hands to grade")
            if r["notes"] and not r["problem"]:
                status += " · " + r["notes"]
            rows.append((r["key"], [r["start"][:16].replace("T", " "), r["site"], r["name"] or r["id"],
                                    money(r["buyin"]) if r["buyin"] else "?", r["entries"] or "?",
                                    r["finish"] or "?", r["hands"], r["graded"], fmt_bi(r["loss_buyins"]),
                                    r["payouts"], r["players_left"], status],
                         {"EV lost": r["loss_buyins"], "Date": r["start"]}))
        self.t_tours.fill(rows)

    def _decisions(self):
        return report.filt(self.store.decisions(), self.v_site.get(), self.v_stage.get(), self.v_sat.get())

    def refresh_report(self):
        allds = self.store.decisions()
        self.cb_site.configure(values=["All"] + sorted({d["site"] for d in allds}))
        self.cb_stage.configure(values=["All"] + sorted({d["stage"] for d in allds}))
        ds = self._decisions()
        s = report.summary(ds)
        if not ds:
            self.l_summary.configure(text="No graded decisions yet.")
            self.l_summary2.configure(text="Import hands, then press “Grade new hands”.")
            self.t_groups.fill([])
            return
        self.l_summary.configure(text=(
            f"{s['decisions']:,} decisions graded in {s['tournaments']} tournaments · "
            f"EV lost {s['loss_buyins']:.2f} buy-ins ({money(s['loss'])}) · {s['mistakes']} mistakes"))
        self.l_summary2.configure(text=(
            f"That's {s['per_tournament']:.2f} buy-ins per tournament and {s['per100']:.2f} buy-ins per 100 "
            "decisions. Biggest leaks first:"))
        rows = []
        for i, g in enumerate(report.groups(ds, self.v_group.get())):
            rows.append((str(i), [g["group"], g["n"], g["mistakes"], f"{g['loss_buyins']:.3f}",
                                  f"{g['per_decision'] * 100:.2f}", money(g["loss"]), g["lean"]],
                         {"Group": (report.depth_order(g["group"]) if self.v_group.get() == "Stack depth"
                                    else g["group"])}))
        self.t_groups.fill(rows)

    def group_to_mistakes(self, _e=None):
        sel = self.t_groups.selected()
        if not sel:
            return
        name = self.t_groups.tv.set(sel[0], "Group")
        self.show_mistakes((self.v_group.get(), name))
        self.nb.select(2)

    def show_mistakes(self, group):
        self.group_filter = group
        ds = self._decisions()
        if group:
            f = report.GROUPS[group[0]]
            ds = [d for d in ds if f(d) == group[1]]
            self.l_mfilter.configure(text=f"Mistakes · {group[0]}: {group[1]}")
        else:
            self.l_mfilter.configure(text="All mistakes")
        self._mist = {}
        rows = []
        for i, d in enumerate(report.mistakes(ds)):
            iid = f"m{i}"
            self._mist[iid] = d
            rows.append((iid, [d["time"][:16].replace("T", " "), d["hand"], d["position"], d["players"],
                               f"{d['eff_bb']:.1f}", d["players_left"], d["stage"], d["situation"], d["chosen"],
                               d["best"], fmt_bi(d["loss_buyins"]), money(d["ev_loss"])],
                         {"EV lost": d["loss_buyins"], "$": d["ev_loss"]}))
        self.t_mist.fill(rows)
        self.tx_detail.delete("1.0", "end")

    def show_detail(self, _e=None):
        sel = self.t_mist.selected()
        if not sel or sel[0] not in self._mist:
            return
        d = self._mist[sel[0]]
        q = {"exact": "exact (a bust at your table)", "close": "close (between two busts at your table)",
             "estimated": "estimated from the time", "unknown": "unknown"}.get(d["left_quality"], d["left_quality"])
        lines = [
            f"{d['site']} tournament {d['tournament'].split(':', 1)[1]} · hand #{d['hand_id']} · {d['time'][:19]} UTC",
            f"You: {d['position']} with {d['cards']} ({d['hand']}), {d['stack_bb']:.1f}bb "
            f"(effective {d['eff_bb']:.1f}bb), {d['players']} at the table",
            f"Players left {d['players_left']} ({q}) · {d['paid']} paid · {d['stage']}"
            + (" · satellite" if d.get("satellite") else ""),
            f"Action before you: {d['line']}",
        ] + ([f"Bounties ({'PKO' if d.get('ko') == 'pko' else 'KO'}): {d['bounties']}"] if d.get("ko") else []) + [
            "",
            f"{'Action':<16}{'Solver plays it':>16}{'EV':>14}",
        ]
        best_ev = max((o[2] for o in d["options"] if o[2] is not None), default=0)
        for lab, fr, ev in d["options"]:
            mark = "  ← you" if lab == d["chosen"] else ""
            evs = f"{ev:,.4f}" if ev is not None else "-"
            diff = f"  ({ev - best_ev:+.4f})" if ev is not None and ev < best_ev - 1e-9 else ""
            if ev is not None and fr >= 0.05 and ev < best_ev - 1e-9:
                diff += " ≈ solver noise" if fr >= 0.25 else ""
            lines.append(f"{lab:<16}{fr * 100:>15.1f}%{evs:>14}{diff}{mark}")
        lines += ["", f"EV lost: {money(d['ev_loss'])} = {d['loss_buyins'] * 100:.1f}% of a buy-in "
                      f"({d['mistake_kind'] or 'no mistake'}), measured against the solver's mix for this hand. "
                      "EV is your share of the prize money left."]
        self.tx_detail.delete("1.0", "end")
        self.tx_detail.insert("1.0", "\n".join(lines))

    # ---------------------------------------------------------------- actions
    def status(self, msg):
        self.l_status.configure(text=msg)

    def import_dialog(self):
        paths = filedialog.askopenfilenames(
            parent=self.root, title="Import hand histories and tournament summaries",
            filetypes=[("Hand histories / summaries", "*.ohh *.ots *.txt *.json"), ("All files", "*.*")])
        if paths:
            self.do_import(paths)

    def do_import(self, paths):
        r = self.store.import_files(paths)
        msg = f"Imported {r['hands']:,} new hands and {r['summaries']} tournament summaries."
        if r["errors"]:
            msg += " Problems: " + " · ".join(r["errors"])
        self.status(msg)
        self.refresh()
        return r

    def _options(self) -> GradeOptions:
        try:
            depth = float(self.v_depth.get())
        except ValueError:
            depth = 60.0
        try:
            th = int(self.v_threads.get() or 0)
        except ValueError:
            th = 0
        return GradeOptions(accuracy=self.v_acc.get(), threads=th, max_depth_bb=depth)

    def grade_all(self):
        self._grade(None)

    def grade_selected(self):
        sel = self.t_tours.selected()
        if sel:
            self._grade(sel)

    def _grade(self, keys):
        if self.worker and self.worker.is_alive():
            return
        todo = len(self.store.pending(keys))
        if not todo:
            self.status("Nothing new to grade.")
            return
        self.stop_event.clear()
        opt = self._options()
        self.b_grade.configure(state="disabled")
        self.b_stop.configure(state="normal")
        self.t0 = time.perf_counter()

        def prog(i, n, h, r):
            self.q.put(("progress", (i, n, h, r)))

        def work():
            try:
                self.store.grade(opt, keys, prog, self.stop_event)
            except Exception as exc:  # pragma: no cover
                self.q.put(("error", f"{type(exc).__name__}: {exc}"))
            self.q.put(("done", None))

        self.worker = threading.Thread(target=work, daemon=True)
        self.worker.start()
        self.status(f"Grading {todo:,} hands...")

    def stop(self):
        self.stop_event.set()
        self.status("Stopping...")

    def _poll(self):
        last = None
        try:
            while True:
                kind, payload = self.q.get_nowait()
                if kind == "progress":
                    last = payload
                elif kind == "error":
                    messagebox.showerror(APP, payload, parent=self.root)
                elif kind == "done":
                    self.b_grade.configure(state="normal")
                    self.b_stop.configure(state="disabled")
                    el = time.perf_counter() - self.t0
                    self.status(f"Done in {el / 60:.1f} min." if not self.stop_event.is_set() else "Stopped.")
                    self.refresh()
        except queue.Empty:
            pass
        if last:
            i, n, h, r = last
            el = time.perf_counter() - self.t0
            eta = el / i * (n - i)
            self.status(f"Graded {i:,} of {n:,} hands · {el / 60:.1f} min so far, about {eta / 60:.0f} min left · "
                        f"last: {h.time[11:16]} {r.status}" + (f" ({r.reason})" if r.reason else ""))
            if i % 10 == 0:
                self.refresh_tournaments()
        self.root.after(300, self._poll)

    def edit_info(self):
        sel = self.t_tours.selected()
        if not sel:
            return
        InfoDialog(self, sel[0])

    def remove(self):
        sel = self.t_tours.selected()
        if not sel or not messagebox.askyesno(APP, f"Remove {len(sel)} tournament(s) and their grades from the "
                                                   "leak finder? Your original files aren't touched.",
                                              parent=self.root):
            return
        for k in sel:
            self.store.remove(k)
        self.refresh()

    def open_folder(self):
        d = self.store.dir
        if sys.platform == "win32":
            os.startfile(d)  # noqa: S606
        else:
            import subprocess
            subprocess.Popen(["xdg-open", str(d)])


class InfoDialog(tk.Toplevel):
    def __init__(self, app: LeakApp, key: str):
        super().__init__(app.root)
        self.app, self.key = app, key
        st = app.store
        ctx = st.context(key)
        info = st.info.get(key) or TourneyInfo(site=ctx.site, tournament_id=ctx.tid, name=ctx.name,
                                                source="user")
        self.info = info
        self.title(f"Tournament info · {ctx.name or ctx.tid}")
        self.transient(app.root)
        f = ttk.Frame(self, padding=12)
        f.pack(fill="both", expand=True)
        src = {"summary": "from the tournament summary", "user": "entered by you"}.get(info.source, info.source)
        ttk.Label(f, text=f"{ctx.site} · {ctx.name or ctx.tid} · {len(ctx.hands)} hands · info {src}",
                  style="Head.TLabel").grid(row=0, column=0, columnspan=3, sticky="w", pady=(0, 8))
        self.v = {}
        fields = [("entries", "Entries (incl. re-entries)", info.entries or ""),
                  ("buyin", "Buy-in to the prize pool", info.buyin or ""),
                  ("fee", "Fee", info.fee or ""),
                  ("pool", "Prize pool (blank = entries × buy-in)", info.prize_pool or ""),
                  ("finish", f"Your finishing place ({ctx.hero})", ctx.hero_finish or ""),
                  ("rebuy", "Rebuys close after (minutes, blank = auto)",
                   "" if info.rebuy_minutes is None else info.rebuy_minutes),
                  ("bstart", "Starting bounty $ (bounty tournaments)", info.bounty_start or
                   (ctx.bounty_start if ctx.ko else "")),
                  ("sstack", "Starting stack (chips; to estimate bounties)", info.starting_stack or
                   (int(ctx.start_stack) if ctx.ko and ctx.start_stack else ""))]
        for r, (k, lab, val) in enumerate(fields, start=1):
            ttk.Label(f, text=lab).grid(row=r, column=0, sticky="w", pady=2)
            self.v[k] = tk.StringVar(value=str(val))
            ttk.Entry(f, textvariable=self.v[k], width=14).grid(row=r, column=1, sticky="w", pady=2, padx=(8, 0))
        r = len(fields) + 1
        self.v_sat = tk.BooleanVar(value=ctx.satellite)
        self.v_rebuy = tk.BooleanVar(value=ctx.rebuy)
        self.KO = {"": "No bounties", "pko": "PKO (half in cash)", "ko": "Knockout (all in cash)",
                   "mystery": "Mystery bounty (not graded)"}
        self.v_ko = tk.StringVar(value=self.KO.get(ctx.ko, self.KO[""]))
        cf = ttk.Frame(f)
        cf.grid(row=r, column=0, columnspan=3, sticky="w", pady=(6, 2))
        ttk.Combobox(cf, textvariable=self.v_ko, values=list(self.KO.values()), state="readonly",
                     width=24).pack(side="left")
        ttk.Checkbutton(cf, text="Satellite", variable=self.v_sat).pack(side="left", padx=12)
        ttk.Checkbutton(cf, text="Rebuy tournament", variable=self.v_rebuy).pack(side="left")
        ttk.Label(f, text="Payouts (paste the lobby list: “1: 30.01”, “1. 30”, or one amount per line). "
                          "Blank = estimate a typical structure from entries and prize pool.",
                  style="Hint.TLabel", wraplength=420, justify="left").grid(row=r + 1, column=0, columnspan=3,
                                                                           sticky="w", pady=(8, 2))
        self.tx = tk.Text(f, height=8, width=50, relief="solid", borderwidth=1)
        self.tx.grid(row=r + 2, column=0, columnspan=3, sticky="ew")
        if info.payouts and info.source != "estimate":
            self.tx.insert("1.0", format_payouts(info.payouts))
        bt = ttk.Frame(f)
        bt.grid(row=r + 3, column=0, columnspan=3, sticky="e", pady=(10, 0))
        ttk.Button(bt, text="Save", command=self.save).pack(side="right")
        ttk.Button(bt, text="Cancel", command=self.destroy).pack(side="right", padx=(0, 6))

    def save(self):
        def num(k, cast=float):
            s = self.v[k].get().strip().replace("$", "").replace(",", "")
            return cast(float(s)) if s else None
        try:
            entries, buyin, fee = num("entries", int), num("buyin"), num("fee")
            pool, finish, rebuy = num("pool"), num("finish", int), num("rebuy")
            bstart, sstack = num("bstart"), num("sstack")
        except ValueError:
            messagebox.showwarning(APP, "Check the numbers.", parent=self)
            return
        i = TourneyInfo.from_dict(self.info.to_dict())
        i.entries = entries or 0
        i.buyin = buyin or 0.0
        i.fee = fee or 0.0
        i.prize_pool = pool or ((entries or 0) * (buyin or 0.0))
        txt = self.tx.get("1.0", "end").strip()
        if txt:
            try:
                i.payouts = [p for p in parse_payouts(txt, i.prize_pool or None) if p > 0]
            except Exception as exc:
                messagebox.showwarning(APP, f"Payouts: {exc}", parent=self)
                return
        elif i.source != "summary":
            i.payouts = []
        if finish:
            i.hero_finish = finish
        i.rebuy_minutes = rebuy
        ko = {v: k for k, v in self.KO.items()}[self.v_ko.get()]
        i.satellite, i.rebuy = self.v_sat.get(), self.v_rebuy.get()
        i.bounty, i.ko_type = bool(ko), ko
        i.bounty_start = bstart or 0.0
        i.starting_stack = sstack or 0.0
        if i.source != "summary":
            i.source = "user"
        self.app.store.set_info(self.key, i)
        self.destroy()
        self.app.refresh()


def main():
    root = tk.Tk()
    try:
        root.iconbitmap(default=os.path.join(getattr(sys, "_MEIPASS", ""), "assets", "icon.ico"))
    except Exception:
        pass
    LeakApp(root)
    root.mainloop()
    return 0
