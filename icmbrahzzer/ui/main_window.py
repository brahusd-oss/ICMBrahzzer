"""ICMBrahzzer main window."""

from __future__ import annotations

import traceback
from pathlib import Path

import numpy as np
from PySide6.QtCore import QObject, QRunnable, QSettings, Qt, QThreadPool, QTimer, Signal
from PySide6.QtGui import QAction, QBrush, QColor, QKeySequence
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QComboBox, QDockWidget, QDoubleSpinBox, QFileDialog,
    QFormLayout, QGroupBox, QHBoxLayout, QHeaderView, QInputDialog, QLabel, QLineEdit,
    QMainWindow, QMessageBox, QPlainTextEdit, QProgressBar, QPushButton, QScrollArea,
    QSpinBox, QTableWidget, QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget,
)

from .. import __version__
from ..core.analysis import Analysis, analyze
from ..core.icm import EXACT_MAX_PLAYERS
from ..core.payouts import format_payouts, generate_payouts, parse_payouts
from ..core.tournament import PRESETS, Player, Tournament, example_final_table, preset_players_left
from .widgets import HeatMatrix, PokerTableView, fmt_chips, fmt_money

APP = "ICMBrahzzer"
FILE_FILTER = "ICMBrahzzer spot (*.icmb);;JSON (*.json)"


# ---------------------------------------------------------------- background job

class _Cancelled(Exception):
    pass


class _JobSignals(QObject):
    done = Signal(int, object)
    failed = Signal(int, str)
    progress = Signal(int, float)


class CalcJob(QRunnable):
    def __init__(self, job_id: int, tournament_json: str, opts: dict):
        super().__init__()
        self.job_id = job_id
        self.data = tournament_json
        self.opts = opts
        self.cancelled = False
        self.signals = _JobSignals()

    def run(self):
        def progress(frac):
            if self.cancelled:
                raise _Cancelled()
            self.signals.progress.emit(self.job_id, float(frac))

        try:
            t = Tournament.from_json(self.data)
            res = analyze(t, progress=progress, **self.opts)
        except _Cancelled:
            return
        except Exception as exc:  # shown in the status bar
            traceback.print_exc()
            self.signals.failed.emit(self.job_id, str(exc))
            return
        self.signals.done.emit(self.job_id, res)


# ---------------------------------------------------------------- helpers

def _spin(lo, hi, decimals=0, step=1.0, suffix=""):
    w = QDoubleSpinBox()
    w.setRange(lo, hi)
    w.setDecimals(decimals)
    w.setSingleStep(step)
    w.setGroupSeparatorShown(True)
    w.setKeyboardTracking(False)
    if suffix:
        w.setSuffix(suffix)
    return w


def _ispin(lo, hi):
    w = QSpinBox()
    w.setRange(lo, hi)
    w.setGroupSeparatorShown(True)
    w.setKeyboardTracking(False)
    return w


def _item(text, align=Qt.AlignRight | Qt.AlignVCenter, editable=False):
    it = QTableWidgetItem(text)
    it.setTextAlignment(align)
    if not editable:
        it.setFlags(it.flags() & ~Qt.ItemIsEditable)
    return it


def _parse_number(text: str) -> float:
    t = text.strip().lower().replace(",", "").replace(" ", "")
    mult = 1.0
    if t.endswith("bb"):
        raise ValueError("bb")
    if t.endswith("k"):
        mult, t = 1e3, t[:-1]
    elif t.endswith("m"):
        mult, t = 1e6, t[:-1]
    return float(t) * mult


# ---------------------------------------------------------------- main window

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(APP)
        self.resize(1500, 920)
        self.setDockNestingEnabled(True)
        self.t: Tournament = example_final_table()
        self.path: Path | None = None
        self.analysis: Analysis | None = None
        self.selected = -1
        self._loading = False
        self._job: CalcJob | None = None
        self._job_id = 0
        self.pool = QThreadPool.globalInstance()
        self.calc_timer = QTimer(self, singleShot=True, interval=250)
        self.calc_timer.timeout.connect(self.calculate)

        self._build_actions()
        self._build_central()
        self._build_docks()
        self._build_status()
        self.default_state = self.saveState()
        s = QSettings("Brah Studios", APP)
        if s.value("geometry"):
            self.restoreGeometry(s.value("geometry"))
        if s.value("state"):
            self.restoreState(s.value("state"))
        self.load_model_into_ui()

    # ------------------------------------------------------------ construction
    def _build_actions(self):
        mb = self.menuBar()
        m_file = mb.addMenu("&File")
        self.act_new = QAction("&New spot", self, shortcut=QKeySequence.New, triggered=self.new_spot)
        self.act_example = QAction("Load &sample final table", self, triggered=self.load_example)
        self.act_open = QAction("&Open...", self, shortcut=QKeySequence.Open, triggered=self.open_file)
        self.act_save = QAction("&Save", self, shortcut=QKeySequence.Save, triggered=self.save_file)
        self.act_save_as = QAction("Save &as...", self, shortcut=QKeySequence.SaveAs, triggered=self.save_file_as)
        self.act_quit = QAction("E&xit", self, shortcut=QKeySequence.Quit, triggered=self.close)
        for a in (self.act_new, self.act_example, None, self.act_open, self.act_save, self.act_save_as, None, self.act_quit):
            m_file.addSeparator() if a is None else m_file.addAction(a)

        self.act_calc = QAction("Calculate", self, shortcut=QKeySequence("F5"), triggered=self.calculate)
        m_tools = mb.addMenu("&Tools")
        m_tools.addAction(self.act_calc)
        self.m_window = mb.addMenu("&Window")
        m_help = mb.addMenu("&Help")
        m_help.addAction(QAction("How to read the results", self, triggered=self.show_help))
        m_help.addAction(QAction(f"About {APP}", self, triggered=self.show_about))

        tb = self.addToolBar("Main")
        tb.setObjectName("toolbar_main")
        tb.setMovable(False)
        btn = QPushButton("▶  Calculate (F5)")
        btn.setObjectName("primary")
        btn.clicked.connect(self.calculate)
        tb.addWidget(btn)
        tb.addSeparator()
        tb.addWidget(QLabel(" Engine: "))
        self.method = QComboBox()
        self.method.addItems(["Auto", "Exact", "Monte Carlo"])
        self.method.setToolTip(
            f"Auto uses exact ICM up to {EXACT_MAX_PLAYERS} players left and Monte Carlo above that."
        )
        tb.addWidget(self.method)
        tb.addWidget(QLabel("  Trials: "))
        self.trials = _ispin(10_000, 20_000_000)
        self.trials.setSingleStep(50_000)
        self.trials.setValue(200_000)
        self.trials.setToolTip("Monte Carlo samples for the equity table. More = smaller ± error.")
        tb.addWidget(self.trials)
        tb.addWidget(QLabel("  BF trials: "))
        self.bf_trials = _ispin(5_000, 5_000_000)
        self.bf_trials.setSingleStep(20_000)
        self.bf_trials.setValue(60_000)
        self.bf_trials.setToolTip("Monte Carlo samples per bubble factor (uses common random numbers).")
        tb.addWidget(self.bf_trials)
        tb.addSeparator()
        self.chk_pressure = QCheckBox("Bubble factors")
        self.chk_pressure.setChecked(True)
        tb.addWidget(self.chk_pressure)
        self.chk_auto = QCheckBox("Auto-calculate")
        self.chk_auto.setChecked(True)
        self.chk_auto.setToolTip("Recalculate on every change when the spot is small enough to be instant.")
        tb.addWidget(self.chk_auto)
        for w in (self.method, self.chk_pressure):
            (w.currentIndexChanged if isinstance(w, QComboBox) else w.toggled).connect(self.model_changed)

    def _dock(self, title, widget, name):
        d = QDockWidget(title, self)
        d.setObjectName(name)
        d.setWidget(widget)
        d.setFeatures(QDockWidget.DockWidgetMovable | QDockWidget.DockWidgetFloatable | QDockWidget.DockWidgetClosable)
        self.m_window.addAction(d.toggleViewAction())
        return d

    def _build_central(self):
        self.table_view = PokerTableView()
        self.table_view.seatClicked.connect(self.select_player)
        wrap = QWidget()
        lay = QVBoxLayout(wrap)
        lay.setContentsMargins(4, 4, 4, 4)
        lay.addWidget(self.table_view)
        self.setCentralWidget(wrap)

    def _build_docks(self):
        self.d_setup = self._dock("Tournament", self._build_setup_panel(), "dock_setup")
        self.d_payouts = self._dock("Payouts", self._build_payouts_panel(), "dock_payouts")
        self.d_players = self._dock("Players", self._build_players_panel(), "dock_players")
        self.d_outline = self._dock("Outline", self._build_outline_panel(), "dock_outline")
        self.d_pressure = self._dock("ICM pressure", self._build_pressure_panel(), "dock_pressure")
        self.addDockWidget(Qt.LeftDockWidgetArea, self.d_setup)
        self.tabifyDockWidget(self.d_setup, self.d_payouts)
        self.d_setup.raise_()
        self.addDockWidget(Qt.LeftDockWidgetArea, self.d_players)
        self.addDockWidget(Qt.RightDockWidgetArea, self.d_outline)
        self.addDockWidget(Qt.RightDockWidgetArea, self.d_pressure)
        self.resizeDocks([self.d_setup, self.d_outline], [400, 600], Qt.Horizontal)
        self.resizeDocks([self.d_setup, self.d_players], [560, 320], Qt.Vertical)
        self.m_window.addSeparator()
        self.m_window.addAction(QAction("Reset layout", self, triggered=lambda: self.restoreState(self.default_state)))

    def _build_setup_panel(self):
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(6, 6, 6, 6)

        g = QGroupBox("Structure")
        f = QFormLayout(g)
        self.e_name = QLineEdit()
        self.e_entrants = _ispin(2, 10_000_000)
        self.e_reentries = _ispin(0, 10_000_000)
        self.e_start = _spin(1, 1e12, 0, 1000)
        self.e_chips = _spin(0, 1e15, 0, 1000)
        self.c_chips_auto = QCheckBox("Auto")
        self.e_buyin = _spin(0, 1e9, 2, 1, "")
        self.e_buyin.setPrefix("$")
        self.e_pool = _spin(0, 1e12, 2, 100)
        self.e_pool.setPrefix("$")
        self.c_pool_auto = QCheckBox("Auto")
        f.addRow("Name", self.e_name)
        f.addRow("Entrants", self.e_entrants)
        f.addRow("Re-entries / rebuys", self.e_reentries)
        f.addRow("Starting stack", self.e_start)
        f.addRow("Total chips", self._row(self.e_chips, self.c_chips_auto))
        f.addRow("Buy-in (to prize pool)", self.e_buyin)
        f.addRow("Prize pool", self._row(self.e_pool, self.c_pool_auto))
        v.addWidget(g)

        g = QGroupBox("Situation")
        f = QFormLayout(g)
        self.e_left = _ispin(2, 10_000_000)
        self.cb_preset = QComboBox()
        self.cb_preset.addItems(PRESETS)
        self.e_table_size = _ispin(2, 9)
        self.e_table_size.setValue(9)
        self.e_table_size.setToolTip("Players per table, used by the presets.")
        b_apply = QPushButton("Apply")
        b_apply.clicked.connect(self.apply_preset)
        f.addRow("Players left", self.e_left)
        f.addRow("Preset", self._row(self.cb_preset, QLabel("Table size"), self.e_table_size, b_apply))
        self.l_situation = QLabel()
        self.l_situation.setObjectName("summary")
        self.l_situation.setWordWrap(True)
        f.addRow(self.l_situation)
        v.addWidget(g)

        g = QGroupBox("Blinds")
        f = QFormLayout(g)
        self.e_sb = _spin(0, 1e12, 0, 100)
        self.e_bb = _spin(0, 1e12, 0, 100)
        self.e_ante = _spin(0, 1e12, 0, 100)
        f.addRow("Small blind", self.e_sb)
        f.addRow("Big blind", self.e_bb)
        f.addRow("BB ante", self.e_ante)
        v.addWidget(g)

        g = QGroupBox("Rest of the field (players not at this table)")
        f = QFormLayout(g)
        self.cb_field = QComboBox()
        self.cb_field.addItems(["Generate from average stack", "Enter every stack"])
        self.e_fmin = _spin(0, 1e15, 0, 1000)
        self.e_fmin.setSpecialValueText("auto (15% of avg)")
        self.e_fmax = _spin(0, 1e15, 0, 1000)
        self.e_fmax.setSpecialValueText("auto (4x avg)")
        self.e_fexplicit = QPlainTextEdit()
        self.e_fexplicit.setPlaceholderText("Paste chip counts, one per line or separated by spaces/commas")
        self.e_fexplicit.setFixedHeight(70)
        self.b_fexplicit = QPushButton("Apply stacks")
        self.b_fexplicit.clicked.connect(self.on_setup_changed)
        f.addRow("Mode", self.cb_field)
        f.addRow("Smallest stack", self.e_fmin)
        f.addRow("Biggest stack", self.e_fmax)
        f.addRow("Stacks", self.e_fexplicit)
        f.addRow("", self.b_fexplicit)
        self.l_field = QLabel()
        self.l_field.setObjectName("summary")
        self.l_field.setWordWrap(True)
        f.addRow(self.l_field)
        v.addWidget(g)
        v.addStretch(1)

        for sp in (self.e_entrants, self.e_reentries, self.e_left):
            sp.valueChanged.connect(self.on_setup_changed)
        for sp in (self.e_start, self.e_chips, self.e_buyin, self.e_pool, self.e_sb, self.e_bb,
                   self.e_ante, self.e_fmin, self.e_fmax):
            sp.valueChanged.connect(self.on_setup_changed)
        for c in (self.c_chips_auto, self.c_pool_auto):
            c.toggled.connect(self.on_setup_changed)
        self.cb_field.currentIndexChanged.connect(self.on_setup_changed)
        self.e_name.editingFinished.connect(self.on_setup_changed)

        sc = QScrollArea()
        sc.setWidgetResizable(True)
        sc.setWidget(w)
        return sc

    @staticmethod
    def _row(*widgets):
        w = QWidget()
        h = QHBoxLayout(w)
        h.setContentsMargins(0, 0, 0, 0)
        for x in widgets:
            h.addWidget(x)
        return w

    def _build_payouts_panel(self):
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(6, 6, 6, 6)
        g = QGroupBox("Generate a typical MTT structure")
        f = QFormLayout(g)
        self.g_paid = _spin(0.1, 100, 1, 1, " %")
        self.g_paid.setValue(15)
        self.g_first = _spin(1, 100, 1, 1, " %")
        self.g_first.setValue(18)
        self.g_min = _spin(0, 100, 2, 0.1, " x buy-in")
        self.g_min.setValue(1.8)
        self.g_band = QCheckBox("Group places into bands (10-12, 13-15, ...)")
        self.g_band.setChecked(True)
        b = QPushButton("Generate")
        b.clicked.connect(self.generate_payouts)
        f.addRow("Places paid", self.g_paid)
        f.addRow("1st place share", self.g_first)
        f.addRow("Min cash", self.g_min)
        f.addRow(self.g_band)
        f.addRow(b)
        v.addWidget(g)

        g = QGroupBox("Payouts (edit or paste, then Apply)")
        gv = QVBoxLayout(g)
        hint = QLabel("One line per place or range: “1: 18000”, “10-12: 1467.30”, “3: 6%”, or a plain list.")
        hint.setObjectName("hint")
        hint.setWordWrap(True)
        gv.addWidget(hint)
        self.p_text = QPlainTextEdit()
        self.p_text.setFixedHeight(120)
        gv.addWidget(self.p_text)
        b = QPushButton("Apply payouts")
        b.clicked.connect(self.apply_payout_text)
        gv.addWidget(b)
        v.addWidget(g)

        self.p_summary = QLabel()
        self.p_summary.setObjectName("summary")
        v.addWidget(self.p_summary)
        self.p_table = QTableWidget(0, 3)
        self.p_table.setHorizontalHeaderLabels(["Place", "Payout", "% of pool"])
        self.p_table.verticalHeader().setVisible(False)
        self.p_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.p_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        v.addWidget(self.p_table, 1)
        return w

    def _build_players_panel(self):
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(6, 6, 6, 6)
        self.pl_table = QTableWidget(0, 5)
        self.pl_table.setHorizontalHeaderLabels(["Seat", "Pos", "Name", "Stack (chips)", "Stack (bb)"])
        self.pl_table.verticalHeader().setVisible(False)
        hh = self.pl_table.horizontalHeader()
        hh.setSectionResizeMode(QHeaderView.Stretch)
        hh.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self.pl_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.pl_table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.pl_table.itemChanged.connect(self.on_player_edited)
        self.pl_table.itemSelectionChanged.connect(self.on_player_selected)
        v.addWidget(self.pl_table, 1)
        row = QHBoxLayout()
        for text, fn in (("Add", self.add_player), ("Remove", self.remove_player),
                         ("Move button", self.move_button), ("Paste stacks...", self.paste_stacks)):
            b = QPushButton(text)
            b.clicked.connect(fn)
            row.addWidget(b)
        v.addLayout(row)
        hint = QLabel("Type stacks in chips (1.2m, 850k work) or in the bb column. Seat 1 is at the bottom of the table.")
        hint.setObjectName("hint")
        hint.setWordWrap(True)
        v.addWidget(hint)
        return w

    def _build_outline_panel(self):
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(6, 6, 6, 6)
        self.o_summary = QLabel()
        self.o_summary.setObjectName("summary")
        self.o_summary.setWordWrap(True)
        v.addWidget(self.o_summary)
        cols = ["Pos", "Name", "Stack", "Stack (bb)", "Chips %", "ICM $EV", "± (MC)", "EQ %", "Chip EV $", "ICM − chip EV"]
        self.o_table = QTableWidget(0, len(cols))
        self.o_table.setHorizontalHeaderLabels(cols)
        self.o_table.verticalHeader().setVisible(False)
        self.o_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.o_table.horizontalHeader().setStretchLastSection(True)
        self.o_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.o_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.o_table.itemSelectionChanged.connect(
            lambda: self.select_player(self.o_table.currentRow(), source="outline"))
        v.addWidget(self.o_table, 1)
        return w

    def _build_pressure_panel(self):
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(6, 6, 6, 6)
        hint = QLabel(
            "Row = hero, column = villain, for an all-in of the smaller stack with no dead money. "
            "Bubble factor 1.00 = no ICM pressure. Risk premium = extra equity hero needs above 50% to call."
        )
        hint.setObjectName("hint")
        hint.setWordWrap(True)
        v.addWidget(hint)
        self.tabs_pressure = QTabWidget()
        self.m_bf = HeatMatrix(1.0, 2.0, "{:.2f}")
        self.m_rp = HeatMatrix(0.0, 0.17, "{:.1%}")
        self.tabs_pressure.addTab(self.m_bf, "Bubble factors")
        self.tabs_pressure.addTab(self.m_rp, "Risk premium")
        v.addWidget(self.tabs_pressure, 1)
        return w

    def _build_status(self):
        self.status = QLabel("Ready")
        self.progress = QProgressBar()
        self.progress.setRange(0, 1000)
        self.progress.setFixedWidth(220)
        self.progress.hide()
        self.statusBar().addWidget(self.status, 1)
        self.statusBar().addPermanentWidget(self.progress)
        self.statusBar().addPermanentWidget(QLabel(f"v{__version__}  "))

    # ------------------------------------------------------------ model <-> UI
    def load_model_into_ui(self):
        t = self.t
        self._loading = True
        try:
            self.e_name.setText(t.name)
            self.e_entrants.setValue(t.entrants)
            self.e_reentries.setValue(t.reentries)
            self.e_start.setValue(t.starting_stack)
            self.c_chips_auto.setChecked(not t.total_chips_override)
            self.e_chips.setValue(t.total_chips)
            self.e_buyin.setValue(t.buy_in)
            self.c_pool_auto.setChecked(not t.prize_pool_override)
            self.e_pool.setValue(t.prize_pool)
            self.e_left.setValue(t.players_left)
            self.e_sb.setValue(t.sb)
            self.e_bb.setValue(t.bb)
            self.e_ante.setValue(t.ante)
            self.cb_field.setCurrentIndex(1 if t.field_mode == "explicit" else 0)
            self.e_fmin.setValue(t.field_min or 0)
            self.e_fmax.setValue(t.field_max or 0)
            self.e_fexplicit.setPlainText(" ".join(fmt_chips(x).replace(",", "") for x in t.field_explicit))
            self.p_text.setPlainText(format_payouts(t.payouts))
        finally:
            self._loading = False
        self.model_changed()

    def on_setup_changed(self, *_):
        if self._loading:
            return
        t = self.t
        t.name = self.e_name.text().strip() or "Untitled"
        t.entrants = self.e_entrants.value()
        t.reentries = self.e_reentries.value()
        t.starting_stack = self.e_start.value()
        t.total_chips_override = None if self.c_chips_auto.isChecked() else self.e_chips.value()
        t.buy_in = self.e_buyin.value()
        t.prize_pool_override = None if self.c_pool_auto.isChecked() else self.e_pool.value()
        t.players_left = self.e_left.value()
        t.sb, t.bb, t.ante = self.e_sb.value(), self.e_bb.value(), self.e_ante.value()
        t.field_mode = "explicit" if self.cb_field.currentIndex() == 1 else "generated"
        t.field_min = self.e_fmin.value() or None
        t.field_max = self.e_fmax.value() or None
        if t.field_mode == "explicit":
            try:
                txt = self.e_fexplicit.toPlainText().replace(",", " ")
                t.field_explicit = [_parse_number(x) for x in txt.split() if x.strip()]
            except ValueError:
                self.set_status("Couldn't read the rest-of-field stacks: use plain chip counts.", error=True)
        self.model_changed()

    def model_changed(self, *_):
        t = self.t
        self._loading = True
        try:
            self.e_chips.setEnabled(not self.c_chips_auto.isChecked())
            self.e_pool.setEnabled(not self.c_pool_auto.isChecked())
            if self.c_chips_auto.isChecked():
                self.e_chips.setValue(t.total_chips)
            if self.c_pool_auto.isChecked():
                self.e_pool.setValue(t.prize_pool)
            explicit = t.field_mode == "explicit"
            self.e_fmin.setEnabled(not explicit)
            self.e_fmax.setEnabled(not explicit)
            self.e_fexplicit.setEnabled(explicit)
            self.b_fexplicit.setEnabled(explicit)
        finally:
            self._loading = False
        self.refresh_summaries()
        self.refresh_players()
        self.refresh_payout_table()
        self.analysis = None
        self.refresh_results()
        self.schedule_calc()

    def refresh_summaries(self):
        t = self.t
        bb = t.bb or 1
        paid = t.paid_places
        itm = "in the money" if t.players_left <= paid else f"{t.players_left - paid} from the money"
        pool = t.prize_pool
        rem = t.remaining_pool
        avg = t.total_chips / max(t.players_left, 1)
        self.l_situation.setText(
            f"{t.players_left:,} of {t.total_entries:,} entries left · {paid:,} paid · {itm}<br>"
            f"Money still to be paid: <b>{fmt_money(rem)}</b> ({rem / pool * 100 if pool else 0:.1f}% of pool)<br>"
            f"Average stack: {fmt_chips(avg)} ({avg / bb:.1f} bb)"
        )
        if t.rest_count == 0:
            self.l_field.setText("Everyone left is at this table, so no other stacks are needed.")
        else:
            txt = (f"{t.rest_count:,} other players · {fmt_chips(t.rest_chips)} chips · "
                   f"average {fmt_chips(t.rest_average)} ({t.rest_average / bb:.1f} bb)")
            if t.field_mode == "explicit":
                txt += f" · {len(t.field_explicit):,} stacks entered"
            self.l_field.setText(txt)

    def refresh_players(self):
        t = self.t
        pos = t.positions()
        bb = t.bb or 1
        self._loading = True
        try:
            self.pl_table.setRowCount(len(t.table))
            for i, p in enumerate(t.table):
                self.pl_table.setItem(i, 0, _item(str(i + 1), Qt.AlignCenter))
                self.pl_table.setItem(i, 1, _item(pos[i], Qt.AlignCenter))
                self.pl_table.setItem(i, 2, _item(p.name, Qt.AlignLeft | Qt.AlignVCenter, editable=True))
                self.pl_table.setItem(i, 3, _item(fmt_chips(p.stack), editable=True))
                self.pl_table.setItem(i, 4, _item(f"{p.stack / bb:.2f}", editable=True))
            if 0 <= self.selected < len(t.table):
                self.pl_table.selectRow(self.selected)
        finally:
            self._loading = False
        self.refresh_table_view()

    def refresh_table_view(self):
        t = self.t
        pos = t.positions()
        a = self.analysis
        seats = []
        for i, p in enumerate(t.table):
            d = {"name": p.name, "pos": pos[i], "stack_bb": p.stack / (t.bb or 1)}
            if a is not None and i < len(a.ev):
                d["ev"] = float(a.ev[i])
                d["ev_diff"] = float(a.ev[i] - a.chip_ev[i])
            seats.append(d)
        center = f"{t.players_left:,} left · {fmt_money(t.remaining_pool)} to play for"
        if t.bb:
            center += f"\nBlinds {fmt_chips(t.sb)}/{fmt_chips(t.bb)}" + (f" · ante {fmt_chips(t.ante)}" if t.ante else "")
        self.table_view.set_data(seats, t.button % max(len(t.table), 1), center, self.selected)

    def refresh_payout_table(self):
        t = self.t
        pool = t.prize_pool or 1
        pays = t.payouts
        self.p_table.setRowCount(len(pays))
        for i, x in enumerate(pays):
            done = i >= t.players_left
            cells = [_item(str(i + 1), Qt.AlignCenter), _item(fmt_money(x)), _item(f"{x / pool * 100:.2f}%")]
            for c, it in enumerate(cells):
                if done:
                    it.setForeground(QBrush(QColor("#9a9a9a")))
                self.p_table.setItem(i, c, it)
        total = sum(pays)
        self.p_summary.setText(
            f"{t.paid_places:,} places paid · total {fmt_money(total)} "
            f"({total / pool * 100:.1f}% of the prize pool) · grey = already paid out"
        )

    def refresh_results(self):
        a = self.analysis
        t = self.t
        pos = t.positions()
        if a is None:
            self.o_table.setRowCount(0)
            self.m_bf.set_matrix(pos, None)
            self.m_rp.set_matrix(pos, None)
            self.refresh_table_view()
            return
        n = len(a.ev)
        self.o_table.setRowCount(n)
        for i in range(n):
            diff = a.ev[i] - a.chip_ev[i]
            vals = [
                _item(a.positions[i], Qt.AlignCenter),
                _item(a.names[i], Qt.AlignLeft | Qt.AlignVCenter),
                _item(fmt_chips(a.stacks[i])),
                _item(f"{a.stacks_bb[i]:.2f}"),
                _item(f"{a.chip_pct[i]:.2f}%"),
                _item(fmt_money(a.ev[i])),
                _item("" if a.method == "exact" else f"±{a.ev_se[i]:.2f}"),
                _item(f"{a.eq_pct[i]:.2f}%"),
                _item(fmt_money(a.chip_ev[i])),
                _item(f"{'+' if diff >= 0 else '−'}{fmt_money(abs(diff))}"),
            ]
            vals[5].setForeground(QBrush(QColor("#000000")))
            vals[9].setForeground(QBrush(QColor("#1a7f1a") if diff >= 0 else QColor("#b02020")))
            for c, it in enumerate(vals):
                self.o_table.setItem(i, c, it)
        engine = "Exact ICM" if a.method == "exact" else f"Monte Carlo ICM, {a.trials:,} trials"
        self.o_summary.setText(
            f"<b>{engine}</b> · {a.players_left:,} players · {fmt_money(a.remaining_pool)} left to pay · "
            f"{a.seconds:.2f}s"
        )
        labels = a.positions if len(set(a.positions)) == len(a.positions) else a.names
        self.m_bf.set_matrix(labels, a.bf)
        self.m_rp.set_matrix(labels, a.rp)
        self.refresh_table_view()

    # ------------------------------------------------------------ calculation
    def method_key(self):
        return {0: "auto", 1: "exact", 2: "montecarlo"}[self.method.currentIndex()]

    def is_fast(self):
        m = self.method_key()
        return m == "exact" or (m == "auto" and self.t.players_left <= EXACT_MAX_PLAYERS)

    def schedule_calc(self):
        if self.t.validate():
            self.set_status(" ".join(self.t.validate()), error=True)
            return
        if self.chk_auto.isChecked() and self.is_fast():
            self.calc_timer.start()
        else:
            self.set_status("Inputs changed. Press Calculate (F5) to run the Monte Carlo engine.")

    def calculate(self):
        errs = self.t.validate()
        if errs:
            self.set_status(" ".join(errs), error=True)
            return
        if self.method_key() == "exact" and self.t.players_left > EXACT_MAX_PLAYERS:
            self.set_status(f"Exact ICM handles up to {EXACT_MAX_PLAYERS} players left. Use Auto or Monte Carlo.",
                            error=True)
            return
        if self._job is not None:
            self._job.cancelled = True
        self._job_id += 1
        opts = dict(method=self.method_key(), trials=self.trials.value(),
                    pressure=self.chk_pressure.isChecked(), pressure_trials=self.bf_trials.value())
        job = CalcJob(self._job_id, self.t.to_json(), opts)
        job.signals.done.connect(self.on_job_done)
        job.signals.failed.connect(self.on_job_failed)
        job.signals.progress.connect(self.on_job_progress)
        self._job = job
        self.progress.setValue(0)
        self.progress.setVisible(not self.is_fast())
        self.set_status("Calculating...")
        self.pool.start(job)

    def on_job_progress(self, job_id, frac):
        if job_id == self._job_id:
            self.progress.setValue(int(frac * 1000))

    def on_job_done(self, job_id, res):
        if job_id != self._job_id:
            return
        self._job = None
        self.progress.hide()
        self.analysis = res
        self.refresh_results()
        self.set_status(f"Done in {res.seconds:.2f}s.")

    def on_job_failed(self, job_id, msg):
        if job_id != self._job_id:
            return
        self._job = None
        self.progress.hide()
        self.set_status(f"Calculation failed: {msg}", error=True)

    def set_status(self, msg, error=False):
        self.status.setText(msg)
        self.status.setStyleSheet("color: #b02020;" if error else "")

    # ------------------------------------------------------------ players
    def on_player_edited(self, item):
        if self._loading:
            return
        r, c = item.row(), item.column()
        if r >= len(self.t.table):
            return
        p = self.t.table[r]
        txt = item.text()
        try:
            if c == 2:
                p.name = txt.strip() or f"Player {r + 1}"
            elif c == 3:
                p.stack = max(0.0, _parse_number(txt))
            elif c == 4:
                p.stack = max(0.0, float(txt.lower().replace("bb", "").replace(",", "").strip()) * (self.t.bb or 1))
        except ValueError:
            self.set_status(f"Couldn't read “{txt}” as a number.", error=True)
        self.model_changed()

    def on_player_selected(self):
        if self._loading:
            return
        rows = self.pl_table.selectionModel().selectedRows()
        self.selected = rows[0].row() if rows else -1
        self.refresh_table_view()

    def select_player(self, i, source="table"):
        self.selected = i
        self._loading = True
        try:
            if 0 <= i < self.pl_table.rowCount():
                self.pl_table.selectRow(i)
        finally:
            self._loading = False
        self.refresh_table_view()

    def add_player(self):
        if len(self.t.table) >= 9:
            self.set_status("A table holds at most 9 players.", error=True)
            return
        avg = (self.t.total_chips / max(self.t.players_left, 1))
        self.t.table.append(Player(f"Player {len(self.t.table) + 1}", round(avg, -2)))
        self.t.players_left = max(self.t.players_left, len(self.t.table))
        self._loading = True
        self.e_left.setValue(self.t.players_left)
        self._loading = False
        self.model_changed()

    def remove_player(self):
        if not self.t.table:
            return
        i = self.selected if 0 <= self.selected < len(self.t.table) else len(self.t.table) - 1
        del self.t.table[i]
        self.selected = -1
        if len(self.t.table):
            self.t.button %= len(self.t.table)
        self.model_changed()

    def move_button(self):
        if self.t.table:
            self.t.button = (self.t.button + 1) % len(self.t.table)
            self.model_changed()

    def paste_stacks(self):
        text, ok = QInputDialog.getMultiLineText(
            self, "Paste stacks",
            "Chip counts in seat order (one per line, or separated by spaces/commas).\n"
            "Optionally put a name before the number, e.g. “Hero 1,250,000”.", "")
        if not ok or not text.strip():
            return
        players = []
        for ln in text.replace(";", "\n").splitlines():
            ln = ln.strip()
            if not ln:
                continue
            parts = ln.rsplit(None, 1)
            if len(parts) == 2 and not parts[0].replace(",", "").replace(".", "").isdigit():
                name, num = parts
            else:
                name, num = None, ln
            for tok in ([num] if name else num.replace(",", " ").split()):
                try:
                    val = _parse_number(tok)
                except ValueError:
                    continue
                players.append(Player(name or f"Player {len(players) + 1}", val))
        if not 2 <= len(players) <= 9:
            QMessageBox.warning(self, APP, f"Found {len(players)} stacks; a table needs 2-9.")
            return
        self.t.table = players
        self.t.button %= len(players)
        self.t.players_left = max(self.t.players_left, len(players))
        self.load_model_into_ui()

    # ------------------------------------------------------------ payouts / presets
    def apply_payout_text(self):
        try:
            pays = parse_payouts(self.p_text.toPlainText(), self.t.prize_pool)
        except Exception as exc:
            QMessageBox.warning(self, APP, f"Couldn't read the payouts:\n{exc}")
            return
        if not pays:
            return
        self.t.payouts = pays
        self.p_text.setPlainText(format_payouts(pays))
        self.model_changed()

    def generate_payouts(self):
        t = self.t
        pays = generate_payouts(t.total_entries, t.prize_pool, self.g_paid.value(), self.g_first.value(),
                                self.g_band.isChecked(), self.g_min.value() * t.buy_in)
        t.payouts = pays
        self.p_text.setPlainText(format_payouts(pays))
        self.model_changed()

    def apply_preset(self):
        n = preset_players_left(self.t, self.cb_preset.currentText(), self.e_table_size.value())
        if n < len(self.t.table):
            self.t.table = self.t.table[:n]
            self.t.button %= max(n, 1)
            self.set_status(f"Table reduced to {n} players for this preset.")
        self.t.players_left = n
        self.load_model_into_ui()

    # ------------------------------------------------------------ files
    def new_spot(self):
        self.t = Tournament(table=[Player(f"Player {i + 1}", 20000) for i in range(9)])
        self.path = None
        self.setWindowTitle(APP)
        self.load_model_into_ui()

    def load_example(self):
        self.t = example_final_table()
        self.path = None
        self.setWindowTitle(APP)
        self.load_model_into_ui()

    def open_file(self):
        fn, _ = QFileDialog.getOpenFileName(self, "Open spot", "", FILE_FILTER)
        if not fn:
            return
        try:
            self.t = Tournament.from_json(Path(fn).read_text(encoding="utf-8"))
        except Exception as exc:
            QMessageBox.warning(self, APP, f"Couldn't open the file:\n{exc}")
            return
        self.path = Path(fn)
        self.setWindowTitle(f"{APP} - {self.path.name}")
        self.load_model_into_ui()

    def save_file(self):
        if self.path is None:
            return self.save_file_as()
        self.path.write_text(self.t.to_json(), encoding="utf-8")
        self.set_status(f"Saved {self.path.name}")

    def save_file_as(self):
        fn, _ = QFileDialog.getSaveFileName(self, "Save spot", f"{self.t.name}.icmb", FILE_FILTER)
        if not fn:
            return
        self.path = Path(fn)
        self.setWindowTitle(f"{APP} - {self.path.name}")
        self.save_file()

    # ------------------------------------------------------------ help
    def show_help(self):
        QMessageBox.information(self, "How to read the results", (
            "ICM $EV – the share of the money still to be paid that each stack is worth (Malmuth-Harville model).\n\n"
            "EQ % – ICM $EV as a percentage of that money.\n\n"
            "Chip EV $ – what the stack would be worth if every chip had the same value. "
            "ICM − chip EV shows how much ICM shrinks big stacks and props up short ones.\n\n"
            "± (MC) – standard error of the Monte Carlo estimate (big fields only).\n\n"
            "Bubble factor – dollars of equity lost when losing an all-in for every dollar won when winning it. "
            "Risk premium – extra equity above 50% needed to call an all-in with no dead money.\n\n"
            "Big fields: players not at your table are generated from the average stack (or entered exactly), "
            "and the Monte Carlo engine samples finishing orders. These spots are approximations."
        ))

    def show_about(self):
        QMessageBox.about(self, f"About {APP}",
                          f"<b>{APP}</b> v{__version__}<br>ICM calculator for NLH tournaments.<br>Brah Studios")

    def closeEvent(self, ev):
        s = QSettings("Brah Studios", APP)
        s.setValue("geometry", self.saveGeometry())
        s.setValue("state", self.saveState())
        if self._job is not None:
            self._job.cancelled = True
        super().closeEvent(ev)
