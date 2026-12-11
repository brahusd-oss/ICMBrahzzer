"""Custom widgets: poker table view and heat-map matrix."""

from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import QAbstractItemView, QHeaderView, QTableWidget, QTableWidgetItem, QWidget

from .theme import FELT, FELT_RIM


def fmt_money(x: float) -> str:
    return f"${x:,.2f}"


def fmt_chips(x: float) -> str:
    return f"{x:,.0f}"


class PokerTableView(QWidget):
    """Oval table with a box per seat, like a tournament client."""

    seatClicked = Signal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(420, 300)
        self.seats: list[dict] = []
        self.button = 0
        self.selected = -1
        self.center_text = ""
        self._boxes: list[QRectF] = []

    def set_data(self, seats: list[dict], button: int, center_text: str, selected: int = -1):
        """seats: dicts with keys name, pos, stack_bb, ev (optional), ev_diff (optional)."""
        self.seats = seats
        self.button = button
        self.center_text = center_text
        self.selected = selected
        self.update()

    def mousePressEvent(self, ev):
        for i, r in enumerate(self._boxes):
            if r.contains(ev.position()):
                self.seatClicked.emit(i)
                return
        super().mousePressEvent(ev)

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        p.fillRect(self.rect(), QColor("#ffffff"))
        cx, cy = w / 2, h / 2
        bw, bh = 108, 52
        # seats sit on an outer ring; the felt is a landscape oval inside it
        srx = max((w - bw) / 2 - 6, 60.0)
        sry = max(min((h - bh) / 2 - 6, srx * 1.05), 50.0)
        rx = srx * 0.80
        ry = min(rx * 0.62, sry * 0.70)
        # rim + felt
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(FELT_RIM))
        p.drawEllipse(QPointF(cx, cy), rx + 7, ry + 7)
        p.setBrush(QColor(FELT))
        p.drawEllipse(QPointF(cx, cy), rx, ry)
        # center text
        if self.center_text:
            f = QFont(self.font())
            f.setPointSizeF(9)
            p.setFont(f)
            lines = self.center_text.split("\n")
            fm = p.fontMetrics()
            lh = fm.height()
            tw = max(fm.horizontalAdvance(s) for s in lines) + 16
            box = QRectF(cx - tw / 2, cy - lh * len(lines) / 2 - 4, tw, lh * len(lines) + 8)
            p.setBrush(QColor(0, 0, 0, 70))
            p.drawRoundedRect(box, 6, 6)
            p.setPen(QColor("white"))
            p.drawText(box, Qt.AlignCenter, self.center_text)
        n = len(self.seats)
        self._boxes = []
        if n == 0:
            return
        for i, seat in enumerate(self.seats):
            ang = math.pi / 2 + 2 * math.pi * i / n  # seat 1 at the bottom, clockwise
            sx = cx + srx * math.cos(ang)
            sy = cy + sry * math.sin(ang)
            box = QRectF(sx - bw / 2, sy - bh / 2, bw, bh)
            box.moveLeft(min(max(box.left(), 4), w - bw - 4))
            box.moveTop(min(max(box.top(), 4), h - bh - 4))
            self._boxes.append(box)
            sel = i == self.selected
            p.setPen(QPen(QColor("#7a7a7a"), 1))
            p.setBrush(QColor("#fff3a0") if sel else QColor("#ffffff"))
            p.drawRect(box)
            p.setPen(QColor("#222222"))
            f = QFont(self.font())
            f.setPointSizeF(8.5)
            f.setBold(True)
            p.setFont(f)
            top = QRectF(box.left(), box.top() + 2, bw, 16)
            p.drawText(top, Qt.AlignCenter, f"{seat.get('pos', '')}  {seat.get('name', '')}")
            f.setBold(False)
            p.setFont(f)
            mid = QRectF(box.left(), box.top() + 18, bw, 16)
            p.drawText(mid, Qt.AlignCenter, f"{seat.get('stack_bb', 0):.2f}bb")
            if seat.get("ev") is not None:
                diff = seat.get("ev_diff", 0.0)
                p.setPen(QColor("#1a7f1a") if diff >= 0 else QColor("#b02020"))
                bot = QRectF(box.left(), box.top() + 35, bw, 16)
                p.drawText(bot, Qt.AlignCenter, fmt_money(seat["ev"]))
            # dealer button
            if i == self.button:
                dx = cx + (rx - 18) * math.cos(ang + 0.25)
                dy = cy + (ry - 14) * math.sin(ang + 0.25)
                p.setPen(QPen(QColor("#b35a00"), 2))
                p.setBrush(QColor("#ffffff"))
                p.drawEllipse(QPointF(dx, dy), 9, 9)
                f2 = QFont(self.font())
                f2.setPointSizeF(7)
                f2.setBold(True)
                p.setFont(f2)
                p.setPen(QColor("#b35a00"))
                p.drawText(QRectF(dx - 9, dy - 9, 18, 18), Qt.AlignCenter, "D")


def _heat(value: float, lo: float, hi: float) -> QColor:
    """White -> red for lo -> hi (green tint below lo)."""
    if value is None or not np.isfinite(value):
        return QColor("#eeeeee")
    if value < lo:
        t = min(1.0, (lo - value) / max(hi - lo, 1e-9))
        return QColor(int(255 - 60 * t), 255, int(255 - 60 * t))
    t = min(1.0, (value - lo) / max(hi - lo, 1e-9))
    return QColor(255, int(255 - 175 * t), int(255 - 175 * t))


class HeatMatrix(QTableWidget):
    """Square matrix (row = hero, column = villain) colored by value."""

    def __init__(self, lo: float, hi: float, fmt: str, parent=None):
        super().__init__(parent)
        self.lo, self.hi, self.fmt = lo, hi, fmt
        self.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.setSelectionMode(QAbstractItemView.SingleSelection)
        self.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.verticalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.verticalHeader().setDefaultAlignment(Qt.AlignCenter)

    def set_matrix(self, labels: list[str], m: np.ndarray | None):
        self.clear()
        n = len(labels)
        self.setRowCount(n)
        self.setColumnCount(n)
        self.setHorizontalHeaderLabels(labels)
        self.setVerticalHeaderLabels(labels)
        if m is None:
            return
        for i in range(n):
            for j in range(n):
                v = m[i, j]
                if i == j or not np.isfinite(v):
                    txt = "" if i == j else "∞"
                    item = QTableWidgetItem(txt)
                    item.setBackground(QBrush(QColor("#e4e4e4") if i == j else QColor("#ff5050")))
                else:
                    item = QTableWidgetItem(self.fmt.format(v))
                    item.setBackground(QBrush(_heat(v, self.lo, self.hi)))
                item.setTextAlignment(Qt.AlignCenter)
                item.setForeground(QBrush(QColor("#111111")))
                self.setItem(i, j, item)
