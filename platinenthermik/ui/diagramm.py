"""Zeitdiagramm im Dashboard-Design (Qt-Malfläche, mit Fadenkreuz und Werteanzeige)."""
from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QSizePolicy, QWidget

from ..kern.zahlen import z
from . import theme


def teilung(a, b, n=5):
    """Runde Achsenteilung: (Werte, Nachkommastellen)."""
    if b - a <= 0:
        b = a + 1
    roh = (b - a) / n
    p = 10 ** math.floor(math.log10(roh))
    s = next(k * p for k in (1, 2, 2.5, 5, 10) if k * p >= roh * 0.999)
    w = np.arange(math.ceil(a / s - 1e-9), math.floor(b / s + 1e-9) + 1) * s
    st = max(0, -math.floor(math.log10(s) + 1e-9) + (1 if abs(s / 10 ** math.floor(math.log10(s) + 1e-9) - 2.5) < 1e-6 else 0))
    return w, st


def zeiteinheit(ende):
    """Passende Einheit der Zeitachse: (Name, Sekunden je Einheit, runde Teilungen)."""
    if ende <= 240:
        return "s", 1.0
    if ende <= 4 * 3600:
        return "min", 60.0
    if ende <= 4 * 86400:
        return "h", 3600.0
    return "Tage", 86400.0


class Zeitdiagramm(QWidget):
    """Bis zu sechs Verläufe über der Zeit, gemeinsame Achse in °C (oder %). Ein Klick springt zur Zeit."""

    zeit_gewaehlt = Signal(float)

    def __init__(self, titel="", yname="Temperatur", ye="°C", leer="Noch keine Simulation"):
        super().__init__()
        self.titel, self.yname, self.ye, self.leer = titel, yname, ye, leer
        self.reihen = []                     # (x in s, y, Name, Farbe, gestrichelt)
        self.grenzen = []                    # (Wert, Name)
        self.jetzt = None
        self.maus = None
        self.punkte = None                   # bearbeitbare Stützstellen (Kurveneditor)
        self.setMouseTracking(True)
        self.setMinimumSize(280, 180)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._a = QRectF()
        self._bereich = (0, 1, 0, 1)

    def setze(self, reihen, grenzen=()):
        self.reihen, self.grenzen = list(reihen), list(grenzen)
        self.update()

    def zeit(self, t):
        self.jetzt = t
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        self.zeichne(p, QRectF(self.rect()))

    # ------------------------------------------------------------------ Koordinaten
    def _x(self, v):
        x0, x1, *_ = self._bereich
        return self._a.left() + (v - x0) / (x1 - x0) * self._a.width()

    def _y(self, v):
        *_, y0, y1 = self._bereich
        return self._a.bottom() - (v - y0) / (y1 - y0) * self._a.height()

    def aus_pixel(self, p):
        x0, x1, y0, y1 = self._bereich
        return x0 + (p.x() - self._a.left()) / max(self._a.width(), 1) * (x1 - x0), y0 + (self._a.bottom() - p.y()) / max(self._a.height(), 1) * (y1 - y0)

    # ------------------------------------------------------------------ Zeichnen
    def zeichne(self, p: QPainter, r: QRectF, interaktiv=True, hell=False):
        """hell: Farben für den Druck auf weißem Papier."""
        tx_, ged, lin = ("#1B1F24", "#5A626E", "#D5D9DE") if hell else (theme.TEXT, theme.TEXT_GEDAEMPFT, theme.LINIE)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        f = QFont(theme.SCHRIFT)
        f.setPointSizeF(9.5 * theme.PT)
        f.setBold(True)
        p.setFont(f)
        p.setPen(QColor(tx_))
        oben = r.top()
        if self.titel:
            p.drawText(QRectF(r.left() + 2, r.top(), r.width(), 20), Qt.AlignmentFlag.AlignVCenter, self.titel)
            oben += 22
        f.setBold(False)
        f.setPointSizeF(8 * theme.PT)
        p.setFont(f)
        fm = p.fontMetrics()
        if not self.reihen:
            p.setPen(QColor(ged))
            p.drawText(r, Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, self.leer)
            return
        if len(self.reihen) > 1:
            x = r.left() + 2
            for _, _, name, farbe, strich in self.reihen:
                b = 19 + fm.horizontalAdvance(name) + 16
                if x + b > r.right() and x > r.left() + 3:
                    x = r.left() + 2
                    oben += 17
                p.setPen(QPen(QColor(farbe), 2, Qt.PenStyle.DashLine if strich else Qt.PenStyle.SolidLine))
                p.drawLine(QPointF(x, oben + 8), QPointF(x + 14, oben + 8))
                p.setPen(QColor(ged))
                p.drawText(QPointF(x + 19, oben + 12), name)
                x += b
            oben += 20
        x0, x1 = min(float(a[0].min()) for a in self.reihen), max(float(a[0].max()) for a in self.reihen)
        x1 = x1 if x1 > x0 else x0 + 1
        y0, y1 = min(float(np.nanmin(a[1])) for a in self.reihen), max(float(np.nanmax(a[1])) for a in self.reihen)
        for w, _ in self.grenzen:
            if w < y1 + 0.6 * (y1 - y0):                                   # ferne Grenzwerte drücken die Kurven nicht zusammen
                y1 = max(y1, w)
        d = max(y1 - y0, 1.0)
        y0, y1 = y0 - 0.06 * d, y1 + 0.10 * d
        ty, sty = teilung(y0, y1, max(3, int((r.bottom() - oben) / 45)))
        breit = max(fm.horizontalAdvance(z(t, sty)) for t in ty) + 10
        self._a = a = QRectF(r.left() + breit, oben + 16, max(r.width() - breit - 12, 10), max(r.bottom() - oben - 16 - 34, 10))
        self._bereich = (x0, x1, y0, y1)
        p.setPen(QColor(ged))
        p.drawText(QPointF(r.left() + 2, oben + 9), f"{self.yname} [{self.ye}]")
        for t in ty:
            p.setPen(QPen(QColor(lin), 1))
            p.drawLine(QPointF(a.left(), self._y(t)), QPointF(a.right(), self._y(t)))
            p.setPen(QColor(ged))
            p.drawText(QRectF(r.left(), self._y(t) - 8, breit - 6, 16), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, z(t, sty))
        einheit, teiler = zeiteinheit(x1)
        tx, stx = teilung(x0 / teiler, x1 / teiler, max(3, int(a.width() / 70)))
        for t in tx:
            p.drawText(QRectF(self._x(t * teiler) - 30, a.bottom() + 4, 60, 14), Qt.AlignmentFlag.AlignHCenter, z(t, stx))
        p.drawText(QRectF(a.left(), a.bottom() + 18, a.width(), 15), Qt.AlignmentFlag.AlignHCenter, f"Zeit [{einheit}]")
        for w, name in self.grenzen:
            if y0 < w < y1:
                p.setPen(QPen(QColor(ged), 1.3, Qt.PenStyle.DashLine))
                p.drawLine(QPointF(a.left(), self._y(w)), QPointF(a.right(), self._y(w)))
                p.setPen(QColor(tx_))
                p.drawText(QPointF(a.right() - fm.horizontalAdvance(name) - 3, self._y(w) - 4), name)
        p.save()
        p.setClipRect(a.adjusted(-2, -2, 2, 2))
        for xs, ys, _, farbe, strich in self.reihen:
            w = QPainterPath()
            neu = True
            for u, v in zip(xs, ys):
                if not np.isfinite(v):
                    neu = True
                    continue
                q = QPointF(self._x(u), self._y(v))
                w.moveTo(q) if neu else w.lineTo(q)
                neu = False
            p.setPen(QPen(QColor(farbe), 2, Qt.PenStyle.DashLine if strich else Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawPath(w)
        p.restore()
        if interaktiv and self.jetzt is not None and x0 <= self.jetzt <= x1:
            p.setPen(QPen(QColor(theme.TEAL), 1.4))
            p.drawLine(QPointF(self._x(self.jetzt), a.top() - 4), QPointF(self._x(self.jetzt), a.bottom()))
        self._punkte_malen(p)
        if interaktiv and self.maus is not None and a.left() <= self.maus.x() <= a.right() and self.punkte is None:
            self._fadenkreuz(p, a, x0, x1, einheit, teiler)

    def _punkte_malen(self, p):
        pass

    def _fadenkreuz(self, p, a, x0, x1, einheit, teiler):
        v = x0 + (self.maus.x() - a.left()) / a.width() * (x1 - x0)
        p.setPen(QPen(QColor(theme.TEXT_GEDAEMPFT), 1))
        p.drawLine(QPointF(self.maus.x(), a.top()), QPointF(self.maus.x(), a.bottom()))
        zeilen = [(None, f"{z(v / teiler, 1)} {einheit}")]
        for xs, ys, name, farbe, _ in self.reihen:
            w = float(np.interp(v, xs, ys))
            if np.isfinite(w):
                zeilen.append((farbe, f"{name}  {z(w, 1)} {self.ye}"))
                p.setPen(QPen(QColor(theme.KARTE), 2))
                p.setBrush(QColor(farbe))
                p.drawEllipse(QPointF(self._x(v), self._y(w)), 4.5, 4.5)
        fm = p.fontMetrics()
        b = max(fm.horizontalAdvance(t) for _, t in zeilen) + 32
        h = 16 * len(zeilen) + 8
        x = self.maus.x() + 12 if self.maus.x() + b + 14 < a.right() else self.maus.x() - b - 12
        k = QRectF(x, max(a.top(), min(self.maus.y() - h / 2, a.bottom() - h)), b, h)
        p.setPen(QPen(QColor(theme.LINIE), 1))
        p.setBrush(QColor(theme.FELD))
        p.drawRoundedRect(k, 5, 5)
        for i, (fa, t) in enumerate(zeilen):
            y = k.top() + 16 + 16 * i
            if fa:
                p.setPen(QPen(QColor(fa), 2.5))
                p.drawLine(QPointF(k.left() + 8, y - 4), QPointF(k.left() + 18, y - 4))
            p.setPen(QColor(theme.TEXT))
            p.drawText(QPointF(k.left() + (24 if fa else 8), y), t)

    def mouseMoveEvent(self, ev):
        self.maus = ev.position()
        if ev.buttons() & Qt.MouseButton.LeftButton and self.punkte is None and self.reihen:
            self._springen(ev.position())
        self.update()

    def mousePressEvent(self, ev):
        if ev.button() == Qt.MouseButton.LeftButton and self.punkte is None and self.reihen:
            self._springen(ev.position())

    def _springen(self, p):
        x0, x1, *_ = self._bereich
        self.zeit_gewaehlt.emit(float(np.clip(self.aus_pixel(p)[0], x0, x1)))

    def leaveEvent(self, _):
        self.maus = None
        self.update()


class Balken(QWidget):
    """Waagrechte Balken für Anteile: Liste (Name, Anteil 0..1, Text)."""

    def __init__(self):
        super().__init__()
        self.werte = []
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def setze(self, werte):
        self.werte = list(werte)
        self.setFixedHeight(max(26 * len(self.werte), 10))
        self.update()

    def paintEvent(self, _):
        if not self.werte:
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        f = QFont(theme.SCHRIFT)
        f.setPointSizeF(8.5 * theme.PT)
        p.setFont(f)
        fm = p.fontMetrics()
        b = max(fm.horizontalAdvance(n) for n, *_ in self.werte) + 10
        rechts = max(fm.horizontalAdvance(t) for *_, t in self.werte) + 10
        gr = max(max(w for _, w, _ in self.werte), 1e-9)
        breite = max(self.width() - b - rechts, 10)
        for i, (n, w, t) in enumerate(self.werte):
            y = 26 * i + 5
            p.setPen(QColor(theme.TEXT_GEDAEMPFT))
            p.drawText(QRectF(0, y, b, 15), Qt.AlignmentFlag.AlignVCenter, n)
            q = QRectF(b, y + 1, max(2.0, breite * max(w, 0) / gr), 13)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(theme.REIHE_1))
            p.drawRoundedRect(q, min(4, q.width() / 2), 4)
            p.drawRect(QRectF(q.left(), q.top(), min(4, q.width() / 2), q.height()))
            p.setPen(QColor(theme.TEXT))
            p.drawText(QRectF(q.right() + 7, y, rechts, 15), Qt.AlignmentFlag.AlignVCenter, t)
