"""Wärmebild mit Messpunkten und darübergelegter Platine. Ecken und Kanten des Rahmens lassen sich mit der Maus zurechtziehen."""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import QLineF, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QInputDialog, QMenu, QSizePolicy, QWidget

from ..kern import ausrichten, waermebild
from ..kern.modell import sitzt_auf, teil_unter
from ..kern.sicht import umrisslinien
from ..kern.zahlen import z
from . import theme

BEWEGEN, PUNKT, BALKEN = "bewegen", "punkt", "balken"


class Bildansicht(QWidget):
    ecken_geaendert = Signal()
    marken_geaendert = Signal()
    balken_markiert = Signal(float, float, float, float)

    def __init__(self):
        super().__init__()
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMinimumSize(320, 240)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.bild = self.platine = None
        self.teile, self.ecken, self.seite = [], None, 1
        self.mit_kk = False                  # Kühlkörper war montiert und ist im Bild zu sehen
        self.palette_name = "Eisen"
        self.werkzeug = BEWEGEN
        self.umrisse, self.namen = True, False
        self.zoom, self.versatz = 1.0, QPointF(0, 0)
        self.griff = None                    # ("ecke", i) | ("marke", i, teil) | ("alles",) | ("ansicht",) | ("balken",)
        self.maus = None
        self.wahl = None                     # Nummer des Messpunkts
        self.rahmen = None
        self._pix = self._ausschnitt = None

    # ------------------------------------------------------------------ Inhalt
    def setze(self, bild, platine=None, teile=(), ecken=None, seite=1, mit_kk=False):
        """platine: die Platine oder eine Liste von Platinen, um die der Rahmen liegt."""
        neu = bild is not self.bild
        self.mit_kk = mit_kk
        self.bild, self.platine, self.teile = bild, platine, list(teile)
        self.ecken, self.seite = None if ecken is None else np.array(ecken, float), seite
        if neu:
            self.zoom, self.versatz, self.wahl = 1.0, QPointF(0, 0), None
        self.neu_malen()

    def neu_malen(self):
        self._pix = None
        self.update()

    def werkzeug_setzen(self, w):
        self.werkzeug = w
        self.setCursor(Qt.CursorShape.CrossCursor if w != BEWEGEN else Qt.CursorShape.ArrowCursor)

    # ------------------------------------------------------------------ Koordinaten
    def _feld(self):
        """Ausschnitt in Bildpunkten: das ganze Bild und alle Ecken des Rahmens, damit man sie auch außerhalb des Bildes greifen kann."""
        if self.griff is None or self._ausschnitt is None:                     # beim Ziehen bleibt der Maßstab stehen
            b, h = self.bild.groesse
            lo, hi = np.zeros(2), np.array([b, h], float)
            if self.ecken is not None:
                lo, hi = np.minimum(lo, np.maximum(self.ecken.min(0), [-b, -h])), np.maximum(hi, np.minimum(self.ecken.max(0), [2 * b, 2 * h]))
            self._ausschnitt = lo, hi
        return self._ausschnitt

    def _mass(self):
        lo, hi = self._feld()
        return min(self.width() / (hi - lo)[0], self.height() / (hi - lo)[1]) * 0.95 * self.zoom

    def _nach(self, x, y) -> QPointF:
        m, (cx, cy) = self._mass(), sum(self._feld()) / 2
        return QPointF(self.width() / 2 + self.versatz.x() + (x - cx) * m, self.height() / 2 + self.versatz.y() + (y - cy) * m)

    def _von(self, p: QPointF):
        m, (cx, cy) = self._mass(), sum(self._feld()) / 2
        return (p.x() - self.width() / 2 - self.versatz.x()) / m + cx, (p.y() - self.height() / 2 - self.versatz.y()) / m + cy

    # ------------------------------------------------------------------ Zeichnen
    def _bildpixel(self):
        if self._pix is None:
            a = np.ascontiguousarray(self.bild.farbbild if not self.bild.radiometrisch else self.bild.bild(self.palette_name))
            self._puffer = a
            self._pix = QImage(a.data, a.shape[1], a.shape[0], 3 * a.shape[1], QImage.Format.Format_RGB888)
        return self._pix

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform)
        p.fillRect(self.rect(), QColor("#0B0E12"))
        f = QFont(theme.SCHRIFT)
        f.setPointSizeF(9 * theme.PT)
        p.setFont(f)
        if self.bild is None:
            p.setPen(QColor(theme.TEXT_GEDAEMPFT))
            f.setPointSizeF(12 * theme.PT)
            p.setFont(f)
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "Wärmebild (JPEG) hierher ziehen\noder links öffnen")
            return
        b, h = self.bild.groesse
        p.drawImage(QRectF(self._nach(0, 0), self._nach(b, h)), self._bildpixel())
        if self.ecken is not None and self.platine is not None:
            self._platine_malen(p)
        for i, m in enumerate(self.bild.marken):
            self._marke_malen(p, i, m)
        if self.rahmen:
            p.setPen(QPen(QColor(theme.TEAL), 1.5, Qt.PenStyle.DashLine))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRect(QRectF(self._nach(*self.rahmen[:2]), self._nach(*self.rahmen[2:])))
        self._anzeige(p)

    def _platine_malen(self, p):
        h = ausrichten.homographie(ausrichten.platinenecken(self.platine), self.ecken)
        bretter = [t for t in self.teile if t.art == "platine"]
        p.setPen(QPen(QColor(theme.TEAL), 1.4))
        for t in bretter:                                                      # wirklicher Umriss jeder Platine, daran lässt sich gut ausrichten
            k = umrisslinien(t, self.seite)
            q = ausrichten.abbilden(h, k.reshape(-1, 2)).reshape(-1, 2, 2)
            p.drawLines([QLineF(self._nach(*u), self._nach(*v)) for u, v in q])
        if self.umrisse:
            for t in self.teile:
                kk = t.art == "kuehlkoerper" and self.mit_kk
                if not (t.art == "bauteil" or kk) or not t.aktiv or not kk and not sitzt_auf(t, bretter, self.seite):
                    continue
                a, b = t.kasten
                q = ausrichten.abbilden(h, [[a[0], a[1]], [b[0], a[1]], [b[0], b[1]], [a[0], b[1]]])
                heiss = t.leistung > 0
                p.setPen(QPen(QColor(theme.AMBER if heiss else "#C9D2DE"), 1.5 if heiss else 0.9))
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawPolygon(QPolygonF([self._nach(*x) for x in q]))
                if self.namen:
                    m = self._nach(*q.mean(0))
                    self._text(p, m.x() - 8, m.y() + 4, t.name, theme.TEXT)
        e = [self._nach(*x) for x in self.ecken]
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(QColor(theme.TEAL), 2))
        p.drawPolygon(QPolygonF(e))
        for i in range(4):                                                     # Kantengriffe
            m = (e[i] + e[(i + 1) % 4]) / 2
            p.setPen(QPen(QColor(theme.DUNKEL_SCHRIFT), 1.2))
            p.setBrush(QColor(theme.TEAL))
            p.drawRect(QRectF(m.x() - 4.5, m.y() - 4.5, 9, 9))
        p.setBrush(Qt.BrushStyle.NoBrush)
        for i, q in enumerate(e):
            p.setPen(QPen(QColor(theme.DUNKEL_SCHRIFT), 1.5))
            p.setBrush(QColor(theme.TEAL if i else theme.AMBER))            # die Ecke links unten der Platine ist gelb
            p.drawEllipse(q, 6.5, 6.5)
        m = self._nach(*self.ecken.mean(0))
        p.setPen(QPen(QColor(theme.TEAL), 1.5))
        for d in (QPointF(9, 0), QPointF(0, 9)):
            p.drawLine(m - d, m + d)

    def _text(self, p, x, y, t, farbe):
        fm = p.fontMetrics()
        p.setPen(Qt.PenStyle.NoPen)
        c = QColor(theme.FELD)
        c.setAlphaF(0.75)
        p.setBrush(c)
        p.drawRoundedRect(QRectF(x - 4, y - fm.ascent() - 1, fm.horizontalAdvance(t) + 8, fm.height() + 2), 3, 3)
        p.setPen(QColor(farbe))
        p.drawText(QPointF(x, y), t)

    def _marke_malen(self, p, i, m):
        ox, oy = self.bild.ort(m)
        o = self._nach(ox, oy)
        for f, b in ((QColor(0, 0, 0, 170), 3.6), (QColor(m.farbe), 1.7 if i != self.wahl else 2.6)):
            p.setPen(QPen(f, b))
            p.setBrush(Qt.BrushStyle.NoBrush)
            if m.art == "box":
                p.drawRect(QRectF(self._nach(m.x1, m.y1), self._nach(m.x2, m.y2)))
            elif m.art == "ellipse":
                p.drawEllipse(QRectF(self._nach(m.x1, m.y1), self._nach(m.x2, m.y2)))
            elif m.art == "line":
                p.drawLine(self._nach(m.x1, m.y1), self._nach(m.x2, m.y2))
            r = 7 if m.art == "spot" else 4
            for d in (QPointF(r, 0), QPointF(0, r)):
                p.drawLine(o - d, o + d)
        self._text(p, o.x() + 11, o.y() - 6, f"{m.name}  {z(self.bild.wert(m), 1)} °C", theme.TEXT)

    def _anzeige(self, p):
        if self.maus is None:
            return
        x, y = self._von(self.maus)
        b, h = self.bild.groesse
        if not (0 <= x < b and 0 <= y < h):
            return
        t = f"{z(float(self.bild.temps[int(y), int(x)]), 1)} °C"
        if self.ecken is not None and self.platine is not None:
            q = ausrichten.Ausrichtung(self.ecken, self.platine, self.seite).auf_platine([[x, y]])[0]
            t += f"   Platine x {z(q[0], 1)}  y {z(q[1], 1)} mm"
        self._text(p, 10, self.height() - 10, t, theme.TEXT)

    # ------------------------------------------------------------------ Maus
    def _finde(self, p):
        if self.ecken is not None and self.platine is not None:
            for i, e in enumerate(self.ecken):
                q = self._nach(*e) - p
                if q.x() ** 2 + q.y() ** 2 < 150:
                    return ("ecke", i)
            for i in range(4):
                q = self._nach(*(self.ecken[i] + self.ecken[(i + 1) % 4]) / 2) - p
                if q.x() ** 2 + q.y() ** 2 < 110:
                    return ("kante", i)
        for i, m in reversed(list(enumerate(self.bild.marken))):
            q = self._nach(*(self.bild.ort(m) if m.art == "spot" else ((m.x1 + m.x2) / 2, (m.y1 + m.y2) / 2))) - p
            if q.x() ** 2 + q.y() ** 2 < 150:
                return ("marke", i)
        if self.ecken is not None and self.platine is not None:
            q = self._nach(*self.ecken.mean(0)) - p
            if q.x() ** 2 + q.y() ** 2 < 200:
                return ("alles",)
        return None

    def mousePressEvent(self, ev):
        if self.bild is None:
            return
        p = ev.position()
        self._letzte = p
        g = self._finde(p)
        self.wahl = g[1] if g and g[0] == "marke" else None
        if ev.button() == Qt.MouseButton.RightButton:
            self._menue(g, ev)
            return
        if ev.button() == Qt.MouseButton.MiddleButton:
            g = ("ansicht",)
        elif self.werkzeug == BALKEN:
            g = ("balken",)
            self.rahmen = [*self._von(p)] * 2
        elif self.werkzeug == PUNKT and g is None:
            self._neu(*self._von(p))
            return
        self.griff = g or ("ansicht",)
        self.update()

    def mouseMoveEvent(self, ev):
        self.maus = ev.position()
        if self.bild is None:
            return
        if self.griff:
            x, y = self._von(ev.position())
            u, v = self._von(self._letzte)
            self._letzte = ev.position()
            art = self.griff[0]
            if art == "ecke":
                self.ecken[self.griff[1]] += (x - u, y - v)
            elif art == "kante":
                self.ecken[[self.griff[1], (self.griff[1] + 1) % 4]] += (x - u, y - v)
            elif art == "alles":
                self.ecken += (x - u, y - v)
            elif art == "marke":
                m = self.bild.marken[self.griff[1]]
                b, h = self.bild.groesse
                dx, dy = x - u, y - v
                m.x1, m.y1 = min(max(m.x1 + dx, 0), b - 0.01), min(max(m.y1 + dy, 0), h - 0.01)
                if m.art != "spot":
                    m.x2, m.y2 = m.x2 + dx, m.y2 + dy
            elif art == "balken":
                self.rahmen[2:] = [x, y]
            elif art == "ansicht":
                m = self._mass()
                self.versatz += QPointF((x - u) * m, (y - v) * m)
        elif self.werkzeug == BEWEGEN:
            self.setCursor(Qt.CursorShape.SizeAllCursor if self._finde(ev.position()) else Qt.CursorShape.ArrowCursor)
        self.update()

    def mouseReleaseEvent(self, _):
        g, self.griff = self.griff, None
        if not g:
            return
        if g[0] in ("ecke", "kante", "alles"):
            self.ecken_geaendert.emit()
        elif g[0] == "marke":
            self.marken_geaendert.emit()
        elif g[0] == "balken" and self.rahmen:
            r, self.rahmen = self.rahmen, None
            self.balken_markiert.emit(*r)
        self.update()

    def mouseDoubleClickEvent(self, ev):
        if self.bild is None:
            return
        g = self._finde(ev.position())
        self.griff = None
        if g and g[0] == "marke":
            self._umbenennen(g[1])
        elif g is None and self.werkzeug == BEWEGEN:
            self.zoom, self.versatz = 1.0, QPointF(0, 0)
            self.update()

    def wheelEvent(self, ev):
        if self.bild is None:
            return
        p = ev.position()
        x, y = self._von(p)
        self.zoom = float(np.clip(self.zoom * 1.2 ** (ev.angleDelta().y() / 120), 0.5, 20))
        q = self._nach(x, y)
        self.versatz += p - q
        self.update()

    def leaveEvent(self, _):
        self.maus = None
        self.update()

    def keyPressEvent(self, ev):
        if self.bild is not None and self.wahl is not None and self.wahl < len(self.bild.marken):
            if ev.key() == Qt.Key.Key_Delete:
                self._loeschen(self.wahl)
                return
            if ev.key() == Qt.Key.Key_F2:
                self._umbenennen(self.wahl)
                return
        super().keyPressEvent(ev)

    # ------------------------------------------------------------------ Messpunkte
    def _neu(self, x, y):
        b, h = self.bild.groesse
        if not (0 <= x < b and 0 <= y < h):
            return
        name = self.bild.neuer_name()
        if self.ecken is not None and self.platine is not None:             # liegt dort ein Bauteil, bekommt der Punkt dessen Namen
            q = ausrichten.Ausrichtung(self.ecken, self.platine, self.seite).auf_platine([[x, y]])[0]
            t = teil_unter(self.teile, *q, self.seite)
            if t is not None and t.name not in {m.name for m in self.bild.marken}:
                name = t.name
        self.bild.marken.append(waermebild.Marke(name, x, y, farbe=waermebild.FARBEN[len(self.bild.marken) % len(waermebild.FARBEN)]))
        self.wahl = len(self.bild.marken) - 1
        self.marken_geaendert.emit()
        self.update()

    def _umbenennen(self, i):
        m = self.bild.marken[i]
        n, ok = QInputDialog.getText(self, "Messpunkt benennen", "Name (z. B. das Kennzeichen des Bauteils):", text=m.name)
        if ok and n.strip():
            m.name, m.bezug = n.strip(), ""
            self.marken_geaendert.emit()
            self.update()

    def _loeschen(self, i):
        del self.bild.marken[i]
        self.wahl = None
        self.marken_geaendert.emit()
        self.update()

    def _menue(self, g, ev):
        m = QMenu(self)
        x, y = self._von(ev.position())
        if g and g[0] == "marke":
            i = g[1]
            q = self.bild.marken[i]
            m.addAction("Umbenennen …", lambda: self._umbenennen(i))
            u = m.addMenu("Gehört zu Bauteil")
            u.addAction("automatisch", lambda: self._bezug(q, ""))
            for t in sorted((t for t in self.teile if t.art == "bauteil"), key=lambda t: t.name)[:60]:
                u.addAction(t.name, lambda n=t.name: self._bezug(q, n))
            m.addAction("Löschen", lambda: self._loeschen(i))
        else:
            m.addAction("Messpunkt hier setzen", lambda: self._neu(x, y))
        m.exec(ev.globalPosition().toPoint())

    def _bezug(self, m, n):
        m.bezug = n
        self.marken_geaendert.emit()
