"""Fenster zum Bearbeiten eines Verlaufs über die Zeit: Tabelle, Diagramm mit ziehbaren Punkten, Vorlagen, Datei einlesen."""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, Qt, Signal
from PySide6.QtGui import QColor, QPen
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFileDialog, QHBoxLayout, QHeaderView,
                               QMessageBox, QPushButton, QTableWidget, QTableWidgetItem, QVBoxLayout)

from ..kern import kurve as ku
from ..kern.zahlen import z
from . import theme
from .bausteine import reihe, text
from .diagramm import Zeitdiagramm


class Kurvenbild(Zeitdiagramm):
    """Diagramm, dessen Stützstellen sich ziehen lassen. Doppelklick legt einen Punkt an, Rechtsklick löscht ihn."""

    geaendert = Signal()

    def __init__(self, k: ku.Kurve, yname, ye):
        super().__init__("", yname, ye)
        self.k, self.punkte, self.griff = k, True, None
        self.setMinimumSize(430, 280)
        self.auffrischen()

    def auffrischen(self):
        z_, w = np.array(self.k.zeit), np.array(self.k.wert)
        ende = max(z_[-1] * (1.0 if self.k.periode else 1.08), self.k.periode, 60.0)
        if self.k.stufen:
            x = np.repeat(z_, 2)[1:]
            y = np.repeat(w, 2)[:-1]
        else:
            x, y = z_, w
        x, y = np.append(x, ende), np.append(y, w[-1])
        self.setze([(x, y, "", theme.REIHE_1, False)])

    def _punkte_malen(self, p):
        for i, (a, b) in enumerate(zip(self.k.zeit, self.k.wert)):
            p.setPen(QPen(QColor(theme.KARTE), 2))
            p.setBrush(QColor(theme.TEAL if i == self.griff else theme.TEXT))
            p.drawEllipse(QPointF(self._x(a), self._y(b)), 5.5, 5.5)

    def _nah(self, q):
        d = [(self._x(a) - q.x()) ** 2 + (self._y(b) - q.y()) ** 2 for a, b in zip(self.k.zeit, self.k.wert)]
        i = int(np.argmin(d))
        return i if d[i] < 150 else None

    def mousePressEvent(self, ev):
        i = self._nah(ev.position())
        if ev.button() == Qt.MouseButton.RightButton and i is not None and len(self.k.zeit) > 1:
            del self.k.zeit[i], self.k.wert[i]
            self.geaendert.emit()
        elif ev.button() == Qt.MouseButton.LeftButton:
            self.griff = i
            self.update()

    def mouseMoveEvent(self, ev):
        if self.griff is None:
            self.setCursor(Qt.CursorShape.PointingHandCursor if self._nah(ev.position()) is not None else Qt.CursorShape.ArrowCursor)
            return
        t, w = self.aus_pixel(ev.position())
        i, zz = self.griff, self.k.zeit
        lo = zz[i - 1] + 1e-3 if i else 0.0
        hi = zz[i + 1] - 1e-3 if i + 1 < len(zz) else max(t, lo)
        schritt = max((self._bereich[1] - self._bereich[0]) / 240, 1.0)
        zz[i] = float(np.clip(round(t / schritt) * schritt, lo, max(hi, lo)))
        self.k.wert[i] = float(np.clip(round(w * 2) / 2, -273 if self.ye == "°C" else 0, 1000))
        self.geaendert.emit()

    def mouseReleaseEvent(self, _):
        self.griff = None
        self.auffrischen()

    def mouseDoubleClickEvent(self, ev):
        if self._nah(ev.position()) is not None:
            return
        t, w = self.aus_pixel(ev.position())
        if t < 0:
            return
        self.k.zeit.append(float(round(t)))
        self.k.wert.append(float(round(w * 2) / 2))
        self.k.ordnen()
        self.geaendert.emit()


class Kurveneditor(QDialog):
    def __init__(self, eltern, k: ku.Kurve, titel, yname="Temperatur", ye="°C", vorlagen=True, einst=None):
        super().__init__(eltern)
        self.setWindowTitle(titel)
        self.k = ku.Kurve.aus_dict(k.als_dict())
        self.ye, self.einst = ye, einst
        ende = max(self.k.zeit[-1], self.k.periode)
        self.einheit = "s" if 0 < ende <= 240 else "h" if ende > 6 * 3600 else "min"
        v = QVBoxLayout(self)
        v.setContentsMargins(18, 16, 18, 14)
        v.setSpacing(10)
        v.addWidget(text("Punkte im Diagramm ziehen, Doppelklick legt einen Punkt an, Rechtsklick löscht ihn. Nach dem letzten Punkt bleibt der Wert stehen."))
        self.bild = Kurvenbild(self.k, yname, ye)
        self.bild.geaendert.connect(self._aus_bild)
        self.tab = QTableWidget(0, 2)
        self.tab.verticalHeader().hide()
        self.tab.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.tab.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.tab.setFixedWidth(262)
        self.tab.itemChanged.connect(self._aus_tabelle)
        self.yname = yname
        self.eh = QComboBox()
        for n, w in (("Sekunden", "s"), ("Minuten", "min"), ("Stunden", "h"), ("Tage", "d")):
            self.eh.addItem(n, w)
        self.eh.setCurrentIndex(self.eh.findData(self.einheit))
        self.eh.currentIndexChanged.connect(self._einheit)
        plus, weg = QPushButton("+ Punkt"), QPushButton("Löschen")
        plus.clicked.connect(self._dazu)
        weg.clicked.connect(self._weg)
        links = QVBoxLayout()
        links.setSpacing(7)
        links.addLayout(reihe(text("Zeit in", umbruch=False), (self.eh, 1)))
        links.addWidget(self.tab, 1)
        links.addLayout(reihe((plus, 1), (weg, 1)))
        h = QHBoxLayout()
        h.setSpacing(14)
        h.addLayout(links)
        h.addWidget(self.bild, 1)
        v.addLayout(h, 1)
        self.stufen = QCheckBox("Stufen statt Rampen")
        self.stufen.setChecked(self.k.stufen)
        self.stufen.toggled.connect(self._schalter)
        self.wdh = QCheckBox("wiederholen alle")
        self.wdh.setChecked(self.k.periode > 0)
        self.wdh.toggled.connect(self._schalter)
        self.per = QDoubleSpinBox()
        self.per.setRange(0.1, 1e6)
        self.per.setDecimals(1)
        self.per.valueChanged.connect(self._schalter)
        datei = QPushButton("Datei einlesen …")
        datei.setToolTip("CSV oder Textdatei mit zwei Spalten: Zeit und Wert. Die Zeiteinheit in der Kopfzeile wird beachtet, z. B. Zeit [min].")
        datei.clicked.connect(self._datei)
        zeile = [self.stufen, self.wdh, self.per, None, datei]
        if vorlagen:
            self.vor = QComboBox()
            self.vor.addItem("Vorlage einsetzen …")
            self.vor.addItems(ku.VORLAGEN)
            self.vor.activated.connect(self._vorlage)
            zeile.append(self.vor)
        v.addLayout(reihe(*zeile))
        b = QDialogButtonBox()
        ok = b.addButton("Übernehmen", QDialogButtonBox.ButtonRole.AcceptRole)
        ok.setObjectName("Primaer")
        b.addButton("Abbrechen", QDialogButtonBox.ButtonRole.RejectRole)
        b.accepted.connect(self.accept)
        b.rejected.connect(self.reject)
        v.addWidget(b)
        self.resize(900, 530)
        self._sperre = False
        self._zeigen()
        theme.dunkle_titelleiste(self)

    # ------------------------------------------------------------------
    def _zeigen(self):
        self._sperre = True
        f = ku.EINHEIT[self.einheit]
        self.tab.setHorizontalHeaderLabels([f"Zeit [{self.einheit}]", f"{self.yname} [{self.ye}]"])
        self.tab.setRowCount(len(self.k.zeit))
        for i, (a, b) in enumerate(zip(self.k.zeit, self.k.wert)):
            for s, w, n in ((0, a / f, 2), (1, b, 1)):
                q = QTableWidgetItem(z(w, n).replace(" ", "").replace("−", "-"))
                q.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                self.tab.setItem(i, s, q)
        self.stufen.setChecked(self.k.stufen)
        self.wdh.setChecked(self.k.periode > 0)
        self.per.setEnabled(self.k.periode > 0)
        self.per.setSuffix(f" {self.einheit}")
        self.per.setValue((self.k.periode or max(self.k.zeit[-1], 60)) / f)
        self.bild.k = self.k
        self.bild.auffrischen()
        self._sperre = False

    def _aus_bild(self):
        self._zeigen()

    def _aus_tabelle(self, _):
        if self._sperre:
            return
        f = ku.EINHEIT[self.einheit]
        try:
            zahl = lambda q: float(q.text().replace("−", "-").replace(" ", "").replace(",", "."))            # noqa: E731
            zt = [max(zahl(self.tab.item(i, 0)) * f, 0.0) for i in range(self.tab.rowCount())]
            wt = [zahl(self.tab.item(i, 1)) for i in range(self.tab.rowCount())]
        except (ValueError, AttributeError):
            self._zeigen()
            return
        self.k.zeit, self.k.wert = zt, wt
        self.k.ordnen()
        self._zeigen()

    def _einheit(self, _):
        self.einheit = self.eh.currentData()
        self._zeigen()

    def _dazu(self):
        self.k.zeit.append(self.k.zeit[-1] + max(self.k.zeit[-1] * 0.25, ku.EINHEIT[self.einheit] * 10))
        self.k.wert.append(self.k.wert[-1])
        self._zeigen()

    def _weg(self):
        zeilen = {i.row() for i in self.tab.selectedIndexes()} or {len(self.k.zeit) - 1}
        rest = [i for i in range(len(self.k.zeit)) if i not in zeilen]
        if rest:
            self.k.zeit, self.k.wert = [self.k.zeit[i] for i in rest], [self.k.wert[i] for i in rest]
            self._zeigen()

    def _schalter(self, *_):
        if self._sperre:
            return
        self.k.stufen = self.stufen.isChecked()
        self.k.periode = self.per.value() * ku.EINHEIT[self.einheit] if self.wdh.isChecked() else 0.0
        if self.k.periode:
            self.k.periode = max(self.k.periode, self.k.zeit[-1] * 1.0, 1.0)
        self._zeigen()

    def _vorlage(self, i):
        if i > 0:
            self.k = ku.vorlage(ku.VORLAGEN[i - 1], self.k.wert[0])
            ende = max(self.k.zeit[-1], self.k.periode)
            self.einheit = "h" if ende > 6 * 3600 else "min"
            self.eh.setCurrentIndex(self.eh.findData(self.einheit))
            self._zeigen()
        self.vor.setCurrentIndex(0)

    def _datei(self):
        ordner = str(self.einst.value("ordner", "")) if self.einst else ""
        p, _ = QFileDialog.getOpenFileName(self, "Verlauf einlesen", ordner, "Tabellen (*.csv *.txt *.tsv);;Alle Dateien (*)")
        if not p:
            return
        try:
            with open(p, "rb") as f:
                roh = f.read()
            try:
                inhalt = roh.decode("utf-8")
            except UnicodeDecodeError:
                inhalt = roh.decode("cp1252", "replace")
            k = ku.aus_text(inhalt, self.einheit)
        except (OSError, ku.KurvenFehler) as e:
            QMessageBox.warning(self, "Verlauf einlesen", str(e))
            return
        self.k = k
        self._zeigen()
