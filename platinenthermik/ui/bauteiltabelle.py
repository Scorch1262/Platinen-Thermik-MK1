"""Reiter „Bauteile“: alle Teile mit Leistung, Werkstoff, Anbindung und Temperaturen, direkt in der Tabelle änderbar."""
from __future__ import annotations

import re

import numpy as np
from PySide6.QtCore import QEvent, QItemSelectionModel, Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QHeaderView, QLineEdit, QMenu, QStyledItemDelegate, QTableWidget, QTableWidgetItem,
                               QVBoxLayout, QWidget)

from ..kern import werkstoffe as ws
from ..kern.modell import ARTEN
from ..kern.zahlen import z
from . import theme
from .bausteine import reihe, text

SPALTEN = ("Teil", "Leistung [W]", "Herkunft", "am Ende [°C]", "höchstens [°C]", "zulässig [°C]", "Reserve [K]", "Werkstoff", "Anbindung", "Thermovias")
NAME, LEISTUNG, HERKUNFT, ENDE, HOECHST, GRENZE, RESERVE, STOFF, ANBINDUNG, VIAS = range(10)
ROLLE = Qt.ItemDataRole.UserRole


def zahl(t: str):
    try:
        return float(t.replace("−", "-").replace(" ", "").replace(",", "."))
    except ValueError:
        return None


def natuerlich(t: str):
    """Sortierschlüssel, der C2 vor C10 einordnet."""
    return [(1, int(x), "") if x.isdigit() else (0, 0, x) for x in re.split(r"(\d+)", t.lower()) if x]


class Eintrag(QTableWidgetItem):
    """Sortiert Zahlen nach ihrem Wert."""

    def __lt__(self, anderer):
        a, b = self.data(ROLLE), anderer.data(ROLLE)
        if isinstance(a, float) and isinstance(b, float):
            return a < b
        return natuerlich(self.text()) < natuerlich(anderer.text())


class Auswahlfeld(QStyledItemDelegate):
    def __init__(self, liste):
        super().__init__()
        self.liste = liste                   # (Zeile) -> Einträge

    def createEditor(self, eltern, _, index):
        q = QComboBox(eltern)
        q.addItems(self.liste(index.row()))
        q.installEventFilter(self)
        q.activated.connect(lambda *_: (self.commitData.emit(q), self.closeEditor.emit(q)))
        return q

    def setEditorData(self, q, index):
        q.setCurrentText(index.data())
        q.showPopup()

    def setModelData(self, q, m, index):
        m.setData(index, q.currentText())

    def eventFilter(self, q, ev):
        if ev.type() == QEvent.Type.FocusOut:           # die aufgeklappte Liste nimmt dem Feld kurz den Fokus, das darf es nicht schließen
            return False
        return super().eventFilter(q, ev)


class Bauteiltabelle(QWidget):
    geaendert = Signal()
    gewaehlt = Signal(object)
    art = Signal(object, str)                # Teilenummern, neue Art

    def __init__(self):
        super().__init__()
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 8, 0, 0)
        v.setSpacing(7)
        self.suche = QLineEdit()
        self.suche.setPlaceholderText("Teil suchen …")
        self.suche.setClearButtonEnabled(True)
        self.suche.textChanged.connect(self._filtern)
        self.nur = QCheckBox("nur Wärmequellen")
        self.nur.toggled.connect(self._filtern)
        v.addLayout(reihe((self.suche, 1), self.nur))
        self.t = QTableWidget(0, len(SPALTEN))
        self.t.setHorizontalHeaderLabels(SPALTEN)
        self.t.verticalHeader().hide()
        self.t.verticalHeader().setDefaultSectionSize(29)
        self.t.setAlternatingRowColors(True)
        self.t.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.t.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.t.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.t.customContextMenuRequested.connect(self._menue)
        self.t.setEditTriggers(QAbstractItemView.EditTrigger.DoubleClicked | QAbstractItemView.EditTrigger.EditKeyPressed | QAbstractItemView.EditTrigger.AnyKeyPressed)
        h = self.t.horizontalHeader()
        h.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        h.setSortIndicatorShown(True)
        h.setSortIndicator(NAME, Qt.SortOrder.AscendingOrder)
        for s, b in ((NAME, 112), (LEISTUNG, 104), (HERKUNFT, 88), (ENDE, 104), (HOECHST, 112), (GRENZE, 106), (RESERVE, 96), (STOFF, 160), (ANBINDUNG, 176), (VIAS, 100)):
            self.t.setColumnWidth(s, b)
        self._stoffe = Auswahlfeld(self._stoffliste)
        self._anb = Auswahlfeld(lambda r: list(ws.ANBINDUNG))
        self.t.setItemDelegateForColumn(STOFF, self._stoffe)
        self.t.setItemDelegateForColumn(ANBINDUNG, self._anb)
        v.addWidget(self.t, 1)
        v.addWidget(text("Doppelklick ändert Leistung, Werkstoff, Anbindung, Thermovias und zulässige Temperatur. Der Werkstoff eines Bauteils steht für das ganze "
                         "Gehäuse samt Innenleben. Rechtsklick markiert ein oder mehrere Teile als Kühlkörper oder Gehäuse."))
        self.p = self.e = None
        self._sperre = False
        self.t.itemChanged.connect(self._zelle)
        self.t.itemSelectionChanged.connect(self._auswahl)

    def _menue(self, ort):
        nr = [self.t.item(i.row(), NAME).data(ROLLE + 1) for i in self.t.selectionModel().selectedRows(NAME) if not self.t.isRowHidden(i.row())]
        if m := self.menue_bauen(nr):
            m.exec(self.t.viewport().mapToGlobal(ort))

    def menue_bauen(self, nr):
        """Kontextmenü für die gewählten Teile oder None, wenn sich ihre Art nicht ändern lässt."""
        if self.p is None or self.p.platine is None:
            return None
        frei = {t.nr for t in self.p.platine.teile if t.art == "bauteil"}
        fest = {t.nr for e in self.p.anbau if e.aus_platine for t in e.teile} | {t.nr for t in self.p.platine.bretter[1:]}
        nr = [n for n in nr if n in frei or n in fest]
        if not nr:
            return None
        m, zusammen = QMenu(self), f" ({len(nr)} Teile zusammen)" if len(nr) > 1 else ""
        m.addAction("Als Kühlkörper markieren" + zusammen, lambda: self.art.emit(nr, "kuehlkoerper"))
        m.addAction("Als Gehäuse markieren" + zusammen, lambda: self.art.emit(nr, "gehaeuse"))
        if not any(t.nr in nr for t in self.p.platine.bretter):
            m.addAction("Als weitere Platine markieren" + zusammen, lambda: self.art.emit(nr, "platine"))
        if any(n in fest for n in nr):
            m.addAction("Wieder Bauteil", lambda: self.art.emit(nr, "bauteil"))
        return m

    def _teil(self, zeile):
        nr = self.t.item(zeile, NAME).data(ROLLE + 1)
        return next((t for t in self.p.teile if t.nr == nr), None)

    def _stoffliste(self, zeile):
        t = self._teil(zeile)
        g = (ws.BAUTEILE, ws.METALLE, ws.KUNSTSTOFFE, ws.SONSTIGE) if t.art == "bauteil" else (ws.METALLE, ws.KUNSTSTOFFE, ws.SONSTIGE)
        return [*self.p.eigene, *(k for q in g for k in q)]

    def setze(self, projekt, erg):
        self.p, self.e = projekt, erg
        self._sperre = True
        self.t.setSortingEnabled(False)
        teile = [(i, t) for i, t in enumerate(projekt.teile) if t.art != "kupfer"]
        self.t.setRowCount(len(teile))
        rechts = Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        for r, (i, t) in enumerate(teile):
            ende = float(erg.hoechst_ende[i]) if erg is not None and i < len(erg.hoechst_ende) else np.nan
            hoch = float(np.nanmax([ende, *erg.hoechst[i]])) if np.isfinite(ende) else np.nan
            res = t.grenze - hoch if t.grenze else np.nan
            stoff = (t.aufbau or projekt.aufbau).traeger if t.art == "platine" else t.werkstoff
            werte = (t.name, float(t.leistung), {"bild": "Wärmebild", "hand": "eingetragen"}.get(t.quelle, "") if t.leistung else "", ende, hoch, float(t.grenze), res,
                     stoff, t.anbindung if t.art == "bauteil" else "–", float(t.vias) if t.art == "bauteil" else np.nan)
            for s, w in enumerate(werte):
                q = Eintrag()
                aendern = s in (LEISTUNG, GRENZE) or s == STOFF and t.art != "platine" or s in (ANBINDUNG, VIAS) and t.art == "bauteil"
                q.setFlags(Qt.ItemFlag.ItemIsSelectable | Qt.ItemFlag.ItemIsEnabled | (Qt.ItemFlag.ItemIsEditable if aendern else Qt.ItemFlag.NoItemFlags))
                if isinstance(w, float):
                    st = {LEISTUNG: 3, VIAS: 0, GRENZE: 0, RESERVE: 0}.get(s, 1)
                    q.setText("" if s == LEISTUNG and w == 0 else z(w, st))
                    q.setData(ROLLE, w if np.isfinite(w) else -1e9)
                    q.setTextAlignment(rechts)
                else:
                    q.setText(w)
                if s == NAME:
                    q.setData(ROLLE + 1, t.nr)
                    q.setToolTip(f"{ARTEN[t.art]}{': ' + t.typ if t.typ else ''}")
                if s == LEISTUNG and t.leistung > 0:
                    q.setForeground(QColor(theme.AMBER))
                if s == RESERVE and np.isfinite(res):
                    q.setText(("✕ " if res < 0 else "! " if res < 10 else "✓ ") + z(res, 0))
                    q.setForeground(QColor(theme.ROT if res < 0 else theme.AMBER if res < 10 else theme.GRUEN))
                if not aendern and s not in (NAME, RESERVE, ENDE, HOECHST):
                    q.setForeground(QColor(theme.TEXT_GEDAEMPFT))
                self.t.setItem(r, s, q)
        self.t.setSortingEnabled(True)
        self._filtern()
        self._sperre = False

    def _filtern(self, *_):
        s = self.suche.text().strip().lower()
        for r in range(self.t.rowCount()):
            n = self.t.item(r, NAME)
            ok = s in n.text().lower() or s in n.toolTip().lower()
            if self.nur.isChecked():
                ok &= bool(self.t.item(r, LEISTUNG).text())
            self.t.setRowHidden(r, not ok)

    def _zelle(self, q):
        if self._sperre:
            return
        t = self._teil(q.row())
        s, w = q.column(), zahl(q.text())
        if s == LEISTUNG:
            if q.text().strip() == "":
                w = 0.0
            if w is not None and w >= 0:
                t.leistung, t.quelle = w, "hand"
        elif s == GRENZE and w is not None:
            t.grenze = w
        elif s == VIAS and w is not None:
            t.vias = int(np.clip(w, 0, 500))
        elif s == STOFF and (q.text() in ws.FEST or q.text() in self.p.eigene):
            t.werkstoff = q.text()
            if t.art == "gehaeuse":
                t.grenze = ws.grenze_gehaeuse(t.werkstoff)
        elif s == ANBINDUNG and q.text() in ws.ANBINDUNG:
            t.anbindung = q.text()
        self.setze(self.p, self.e)
        self.markiere(t.nr)
        self.geaendert.emit()

    def _auswahl(self):
        if self._sperre:
            return
        r = self.t.currentRow()
        if len(self.t.selectionModel().selectedRows(NAME)) > 1:          # Mehrfachauswahl für das Kontextmenü nicht anfassen
            return
        if r >= 0 and self.t.selectedItems():
            self.gewaehlt.emit(self.t.item(r, NAME).data(ROLLE + 1))

    def markiere(self, nr):
        self._sperre = True
        self.t.clearSelection()
        for r in range(self.t.rowCount()):
            if self.t.item(r, NAME) and self.t.item(r, NAME).data(ROLLE + 1) == nr:
                self.t.setCurrentCell(r, max(self.t.currentColumn(), 0), QItemSelectionModel.SelectionFlag.ClearAndSelect | QItemSelectionModel.SelectionFlag.Rows)
                self.t.scrollToItem(self.t.item(r, NAME))
        self._sperre = False
