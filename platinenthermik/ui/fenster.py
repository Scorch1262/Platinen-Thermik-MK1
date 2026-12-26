"""Hauptfenster."""
from __future__ import annotations

import os
import re
import traceback
from dataclasses import replace

import numpy as np
from PySide6.QtCore import QSettings, QSize, Qt, QThread, QTimer, QUrl, Signal
from PySide6.QtGui import QCursor, QDesktopServices, QIcon, QKeySequence, QShortcut
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFileDialog, QFrame, QGridLayout, QHBoxLayout,
                               QHeaderView, QLabel, QLineEdit, QListWidget, QListWidgetItem, QMainWindow, QMenu, QMessageBox, QProgressBar, QProgressDialog,
                               QPushButton, QScrollArea, QSlider, QSpinBox, QSplitter, QTableWidget, QTableWidgetItem, QTabWidget, QToolButton, QVBoxLayout, QWidget)

from .. import APP_NAME, __version__
from ..kern import ausrichten, gitter, kurve, modell, projekt, quellen, rechnung, step_lader, umgebung, waerme, waermebild
from ..kern import werkstoffe as ws
from ..kern.projekt import Fuehler, Projekt
from ..kern.zahlen import dauer, grad, watt, z
from . import bildansicht, theme, video
from .ansicht3d import ABWEICHUNG, FLUSS, MESSUNG, MODELL, NACHRECHNUNG, TEMP, Ansicht3D, Messbild, vorbereiten
from .bauteiltabelle import Bauteiltabelle
from .bausteine import Ablage, Farblegende, Kachel, Karte, Umbruchleiste, Zeile, reihe, text
from .bildansicht import Bildansicht
from .diagramm import Balken, Zeitdiagramm
from .kurveneditor import Kurveneditor

FAERBUNG = (("Modell in CAD-Farben", MODELL), ("Temperatur", TEMP), ("Wärmestromdichte", FLUSS), ("Wärmebild auf Platine", MESSUNG),
            ("Wärmebild nachgerechnet", NACHRECHNUNG), ("Abweichung zum Bild", ABWEICHUNG))
EINHEITEN = (("Sekunden", 1.0), ("Minuten", 60.0), ("Stunden", 3600.0))


ORIGINAL_BIS = 30_000_000                    # Größe, bis zu der die STEP-Datei selbst mit ins Projekt kommt


def _ersatzhinweis(roh) -> str:
    n = roh.ersetzt
    return "" if not n else f". {n} Körper waren nicht lesbar und {'ist' if n == 1 else 'sind'} als Quader übernommen".replace("1 Körper waren", "1 Körper war")


def fehlertext(e: BaseException) -> str:
    """Meldung für einen Fehler, mit dem niemand gerechnet hat. Die Stelle im Programm hilft beim Beheben."""
    if isinstance(e, (step_lader.LadeFehler, modell.ModellFehler, waermebild.BildFehler, projekt.ProjektFehler, kurve.KurvenFehler)):
        return str(e)
    if isinstance(e, MemoryError):
        return "Der Arbeitsspeicher reicht für diese Genauigkeit nicht aus. Bitte eine gröbere Stufe wählen."
    if isinstance(e, ValueError) and str(e).endswith("."):
        return str(e)
    stellen = [s for s in traceback.extract_tb(e.__traceback__) if "platinenthermik" in s.filename.replace("\\", "/").lower()]
    ort = f"\n\nStelle: {os.path.basename(stellen[-1].filename)}, Zeile {stellen[-1].lineno} ({stellen[-1].name}), Version {__version__}" if stellen else ""
    return f"Das Programm ist auf einen unerwarteten Fehler gestoßen:\n{type(e).__name__}: {e}{ort}"


class Arbeit(QThread):
    """Führt eine Aufgabe im Hintergrund aus: aufgabe(self) -> Ergebnis."""
    fortschritt = Signal(float, str)
    fertig = Signal(object)
    fehler = Signal(str)
    vorlauf = None                           # Arbeit, die beim Programmstart die Rechenfunktionen übersetzt

    def __init__(self, aufgabe, parent=None, kern=True):
        super().__init__(parent)
        self.aufgabe, self.kern = aufgabe, kern      # kern: braucht die parallelen Rechenfunktionen
        self.gestoppt = False

    def melde(self, a, t):
        self.fortschritt.emit(float(a), t)

    def abbruch(self) -> bool:
        return self.gestoppt

    def run(self):
        try:
            if self.kern and Arbeit.vorlauf is not None and Arbeit.vorlauf is not self:      # erst fertig übersetzen, nie zwei parallele Rechnungen zugleich
                if Arbeit.vorlauf.isRunning():
                    self.melde(0.0, "Rechenkern wird vorbereitet, das dauert nur beim ersten Start")
                Arbeit.vorlauf.wait()
            self.fertig.emit(self.aufgabe(self))
        except waerme.Abbruch:
            self.fehler.emit("")
        except BaseException as e:  # noqa: BLE001
            if not self.gestoppt:
                traceback.print_exc()
            self.fehler.emit("" if self.gestoppt else fehlertext(e))


class Regler(QDoubleSpinBox):
    """Zahlenfeld, das beim Scrollen der Seite nicht aus Versehen verstellt wird."""

    def __init__(self, a, b, wert, stellen=1, einheit="", leer=""):
        super().__init__()
        self.setRange(a, b)
        self.setDecimals(stellen)
        self.setSuffix(f" {einheit}" if einheit else "")
        if leer:
            self.setSpecialValueText(leer)
        self.setValue(wert)
        self.setKeyboardTracking(False)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMinimumWidth(54)             # sonst richtet sich die Breite nach dem größten möglichen Wert

    def wheelEvent(self, ev):
        ev.ignore() if not self.hasFocus() else super().wheelEvent(ev)

    def textFromValue(self, v):
        t = super().textFromValue(v)
        return t.rstrip("0").rstrip(",") if "," in t else t


class Auswahl(QComboBox):
    def __init__(self, eintraege=(), tipps=None):
        super().__init__()
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMinimumContentsLength(5)
        self.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        for e in eintraege:
            n, w = e if isinstance(e, tuple) else (e, e)
            self.addItem(n, w)
        for i, t in enumerate(tipps or ()):
            self.setItemData(i, t, Qt.ItemDataRole.ToolTipRole)

    def wheelEvent(self, ev):
        ev.ignore()

    def waehle(self, w):
        i = self.findData(w)
        if i >= 0:
            self.setCurrentIndex(i)


class Hauptfenster(QMainWindow):
    def __init__(self, symbol="", beispiele=""):
        super().__init__()
        self.beispiele = beispiele
        self.einst = QSettings(APP_NAME, APP_NAME)
        self.p = Projekt()
        self.p.genauigkeit = str(self.einst.value("genauigkeit", "mittel"))
        self.erg = self.abgleich = self.arbeit = None
        self.pfad, self.geaendert, self.veraltet = "", False, False
        self.wahl = None                     # Teil.nr der Auswahl
        self.setzen = False                  # nächster Klick setzt einen Messpunkt
        self.platzieren = None               # Einfuhr, die der nächste Klick aufsetzt
        self._sperre = 0
        self.setAcceptDrops(True)
        if symbol and os.path.isfile(symbol):
            self.setWindowIcon(QIcon(symbol))
        haupt = QWidget()
        haupt.setObjectName("Hauptflaeche")
        v = QVBoxLayout(haupt)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)
        v.addWidget(self._kopf())
        teiler = QSplitter(Qt.Orientation.Horizontal)
        teiler.setChildrenCollapsible(False)
        teiler.addWidget(self._links())
        teiler.addWidget(self._mitte())
        teiler.addWidget(self._rechts())
        teiler.setStretchFactor(1, 1)
        teiler.setSizes([362, 816, 350])
        rahmen = QWidget()
        r = QVBoxLayout(rahmen)
        r.setContentsMargins(8, 8, 8, 6)
        r.addWidget(teiler)
        v.addWidget(rahmen, 1)
        self.setCentralWidget(haupt)
        self.status = QLabel("Bereit")
        self.statusBar().addWidget(self.status, 1)
        self.setMinimumSize(1120, 680)
        self.resize(1560, 920)
        if (g := self.einst.value("fenster")) is not None:
            self.restoreGeometry(g)
        self._alles_zeigen()

    # =================================================================== Aufbau
    def _kopf(self):
        k = QFrame()
        k.setObjectName("Kopf")
        h = QHBoxLayout(k)
        h.setContentsMargins(16, 7, 14, 7)
        h.setSpacing(9)
        for t, s in (("●", "Punkt"), (APP_NAME, "Titel"), (f"v{__version__}  ·  Thermische Simulation von Platinen", "Untertitel")):
            q = QLabel(t)
            q.setObjectName(s)
            h.addWidget(q)
        h.addStretch(1)
        self.chip_datei, self.chip = QLabel("Keine Platine"), QLabel("Bereit")
        for q in (self.chip_datei, self.chip):
            q.setObjectName("Chip")
            h.addWidget(q)
        m = QToolButton()
        m.setText("Projekt ▾")
        m.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        me = QMenu(m)
        me.addAction("Neu", self.neu, "Ctrl+N")
        me.addAction("Öffnen …", self.projekt_waehlen, "Ctrl+O")
        me.addAction("Speichern", self.speichern, "Ctrl+S")
        me.addAction("Speichern unter …", lambda: self.speichern(True), "Ctrl+Shift+S")
        me.addSeparator()
        me.addAction("Eigener Werkstoff …", self.werkstoff_anlegen)
        m.setMenu(me)
        for a in me.actions():
            self.addAction(a)
        h.addWidget(m)
        return k

    def _rollbar(self, breite):
        s = QScrollArea()
        s.setWidgetResizable(True)
        s.setMinimumWidth(breite)
        s.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(0, 0, 6, 0)
        v.setSpacing(9)
        s.setWidget(w)
        return s, v

    @staticmethod
    def _feld(g, z_, name, w, w2=None):
        q = text(name, umbruch=False)
        g.addWidget(q, z_, 0)
        if w2 is None:
            g.addWidget(w, z_, 1, 1, 2)
        else:
            g.addWidget(w, z_, 1)
            g.addWidget(w2, z_, 2)
        return q

    @staticmethod
    def _raster():
        g = QGridLayout()
        g.setContentsMargins(0, 0, 0, 0)
        g.setHorizontalSpacing(8)
        g.setVerticalSpacing(6)
        g.setColumnStretch(1, 1)
        return g

    def _links(self):
        s, v = self._rollbar(352)
        self.rolle_links = s
        # ---------------------------------------------------------- 1 Platine
        k = Karte("1 · Platine")
        self.ab_platine = Ablage("STEP-Datei der Platine hierher ziehen")
        self.ab_platine.geklickt.connect(lambda: self.step_waehlen("platine"))
        k.dazu(self.ab_platine)
        self.lauf_oben = QVBoxLayout()                       # hier steht der Fortschritt beim Laden, beim Rechnen steht er unter „Simulation“
        k.dazu(self.lauf_oben)
        b = QPushButton("Beispiel laden ▾")
        m = QMenu(b)
        m.addAction("Motorregler mit Wärmebild", lambda: self.beispiel(False))
        m.addAction("Motorregler mit Kühlkörper und Gehäuse", lambda: self.beispiel(True))
        b.setMenu(m)
        k.dazu(b)
        self.masse = k.dazu(text("", "Klein"))
        g = self._raster()
        self.brett_wahl = Auswahl()
        self.brett_wahl.setToolTip("Material und Kupfer lassen sich für jede Platine der Datei einzeln einstellen")
        self.brett_wahl.activated.connect(self._brett_gewaehlt)
        self.brett_name = self._feld(g, 2, "Gilt für", self.brett_wahl)
        self.brett_nr = 0
        self.traeger = Auswahl(ws.PLATINEN)
        self._feld(g, 0, "Material", self.traeger)
        self.kupfer = Auswahl([(f"{q} µm", float(q)) for q in ws.KUPFER_UM])
        self.lagen = Auswahl([("1 Lage", 1)] + [(f"{q} Lagen", q) for q in ws.LAGEN[1:]])
        self._feld(g, 1, "Kupfer", self.kupfer, self.lagen)
        k.dazu(g)
        v.addWidget(k)
        k = Karte("Kupfer im Einzelnen", True, False)
        k.dazu(text("Anteil der Fläche, der mit Kupfer bedeckt ist. Enthält die STEP-Datei Leiterbahnen, nimmt das Programm außen deren Verlauf."))
        g = self._raster()
        self.dk_o, self.dk_u, self.dk_i = (Regler(0, 100, 50, 0, "%") for _ in range(3))
        self.cu_i = Auswahl([(f"{q} µm", float(q)) for q in ws.KUPFER_UM])
        self.vias = Regler(0, 100, 4, 1, "je cm²")
        for i, (n, w) in enumerate((("Oberseite", self.dk_o), ("Unterseite", self.dk_u), ("Innenlagen", self.dk_i), ("Innenlagen Dicke", self.cu_i),
                                    ("Vias (0,3 mm)", self.vias))):
            self._feld(g, i, n, w)
        k.dazu(g)
        v.addWidget(k)
        for w in (self.traeger, self.kupfer, self.lagen, self.cu_i):
            w.activated.connect(self._aufbau_geaendert)
        for w in (self.dk_o, self.dk_u, self.dk_i, self.vias):
            w.valueChanged.connect(self._aufbau_geaendert)

        # ---------------------------------------------------------- 2 Wärmebild
        k = Karte("2 · Wärmebild")
        self.ab_bild = Ablage("Wärmebild (JPEG) hierher ziehen", "mit Messpunkten aus Wärmebild-Studio MK1")
        self.ab_bild.geklickt.connect(self.bild_waehlen)
        k.dazu(self.ab_bild)
        self.farb_kasten = QWidget()
        g = self._raster()
        self.farb_kasten.setLayout(g)
        self.f_palette = Auswahl([*[(n, n) for n in __import__("platinenthermik.kern.paletten", fromlist=["x"]).PALETTE_NAMES], ("aus dem Farbbalken", "")])
        self.f_min, self.f_max = Regler(-40, 1500, 20, 1, "°C"), Regler(-40, 1500, 80, 1, "°C")
        self._feld(g, 0, "Farbskala", self.f_palette)
        self._feld(g, 1, "von / bis", self.f_min, self.f_max)
        self.f_hinweis = text("Das Bild enthält keine Temperaturdaten. Die Grenzwerte bitte vom Farbbalken im Bild ablesen und eintragen.", "Hinweis")
        g.addWidget(self.f_hinweis, 2, 0, 1, 3)
        self.f_palette.activated.connect(self._farbbild)
        self.f_min.valueChanged.connect(self._farbbild)
        self.f_max.valueChanged.connect(self._farbbild)
        k.dazu(self.farb_kasten)
        self.bild_kasten = QWidget()
        g = self._raster()
        self.bild_kasten.setLayout(g)
        self.m_temp = Regler(-40, 150, 23, 1, "°C")
        self.m_temp.setToolTip("Lufttemperatur, während das Wärmebild aufgenommen wurde")
        self.m_lage = Auswahl([(n, w) for w, (n, _) in umgebung.LAGEN.items()])
        self.m_auflage = Auswahl([("frei in der Luft", "frei"), ("liegt auf Holz oder Kunststoff", "tisch"), ("liegt auf Metall", "metall")])
        self.m_seite = Auswahl([("Oberseite (Bestückung)", 1), ("Unterseite (Rückseite)", -1)])
        self.m_seite.setToolTip("Welche Seite der 3D-Ansicht die Kamera gesehen hat. Beim Laden erkennt das Programm sie an den Messpunkten und den warmen Bauteilen.")
        self.m_rahmen = Auswahl([("alle Platinen", -1)])
        self.m_rahmen.setToolTip("Zeigt das Foto nur eine der Platinen, den Rahmen auf diese beschränken")
        self.m_gesamt = Regler(0, 100000, 0, 2, "W", "unbekannt")
        self.m_gesamt.setToolTip("Freiwillig: aufgenommene minus abgegebene Leistung der Platine. Damit gleicht das Programm auch den Wärmeübergang an die Luft ab.")
        for i, (n, w) in enumerate((("Luft bei Aufnahme", self.m_temp), ("Lage", self.m_lage), ("Auflage", self.m_auflage), ("Bild zeigt", self.m_seite),
                                    ("Verlust gesamt", self.m_gesamt))):
            self._feld(g, i, n, w)
        self.m_rahmen_name = self._feld(g, 5, "Rahmen um", self.m_rahmen)
        self.m_rahmen.activated.connect(self._rahmen_gewaehlt)
        self.m_kk = QCheckBox("Kühlkörper war montiert")
        g.addWidget(self.m_kk, 6, 0, 1, 3)
        k.dazu(self.bild_kasten)
        self.b_ermitteln = QPushButton("Leistungen aus dem Bild berechnen")
        self.b_ermitteln.setObjectName("Primaer")
        self.b_ermitteln.clicked.connect(self.leistungen_ermitteln)
        k.dazu(self.b_ermitteln)
        self.bild_text = k.dazu(text("", "Klein"))
        for w in (self.m_lage, self.m_auflage):
            w.activated.connect(self._messung_geaendert)
        for w in (self.m_temp, self.m_gesamt):
            w.valueChanged.connect(self._messung_geaendert)
        self.m_seite.activated.connect(self._seite)
        self.m_kk.toggled.connect(self._messung_geaendert)
        v.addWidget(k)

        # ---------------------------------------------------------- 3 Kühlkörper und Gehäuse
        k = Karte("3 · Kühlkörper und Gehäuse")
        a, b = QPushButton("+ Kühlkörper"), QPushButton("+ Gehäuse")
        a.clicked.connect(lambda: self.step_waehlen("kuehlkoerper"))
        b.clicked.connect(lambda: self.step_waehlen("gehaeuse"))
        k.dazu(reihe((a, 1), (b, 1)))
        self.b_markieren = QPushButton("Kühlkörper in der Platine markieren")
        self.b_markieren.setCheckable(True)
        self.b_markieren.setToolTip("Für Kühlkörper, die schon in der STEP-Datei der Platine stecken: Knopf drücken und sie danach in der 3D-Ansicht anklicken")
        self.b_markieren.toggled.connect(self._markiermodus)
        QShortcut(QKeySequence(Qt.Key.Key_Escape), self, lambda: self.b_markieren.setChecked(False))
        k.dazu(self.b_markieren)
        self.anbau_liste = QListWidget()
        self.anbau_liste.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.anbau_liste.setTextElideMode(Qt.TextElideMode.ElideRight)
        self.anbau_liste.currentRowChanged.connect(self._anbau_gewaehlt)
        k.dazu(self.anbau_liste)
        self.anbau_kasten = QWidget()
        g = self._raster()
        self.anbau_kasten.setLayout(g)
        self.a_stoff = Auswahl()
        self._feld(g, 0, "Material", self.a_stoff)
        self.a_kontakt = Auswahl(ws.KONTAKT)
        self.a_kontakt_name = self._feld(g, 1, "Übergang", self.a_kontakt)
        self.a_auf = QPushButton("Aufsetzen auf ▾")
        self.a_auf.clicked.connect(self._gehaeuse_mittig)          # beim Kühlkörper öffnet der Knopf stattdessen sein Menü
        self.a_klick = QPushButton("Anklicken")
        self.a_klick.setCheckable(True)
        self.a_klick.setToolTip("Danach in der 3D-Ansicht auf die Fläche klicken, auf der die Kontaktseite liegen soll")
        self.a_klick.toggled.connect(self._platzieren)
        g.addLayout(reihe((self.a_auf, 1), (self.a_klick, 1)), 2, 0, 1, 3)
        self.a_ort = [Regler(-2000, 2000, 0, 2, "") for _ in range(3)]
        for q, n in zip(self.a_ort, "XYZ"):
            q.setPrefix(f"{n} ")
            q.setSingleStep(0.5)
            q.valueChanged.connect(self._anbau_verschoben)
        g.addLayout(reihe(*((q, 1) for q in self.a_ort), abstand=5), 3, 0, 1, 3)
        d = []
        for i, n in enumerate("XYZ"):
            q = QPushButton(f"↻ {n}")
            q.setToolTip(f"Eine Vierteldrehung um die {n}-Achse")
            q.clicked.connect(lambda _=False, i=i: self._anbau_drehen(i, 90))
            d.append((q, 1))
        g.addLayout(reihe(*d, abstand=5), 4, 0, 1, 3)
        self.a_winkel = Regler(-180, 180, 0, 1, "°")
        self.a_winkel.setToolTip("Drehung um die Senkrechte zur Platine")
        self.a_winkel.valueChanged.connect(self._anbau_winkel)
        self.a_weg = QPushButton("Entfernen")
        self.a_weg.setObjectName("Gefahr")
        self.a_weg.clicked.connect(self._anbau_weg)
        g.addLayout(reihe(text("Drehung", umbruch=False), (self.a_winkel, 1), self.a_weg), 5, 0, 1, 3)
        self.a_aktiv = QCheckBox("mitrechnen")
        self.a_aktiv.setToolTip("Ausschalten, um zu sehen, wie warm die Platine ohne dieses Teil wird")
        self.a_aktiv.toggled.connect(self._anbau_aktiv)
        g.addWidget(self.a_aktiv, 6, 0, 1, 3)
        k.dazu(self.anbau_kasten)
        self.innen = Auswahl([("Luft", "luft"), ("Vergussmasse (Epoxid)", "Vergussmasse (Epoxid)"),
                              ("Vergussmasse wärmeleitend", "Vergussmasse wärmeleitend (2 W/mK)"), ("Schaumstoff", "Schaumstoff"), ("Vakuum", "vakuum")])
        self.innen_kasten = QWidget()
        g = self._raster()
        self.innen_kasten.setLayout(g)
        self._feld(g, 0, "Im Gehäuse", self.innen)
        self.innen.activated.connect(self._umgebung_geaendert)
        k.dazu(self.innen_kasten)
        self.a_stoff.activated.connect(self._anbau_stoff)
        self.a_kontakt.activated.connect(self._anbau_stoff)
        v.addWidget(k)

        # ---------------------------------------------------------- 4 Verbauort
        k = Karte("4 · Verbauort und Umgebung")
        g = self._raster()
        self.u_temp = Regler(-100, 300, 25, 1, "°C")
        self.u_kurve = QPushButton("Verlauf …")
        self._feld(g, 0, "Temperatur", self.u_temp, self.u_kurve)
        self.u_ort = Auswahl([(n, w) for w, (n, _) in umgebung.ORTE.items()], [t for _, t in umgebung.ORTE.values()])
        self._feld(g, 1, "Verbauort", self.u_ort)
        self.u_tempo = Regler(0.1, 30, 1, 2, "m/s")
        self.u_richt = Auswahl([(n, w) for w, (n, _) in umgebung.RICHTUNGEN.items()])
        self.u_dick, self.u_k = Regler(0.5, 1000, 20, 1, "mm"), Regler(0.005, 5, 0.035, 3, "W/mK")
        self.z_wind = [self._feld(g, 2, "Luftstrom", self.u_tempo), self.u_tempo, self._feld(g, 3, "Richtung", self.u_richt), self.u_richt]
        self.z_daemm = [self._feld(g, 4, "Dämmung", self.u_dick, self.u_k), self.u_dick, self.u_k]
        self.u_lage = Auswahl([(n, w) for w, (n, _) in umgebung.LAGEN.items()])
        self._feld(g, 5, "Einbaulage", self.u_lage)
        self.u_auflage = Auswahl([(n, w) for w, (n, _) in umgebung.AUFLAGEN.items()])
        self._feld(g, 6, "Unterseite", self.u_auflage)
        self.u_platte = Regler(-100, 300, 25, 1, "°C")
        self.z_platte = [self._feld(g, 7, "Kühlplatte", self.u_platte), self.u_platte]
        k.dazu(g)
        self.u_text = k.dazu(text(""))
        self.u_kurve.clicked.connect(self._temperaturkurve)
        self.u_temp.valueChanged.connect(self._umgebung_temp)
        for w in (self.u_ort, self.u_richt, self.u_lage, self.u_auflage):
            w.activated.connect(self._umgebung_geaendert)
        for w in (self.u_tempo, self.u_dick, self.u_k, self.u_platte):
            w.valueChanged.connect(self._umgebung_geaendert)
        v.addWidget(k)

        # ---------------------------------------------------------- 5 Simulation
        k = Karte("5 · Simulation")
        g = self._raster()
        self.s_dauer = Regler(0, 100000, 0, 1, "", "automatisch")
        self.s_einheit = Auswahl(EINHEITEN)
        self.s_einheit.setCurrentIndex(1)
        self._feld(g, 0, "Dauer", self.s_dauer, self.s_einheit)
        self.s_start = Auswahl([("kalt (Umgebungstemperatur)", False), ("betriebswarm", True)])
        self._feld(g, 1, "Beginn", self.s_start)
        self.s_last = QPushButton("dauernd 100 %")
        self.s_last.setToolTip("Verlustleistung über die Zeit, z. B. für Schaltbetrieb oder Lastspitzen")
        self.s_last.clicked.connect(self._lastkurve)
        self._feld(g, 2, "Leistung", self.s_last)
        self.s_genau = Auswahl([("Schnell", "schnell"), ("Mittel", "mittel"), ("Fein", "fein")])
        self._feld(g, 3, "Genauigkeit", self.s_genau)
        self.s_luft = QCheckBox("Luftströmung mitrechnen")
        g.addWidget(self.s_luft, 4, 0, 1, 3)
        k.dazu(g)
        self.b_start = QPushButton("Simulation starten")
        self.b_start.setObjectName("Primaer")
        self.b_start.clicked.connect(self.simulieren)
        k.dazu(self.b_start)
        self.balken = QProgressBar()
        self.balken.setRange(0, 1000)
        self.balken_text = text("", umbruch=True)
        self.b_stopp = QPushButton("Abbrechen")
        self.b_stopp.clicked.connect(self._abbrechen)
        self.lauf_kasten = QWidget()
        q = QVBoxLayout(self.lauf_kasten)
        q.setContentsMargins(0, 0, 0, 0)
        q.setSpacing(6)
        for w in (self.balken, self.balken_text, self.b_stopp):
            q.addWidget(w)
        self.lauf_kasten.hide()
        self.lauf_unten = QVBoxLayout()
        self.lauf_unten.addWidget(self.lauf_kasten)
        k.dazu(self.lauf_unten)
        self.s_dauer.valueChanged.connect(self._ablauf_geaendert)
        for w in (self.s_einheit, self.s_start, self.s_genau):
            w.activated.connect(self._ablauf_geaendert)
        self.s_luft.toggled.connect(self._ablauf_geaendert)
        v.addWidget(k)
        v.addStretch(1)
        return s

    def _mitte(self):
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(4, 0, 4, 0)
        v.setSpacing(6)
        self.reiter = QTabWidget()
        self.reiter.tabBar().setDrawBase(False)
        ecke = QWidget()
        h = QHBoxLayout(ecke)
        h.setContentsMargins(0, 0, 0, 3)
        self.b_bild, self.b_video = QPushButton("Bild …"), QPushButton("Video …")
        self.b_bild.clicked.connect(self._bild_sichern)
        self.b_video.clicked.connect(self._video)
        h.addWidget(self.b_bild)
        h.addWidget(self.b_video)
        self.reiter.setCornerWidget(ecke)
        v.addWidget(self.reiter)

        # -------- 3D
        d = QWidget()
        q = QVBoxLayout(d)
        q.setContentsMargins(0, 6, 0, 0)
        q.setSpacing(6)
        self.farbe = Auswahl()
        self.farbe.setFixedWidth(188)
        self.farbe.activated.connect(self._faerbung)
        self.k_luft, self.k_fluss, self.k_schnitt = (QToolButton() for _ in range(3))
        for k, t, was, tip in ((self.k_luft, "Luftströmung", "luft", "Teilchen zeigen die Bewegung der Luft, ihre Farbe die Lufttemperatur"),
                               (self.k_fluss, "Wärmefluss", "fluss", "Teilchen wandern mit der Wärme von den Quellen durch Platine und Kühlkörper"),
                               (self.k_schnitt, "Schnitt", "schnitt", "Schneidet das Modell auf und zeigt die Temperatur innen und in der Luft")):
            k.setText(t)
            k.setCheckable(True)
            k.setToolTip(tip)
            k.toggled.connect(lambda an, was=was: self._schalter(was, an))
        self.k_setzen = QToolButton()
        self.k_setzen.setText("+ Messpunkt")
        self.k_setzen.setCheckable(True)
        self.k_setzen.setToolTip("Danach auf eine Oberfläche klicken. Bei eingeschaltetem Schnitt auch im Inneren und in der Luft.")
        self.k_setzen.toggled.connect(self._setzen)
        blick = QToolButton()
        blick.setText("Blick ▾")
        blick.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        m = QMenu(blick)
        for n, w_ in (("Schräg", "iso"), ("Schräg von unten", "iso_unten"), ("Von oben", "oben"), ("Von unten", "unten"), ("Von vorn", "vorn"), ("Von hinten", "hinten"), ("Von links", "links"),
                      ("Von rechts", "rechts")):
            m.addAction(n, lambda w_=w_: self.ansicht.blick(w_))
        blick.setMenu(m)
        anz = QToolButton()
        anz.setText("Anzeige ▾")
        anz.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        m = QMenu(anz)
        for n, was in (("Platine und Bauteile", "platine"), ("Kühlkörper", "kuehlkoerper"), ("Gehäuse", "gehaeuse"), ("Kanten", "kanten"), ("Messpunkte", "punkte")):
            a = m.addAction(n)
            a.setCheckable(True)
            a.setChecked(True)
            if was == "punkte":
                self.k_punkte = a
            a.toggled.connect(lambda an, was=was: self.ansicht.schalten(was, an))
        m.addSeparator()
        u = m.addMenu("Farbskala")
        for n in theme.SKALEN:
            u.addAction(n, lambda n=n: self._palette(n))
        m.addAction("Farbgrenzen festlegen …", self._farbgrenzen)
        anz.setMenu(m)
        q.addLayout(Umbruchleiste(self.farbe, self.k_luft, self.k_fluss, self.k_schnitt, self.k_setzen, blick, anz))
        self.z_schnitt = QWidget()
        self.sch_achse = Auswahl([("quer (X)", 0), ("längs (Y)", 1), ("waagrecht (Z)", 2)])
        self.sch_achse.setCurrentIndex(1)
        self.sch_lage = QSlider(Qt.Orientation.Horizontal)
        self.sch_lage.setRange(0, 1000)
        self.sch_lage.setValue(500)
        self.sch_text = text("", umbruch=False)
        self.sch_text.setMinimumWidth(80)
        self.sch_achse.activated.connect(self._schnitt)
        self.sch_lage.valueChanged.connect(self._schnitt)
        self.z_schnitt.setLayout(reihe(text("Schnitt", umbruch=False), self.sch_achse, (self.sch_lage, 1), self.sch_text))
        self.z_schnitt.hide()
        q.addWidget(self.z_schnitt)
        self.z_gehaeuse = QWidget()
        self.geh_deck = QSlider(Qt.Orientation.Horizontal)
        self.geh_deck.setRange(0, 100)
        self.geh_deck.setValue(18)
        self.geh_deck.valueChanged.connect(self._gehaeuse_deckung)
        self.z_gehaeuse.setLayout(reihe(text("Gehäuse durchsichtig", umbruch=False), (self.geh_deck, 1), text("massiv", umbruch=False)))
        self.z_gehaeuse.hide()
        q.addWidget(self.z_gehaeuse)
        self.ansicht = Ansicht3D()
        self.ansicht.setMinimumHeight(260)
        self.klick = None                                    # (Teilenummer, Ort) des letzten Klicks
        self.ansicht.geklickt.connect(self._geklickt)
        self.ansicht.zeit_geaendert.connect(self._zeit_laeuft)
        q.addWidget(self.ansicht, 1)
        # Zeitleiste
        self.b_spiel = QToolButton()
        self.b_spiel.setText("▶")
        self.b_spiel.setCheckable(True)
        self.b_spiel.setFixedSize(QSize(42, 32))
        self.b_spiel.toggled.connect(self._spiel)
        self.zeit = QSlider(Qt.Orientation.Horizontal)
        self.zeit.setRange(0, 2000)
        self.zeit.valueChanged.connect(self._zeit)
        self.zeit_text = text("", "Klein", False)
        self.zeit_text.setMinimumWidth(92)
        self.b_ende = QToolButton()
        self.b_ende.setText("Endzustand")
        self.b_ende.setToolTip("Temperaturen nach langer Zeit bei gleichbleibenden Bedingungen")
        self.b_ende.clicked.connect(self._endzustand)
        self.leg_luft, self.legende = Farblegende(), Farblegende()
        self.z_zeit = QWidget()
        zl = QVBoxLayout(self.z_zeit)
        zl.setContentsMargins(0, 0, 0, 0)
        zl.setSpacing(4)
        zl.addLayout(reihe(self.b_spiel, (self.zeit, 1), self.zeit_text, self.b_ende))
        zl.addLayout(reihe((self.leg_luft, 1), (self.legende, 1), abstand=18))
        q.addWidget(self.z_zeit)
        self.reiter.addTab(d, "3D-Ansicht")

        # -------- Wärmebild
        d = QWidget()
        q = QVBoxLayout(d)
        q.setContentsMargins(0, 6, 0, 0)
        q.setSpacing(6)
        self.w_auto, self.w_dreh, self.w_spiegel = QToolButton(), QToolButton(), QToolButton()
        for b, t, f, tip in ((self.w_auto, "Automatisch ausrichten", lambda: self.ausrichten_auto(True), "Nutzt gleichnamige Messpunkte und Bauteile, sonst den Umriss der warmen Platine"),
                             (self.w_dreh, "↻ 90°", self._ecken_drehen, "Zuordnung der Ecken um eine Vierteldrehung weiterschalten"),
                             (self.w_spiegel, "Andere Seite", self._ecken_spiegeln, "Falls das Bild seitenverkehrt auf dem Modell liegt: Dann zeigt es die andere Seite der Platine")):
            b.setText(t)
            b.setToolTip(tip)
            b.clicked.connect(f)
        self.w_punkt, self.w_balken, self.w_namen = QToolButton(), QToolButton(), QToolButton()
        self.w_punkt.setText("+ Messpunkt")
        self.w_balken.setText("Farbbalken markieren")
        self.w_balken.setToolTip("Rechteck über den Farbbalken im Bild ziehen. Danach oben die Grenztemperaturen eintragen.")
        self.w_namen.setText("Bauteilnamen")
        for b in (self.w_punkt, self.w_balken, self.w_namen):
            b.setCheckable(True)
        self.w_punkt.toggled.connect(lambda an: self._werkzeug(bildansicht.PUNKT if an else bildansicht.BEWEGEN))
        self.w_balken.toggled.connect(lambda an: self._werkzeug(bildansicht.BALKEN if an else bildansicht.BEWEGEN))
        self.w_namen.toggled.connect(self._namen)
        q.addLayout(Umbruchleiste(self.w_auto, self.w_dreh, self.w_spiegel, self.w_punkt, self.w_balken, self.w_namen))
        self.bildansicht = Bildansicht()
        self.bildansicht.ecken_geaendert.connect(self._ecken_gezogen)
        self.bildansicht.marken_geaendert.connect(self._marken_geaendert)
        self.bildansicht.balken_markiert.connect(self._balken_markiert)
        q.addWidget(self.bildansicht, 1)
        q.addWidget(text("Ecken und Kanten des Rahmens ziehen, bis die türkisen Platinenumrisse zum Bild passen. Die gelbe Ecke gehört zur Ecke links unten, das Kreuz verschiebt alles. "
                         "Doppelklick auf einen Messpunkt benennt ihn um. Mausrad vergrößert."))
        self.reiter.addTab(d, "Wärmebild")

        # -------- Verläufe
        d = QWidget()
        q = QVBoxLayout(d)
        q.setContentsMargins(0, 6, 0, 0)
        q.setSpacing(6)
        self.dg_wahl = Auswahl([("Messpunkte", "punkte"), ("Heißeste Bauteile", "teile"), ("Kühlkörper und Gehäuse", "anbau")])
        self.dg_wahl.activated.connect(self._diagramm)
        q.addLayout(reihe(self.dg_wahl, None))
        k = Karte("")
        self.diagramm = Zeitdiagramm("Temperatur über die Zeit", leer="Noch keine Simulation. Links die Eingaben machen und „Simulation starten“ drücken.")
        self.diagramm.zeit_gewaehlt.connect(self._zeit_aus_diagramm)
        k.dazu(self.diagramm)
        q.addWidget(k, 1)
        self.reiter.addTab(d, "Verläufe")

        # -------- Bauteile
        self.tabelle = Bauteiltabelle()
        self.tabelle.geaendert.connect(self._tabelle_geaendert)
        self.tabelle.gewaehlt.connect(self._teil_gewaehlt)
        self.tabelle.art.connect(self._tabelle_art)
        self.reiter.addTab(self.tabelle, "Bauteile")
        self.reiter.currentChanged.connect(self._reiter)
        return w

    def _rechts(self):
        s, v = self._rollbar(330)
        k = Karte("Ergebnis")
        self.urteil = k.dazu(text("Noch keine Simulation", "Urteil"))
        self.urteil_text = k.dazu(text("Platine laden, Leistungen eintragen oder aus dem Wärmebild berechnen und die Simulation starten."))
        g = QGridLayout()
        g.setSpacing(7)
        self.kacheln = {}
        for i, (n, t) in enumerate((("max", "Heißeste Stelle"), ("teil", "Heißestes Bauteil"), ("platine", "Platine, höchstens"), ("leistung", "Verlustleistung"),
                                    ("tau", "63 % erwärmt nach"), ("anbau", "Kühlkörper / Gehäuse"))):
            self.kacheln[n] = Kachel(t)
            g.addWidget(self.kacheln[n], i // 2, i % 2)
        k.dazu(g)
        self.b_pdf, self.b_csv = QPushButton("Bericht (PDF)"), QPushButton("Werte (CSV)")
        self.b_pdf.clicked.connect(self._pdf)
        self.b_csv.clicked.connect(self._csv)
        k.dazu(reihe((self.b_pdf, 1), (self.b_csv, 1)))
        v.addWidget(k)

        k = self.k_wahl = Karte("Auswahl")
        self.w_name = k.dazu(text("", "Wert"))
        g = self._raster()
        self.w_art = Auswahl([(modell.ARTEN[q], q) for q in ("bauteil", "kuehlkoerper", "gehaeuse", "platine")])
        self.w_art.setToolTip("Als was dieses Teil der Platinen-Datei gerechnet wird")
        self.w_art.activated.connect(self._art_gewaehlt)
        self.w_art_name = self._feld(g, 0, "Art", self.w_art)
        self.w_leistung = Regler(0, 100000, 0, 3, "W")
        self.w_leistung.setSingleStep(0.1)
        self._feld(g, 1, "Verlustleistung", self.w_leistung)
        self.w_stoff = Auswahl()
        self._feld(g, 2, "Material", self.w_stoff)
        self.w_anb = Auswahl(ws.ANBINDUNG)
        self.w_anb_name = self._feld(g, 3, "Anbindung", self.w_anb)
        self.w_vias = QSpinBox()
        self.w_vias.setRange(0, 500)
        self.w_vias.setSpecialValueText("keine")
        self.w_vias_name = self._feld(g, 4, "Thermovias", self.w_vias)
        self.w_grenze = Regler(0, 1000, 125, 0, "°C")
        self._feld(g, 5, "Zulässig bis", self.w_grenze)
        k.dazu(g)
        self.w_temp = k.dazu(text(""))
        self.w_leistung.valueChanged.connect(self._auswahl_geaendert)
        self.w_grenze.valueChanged.connect(self._auswahl_geaendert)
        self.w_vias.valueChanged.connect(self._auswahl_geaendert)
        self.w_stoff.activated.connect(self._auswahl_geaendert)
        self.w_anb.activated.connect(self._auswahl_geaendert)
        v.addWidget(k)

        k = Karte("Messpunkte")
        self.punkt_text = k.dazu(text("„+ Messpunkt“ über der 3D-Ansicht setzt einen virtuellen Fühler. Bei eingeschaltetem Schnitt geht das auch im Inneren und in der Luft."))
        self.punkte = QTableWidget(0, 4)
        self.punkte.setHorizontalHeaderLabels(["Punkt", "jetzt", "am Ende", "Bild"])
        self.punkte.verticalHeader().hide()
        self.punkte.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.punkte.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        hk = self.punkte.horizontalHeader()
        hk.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        hk.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.punkte.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.punkte.customContextMenuRequested.connect(self._punkt_menue)
        self.punkte.cellDoubleClicked.connect(lambda r, _: self._punkt_bearbeiten(r))
        self.punkte.verticalHeader().setDefaultSectionSize(26)
        k.dazu(self.punkte)
        q = QPushButton("Messpunkt über Koordinaten …")
        q.clicked.connect(lambda: self._punkt_bearbeiten(None))
        self.b_koord = q
        k.dazu(q)
        v.addWidget(k)

        self.k_pruef = Karte("Prüfung")
        v.addWidget(self.k_pruef)
        self.k_bilanz = Karte("Wohin geht die Wärme?")
        self.bilanz = Balken()
        self.k_bilanz.dazu(self.bilanz)
        self.bilanz_text = self.k_bilanz.dazu(text(""))
        v.addWidget(self.k_bilanz)
        v.addStretch(1)
        return s

    # =================================================================== Anzeige der Eingaben
    def _alles_zeigen(self):
        """Überträgt das Projekt in alle Bedienelemente."""
        p = self.p
        self._sperre += 1
        a = self._aufbau()
        for w, x in ((self.traeger, a.traeger), (self.kupfer, float(a.kupfer_um)), (self.lagen, a.lagen), (self.cu_i, float(a.kupfer_innen_um)),
                     (self.m_lage, p.messung.lage), (self.m_auflage, p.messung.auflage), (self.m_seite, p.seite), (self.u_ort, p.umgebung.ort),
                     (self.u_richt, p.umgebung.richtung), (self.u_lage, p.umgebung.lage), (self.u_auflage, p.umgebung.auflage), (self.innen, p.umgebung.innenraum),
                     (self.s_start, p.betriebswarm), (self.s_genau, p.genauigkeit)):
            w.waehle(x)
        for w, x in ((self.dk_o, a.deckung_oben * 100), (self.dk_u, a.deckung_unten * 100), (self.dk_i, a.deckung_innen * 100), (self.vias, a.vias_je_cm2),
                     (self.m_temp, p.messung.temperatur(0)), (self.m_gesamt, p.gesamt), (self.u_tempo, p.umgebung.tempo), (self.u_dick, p.umgebung.daemm_dicke),
                     (self.u_k, p.umgebung.daemm_k), (self.u_platte, p.umgebung.platten_temp), (self.u_temp, p.umgebung.temperatur(0))):
            w.setValue(x)
        e = self.s_einheit.currentData()
        if p.dauer:
            e = 1.0 if p.dauer <= 240 else 60.0 if p.dauer <= 4 * 3600 else 3600.0
            self.s_einheit.waehle(e)
        self.s_dauer.setValue(p.dauer / e)
        self.s_luft.setChecked(p.stroemung)
        self.m_kk.setChecked(p.messung_mit_kk)
        self._sperre -= 1
        self._platine_zeigen()
        self._bild_zeigen()
        self._anbau_zeigen()
        self._umgebung_zeigen()
        self._auswahl_zeigen()
        self._ergebnis_zeigen()
        self._punkte_neu()
        self._fenstertitel()

    def _fenstertitel(self):
        n = os.path.basename(self.pfad) if self.pfad else ""
        self.setWindowTitle(f"{'• ' if self.geaendert else ''}{n + ' – ' if n else ''}{APP_NAME}")

    def _chip(self, q, t, stil):
        q.setText(t)
        q.setObjectName(stil)
        q.style().unpolish(q)
        q.style().polish(q)

    def _platine_zeigen(self):
        p = self.p.platine
        self.ab_platine.titel.setText(p.roh.datei if p else "STEP-Datei der Platine hierher ziehen")
        self.ab_platine.unter.setText("andere Datei: hierher ziehen oder klicken" if p else "oder klicken zum Öffnen (.stp, .step)")
        self._chip(self.chip_datei, p.roh.datei if p else "Keine Platine", "ChipAktiv" if p else "Chip")
        bretter = p.bretter if p else []
        if p:
            def mass(t):
                g = np.sort(t.kasten[1] - t.kasten[0])[::-1]
                g = t.kasten[1] - t.kasten[0] if t.normale is None or abs(t.normale[2]) > 0.9 else g
                return f"{z(g[0], 1)} × {z(g[1], 1)} × {z(g[2], 2)} mm"
            n = sum(t.art == "bauteil" for t in p.teile)
            cu = any(t.art == "kupfer" for t in p.teile)
            self.masse.setText(("" if len(bretter) == 1 else f"{len(bretter)} verbundene Platinen: ") + ("; ".join(mass(t) for t in bretter[:4])) +
                               (" …" if len(bretter) > 4 else "") + f", {n} Bauteile" + (", Leiterbahnen vorhanden" if cu else ""))
        self._sperre += 1
        self.brett_nr = min(self.brett_nr, max(len(bretter) - 1, 0))
        for w, erste in ((self.brett_wahl, ()), (self.m_rahmen, (("alle Platinen", -1),))):
            w.clear()
            for n, i in (*erste, *((t.name + (f" ({t.typ})" if t.typ else ""), i) for i, t in enumerate(bretter))):
                w.addItem(n, i)
        self.brett_wahl.waehle(self.brett_nr)
        self.m_rahmen.waehle(self.p.rahmen)
        self._sperre -= 1
        for w in (self.brett_wahl, self.brett_name, self.m_rahmen, self.m_rahmen_name):
            w.setVisible(len(bretter) > 1)
        self.masse.setVisible(bool(p))
        for w in (self.b_start, self.b_ermitteln, self.k_setzen, self.b_koord, self.b_markieren):
            w.setEnabled(bool(p) and self.arbeit is None)
        self.lagen_grau()

    def lagen_grau(self):
        innen = self._aufbau().lagen > 2
        self.dk_i.setEnabled(innen)
        self.cu_i.setEnabled(innen)
        self.dk_u.setEnabled(self._aufbau().lagen > 1)

    def _aufbau(self) -> ws.Platinenaufbau:
        """Aufbau der Platine, die unter „Gilt für“ gewählt ist."""
        b = self.p.platine.bretter if self.p.platine else []
        return (b[self.brett_nr].aufbau if self.brett_nr < len(b) else None) or self.p.aufbau

    def _brett_gewaehlt(self, *_):
        if not self._sperre:
            self.brett_nr = self.brett_wahl.currentData()
            self._alles_zeigen()

    def _rahmenbretter(self) -> list:
        """Platinen, um die der Rahmen im Wärmebild liegt."""
        b = self.p.platine.bretter
        return [b[self.p.rahmen]] if 0 <= self.p.rahmen < len(b) else b

    def _bild_zeigen(self):
        b = self.p.bild
        self.ab_bild.titel.setText(b.name if b else "Wärmebild (JPEG) hierher ziehen")
        if b:
            n = len(b.marken)
            self.ab_bild.unter.setText(f"{n} Messpunkte" + (f" aus {b.herkunft}" if b.herkunft else "") if n else "ohne Messpunkte, bitte im Reiter „Wärmebild“ setzen")
        else:
            self.ab_bild.unter.setText("mit Messpunkten aus Wärmebild-Studio MK1")
        self.farb_kasten.setVisible(bool(b) and not b.radiometrisch)
        self.bild_kasten.setVisible(bool(b))
        self.b_ermitteln.setVisible(bool(b))
        self.m_kk.setVisible(any(e.art == "kuehlkoerper" for e in self.p.anbau))
        self.w_balken.setVisible(bool(b) and not b.radiometrisch)
        for w in (self.w_auto, self.w_dreh, self.w_spiegel):
            w.setEnabled(bool(b) and bool(self.p.platine))
        self.w_punkt.setEnabled(bool(b))
        if b and not b.radiometrisch:
            self._sperre += 1
            self.f_palette.waehle("" if b.tabelle is not None else b.palette)
            self.f_min.setValue(b.grenzen[0])
            self.f_max.setValue(b.grenzen[1])
            self._sperre -= 1
        self.bildansicht.setze(b, self._rahmenbretter() if self.p.platine else None, self.p.teile, self.p.ecken, self.p.seite, self.p.messung_mit_kk)
        self._messbild()
        self._faerbungen()
        self._bildtext()

    def _bildtext(self):
        a = self.abgleich
        if a is None:
            self.bild_text.setText("Zuerst im Reiter „Wärmebild“ prüfen, ob der Platinenumriss passt." if self.p.bild and self.p.platine else "")
        else:
            t = f"<b>{watt(a.summe)}</b> Verlustleistung gefunden, mittlere Abweichung {z(a.streuung, 1)} K."
            if self.p.gesamt and abs(a.summe / self.p.gesamt - 1) > 0.05:
                t += " Die angegebene Gesamtleistung passt nicht zum Bild, bitte Umgebungstemperatur und Kupfer prüfen."
            elif self.p.gesamt and abs(a.h_faktor - 1) > 0.02:
                t += f" Wärmeübergang an die Luft auf das {z(a.h_faktor, 2)}-Fache abgeglichen."
            self.bild_text.setText(t)
        self.bild_text.setVisible(bool(self.bild_text.text()))

    def _anbau_zeigen(self, zeile=None):
        self._sperre += 1
        zeile = self.anbau_liste.currentRow() if zeile is None else zeile
        self.anbau_liste.clear()
        self.anbau_teile = []
        for e in self.p.anbau:
            for t in e.teile:
                q = QListWidgetItem(f"{t.name}   ·   {t.werkstoff}" if t.aktiv else f"{t.name}   ·   wird nicht mitgerechnet")
                q.setToolTip(f"{modell.ARTEN[e.art]}, markiert in {e.roh.datei}" if e.aus_platine else f"{modell.ARTEN[e.art]} aus {e.roh.datei}")
                self.anbau_liste.addItem(q)
                self.anbau_teile.append((e, t))
        n = len(self.anbau_teile)
        self.anbau_liste.setVisible(n > 0)
        self.anbau_liste.setFixedHeight(min(29 * n + 12, 128))
        self.anbau_liste.setCurrentRow(min(max(zeile, 0), n - 1))
        self._sperre -= 1
        self.innen_kasten.setVisible(any(e.art == "gehaeuse" for e in self.p.anbau))
        self.z_gehaeuse.setVisible(any(e.art == "gehaeuse" for e in self.p.anbau))
        self.m_kk.setVisible(bool(self.p.bild) and any(e.art == "kuehlkoerper" for e in self.p.anbau))
        self._anbau_gewaehlt()

    def _anbau_aktuell(self):
        i = self.anbau_liste.currentRow()
        return self.anbau_teile[i] if 0 <= i < len(getattr(self, "anbau_teile", [])) else (None, None)

    def _stoffliste(self, w: Auswahl, art, wert):
        gruppen = (ws.BAUTEILE, ws.METALLE, ws.KUNSTSTOFFE, ws.SONSTIGE) if art == "bauteil" else (ws.METALLE, ws.KUNSTSTOFFE, ws.SONSTIGE) \
            if art == "kuehlkoerper" else (ws.KUNSTSTOFFE, ws.METALLE, ws.SONSTIGE)
        w.clear()
        for n, g in enumerate((self.p.eigene, *gruppen)):
            if n and w.count():
                w.insertSeparator(w.count())
            for k, m in g.items():
                w.addItem(k, k)
                w.setItemData(w.count() - 1, f"{z(m.k, 2)} W/(m K), Emissionsgrad {z(m.eps, 2)}", Qt.ItemDataRole.ToolTipRole)
        if w.findData(wert) < 0:
            w.addItem(wert, wert)
        w.waehle(wert)

    def _anbau_gewaehlt(self, zeile=None):
        """zeile: vom Benutzer angeklickt; None nur auffrischen, ohne die Auswahl in der 3D-Ansicht zu ändern."""
        if self._sperre:
            return
        e, t = self._anbau_aktuell()
        self.anbau_kasten.setVisible(e is not None)
        if e is None:
            return
        self._sperre += 1
        self._stoffliste(self.a_stoff, e.art, t.werkstoff)
        self.a_kontakt.waehle(e.kontakt)
        m = QMenu(self.a_auf)
        if e.art == "gehaeuse":
            self.a_auf.setText("Mittig um die Platine")
            self.a_auf.setMenu(None)
        else:
            self.a_auf.setText("Aufsetzen auf ▾")
            for q in self.p.platine.bretter:
                m.addAction(f"{q.name}, Rückseite Mitte", lambda q=q: self._aufsetzen_auf(q))
            m.addSeparator()
            for q in sorted((q for q in self.p.teile if q.art == "bauteil"), key=lambda q: (-q.leistung, -float(np.prod((q.kasten[1] - q.kasten[0])[:2]))))[:30]:
                m.addAction(q.name + (f"   ({watt(q.leistung)})" if q.leistung else ""), lambda q=q: self._aufsetzen_auf(q))
            self.a_auf.setMenu(m)
        self.a_kontakt_name.setText("Übergang" if e.art == "kuehlkoerper" else "Berührung")
        for q, x in zip(self.a_ort, e.versatz):
            q.setValue(float(x))
        self.a_winkel.setValue(float(e.drehung[2]))
        self.a_weg.setText("Wieder Bauteil" if e.aus_platine else "Entfernen")
        self.a_weg.setToolTip("Hebt die Markierung auf, das Teil zählt wieder zur Bestückung" if e.aus_platine else "")
        self.a_aktiv.setChecked(t.aktiv)
        self._sperre -= 1
        if zeile is not None and t.nr != self.wahl:
            self._teil_gewaehlt(t.nr, von_liste=True)

    def _umgebung_zeigen(self):
        u = self.p.umgebung
        fest = u.temperatur.fest
        self.u_temp.setEnabled(fest)
        self.u_kurve.setText("Verlauf …" if fest else "Verlauf ✓")
        for w in self.z_wind:
            w.setVisible(u.ort == "luftstrom")
        for w in self.z_daemm:
            w.setVisible(u.ort == "isoliert")
        for w in self.z_platte:
            w.setVisible(u.auflage == "platte")
        t = umgebung.ORTE[u.ort][1] + "."
        if not fest:
            k = u.temperatur
            t = f"Umgebung {z(min(k.wert), 0)} bis {z(max(k.wert), 0)} °C über {dauer(k.periode or k.zeit[-1])}" + (", wiederholt" if k.periode else "") + ". " + t
        self.u_text.setText(t)
        l = self.p.leistung                                       # noqa: E741
        self.s_last.setText(f"dauernd {z(l.wert[0], 0)} %" if l.fest else f"{z(min(l.wert), 0)} bis {z(max(l.wert), 0)} %" + (" im Wechsel" if l.periode else ", Verlauf"))

    # =================================================================== Eingaben übernehmen
    def _geaendert(self, geometrie=False, ergebnis=True):
        self.geaendert = True
        self._fenstertitel()
        if ergebnis and self.erg is not None and not self.veraltet:
            self.veraltet = True
            self._chip(self.chip, "Eingaben geändert, neu rechnen", "ChipArbeit")
            self.status.setText("Das gezeigte Ergebnis gehört noch zu den vorherigen Eingaben.")

    def _aufbau_geaendert(self, *_):
        if self._sperre:
            return
        a = ws.Platinenaufbau(self.traeger.currentData(), self.kupfer.currentData(), self.cu_i.currentData(), self.lagen.currentData(),
                              self.dk_o.value() / 100, self.dk_u.value() / 100, self.dk_i.value() / 100, self.vias.value())
        if self.brett_nr:                                              # solange nichts anderes eingestellt ist, gilt der Aufbau der ersten Platine für alle
            self.p.platine.bretter[self.brett_nr].aufbau = a
        else:
            self.p.aufbau = a
        self.lagen_grau()
        self._abgleich_weg()
        self._geaendert()

    def _messung_geaendert(self, *_):
        if self._sperre:
            return
        m = self.p.messung
        m.temperatur = kurve.Kurve.konstant(self.m_temp.value())
        kk = self.p.messung_mit_kk
        m.lage, m.auflage, self.p.gesamt, self.p.messung_mit_kk = self.m_lage.currentData(), self.m_auflage.currentData(), self.m_gesamt.value(), self.m_kk.isChecked()
        self._abgleich_weg()
        if kk != self.p.messung_mit_kk:                                # davon hängt ab, worauf das Bild liegt
            self._bild_zeigen()
            self._fuehler_aus_marken()
        self._geaendert(ergebnis=False)

    def _umgebung_temp(self, w):
        if not self._sperre:
            self.p.umgebung.temperatur = kurve.Kurve.konstant(w)
            self._umgebung_geaendert()

    def _umgebung_geaendert(self, *_):
        if self._sperre:
            return
        u, alt = self.p.umgebung, self.p.umgebung.lage
        u.ort, u.richtung, u.lage, u.auflage, u.innenraum = (w.currentData() for w in (self.u_ort, self.u_richt, self.u_lage, self.u_auflage, self.innen))
        u.tempo, u.daemm_dicke, u.daemm_k, u.platten_temp = (w.value() for w in (self.u_tempo, self.u_dick, self.u_k, self.u_platte))
        self._umgebung_zeigen()
        if u.lage != alt and self.p.platine:
            self.ansicht.auf = u.auf
            self.ansicht.blick("iso")
        self._geaendert()

    def _temperaturkurve(self):
        d = Kurveneditor(self, self.p.umgebung.temperatur, "Umgebungstemperatur über die Zeit", einst=self.einst)
        if d.exec():
            self.p.umgebung.temperatur = d.k
            self._sperre += 1
            self.u_temp.setValue(d.k(0))
            self._sperre -= 1
            self._umgebung_geaendert()

    def _lastkurve(self):
        d = Kurveneditor(self, self.p.leistung, "Verlustleistung über die Zeit", "Leistung", "%", False, self.einst)
        if d.exec():
            d.k.wert = [min(max(w, 0.0), 1000.0) for w in d.k.wert]
            self.p.leistung = d.k
            self._umgebung_zeigen()
            self._geaendert()

    def _ablauf_geaendert(self, *_):
        if self._sperre:
            return
        self.p.dauer = self.s_dauer.value() * self.s_einheit.currentData()
        self.p.betriebswarm, self.p.genauigkeit, self.p.stroemung = self.s_start.currentData(), self.s_genau.currentData(), self.s_luft.isChecked()
        self.einst.setValue("genauigkeit", self.p.genauigkeit)
        self._geaendert()

    # =================================================================== Dateien
    def _ordner(self, pfad=None) -> str:
        if pfad:
            self.einst.setValue("ordner", os.path.dirname(pfad))
        return str(self.einst.value("ordner", ""))

    def step_waehlen(self, art):
        if self.arbeit:
            return
        if art != "platine" and not self.p.platine:
            self._melden("Bitte zuerst die Platine laden, daran richten sich Kühlkörper und Gehäuse aus.")
            return
        titel = {"platine": "Platine", "kuehlkoerper": "Kühlkörper", "gehaeuse": "Gehäuse"}[art]
        p, _ = QFileDialog.getOpenFileNames(self, f"{titel} öffnen", self._ordner(), "STEP-Dateien (*.stp *.step *.STP *.STEP)")
        if p:
            self._ordner(p[0])
            self.step_laden(p[:1] if art == "platine" else p, art)

    def bild_waehlen(self):
        p, _ = QFileDialog.getOpenFileName(self, "Wärmebild öffnen", self._ordner(), "Wärmebilder (*.jpg *.jpeg *.png *.fff *.bmp *.tif *.tiff);;Alle Dateien (*)")
        if p:
            self._ordner(p)
            self.bild_laden(p)

    def oeffne(self, pfade):
        """Dateien von außen: hineingezogen, per Doppelklick oder als Startargument."""
        if self.arbeit:
            return
        pfade = [p for p in pfade if os.path.isfile(p)]
        if pj := [p for p in pfade if p.lower().endswith(projekt.ENDUNG)]:
            self.projekt_oeffnen(pj[0])
            return
        for p in pfade:
            if p.lower().endswith(waermebild.BEGLEIT) and not any(p[:-len(waermebild.BEGLEIT)] == q for q in pfade):
                self._begleit(p)
        for p in pfade:
            if p.lower().endswith(waermebild.ENDUNGEN):
                self.bild_laden(p)
                break
        step = [p for p in pfade if p.lower().endswith(step_lader.ENDUNGEN)]
        if not step:
            if not pfade or not any(p.lower().endswith((*waermebild.ENDUNGEN, waermebild.BEGLEIT)) for p in pfade):
                self._melden("Diese Dateiart kann das Programm nicht öffnen. Möglich sind STEP-Dateien, Wärmebilder und Projekte (.thermik).")
            return
        auftraege = []
        for p in step:
            n = os.path.basename(p).lower()
            art = "kuehlkoerper" if re.search(r"k(ü|ue|u)hl|heat|sink|cooler", n) else "gehaeuse" if re.search(r"geh(ä|ae|a)use|case|hous|enclos|deckel|box|cover", n) else ""
            auftraege.append([p, art])
        if not self.p.platine:
            erste = next((q for q in auftraege if not q[1]), auftraege[0])
            erste[1] = "platine"
            auftraege.sort(key=lambda q: q[1] != "platine")
        for q in auftraege:
            if not q[1]:
                q[1] = self._art_fragen(os.path.basename(q[0]))
        auftraege = [q for q in auftraege if q[1]]
        if auftraege:
            self._step_kette(auftraege)

    def _art_fragen(self, name) -> str:
        m = QMessageBox(self)
        m.setWindowTitle("STEP-Datei zuordnen")
        m.setText(f"Was enthält „{name}“?")
        k = {m.addButton(t, QMessageBox.ButtonRole.AcceptRole): a for t, a in (("Kühlkörper", "kuehlkoerper"), ("Gehäuse", "gehaeuse"), ("neue Platine", "platine"))}
        m.addButton("Abbrechen", QMessageBox.ButtonRole.RejectRole)
        m.exec()
        return k.get(m.clickedButton(), "")

    def _step_kette(self, auftraege):
        (p, art), rest = auftraege[0], auftraege[1:]
        self.step_laden([p], art, (lambda: self._step_kette(rest)) if rest else None)

    def step_laden(self, pfade, art, danach=None):
        def aufgabe(a):
            aus = []
            for n, p in enumerate(pfade):
                name, gross = os.path.basename(p), os.path.getsize(p)
                a.melde(0.9 * n / len(pfade), f"{name} wird gelesen" + (f" ({gross / 1e6:.0f} MB)" if gross > 2e7 else ""))
                roh = step_lader.lade_im_prozess(p, a.abbruch, lambda x, t, n=n, name=name: a.melde(0.9 * (n + x) / len(pfade), f"{name}: {t}"))
                inhalt = b""
                if gross <= ORIGINAL_BIS:                             # größere Originale kommen nicht ins Projekt, das fertige Netz genügt
                    with open(p, "rb") as f:
                        inhalt = f.read()
                aus.append((roh, inhalt))
            if art == "platine":
                a.melde(0.92, "Platine und Bauteile werden zugeordnet")
                e, kk = modell.platine_mit_kuehlkoerpern(aus[0][0])
                e.inhalt = aus[0][1]
                vorrat = {}
                a.melde(0.95, "3D-Ansicht wird vorbereitet")
                vorbereiten([*e.teile, *(t for q in kk for t in q.teile)], vorrat)
                return art, [e, *kk], vorrat
            liste = []
            for roh, inhalt in aus:
                e, passt = modell.teil_einfuegen(roh, art, self.p.platine)
                e.inhalt = inhalt
                liste.append((e, passt))
            return art, liste, None
        self._starte(aufgabe, lambda r: self._step_fertig(r, danach), "STEP-Datei wird gelesen", kern=False, oben=True)

    def _step_fertig(self, r, danach):
        art, liste, vorrat = r
        if art == "platine":
            self.p.platine, self.p.anbau, self.p.zusatz, self.p.fuehler = liste[0], liste[1:], [], []
            self.p.ecken, self.p.rahmen, self.brett_nr = None, -1, 0
            self.p.messung_mit_kk = len(liste) > 1
            self.b_markieren.setChecked(False)
            self.ansicht.vorrat = vorrat
            self.wahl = None
            self._abgleich_weg()
            self._modell_neu(True)
            if self.p.bild:
                self.ausrichten_auto(False)
            n = sum(t.art == "bauteil" for t in liste[0].teile)
            k = len(liste[0].bretter)
            self.status.setText((f"Platine erkannt, {n} Bauteile zugeordnet" if k == 1 else f"{k} verbundene Platinen erkannt, {n} Bauteile zugeordnet") + (
                f", am Namen als Kühlkörper erkannt: {', '.join(e.teile[0].name for e in liste[1:4])}{' …' if len(liste) > 4 else ''}" if len(liste) > 1 else "") + _ersatzhinweis(liste[0].roh))
        else:
            for e, passt in liste:
                self.p.anbau.append(e)
                if not passt:
                    if art == "gehaeuse":
                        modell.um_platine(e, self.p.platine)
                    else:
                        self._auf_waermstes(e)
                t = "sitzt wie in der CAD-Baugruppe" if passt else "wurde automatisch platziert, bitte die Lage prüfen"
                self.status.setText(f"{e.name} {t}" + _ersatzhinweis(e.roh))
            self.abgleich = self.abgleich if not self.p.messung_mit_kk else None
            self._modell_neu(True)
            self._anbau_zeigen(sum(len(e.teile) for e in self.p.anbau) - 1)
        self._alles_zeigen()
        self._geaendert()
        if danach:
            QTimer.singleShot(0, danach)

    def _auf_waermstes(self, e):
        """Kühlkörper auf das Bauteil mit der größten Leistung, sonst auf den größten Leistungshalbleiter, sonst mittig unter die Platine."""
        b = [t for t in self.p.teile if t.art == "bauteil" and t.kasten[1][2] > 0.05]
        t = max((t for t in b if t.leistung > 0), key=lambda t: t.leistung, default=None) or \
            max((t for t in b if t.werkstoff.startswith("Leistungs")), key=lambda t: t.volumen.sum(), default=None)
        if t is None:
            a, c = self.p.platine.teile[0].kasten
            modell.aufsetzen(e, [*((a + c) / 2)[:2], a[2]], (0, 0, -1))
        else:
            modell.aufsetzen(e, [*t.mitte[:2], t.kasten[1][2]], (0, 0, 1))

    def bild_laden(self, pfad):
        try:
            b = waermebild.lade(pfad)
        except waermebild.BildFehler as e:
            self._melden(str(e))
            return
        self.p.bild, self.p.ecken = b, None
        self._abgleich_weg()
        if b.werte is not None:
            self.p.messung.temperatur = kurve.Kurve.konstant(round(b.werte.atm_temp, 1))
        if self.p.platine:
            self.ausrichten_auto(False)
        self._alles_zeigen()
        self.reiter.setCurrentIndex(1)
        self._geaendert(ergebnis=False)
        if not b.marken:
            self.status.setText((self.status.text() + ". " if self.p.platine else "") +
                                "Das Bild enthält keine Messpunkte. Falls sie in Wärmebild-Studio gesetzt wurden, die Datei „.jpg.wbs.json“ neben das Bild legen.")

    def _begleit(self, pfad):
        if self.p.bild is None:
            bild = pfad[:-len(waermebild.BEGLEIT)]
            if os.path.isfile(bild):
                self.bild_laden(bild)
            else:
                self._melden("Bitte zuerst das Wärmebild öffnen, danach die Begleitdatei mit den Messpunkten.")
            return
        try:
            with open(pfad, encoding="utf-8") as f:
                waermebild._begleitdatei(self.p.bild, f.read())
        except (OSError, ValueError, KeyError, TypeError, waermebild.BildFehler) as e:
            self._melden(f"Die Begleitdatei ist nicht lesbar: {e}")
            return
        self._marken_geaendert()
        self.ausrichten_auto(False)

    def beispiel(self, mit_gehaeuse=False):
        if self.arbeit or not self._sichern_fragen():
            return
        q = lambda n: os.path.join(self.beispiele, n)                      # noqa: E731
        self._leeren()
        self.p.umgebung.ort = "ruhend"

        def bild():
            self.bild_laden(q("Motorregler-Waermebild.jpg"))
            self.geaendert = False
            self._fenstertitel()
            if mit_gehaeuse:
                self.leistungen_ermitteln(danach=lambda: self._step_kette([[q("Kuehlkoerper-30x30x15.stp"), "kuehlkoerper"], [q("Gehaeuse-92x62x33.stp"), "gehaeuse"]]))
        self.step_laden([q("Motorregler-Platine.stp")], "platine", bild)

    # ------------------------------------------------------------------ Projekt
    def _leeren(self):
        g = self.p.genauigkeit
        self.p = Projekt(genauigkeit=g)
        self.erg = self.abgleich = self.wahl = None
        self.pfad, self.geaendert, self.veraltet = "", False, False
        self.ansicht.modell_setzen([])
        self._chip(self.chip, "Bereit", "Chip")

    def _sichern_fragen(self) -> bool:
        if not self.geaendert or not self.p.platine:
            return True
        r = QMessageBox.question(self, APP_NAME, "Das Projekt hat ungespeicherte Änderungen. Vorher speichern?",
                                 QMessageBox.StandardButton.Save | QMessageBox.StandardButton.Discard | QMessageBox.StandardButton.Cancel)
        if r == QMessageBox.StandardButton.Save:
            return self.speichern()
        return r == QMessageBox.StandardButton.Discard

    def neu(self):
        if not self.arbeit and self._sichern_fragen():
            self._leeren()
            self._alles_zeigen()

    def projekt_waehlen(self):
        if self.arbeit:
            return
        p, _ = QFileDialog.getOpenFileName(self, "Projekt öffnen", self._ordner(), f"Projekte (*{projekt.ENDUNG})")
        if p:
            self._ordner(p)
            self.projekt_oeffnen(p)

    def projekt_oeffnen(self, pfad):
        if self.arbeit or not self._sichern_fragen():
            return

        def fertig(p):
            self._leeren()
            self.p, self.pfad = p, pfad
            self._modell_neu(True)
            self._alles_zeigen()
            self.geaendert = False
            self._fenstertitel()
            self.status.setText(f"Projekt geöffnet: {os.path.basename(pfad)}")
        self._starte(lambda a: projekt.laden(pfad), fertig, "Projekt wird geöffnet", oben=True)

    def speichern(self, unter=False) -> bool:
        if not self.p.platine:
            self._melden("Es gibt noch nichts zu speichern. Bitte zuerst eine Platine laden.")
            return False
        p = self.pfad
        if unter or not p:
            vor = p or os.path.join(self._ordner(), self.p.platine.name + projekt.ENDUNG)
            p, _ = QFileDialog.getSaveFileName(self, "Projekt speichern", vor, f"Projekte (*{projekt.ENDUNG})")
            if not p:
                return False
            p += "" if p.lower().endswith(projekt.ENDUNG) else projekt.ENDUNG
        try:
            projekt.sichern(self.p, p)
        except projekt.ProjektFehler as e:
            self._melden(str(e))
            return False
        self._ordner(p)
        self.pfad, self.geaendert = p, False
        self._fenstertitel()
        self.status.setText(f"Gespeichert: {os.path.basename(p)}")
        return True

    def werkstoff_anlegen(self):
        d = QDialog(self)
        d.setWindowTitle("Eigener Werkstoff")
        v = QVBoxLayout(d)
        v.setContentsMargins(18, 16, 18, 14)
        v.setSpacing(10)
        v.addWidget(text("Der Werkstoff wird im Projekt gespeichert und steht danach in den Listen für Bauteile, Kühlkörper und Gehäuse ganz oben."))
        g = self._raster()
        n = QLineEdit()
        n.setPlaceholderText("Name")
        w = [Regler(0.005, 5000, 1.0, 3, "W/(m K)"), Regler(1, 25000, 1500, 0, "kg/m³"), Regler(50, 10000, 1000, 0, "J/(kg K)"), Regler(0.01, 1, 0.9, 2)]
        self._feld(g, 0, "Name", n)
        for i, (t, q) in enumerate(zip(("Wärmeleitfähigkeit", "Dichte", "Wärmekapazität", "Emissionsgrad"), w), 1):
            self._feld(g, i, t, q)
        v.addLayout(g)
        b = QDialogButtonBox()
        ok = b.addButton("Anlegen", QDialogButtonBox.ButtonRole.AcceptRole)
        ok.setObjectName("Primaer")
        b.addButton("Abbrechen", QDialogButtonBox.ButtonRole.RejectRole)
        b.accepted.connect(d.accept)
        b.rejected.connect(d.reject)
        v.addWidget(b)
        theme.dunkle_titelleiste(d)
        if d.exec() and n.text().strip():
            name = n.text().strip()
            if name in ws.ALLE:
                name += " (eigen)"
            self.p.eigene[name] = ws.Werkstoff(name, *(q.value() for q in w), 0.0, "Eigene")
            self._geaendert(ergebnis=False)
            self._anbau_zeigen()
            self._auswahl_zeigen()
            self.tabelle.setze(self.p, self.erg)
            self.status.setText(f"Werkstoff „{name}“ angelegt")

    # =================================================================== Modell
    def _modell_neu(self, kamera=False):
        """Geometrie hat sich geändert: 3D-Ansicht neu aufbauen, altes Ergebnis verwerfen."""
        self._ergebnis_weg()
        self.ansicht.modell_setzen(self.p.teile, None, kamera, self.p.umgebung.auf)
        self._fuehler_aus_marken()
        self._messbild()
        self._faerbungen()
        if self.wahl is not None:
            self.ansicht.waehle(self._stelle(self.wahl))

    def _ergebnis_weg(self):
        if self.erg is not None:
            self.erg, self.veraltet = None, False
            self._chip(self.chip, "Bereit", "Chip")
            self._ergebnis_zeigen()

    def _stelle(self, nr):
        return next((i for i, t in enumerate(self.p.teile) if t.nr == nr), None)

    def _anbau_stoff(self, *_):
        e, t = self._anbau_aktuell()
        if self._sperre or e is None:
            return
        t.werkstoff, e.kontakt = self.a_stoff.currentData(), self.a_kontakt.currentData()
        if t.art == "gehaeuse":
            t.grenze = ws.grenze_gehaeuse(t.werkstoff)
        self._anbau_zeigen()
        self._auswahl_zeigen()
        self.ansicht.einfaerben()
        self.ansicht.zeichne()
        self._geaendert()

    def _anbau_bewegt(self, e):
        self._modell_neu()
        self._anbau_gewaehlt()
        self._geaendert()

    def _anbau_verschoben(self, *_):
        e, _ = self._anbau_aktuell()
        if self._sperre or e is None:
            return
        e.versatz = np.array([q.value() for q in self.a_ort])
        e.stellen()
        self._anbau_bewegt(e)

    def _anbau_winkel(self, w):
        e, _ = self._anbau_aktuell()
        if self._sperre or e is None:
            return
        e.drehung = np.array([e.drehung[0], e.drehung[1], w])
        e.stellen()
        self._anbau_bewegt(e)

    def _anbau_drehen(self, achse, grad_):
        e, _ = self._anbau_aktuell()
        if e is None:
            return
        d = np.zeros(3)
        d[achse] = grad_
        e.drehung = modell.winkel(modell.drehmatrix(d) @ modell.drehmatrix(e.drehung))
        e.stellen()
        self._anbau_bewegt(e)

    def _anbau_weg(self):
        e, _ = self._anbau_aktuell()
        if e is not None and e.aus_platine:
            self._umordnen([e])
        elif e is not None:
            self.p.anbau.remove(e)
            self.wahl = None
            self._modell_neu(True)
            self._alles_zeigen()
            self._geaendert()

    def _anbau_aktiv(self, an):
        e, t = self._anbau_aktuell()
        if self._sperre or e is None:
            return
        t.aktiv = an
        self._modell_neu()
        self._anbau_zeigen()
        self.tabelle.setze(self.p, self.erg)
        self._geaendert()

    # =================================================================== Kühlkörper in der Datei der Platine markieren
    def _markierung(self, nr):
        """Der in der Platinen-Datei markierte Kühlkörper oder das Gehäuse mit dieser Teilenummer."""
        return next((e for e in self.p.anbau if e.aus_platine and any(t.nr == nr for t in e.teile)), None)

    def _markiermodus(self, an):
        if an:
            self.k_setzen.setChecked(False)
            self.a_klick.setChecked(False)
            self.reiter.setCurrentIndex(0)
            self.status.setText("Kühlkörper in der 3D-Ansicht anklicken, auch mehrere nacheinander. Esc oder der Knopf links beendet das Markieren.")

    def _moeglichkeiten(self, t, ort) -> list:
        """Was mit einem Klick gemeint sein kann: (Beschriftung, Körpernummern, bestehende Markierung oder None)"""
        def mass(a, b):
            return " × ".join(z(q, 0 if q >= 9.95 else 1) for q in sorted(b - a, reverse=True)) + " mm"
        k = modell.koerper_an(t, ort) if ort is not None else int(t.nummern[np.argmax(t.volumen)])
        i = int(np.nonzero(t.nummern == k)[0][0])
        q = t.dreiecke[t.koerper == i].reshape(-1, 3)
        lo, hi = q.min(0), q.max(0)
        aus = []
        if t.art == "bauteil" or t in self.p.platine.bretter[1:]:
            aus.append((f"Ganzes Teil „{t.name}“ ({len(t.nummern)} Körper, {mass(*t.kasten)})" if len(t.nummern) > 1 else f"„{t.name}“ ({mass(lo, hi)})", t.nummern, None))
        g = modell.gleichfarbig(t, k)
        if t.art == "bauteil" and 1 < len(g) < len(t.nummern):
            w = t.dreiecke[np.isin(t.koerper, np.nonzero(np.isin(t.nummern, g))[0])].reshape(-1, 3)
            aus.append((f"Alle Körper in dieser Farbe ({len(g)} Körper, {mass(w.min(0), w.max(0))})", g, None))
        if len(t.nummern) > 1 or t is self.p.platine.teile[0]:
            aus.append((f"Nur der angeklickte Körper ({mass(lo, hi)})", np.array([k]), None))
        for e in self.p.anbau:                                        # Rippen und Grundplatte sind oft einzelne Körper
            if e.aus_platine and e.art == "kuehlkoerper":
                c, d = e.kasten
                if (np.maximum(lo, c) - np.minimum(hi, d) < 0.1).all():
                    aus.append((f"Angeklickten Körper zu „{e.teile[0].name}“ dazunehmen", np.array([k]), e))
        return aus

    def _fragen(self, moegl, art):
        """Menü am Mauszeiger, wenn der Klick mehrdeutig ist."""
        if len(moegl) < 2:
            return moegl[0] if moegl else None
        m = QMenu(self)
        m.setToolTipsVisible(True)
        m.addAction(f"Als {modell.ARTEN[art]} markieren:").setEnabled(False)
        m.addSeparator()
        k = {m.addAction(q[0]): q for q in moegl}
        return k.get(m.exec(QCursor.pos()))

    def _markieren(self, t, ort, art="kuehlkoerper"):
        q = self._fragen(self._moeglichkeiten(t, ort), art)
        if q is not None:
            self._umordnen([q[2]] if q[2] else [], q[1], art)

    def _art_gewaehlt(self, *_):
        i, art = self._stelle(self.wahl) if self.wahl is not None else None, self.w_art.currentData()
        if self._sperre or i is None:
            return
        t, e = self.p.teile[i], self._markierung(self.wahl)
        if art != t.art and e is not None:
            self._umordnen([e], None if art == "bauteil" else t.nummern, art)
        elif art == "bauteil" and t in self.p.platine.bretter[1:]:
            self._umordnen([], bretter=[q.nummern for q in self.p.platine.bretter if q is not t])
        elif art != t.art:
            self._markieren(t, self.klick[1] if self.klick and self.klick[0] == t.nr else None, art)
        self._auswahl_zeigen()                                        # bei „Abbrechen“ im Menü zurück auf die alte Art

    def _tabelle_art(self, nr, art):
        """Aus der Tabelle: ein oder mehrere Teile, die zusammen ein Kühlkörper oder Gehäuse werden, oder wieder Bauteile."""
        weg = [e for e in (self._markierung(q) for q in nr) if e is not None]
        frei = [t.nummern for t in self.p.platine.teile if t.nr in nr and (t.art == "bauteil" or t in self.p.platine.bretter[1:])]
        bretter = self.p.platine.bretter
        if art == "bauteil":
            ab = [t for t in bretter[1:] if t.nr in nr]
            if weg or ab:
                self._umordnen(weg, bretter=[t.nummern for t in bretter if t not in ab] if ab else None)
        elif frei or weg:
            self._umordnen(weg, np.concatenate([*frei, *(e.teile[0].nummern for e in weg)]), art)

    def _umordnen(self, weg, nummern=None, art="kuehlkoerper", bretter=None):
        """Hebt die Markierungen ``weg`` auf und markiert die Körper ``nummern``. Alle anderen Eingaben bleiben erhalten.

        bretter: Körpernummern je Platine, wenn sich nur ändert, was als Platine zählt.
        """
        p, alt = self.p, self.p.platine
        if self.arbeit or alt is None:
            return
        bleibt = [e for e in p.anbau if e not in weg]
        if art == "platine" and nummern is not None:                  # eine weitere Platine
            bretter, nummern = [*(t.nummern for t in alt.bretter), np.asarray(nummern)], None
        lage = self._lage() if p.ecken is not None and p.bild is not None else None
        erste = nummern is not None and art == "kuehlkoerper" and not any(e.art == "kuehlkoerper" for e in p.anbau)
        vorlagen = [t for e in weg for t in e.vorher]
        # Messpunkte hängen an Körpern der Datei und wandern mit ihnen
        nach = {t.nr: t for e in (alt, *(e for e in p.anbau if e.aus_platine)) for t in e.teile}
        haengt = [(f, modell.koerper_an(nach[f.teil], f.ort)) for f in p.fuehler if f.teil in nach]

        def aufgabe(a):
            a.melde(0.1, "Bauteile werden neu zugeordnet")
            dazu = [] if nummern is None else [np.unique(np.concatenate([np.asarray(nummern), *(e.teile[0].nummern for e in weg)]))]
            ohne = np.concatenate([np.zeros(0, np.int64), *(t.nummern for e in bleibt if e.aus_platine for t in e.teile), *dazu])
            platine, e = modell.neu_ordnen(alt, ohne, vorlagen, bretter), None
            platine.inhalt = alt.inhalt
            if dazu:
                name = max((q.teile[0] for q in weg), key=lambda t: t.volumen.sum()).name if weg else ""
                e = modell.herausloesen(alt, dazu[0], art, name)
                e.vorher += vorlagen
                belegt, n, i = {t.name for q in bleibt for t in q.teile}, e.teile[0].name, 2
                while e.teile[0].name in belegt:
                    e.teile[0].name, i = f"{n} ({i})", i + 1
                if weg and weg[0].art == art:                         # ein Kühlkörper wächst: Eingaben behalten
                    u, v = weg[0], e.teile[0]
                    e.kontakt, v.werkstoff, v.grenze, v.nr = u.kontakt, u.teile[0].werkstoff, u.teile[0].grenze, u.teile[0].nr
            vorrat = dict(self.ansicht.vorrat)
            if np.allclose(platine.basis, alt.basis):
                a.melde(0.5, "3D-Ansicht wird vorbereitet")
                vorbereiten([*platine.teile, *p.zusatz, *(t for q in (*bleibt, *([e] if e else [])) for t in q.teile)], vorrat)
            return platine, e, vorrat

        def fertig(r):
            platine, e, vorrat = r
            neue = [*bleibt, *([e] if e else [])]
            if not np.allclose(platine.basis, alt.basis):             # eine andere Platine gefunden, alles andere bleibt an seinem Ort
                m = platine.basis[:, :3] @ alt.basis[:, :3].T
                v = platine.basis[:, 3] - m @ alt.basis[:, 3]
                for q in neue:
                    modell.mitziehen(q, alt.basis, platine.basis)
                for f in p.fuehler:
                    f.ort = tuple(float(x) for x in m @ np.asarray(f.ort) + v)
                p.zusatz, p.ecken = [], None
            p.platine, p.anbau = platine, neue
            p.rahmen = p.rahmen if p.rahmen < len(platine.bretter) else -1
            if p.ecken is not None and lage is not None:              # der Rahmen liegt vielleicht um andere Platinen, die Ausrichtung bleibt
                p.ecken = lage.ins_bild(ausrichten.platinenecken(self._rahmenbretter()))
            besitzer = {int(k): t.nr for q in (platine, *(q for q in neue if q.aus_platine)) for t in q.teile for k in t.nummern}
            for f, k in haengt:
                f.teil = besitzer.get(k, f.teil)
            if erste:
                p.messung_mit_kk = True                               # was in der CAD-Datei steckt, war meist auch auf dem Foto montiert
            self.ansicht.vorrat = vorrat
            self.wahl = self.klick = None
            self._abgleich_weg()
            self._modell_neu()
            if p.bild is not None and p.ecken is None:
                self.ausrichten_auto(False)
            self._alles_zeigen()
            if e is not None:
                self._anbau_zeigen(sum(len(q.teile) for q in neue) - 1)
                self._teil_gewaehlt(e.teile[0].nr, von_liste=True)
                self.status.setText(f"„{e.teile[0].name}“ ist jetzt {'ein Kühlkörper' if e.art == 'kuehlkoerper' else 'Gehäuse'}: {e.teile[0].werkstoff}, {e.kontakt}. "
                                    "Ändern lässt sich das links unter „Kühlkörper und Gehäuse“.")
            else:
                self.status.setText("Markierung aufgehoben, das Teil zählt wieder zur Bestückung" if bretter is None else
                                    f"Das Modell hat jetzt {len(platine.bretter)} Platine{'n' if len(platine.bretter) > 1 else ''}")
            self._geaendert()
        self._starte(aufgabe, fertig, "Bauteile werden neu zugeordnet", kern=False, oben=True)

    def _gehaeuse_mittig(self):
        e, _ = self._anbau_aktuell()
        if e is not None and e.art == "gehaeuse":
            modell.um_platine(e, self.p.platine)
            self._anbau_bewegt(e)

    def _aufsetzen_auf(self, t):
        e, _ = self._anbau_aktuell()
        if e is None:
            return
        if t.art == "platine":
            a, b = t.kasten
            modell.aufsetzen(e, [*((a + b) / 2)[:2], a[2]], (0, 0, -1))
        elif t.kasten[1][2] > 0.05:
            modell.aufsetzen(e, [*t.mitte[:2], t.kasten[1][2]], (0, 0, 1))
        else:
            modell.aufsetzen(e, [*t.mitte[:2], t.kasten[0][2]], (0, 0, -1))
        self._anbau_bewegt(e)

    def _platzieren(self, an):
        e, _ = self._anbau_aktuell()
        self.platzieren = e if an else None
        if an:
            self.k_setzen.setChecked(False)
            self.b_markieren.setChecked(False)
            self.reiter.setCurrentIndex(0)
            self.status.setText("Auf die Fläche klicken, auf der die Kontaktseite liegen soll")

    # =================================================================== Klick, Auswahl, Bauteile
    def _geklickt(self, ort, n, stelle):
        t = self.p.teile[stelle] if stelle is not None else None
        self.klick = (t.nr, tuple(float(x) for x in ort)) if t is not None else None
        if self.b_markieren.isChecked() and self.arbeit is None:
            if t is not None and t.nummern is not None and t in self.p.platine.teile and t.art in ("bauteil", "platine"):
                self._markieren(t, ort)
            elif t is not None:
                self._teil_gewaehlt(t.nr)
                self.status.setText(f"„{t.name}“ ist schon als {modell.ARTEN[t.art]} eingetragen")
            return
        if self.platzieren is not None:
            e = self.platzieren
            if t is not None and t not in e.teile:
                modell.aufsetzen(e, ort, n)
                self.a_klick.setChecked(False)
                self._anbau_bewegt(e)
            return
        if self.setzen:
            self.k_setzen.setChecked(False)
            name = self._freier_name(t.name if t is not None and t.art == "bauteil" else "T")
            self.p.fuehler.append(Fuehler(name, tuple(float(x) for x in ort), t.nr if t is not None else None))
            self._punkte_neu()
            self._geaendert(ergebnis=False)
            return
        if t is not None:
            self._teil_gewaehlt(t.nr if t.nr != self.wahl else None)

    def _freier_name(self, basis):
        belegt = {f.name for f in self.p.fuehler}
        if basis != "T" and basis not in belegt:
            return basis
        n = 1
        while f"{basis}{'-' if basis != 'T' else ''}{n}" in belegt:
            n += 1
        return f"{basis}{'-' if basis != 'T' else ''}{n}"

    def _teil_gewaehlt(self, nr, von_liste=False):
        self.wahl = nr
        self.ansicht.waehle(self._stelle(nr) if nr is not None else None)
        self._auswahl_zeigen()
        if not von_liste:
            for i, (_, t) in enumerate(getattr(self, "anbau_teile", [])):
                if t.nr == nr and self.anbau_liste.currentRow() != i:
                    self.anbau_liste.setCurrentRow(i)
        self.tabelle.markiere(nr)

    def _auswahl_zeigen(self):
        i = self._stelle(self.wahl) if self.wahl is not None else None
        self.k_wahl.setVisible(i is not None)
        if i is None:
            return
        t = self.p.teile[i]
        self._sperre += 1
        self.w_name.setText(t.name + (f"  ·  {t.typ}" if t.typ and t.typ != t.name else ""))
        self.w_leistung.setValue(t.leistung)
        self.w_stoff.setEnabled(t.art != "platine")
        if t.art == "platine":
            self.w_stoff.clear()
            traeger = (t.aufbau or self.p.aufbau).traeger
            self.w_stoff.addItem(traeger, traeger)
        else:
            self._stoffliste(self.w_stoff, t.art, t.werkstoff)
        bt = t.art == "bauteil"
        for w in (self.w_art, self.w_art_name):
            w.setVisible(t.nummern is not None and (bt and t in self.p.platine.teile or t in self.p.platine.bretter[1:] or self._markierung(t.nr) is not None))
        self.w_art.waehle(t.art)
        for w in (self.w_anb, self.w_anb_name, self.w_vias, self.w_vias_name):
            w.setVisible(bt)
        self.w_anb.waehle(t.anbindung)
        self.w_vias.setValue(t.vias)
        self.w_grenze.setValue(t.grenze)
        herk = {"bild": "Leistung aus dem Wärmebild berechnet. ", "hand": "Leistung von Hand eingetragen. "}.get(t.quelle, "") if t.leistung else ""
        if self.erg is not None and i < len(self.erg.hoechst_ende):
            herk += f"Am Ende {grad(self.erg.hoechst_ende[i])}."
        self.w_temp.setText(herk)
        self.w_temp.setVisible(bool(herk))
        self._sperre -= 1

    def _auswahl_geaendert(self, *_):
        i = self._stelle(self.wahl) if self.wahl is not None else None
        if self._sperre or i is None:
            return
        t = self.p.teile[i]
        if abs(t.leistung - self.w_leistung.value()) > 1e-9:
            t.leistung, t.quelle = self.w_leistung.value(), "hand"
        t.grenze, t.vias = self.w_grenze.value(), self.w_vias.value()
        if t.art != "platine":
            t.werkstoff = self.w_stoff.currentData()
        if t.art == "bauteil":
            t.anbindung = self.w_anb.currentData()
        self._teile_geaendert()

    def _tabelle_geaendert(self):
        self._auswahl_zeigen()
        self._teile_geaendert(False)

    def _teile_geaendert(self, tabelle=True):
        if tabelle:
            self.tabelle.setze(self.p, self.erg)
        self._anbau_zeigen()
        self._kachel_leistung()
        self.bildansicht.update()
        self._geaendert()

    # =================================================================== Wärmebild
    def _farbbild(self, *_):
        b = self.p.bild
        if self._sperre or b is None or b.radiometrisch:
            return
        p = self.f_palette.currentData()
        if p:
            b.palette, b.tabelle = p, None
        elif b.tabelle is None:
            self.f_palette.waehle(b.palette)
            self.reiter.setCurrentIndex(1)
            self.w_balken.setChecked(True)
            self.status.setText("Rechteck über den Farbbalken im Bild ziehen")
        b.grenzen = (self.f_min.value(), max(self.f_max.value(), self.f_min.value() + 1))
        b.neu_rechnen()
        self._abgleich_weg()
        self._bild_zeigen()
        self._punkte_neu()

    def _balken_markiert(self, *r):
        self.w_balken.setChecked(False)
        b = self.p.bild
        try:
            b.tabelle = waermebild.skala_aus_streifen(b.farbbild, *r)
        except waermebild.BildFehler as e:
            self._melden(str(e))
            return
        b.neu_rechnen()
        self._abgleich_weg()
        self._bild_zeigen()
        self._punkte_neu()
        self.status.setText("Farbskala aus dem Bild übernommen. Links die Temperaturen an beiden Enden eintragen.")

    def _werkzeug(self, w):
        if w == bildansicht.PUNKT:
            self.w_balken.setChecked(False)
        elif w == bildansicht.BALKEN:
            self.w_punkt.setChecked(False)
        self.bildansicht.werkzeug_setzen(w)

    def _namen(self, an):
        self.bildansicht.namen = an
        self.bildansicht.update()

    def ausrichten_auto(self, melden=True, seite_suchen=True):
        if not (self.p.bild and self.p.platine):
            return
        teile, grund = self._bildteile(), ""
        if seite_suchen:
            self.p.seite, grund = ausrichten.seite_vorschlag(self.p.bild, self._rahmenbretter(), teile)
        self.p.ecken, t = ausrichten.vorschlag(self.p.bild, self._rahmenbretter(), teile, self.p.seite)
        self._ecken_neu()
        self.ansicht.seite_zeigen(self.p.seite)
        self.status.setText(f"Ausgerichtet: {t}. Das Bild liegt auf der {self._seitenname()}" + (f", {grund}" if grund else ". Zeigt das Bild die andere, im Reiter „Wärmebild“ auf „Andere Seite“ klicken" if seite_suchen else ""))

    def _bildteile(self) -> list:
        """Teile, die bei der Aufnahme dabei waren."""
        return [t for t in self.p.teile if t.art != "gehaeuse" and (t.art != "kuehlkoerper" or self.p.messung_mit_kk)]

    def _seitenname(self) -> str:
        return "Oberseite" if self.p.seite > 0 else "Unterseite"

    def _rahmen_gewaehlt(self, *_):
        if self._sperre or not self.p.platine:
            return
        alt = self._lage() if self.p.ecken is not None else None
        self.p.rahmen = self.m_rahmen.currentData()
        if alt is not None:                                            # die Ausrichtung bleibt, nur der Rahmen liegt um etwas anderes
            self.p.ecken = alt.ins_bild(ausrichten.platinenecken(self._rahmenbretter()))
            self._ecken_neu()

    def _ecken_neu(self):
        self._abgleich_weg()
        self._sperre += 1
        self.m_seite.waehle(self.p.seite)
        self._sperre -= 1
        self.bildansicht.setze(self.p.bild, self._rahmenbretter(), self.p.teile, self.p.ecken, self.p.seite, self.p.messung_mit_kk)
        self._messbild()
        self._fuehler_aus_marken()
        self._faerbungen()
        self._geaendert(ergebnis=False)

    def _ecken_gezogen(self):
        self.p.ecken, alt = self.bildansicht.ecken.copy(), self.p.seite
        self.p.seite = ausrichten.seite_aus_ecken(self.p.ecken)        # Bild und Seite passen so immer zusammen, nichts scheint durch die Platine
        self._ecken_neu()
        if self.p.seite != alt:
            self._seite_melden()
        else:
            self.status.setText("Ausrichtung geändert" + self._namen_daneben())

    def _ecken_drehen(self):
        if self.p.ecken is not None:
            self.p.ecken = ausrichten.drehen(self.p.ecken)
            self._ecken_neu()
            self.status.setText("Bild um 90° gedreht" + self._namen_daneben())

    def _seite_melden(self):
        self.ansicht.seite_zeigen(self.p.seite)
        self.status.setText(f"Das Bild liegt jetzt auf der {self._seitenname()} der Platine" + self._namen_daneben())

    def _namen_daneben(self) -> str:
        """Hinweis, wenn benannte Messpunkte weit neben ihren Bauteilen liegen: Dann stimmt die Seite oder die Drehung nicht."""
        paare, lage = ausrichten.paare_nach_namen(self.p.bild.marken, self._bildteile()), self._lage()
        if len(paare) < 2:
            return ""
        ab = np.linalg.norm(lage.auf_platine([self.p.bild.ort(m) for m, _ in paare]) - [t.mitte[:2] for _, t in paare], axis=1)
        if np.median(ab) < 0.12 * np.linalg.norm(np.ptp(lage.welt, 0)):
            return ""
        i = int(np.argmax(ab))
        return f". Achtung, die Namen der Messpunkte passen nicht dazu: {paare[i][0].name} liegt {ab[i]:.0f} mm neben seinem Bauteil"

    def _ecken_spiegeln(self):
        self._seite_wechseln(-self.p.seite)

    def _seite(self, *_):
        if not self._sperre:
            self._seite_wechseln(self.m_seite.currentData())

    def _seite_wechseln(self, seite):
        """Das Bild zeigt die andere Seite. Der Rahmen bleibt im Bild stehen, wo er ist."""
        self.p.seite = seite
        if self.p.bild is None or self.p.platine is None:
            return
        if self.p.ecken is None:
            self.ausrichten_auto(seite_suchen=False)
            return
        self.p.ecken = ausrichten.andere_seite(self.p.ecken, self.p.bild, self._rahmenbretter(), self._bildteile(), seite)
        self._ecken_neu()
        self._seite_melden()

    def _marken_geaendert(self):
        self._abgleich_weg()
        self._fuehler_aus_marken()
        self._bild_zeigen()
        self._geaendert(ergebnis=False)

    def _abgleich_weg(self):
        if self.abgleich is not None:
            self.abgleich = None
            self._messbild()
            self._faerbungen()
        self._bildtext()

    def _lage(self):
        return ausrichten.Ausrichtung(self.p.ecken, self._rahmenbretter(), self.p.seite)

    def _messbild(self):
        p = self.p
        if p.bild is None or p.ecken is None or p.platine is None:
            self.ansicht.messbild_setzen(None)
            return
        a = self.abgleich
        self.ansicht.messbild_setzen(Messbild(p.bild, self._lage(), a.netz if a else None, a.feld if a else None, p.messung_mit_kk))

    def _fuehler_aus_marken(self):
        """Zu jedem Messpunkt im Wärmebild gibt es einen Fühler an derselben Stelle des Modells."""
        p = self.p
        p.fuehler = [f for f in p.fuehler if not f.marke]
        if p.bild is not None and p.ecken is not None and p.platine is not None:
            lage, neu = self._lage(), []
            paare = {id(m): t for m, t in ausrichten.paare_nach_namen(p.bild.marken, p.teile)}
            for m in p.bild.marken:
                q = lage.auf_platine([p.bild.ort(m)])[0]
                t = paare.get(id(m))
                if t is not None and t.art == "bauteil" and not modell.sitzt_auf(t, p.platine.bretter, p.seite):
                    q, t = t.mitte[:2], None                           # Bauteil auf der abgewandten Seite: Gemessen wird die Platine davor
                t = t or modell.teil_unter(p.teile, *q, p.seite, ("bauteil", "kuehlkoerper") if p.messung_mit_kk else ("bauteil",))
                if t is not None:
                    c, d = t.kasten
                    q = np.clip(q, c[:2] + 0.2 * (d - c)[:2], d[:2] - 0.2 * (d - c)[:2])
                    h = d[2] if p.seite > 0 else c[2]
                elif (t := modell.brett_unter(p.platine.bretter, *q, p.seite)) is not None:
                    h = t.kasten[1][2] if p.seite > 0 else t.kasten[0][2]
                else:
                    continue
                neu.append(Fuehler(m.name, (float(q[0]), float(q[1]), float(h)), t.nr, m.name))
            p.fuehler = neu + p.fuehler
        self._punkte_neu()

    def leistungen_ermitteln(self, danach=None):
        p = self.p
        if self.arbeit or not (p.bild and p.platine):
            return
        if p.ecken is None:
            self.ausrichten_auto()
        lage = self._lage()
        tu = p.messung.temperatur(0.0)
        if p.bild.spanne()[1] - tu < 2:
            self._melden("Das Wärmebild ist kaum wärmer als die angegebene Lufttemperatur. Bitte „Luft bei Aufnahme“ prüfen.")
            return
        alt = [t for t in p.zusatz if t.quelle != "hand"]
        ohne = [t for t in p.teile if t not in alt]
        neue = quellen.fehlende_quellen(p.bild, lage, ohne, tu)
        teile = [*p.platine.teile, *(t for t in p.zusatz if t.quelle == "hand"), *neue]
        kont = p.kontakte()
        if p.messung_mit_kk:
            teile += [t if t.aktiv else replace(t, aktiv=True) for e in p.anbau if e.art == "kuehlkoerper" for t in e.teile]
        fest = {t.nr: t.leistung for t in teile if t.quelle == "hand" and t.leistung > 0 and t.art == "bauteil"}
        aufbau, mess, eigene, gesamt, bild = p.aufbau, p.messung, dict(p.eigene), p.gesamt or None, p.bild

        def aufgabe(ar):
            ar.melde(0.05, "Rechengitter für die Aufnahme")
            g = gitter.baue_gitter(teile, 90_000)
            n = waerme.Waermenetz(g, teile, aufbau, mess, kont, eigene)
            schritte = 3 if not gesamt else 11
            r = quellen.ermitteln(n, bild, lage, tu, gesamt, fest, ar.abbruch, lambda q: ar.melde(0.1 + 0.88 * min(q / schritte, 1), "Wärmequellen werden gesucht"))
            r.netz, r.neue = n, neue
            return r

        def fertig(r):
            p.zusatz = [t for t in p.zusatz if t.quelle == "hand"] + r.neue
            for t in p.teile:
                if t.nr in r.leistungen:
                    if t.nr not in fest:
                        t.leistung, t.quelle = r.leistungen[t.nr], "bild"
                elif t.quelle == "bild":
                    t.leistung, t.quelle = 0.0, ""
            for t in r.neue:
                t.quelle = "bild"
            p.h_faktor = r.h_faktor if gesamt else 1.0
            self.abgleich = r
            if r.neue or alt:
                self._modell_neu()
            self._fuehler_aus_marken()
            self._alles_zeigen()
            self._geaendert()
            self.farbe.waehle(ABWEICHUNG if r.streuung > 3 else MESSUNG)
            self._faerbung()
            self.reiter.setCurrentIndex(0)
            t = f"{watt(r.summe)} Verlustleistung aus dem Wärmebild berechnet"
            if r.neue:
                t += f". Für {', '.join(q.name for q in r.neue)} fehlt ein Bauteil in der STEP-Datei, dort heizt eine Ersatzquelle"
            self.status.setText(t)
            if danach:
                QTimer.singleShot(0, danach)
        self._starte(aufgabe, fertig, "Leistungen werden aus dem Wärmebild berechnet")

    # =================================================================== Messpunkte
    def _punkte_neu(self):
        """Fühler in der 3D-Ansicht und Tabelle neu aufbauen."""
        nach = {t.nr: i for i, t in enumerate(self.p.teile)}
        mess = {m.name: self.p.bild.wert(m) for m in self.p.bild.marken} if self.p.bild else {}
        self.p.fuehler = [f for f in self.p.fuehler if f.teil is None or f.teil in nach]
        self.ansicht.fuehler_setzen([(f.name, f.ort, nach.get(f.teil), grad(mess[f.marke]) if f.marke in mess else "") for f in self.p.fuehler])
        self.punkte.setRowCount(len(self.p.fuehler))
        for r, f in enumerate(self.p.fuehler):
            for s in range(4):
                q = QTableWidgetItem("")
                if s:
                    q.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                self.punkte.setItem(r, s, q)
            self.punkte.item(r, 0).setText(f.name)
            self.punkte.item(r, 0).setToolTip(f"x {z(f.ort[0], 1)}, y {z(f.ort[1], 1)}, z {z(f.ort[2], 1)} mm" + ("" if f.teil else ", freie Stelle"))
            self.punkte.item(r, 3).setText(z(mess[f.marke], 1) if f.marke in mess else "")
        n = len(self.p.fuehler)
        self.punkte.setVisible(n > 0)
        self.punkte.setFixedHeight(min(26 * n + 38, 26 * 12 + 38))
        self.punkt_text.setVisible(n == 0)
        self._punktwerte(True)
        self._diagramm()

    def _punktwerte(self, ende=False):
        if self.erg is None:
            for r in range(self.punkte.rowCount()):
                for s in (1, 2):
                    if self.punkte.item(r, s):
                        self.punkte.item(r, s).setText("–")
            return
        nach = {t.nr: i for i, t in enumerate(self.p.teile)}
        for r, f in enumerate(self.p.fuehler):
            p = np.array(f.ort) * 1e-3
            self.punkte.item(r, 1).setText(z(self.erg.messen(p, self.ansicht.zeit, nach.get(f.teil)), 1))
            if ende:
                self.punkte.item(r, 2).setText(z(self.erg.messen(p, -1.0, nach.get(f.teil)), 1))

    def _setzen(self, an):
        self.setzen = an
        if an:
            self.a_klick.setChecked(False)
            self.b_markieren.setChecked(False)
            self.reiter.setCurrentIndex(0)
            self.k_punkte.setChecked(True)
            self.status.setText("Auf die gewünschte Stelle klicken" + ("" if self.k_schnitt.isChecked() else ". Für das Innere und die Luft vorher „Schnitt“ einschalten"))

    def _punkt_menue(self, pos):
        r = self.punkte.rowAt(pos.y())
        if r < 0:
            return
        f = self.p.fuehler[r]
        m = QMenu(self)
        if f.marke:
            m.addAction("Im Wärmebild bearbeiten", lambda: self.reiter.setCurrentIndex(1))
        else:
            m.addAction("Bearbeiten …", lambda: self._punkt_bearbeiten(r))
            m.addAction("Löschen", lambda: self._punkt_weg(r))
        m.exec(self.punkte.viewport().mapToGlobal(pos))

    def _punkt_weg(self, r):
        del self.p.fuehler[r]
        self._punkte_neu()
        self._geaendert(ergebnis=False)

    def _punkt_bearbeiten(self, r):
        """Name und Koordinaten eines Fühlers; r = None legt einen neuen an."""
        f = self.p.fuehler[r] if r is not None else None
        if f is not None and f.marke:
            self.reiter.setCurrentIndex(1)
            return
        d = QDialog(self)
        d.setWindowTitle("Messpunkt")
        v = QVBoxLayout(d)
        v.setContentsMargins(18, 16, 18, 14)
        v.setSpacing(10)
        v.addWidget(text("Ursprung ist die Mitte der Platine, z = 0 ihre Oberseite. Die Temperatur gilt genau an dieser Stelle, im Körper oder in der Luft."))
        g = self._raster()
        n = QLineEdit(f.name if f else self._freier_name("T"))
        self._feld(g, 0, "Name", n)
        q = [Regler(-5000, 5000, f.ort[i] if f else (0, 0, 10)[i], 2, "mm") for i in range(3)]
        for i, w in enumerate(q):
            self._feld(g, i + 1, "XYZ"[i], w)
        v.addLayout(g)
        b = QDialogButtonBox()
        ok = b.addButton("Übernehmen", QDialogButtonBox.ButtonRole.AcceptRole)
        ok.setObjectName("Primaer")
        b.addButton("Abbrechen", QDialogButtonBox.ButtonRole.RejectRole)
        b.accepted.connect(d.accept)
        b.rejected.connect(d.reject)
        v.addWidget(b)
        theme.dunkle_titelleiste(d)
        if not d.exec():
            return
        ort = tuple(w.value() for w in q)
        neu = Fuehler(n.text().strip() or "T", ort, f.teil if f and np.allclose(f.ort, ort) else None)
        if f is None:
            self.p.fuehler.append(neu)
        else:
            self.p.fuehler[r] = neu
        self._punkte_neu()
        self._geaendert(ergebnis=False)

    # =================================================================== Simulation
    def auftrag(self) -> rechnung.Auftrag:
        from copy import copy, deepcopy
        p = self.p
        teile = []
        for t in p.teile:                                        # eigene Kopie, damit Eingaben während der Rechnung nichts durcheinanderbringen
            q = copy(t)
            q.stoffe = list(t.stoffe)
            teile.append(q)
        return rechnung.Auftrag(teile, p.aufbau, deepcopy(p.umgebung), deepcopy(p.leistung), p.kontakte(), dict(p.eigene), p.dauer, p.betriebswarm, p.genauigkeit,
                                p.stroemung, h_faktor=p.h_faktor)

    def simulieren(self):
        p = self.p
        if self.arbeit or not p.platine:
            return
        if sum(t.leistung for t in p.teile) <= 0 and p.umgebung.temperatur.fest:
            self._melden("Es ist noch keine Verlustleistung eingetragen. Entweder „Leistungen aus dem Bild berechnen“ oder im Reiter „Bauteile“ eintragen.")
            self.reiter.setCurrentIndex(3)
            return
        a = self.auftrag()
        self._starte(lambda ar: rechnung.rechne(a, ar.melde, ar.abbruch), self._simuliert, "Simulation läuft")

    def _simuliert(self, e):
        self.erg, self.veraltet, self.wahl = e, False, None
        self.ansicht.waehle(None, False)
        self.k_luft.setEnabled(e.luft_ende is not None)
        self.ansicht.ergebnis_setzen(e, False)
        self._faerbungen()
        if self.ansicht.modus not in (TEMP, FLUSS):
            self.farbe.waehle(TEMP)
        self._faerbung()
        if e.luft_ende is None:
            self.k_luft.setChecked(False)
        elif not self.k_luft.isChecked() and not self.k_fluss.isChecked() and not self.k_schnitt.isChecked():
            self.k_luft.setChecked(True)
        self.ansicht.schalten("schnitt", self.k_schnitt.isChecked(), False)
        self._chip(self.chip, "Ergebnis", "ChipAktiv")
        self._ergebnis_zeigen()
        self._auswahl_zeigen()
        self._endzustand()
        self.reiter.setCurrentIndex(0)
        self.status.setText(f"Simulation fertig: {dauer(e.zeiten[-1])} Verlauf, {z(e.netz.n, 0)} Zellen, {z(e.dauer, 0)} s Rechenzeit")

    def _ergebnis_zeigen(self):
        e = self.erg
        da = e is not None
        for w in (self.b_pdf, self.b_csv, self.b_video, self.zeit, self.b_spiel, self.b_ende, self.k_luft, self.k_fluss, self.k_schnitt):
            w.setEnabled(da)
        if da and e.luft_ende is None:
            self.k_luft.setEnabled(False)
        self.z_zeit.setVisible(True)
        self.k_pruef.setVisible(da)
        self.k_bilanz.setVisible(da)
        if not da:
            for k in (self.k_luft, self.k_fluss, self.k_schnitt, self.b_spiel):
                k.setChecked(False)
            self.urteil.setText("Noch keine Simulation")
            self.urteil.setStyleSheet("")
            self.urteil_text.setText("Platine laden, Leistungen eintragen oder aus dem Wärmebild berechnen und die Simulation starten." if not self.p.platine else
                                     "Umgebung und Leistungen prüfen, dann die Simulation starten.")
            for k in self.kacheln.values():
                k.setze("–")
            self._kachel_leistung()
            self.zeit_text.setText("")
            self.legende.setze(None, None, None)
            self.leg_luft.setze(None, None, None)
            self.tabelle.setze(self.p, None)
            self._punktwerte()
            self._diagramm()
            return
        teile = e.teile
        sp = np.fmax(np.nanmax(np.where(np.isnan(e.hoechst), -np.inf, e.hoechst), 1), np.nan_to_num(e.hoechst_ende, nan=-np.inf))
        i = int(np.argmax(sp))
        self.kacheln["max"].setze(grad(sp[i]), f"{teile[i].name}", theme.TEAL)
        b = [n for n, t in enumerate(teile) if t.art == "bauteil" and np.isfinite(sp[n])]
        if b:
            n = max(b, key=lambda n: sp[n])
            self.kacheln["teil"].setze(teile[n].name, grad(sp[n]))
        else:
            self.kacheln["teil"].setze("–")
        n = max(e.netz.bretter, key=lambda n: np.nan_to_num(sp[n], nan=-np.inf))
        self.kacheln["platine"].setze(grad(sp[n]), f"{z(sp[n] - e.ende_umgebung, 0)} K über Umgebung" + (f", {teile[n].name}" if len(e.netz.bretter) > 1 else ""))
        tau = e.zeitkonstante()
        self.kacheln["tau"].setze(dauer(tau) if np.isfinite(tau) else "–", "heißeste Stelle")
        an = [n for n, t in enumerate(teile) if t.art in ("kuehlkoerper", "gehaeuse") and np.isfinite(sp[n])]
        if an:
            n = max(an, key=lambda n: sp[n])
            self.kacheln["anbau"].setze(grad(sp[n]), teile[n].name)
        else:
            self.kacheln["anbau"].setze("–", "nicht vorhanden")
        self._kachel_leistung()
        # ---------------------------------------------- Prüfung
        lay = self.k_pruef.lay
        while lay.count():
            w = lay.takeAt(0).widget()
            if w:
                w.setParent(None)
                w.deleteLater()
        reserve = sorted(((t.grenze - sp[n], n, t) for n, t in enumerate(teile) if t.grenze and np.isfinite(sp[n]) and t.art != "kupfer"), key=lambda q: q[0])
        schlecht = [q for q in reserve if q[0] < 0]
        knapp = [q for q in reserve if 0 <= q[0] < 10]
        if schlecht:
            self.urteil.setText("ZU HEISS")
            self.urteil.setStyleSheet(f"color: {theme.ROT};")
            self.urteil_text.setText(f"{len(schlecht)} Teile liegen über ihrer zulässigen Temperatur." if len(schlecht) > 1 else f"{schlecht[0][2].name} liegt über der zulässigen Temperatur.")
        elif knapp:
            self.urteil.setText("KNAPP")
            self.urteil.setStyleSheet(f"color: {theme.AMBER};")
            self.urteil_text.setText(f"{knapp[0][2].name} hat nur {z(knapp[0][0], 0)} K Reserve bis zur zulässigen Temperatur.")
        else:
            self.urteil.setText("IN ORDNUNG")
            self.urteil.setStyleSheet(f"color: {theme.GRUEN};")
            self.urteil_text.setText(f"Alle Teile bleiben mindestens {z(reserve[0][0], 0)} K unter ihrer zulässigen Temperatur." if reserve else "")
        for r, n, t in (schlecht + knapp)[:10] or reserve[:4]:
            st = "kritisch" if r < 0 else "achtung" if r < 10 else "gut"
            q = Zeile(theme.STATUS_ZEICHEN[st], theme.STATUS[st], t.name, grad(sp[n]),
                      f"zulässig {z(t.grenze, 0)} °C, " + (f"{z(-r, 0)} K darüber" if r < 0 else f"{z(r, 0)} K Reserve"), True)
            q.setToolTip("Anklicken, um das Teil in der 3D-Ansicht hervorzuheben")
            q.geklickt.connect(lambda nr=t.nr, n=n: self._teil_gewaehlt(self.p.teile[n].nr if n < len(self.p.teile) else nr))
            lay.addWidget(q)
        lay.addWidget(text("Zulässige Werte sind Richtwerte und je Bauteil änderbar. Maßgeblich ist das Datenblatt."))
        # ---------------------------------------------- Bilanz
        q = e.bilanz_ende
        w = [("Luft (Konvektion)", q.konvektion), ("Strahlung", q.strahlung), ("Auflage", q.auflage), ("Luftaustausch", q.lueftung)]
        ges = max(sum(max(x, 0) for _, x in w), 1e-9)
        if e.auftrag.umgebung.ort == "isoliert":
            w[0] = ("durch die Dämmung", q.konvektion)
        elif e.auftrag.umgebung.ort == "wasser":
            w[0] = ("Wasser", q.konvektion)
        self.bilanz.setze([(n, max(x, 0) / ges, f"{watt(x)}  {z(x / ges * 100, 0)} %") for n, x in w if abs(x) > 0.002 * ges])
        t = "Im Endzustand."
        if e.luft_ende is not None:
            t += f" Schnellste Luft {z(e.luft_ende.vmax, 2)} m/s."
        if e.netz.raeume() and e.auftrag.umgebung.innenraum == "luft":
            m = e.netz.raum == max(e.netz.raeume(), key=lambda r: (e.netz.raum == r).sum())
            t += f" Luft im Gehäuse im Mittel {grad(float(np.average(e.ende[m], weights=e.netz.vol[m])))}."
        self.bilanz_text.setText(t)
        self.tabelle.setze(self.p, e)
        self._punktwerte(True)
        self._diagramm()

    def _kachel_leistung(self):
        p = sum(t.leistung for t in self.p.teile)
        n = sum(t.leistung > 0 for t in self.p.teile)
        self.kacheln["leistung"].setze(watt(p) if self.p.platine else "–", f"{n} Wärmequellen" if n != 1 else "1 Wärmequelle")

    # =================================================================== 3D-Bedienung
    def _faerbungen(self):
        """Nur Einfärbungen anbieten, für die Daten da sind."""
        m = self.ansicht.mess
        da = {MODELL: True, TEMP: self.erg is not None, FLUSS: self.erg is not None, MESSUNG: m is not None,
              NACHRECHNUNG: m is not None and m.feld is not None, ABWEICHUNG: m is not None and m.feld is not None}
        self.farbe.clear()
        for n, w in FAERBUNG:
            if da[w]:
                self.farbe.addItem(n, w)
        self.farbe.waehle(self.ansicht.modus)
        self._legenden()

    def _faerbung(self, *_):
        if self.farbe.currentData():
            self.ansicht.modus_setzen(self.farbe.currentData())
            self._legenden()

    def _legenden(self):
        self.legende.setze(*(self.ansicht.legende() or (None, None, None)))
        self.leg_luft.setze(*(self.ansicht.luftlegende() or (None, None, None)))

    def _schalter(self, was, an):
        self.ansicht.schalten(was, an)
        if was == "schnitt":
            self.z_schnitt.setVisible(an)
            self._schnitttext()
        self._legenden()

    def _schnitt(self, *_):
        self.ansicht.schnitt_setzen(self.sch_achse.currentData(), self.sch_lage.value() / 1000)
        self._schnitttext()

    def _schnitttext(self):
        self.sch_text.setText(f"{'XYZ'[self.ansicht.schnitt_achse]} {z(self.ansicht.schnittort() * 1e3, 1)} mm")

    def _gehaeuse_deckung(self, w):
        self.ansicht.gehaeuse_deckung = max(w / 100, 0.03)
        self.ansicht._sichtbarkeit()
        self.ansicht.zeichne()

    def _palette(self, n):
        self.ansicht.palette = n
        self.ansicht.einfaerben()
        self.ansicht._schnitt_malen()
        self.ansicht.zeichne()
        self._legenden()

    def _farbgrenzen(self):
        d = QDialog(self)
        d.setWindowTitle("Farbgrenzen")
        v = QVBoxLayout(d)
        v.setContentsMargins(18, 16, 18, 14)
        v.setSpacing(10)
        a, b = self.ansicht.bereich or (self.ansicht.grenzen() if self.ansicht.modus == TEMP else (20.0, 80.0))
        auto = QCheckBox("automatisch (kälteste und heißeste Stelle des ganzen Verlaufs)")
        auto.setChecked(self.ansicht.bereich is None)
        u, o = Regler(-200, 2000, a, 1, "°C"), Regler(-200, 2000, b, 1, "°C")
        for q in (u, o):
            q.setEnabled(not auto.isChecked())
            auto.toggled.connect(lambda an, q=q: q.setEnabled(not an))
        v.addWidget(auto)
        g = self._raster()
        self._feld(g, 0, "von / bis", u, o)
        v.addLayout(g)
        k = QDialogButtonBox()
        ok = k.addButton("Übernehmen", QDialogButtonBox.ButtonRole.AcceptRole)
        ok.setObjectName("Primaer")
        k.accepted.connect(d.accept)
        v.addWidget(k)
        theme.dunkle_titelleiste(d)
        if d.exec():
            self.ansicht.bereich = None if auto.isChecked() else (u.value(), max(o.value(), u.value() + 0.5))
            self._palette(self.ansicht.palette)

    def _zeit_setzen(self, t):
        """Zeit in Leiste, Text, Tabelle und Diagramm zeigen."""
        self._sperre += 1
        if t >= 0:
            self.zeit.setValue(int(round(2000 * t / max(self.erg.zeiten[-1], 1e-9))))
        else:
            self.zeit.setValue(2000)
        self._sperre -= 1
        self.zeit_text.setText("Endzustand" if t < 0 else f"{dauer(t)}")
        self.diagramm.zeit(t if t >= 0 else None)
        self._punktwerte()

    def _zeit(self, w):
        if self._sperre or self.erg is None:
            return
        t = w / 2000 * float(self.erg.zeiten[-1])
        self.ansicht.zeit_setzen(t)
        self._zeit_setzen(t)

    def _zeit_laeuft(self, t):
        if self.erg is not None:
            self._zeit_setzen(t)
            if self.ansicht.modus == FLUSS:
                self._legenden()

    def _zeit_aus_diagramm(self, t):
        if self.erg is not None:
            self.ansicht.zeit_setzen(t)
            self._zeit_setzen(t)

    def _spiel(self, an):
        self.b_spiel.setText("❚❚" if an else "▶")
        self.ansicht.spielen(an)

    def _endzustand(self):
        if self.erg is not None:
            self.b_spiel.setChecked(False)
            self.ansicht.zeit_setzen(-1.0)
            self._zeit_setzen(-1.0)
            self._legenden()

    def _reiter(self, i):
        self.b_bild.setVisible(i in (0, 2))
        self.b_video.setVisible(i == 0)

    # =================================================================== Diagramm
    def reihen(self, art) -> tuple:
        """(Reihen, Grenzen) für das Zeitdiagramm."""
        e = self.erg
        r, g = [], []
        if art == "punkte":
            nach = {t.nr: i for i, t in enumerate(self.p.teile)}
            alle = [(f, np.array(f.ort) * 1e-3, nach.get(f.teil)) for f in self.p.fuehler]
            if len(alle) > 6:                                    # eigene Fühler zuerst, dann die heißesten
                alle.sort(key=lambda q: (bool(q[0].marke), -e.messen(q[1], -1.0, q[2])))
            for n, (f, p, t) in enumerate(alle[:6]):
                r.append((e.zeiten, e.verlauf(p, t), f.name, theme.REIHEN[n], False))
        else:
            wahl = [i for i, t in enumerate(e.teile) if (t.art == "bauteil") == (art == "teile") and t.art not in ("platine", "kupfer") and np.isfinite(e.hoechst_ende[i])]
            wahl = sorted(wahl, key=lambda i: -np.nanmax(e.hoechst[i]))[:5]
            if art == "teile":
                wahl = wahl[:max(6 - len(e.netz.bretter), 3)] + e.netz.bretter[:3]
            for n, i in enumerate(wahl):
                r.append((e.zeiten, e.hoechst[i], e.teile[i].name, theme.REIHEN[n], False))
            gr = {e.teile[i].grenze for i in wahl if i not in e.netz.bretter and e.teile[i].grenze}
            if gr:
                g.append((min(gr), f"zulässig {z(min(gr), 0)} °C"))
        if r:
            r.append((e.zeiten, e.umgebung, "Umgebung", theme.TEXT_GEDAEMPFT, True))
        return r, g

    def _diagramm(self, *_):
        if self.erg is None:
            self.diagramm.setze([])
            return
        r, g = self.reihen(self.dg_wahl.currentData())
        self.diagramm.leer = {"punkte": "Noch keine Messpunkte. „+ Messpunkt“ über der 3D-Ansicht setzt welche.", "anbau": "Kein Kühlkörper und kein Gehäuse vorhanden."}.get(
            self.dg_wahl.currentData(), "")
        self.diagramm.setze(r, g)

    # =================================================================== Ausgabe
    def _ziel(self, titel, endung, filt):
        n = self.p.platine.name if self.p.platine else "Platine"
        p, _ = QFileDialog.getSaveFileName(self, titel, os.path.join(self._ordner(), n + endung), filt)
        if p:
            self._ordner(p)
            if not os.path.splitext(p)[1]:
                p += endung[endung.rfind("."):]
        return p

    def _bild_sichern(self):
        if not (p := self._ziel("Bild speichern", "-Ansicht.png", "PNG-Bild (*.png)")):
            return
        if self.reiter.currentIndex() == 2:
            self.diagramm.grab().save(p)
        else:
            self.ansichtsbild(p, (2400, 1500))
        self.status.setText(f"Bild gespeichert: {os.path.basename(p)}")

    def ansichtsbild(self, pfad, groesse, hell=False):
        """3D-Ansicht mit Beschriftung und Farbskala in eine Bilddatei."""
        from PySide6.QtGui import QImage
        a = self.ansicht.kopie(*groesse)
        a.laeuft = False
        if self.erg is not None and (a.zeige["luft"] or a.zeige["fluss"]):
            for _ in range(20):
                a.weiter(0.033)
        leg = (a.luftlegende(), a.legende())
        b = video.beschriften(a.pixel(), a.titeltext, leg, a.mass, groesse)
        a.schliessen()
        QImage(b.data, b.shape[1], b.shape[0], 4 * b.shape[1], QImage.Format.Format_RGB32).copy().save(pfad)

    def _video(self):
        if self.erg is None:
            return
        d = video.VideoFenster(self, self.einst)
        if not d.exec():
            return
        endung = d.art.currentData()
        p = self._ziel("Video speichern", "-Erwaermung" + endung, "Video (*.mp4 *.mov)")
        if p:
            self.b_spiel.setChecked(False)
            if self.video_schreiben(p, **d.werte()):
                self.status.setText(f"Video gespeichert: {os.path.basename(p)}")

    def video_schreiben(self, pfad, **werte) -> bool:
        f = QProgressDialog("Video wird aufgenommen …", "Abbrechen", 0, 100, self)
        f.setWindowTitle("Video")
        f.setWindowModality(Qt.WindowModality.WindowModal)
        f.setMinimumDuration(0)
        f.setMinimumWidth(380)
        theme.dunkle_titelleiste(f)
        try:
            return video.aufnehmen(self.ansicht, pfad, melde=lambda i, n: f.setValue(int(100 * i / n)), abbruch=f.wasCanceled, **werte)
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            self._melden("Das Video konnte nicht geschrieben werden.\n" + fehlertext(e))
            return False
        finally:
            f.close()

    def _csv(self):
        from . import bericht
        if self.erg is not None and (p := self._ziel("Werte speichern", "-Werte.csv", "CSV-Tabelle (*.csv)")):
            self._schreiben(lambda: bericht.csv_schreiben(self, p), p)

    def _pdf(self):
        from . import bericht
        if self.erg is not None and (p := self._ziel("Bericht speichern", "-Bericht.pdf", "PDF-Datei (*.pdf)")):
            if self._schreiben(lambda: bericht.pdf_schreiben(self, p), p):
                QDesktopServices.openUrl(QUrl.fromLocalFile(p))

    def _schreiben(self, tu, p) -> bool:
        try:
            tu()
        except OSError as e:
            self._melden(f"„{os.path.basename(p)}“ lässt sich nicht schreiben. Ist die Datei noch geöffnet?\n({e.strerror or e})")
            return False
        self.status.setText(f"Gespeichert: {os.path.basename(p)}")
        return True

    # =================================================================== Hintergrundarbeit
    def _starte(self, aufgabe, fertig, titel, kern=True, oben=False):
        if self.arbeit is not None:
            return
        a = self.arbeit = Arbeit(aufgabe, self, kern)
        self._chip(self.chip, titel, "ChipArbeit")
        self.balken.setValue(0)
        self.balken_text.setText(titel)
        (self.lauf_oben if oben else self.lauf_unten).addWidget(self.lauf_kasten)
        self.lauf_kasten.show()
        self.b_start.setVisible(oben)
        self.b_start.setEnabled(False)
        if oben:
            self.rolle_links.verticalScrollBar().setValue(0)
        self.b_ermitteln.setEnabled(False)
        a.fortschritt.connect(self._fortschritt)

        def ende(r):
            self._ende()
            fertig(r)
        a.fertig.connect(ende)
        a.fehler.connect(self._fehler)
        a.start()

    def _ende(self):
        a, self.arbeit = self.arbeit, None
        if a is not None:
            a.wait()
            a.deleteLater()
        self.lauf_kasten.hide()
        self.b_start.show()
        self._platine_zeigen()
        self._chip(self.chip, *(("Eingaben geändert, neu rechnen", "ChipArbeit") if self.veraltet else ("Ergebnis", "ChipAktiv") if self.erg else ("Bereit", "Chip")))

    def _fortschritt(self, a, t):
        self.balken.setValue(int(1000 * a))
        self.balken_text.setText(t)
        self.status.setText(t)

    def _fehler(self, t):
        self._ende()
        if t:
            self._chip(self.chip, "Fehler", "ChipFehler")
            self.status.setText(t.split("\n")[0])
            self._melden(t)
        else:
            self.status.setText("Abgebrochen")

    def _melden(self, t):
        QMessageBox.warning(self, APP_NAME, t)

    def unerwartet(self, e):
        """Fehler außerhalb der Hintergrundarbeit."""
        self._melden(fehlertext(e))

    def _abbrechen(self):
        if self.arbeit is not None:
            self.arbeit.gestoppt = True
            self.balken_text.setText("Wird abgebrochen …")

    def vorbereiten(self):
        """Übersetzt die Rechenfunktionen im Hintergrund, während die ersten Dateien ausgesucht werden."""
        from ..kern.vorlauf import uebersetzen
        a = Arbeit.vorlauf = Arbeit(uebersetzen, self)
        a.start(QThread.Priority.LowPriority)

    # =================================================================== Fenster
    def dragEnterEvent(self, ev):
        if ev.mimeData().hasUrls() and self.arbeit is None:
            ev.acceptProposedAction()
            self.ab_platine.aktiv(True)
            self.ab_bild.aktiv(True)

    def _ablage_aus(self):
        self.ab_platine.aktiv(False)
        self.ab_bild.aktiv(False)

    def dragLeaveEvent(self, _):
        self._ablage_aus()

    def dropEvent(self, ev):
        self._ablage_aus()
        pfade = [u.toLocalFile() for u in ev.mimeData().urls() if u.isLocalFile()]
        ev.acceptProposedAction()
        if pfade:
            self._ordner(pfade[0])
            QTimer.singleShot(0, lambda: self.oeffne(pfade))

    def closeEvent(self, ev):
        if not self._sichern_fragen():
            ev.ignore()
            return
        if self.arbeit is not None:
            self.arbeit.gestoppt = True
            self.arbeit.wait(8000)
        if Arbeit.vorlauf is not None:
            Arbeit.vorlauf.gestoppt = True
            Arbeit.vorlauf.wait(20000)
        self.ansicht.uhr.stop()
        self.einst.setValue("fenster", self.saveGeometry())
        super().closeEvent(ev)

    def showEvent(self, ev):
        super().showEvent(ev)
        theme.dunkle_titelleiste(self)
