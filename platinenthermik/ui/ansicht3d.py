"""3D-Ansicht (VTK in Qt): Platine, Kühlkörper, Gehäuse, Temperaturen, Schnitt, Luftströmung, Wärmefluss, Messpunkte."""
from __future__ import annotations

import time
from dataclasses import dataclass, field, replace

import numpy as np
from numba import njit
from PySide6.QtCore import QTimer, Signal
from PySide6.QtWidgets import QVBoxLayout, QWidget

import vtkmodules.qt
vtkmodules.qt.PyQtImpl = "PySide6"
from vtkmodules.qt.QVTKRenderWindowInteractor import QVTKRenderWindowInteractor  # noqa: E402

import vtkmodules.vtkInteractionStyle  # noqa: F401,E402
import vtkmodules.vtkRenderingFreeType  # noqa: F401,E402
import vtkmodules.vtkRenderingOpenGL2  # noqa: F401,E402
from vtkmodules.util import numpy_support as nps  # noqa: E402
from vtkmodules.vtkCommonCore import vtkPoints, vtkUnsignedCharArray  # noqa: E402
from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPlane, vtkPolyData  # noqa: E402
from vtkmodules.vtkFiltersSources import vtkSphereSource  # noqa: E402
from vtkmodules.vtkInteractionStyle import vtkInteractorStyleTrackballCamera  # noqa: E402
from vtkmodules.vtkIOImage import vtkPNGWriter  # noqa: E402
from vtkmodules.vtkRenderingCore import (  # noqa: E402
    vtkActor, vtkBillboardTextActor3D, vtkCellPicker, vtkPolyDataMapper, vtkRenderer, vtkRenderWindow, vtkTextActor, vtkWindowToImageFilter,
)

from ..kern import anzeigenetz  # noqa: E402
from ..kern.ablesen import Ableser  # noqa: E402
from ..kern.sicht import verdeckt  # noqa: E402
from ..kern.zahlen import dauer, grad, z  # noqa: E402
from . import theme  # noqa: E402
from .bildflaeche import ALS_BILD, Bildflaeche  # noqa: E402

N_LUFT, N_WAERME, SCHWEIF = 2600, 1500, 12
BILD = 0.033                                 # s je Bild der Anzeige
NACHLAUF = 1.4                               # s, die das letzte Bild stehen bleibt, bevor es von vorn beginnt
MODELL, TEMP, FLUSS, MESSUNG, NACHRECHNUNG, ABWEICHUNG = "modell", "temp", "fluss", "messung", "nachrechnung", "abweichung"
GRAU = (96, 104, 116)


def farbtafel(skala) -> np.ndarray:
    x = np.linspace(0, 1, 256)
    st = [s for s, _ in skala]
    f = np.array([theme.rgb(c) for _, c in skala]) * 255
    return np.stack([np.interp(x, st, f[:, k]) for k in range(3)], -1).astype(np.uint8)


def farben(werte, skala, a, b, leer=GRAU) -> np.ndarray:
    """Werte -> RGB uint8; NaN bekommt die Farbe ``leer``."""
    q = (np.asarray(werte, np.float32) - a) / max(b - a, 1e-9)
    ok = np.isfinite(q)
    aus = farbtafel(skala)[(np.clip(np.where(ok, q, 0), 0, 1) * 255).astype(np.uint8)]
    if not ok.all():
        aus[~ok] = leer
    return aus


def _punkte(p) -> vtkPoints:
    v = vtkPoints()
    v.SetData(nps.numpy_to_vtk(np.ascontiguousarray(p, np.float32), deep=True))
    return v


def _zellen(laenge, zahl, ecken=None) -> vtkCellArray:
    c = vtkCellArray()
    off = np.arange(zahl + 1, dtype=np.int64) * laenge
    con = np.arange(zahl * laenge, dtype=np.int64) if ecken is None else np.ascontiguousarray(ecken, np.int64).ravel()
    c.SetData(nps.numpy_to_vtkIdTypeArray(off, deep=True), nps.numpy_to_vtkIdTypeArray(con, deep=True))
    return c


def _faerben(poly, werte):
    a = nps.numpy_to_vtk(np.ascontiguousarray(werte, np.uint8), deep=True, array_type=3)
    a.SetName("Farbe")
    poly.GetPointData().SetScalars(a)
    poly.Modified()


@dataclass
class Gruppe:
    """Teile, die zusammen gezeichnet werden (Platine mit Bauteilen, Kühlkörper, Gehäuse)."""
    art: str
    punkte: np.ndarray
    normalen: np.ndarray
    zellen: np.ndarray
    kanten: np.ndarray
    vt: np.ndarray                           # Teil je Punkt
    ct: np.ndarray                           # Teil je Dreieck
    kt: np.ndarray                           # Teil je Kante
    leser: object = None
    leser_mess: object = None


def vorbereiten(teile, vorrat=None) -> list:
    """Anzeigenetze aller Teile (ohne VTK, für den Hintergrund). Reihenfolge und Nummern wie in ``teile``.

    vorrat: Wörterbuch mit den Netzen vom letzten Mal; Gruppen, deren Teile unverändert sind, werden daraus übernommen.
    """
    vorrat = {} if vorrat is None else vorrat
    k = np.array([t.kasten for t in teile if t.aktiv]) * 1e-3
    gr = float(np.linalg.norm(k[:, 1].max(0) - k[:, 0].min(0)))
    aus = []
    for art, welche in (("platine", ("platine", "bauteil", "kupfer")), ("kuehlkoerper", ("kuehlkoerper",)), ("gehaeuse", ("gehaeuse",))):
        n = [(i, t) for i, t in enumerate(teile) if t.art in welche and t.aktiv]
        if not n:
            continue
        kennung = tuple((i, t.nr, id(t.dreiecke)) for i, t in n)
        if vorrat.get(art, (None,))[0] == kennung:
            g = vorrat[art][1]
            aus.append(Gruppe(art, g.punkte, g.normalen, g.zellen, g.kanten, g.vt, g.ct, g.kt))
            continue
        pu, no, ze, ka, vt, ct, kt, ab = [], [], [], [], [], [], [], 0
        _, alt, _, stuecke, alt_gr = vorrat.get(art) or (None, None, None, {}, 0.0)
        wo, zahl_z, zahl_k = {}, 0, 0
        for i, t in n:
            if (s := stuecke.get(t.nr)) is not None and s[0] is t.dreiecke and alt_gr == gr and s[1] == t.art:      # unverändert: aus der alten Ansicht
                _, _, (p0, p1), (z0, z1), (k0, k1) = s
                pu.append(alt.punkte[p0:p1])
                no.append(alt.normalen[p0:p1])
                ze.append(alt.zellen[z0:z1] - p0 + ab)
                ka.append(alt.kanten[k0:k1])
                vt.append(np.full(p1 - p0, i, np.int32))
                ct.append(np.full(z1 - z0, i, np.int32))
                kt.append(np.full(k1 - k0, i, np.int32))
                wo[t.nr] = t.dreiecke, t.art, (ab, ab + p1 - p0), (zahl_z, zahl_z + z1 - z0), (zahl_k, zahl_k + k1 - k0)
                ab, zahl_z, zahl_k = ab + p1 - p0, zahl_z + z1 - z0, zahl_k + k1 - k0
                continue
            beginn = ab, zahl_z, zahl_k
            d = t.dreiecke * 1e-3
            a, b = t.kasten
            eigen = float(np.linalg.norm(b - a)) * 1e-3
            weite = gr / 120 if t.art == "platine" else max(min(eigen / 6, gr / 90), 0.3e-3)
            # dünne Stifte bekommen keine Kantenlinien, sie wären sonst ganz schwarz
            lo, hi = np.full((len(t.volumen), 3), np.inf), np.full((len(t.volumen), 3), -np.inf)
            np.minimum.at(lo, t.koerper, d.min(1))
            np.maximum.at(hi, t.koerper, d.max(1))
            duenn = (np.sort(hi - lo, 1)[:, 1] < 0.011 * gr)[t.koerper]
            for wahl, mit_kanten in ((~duenn, True), (duenn, False)):
                if not wahl.any():
                    continue
                q = anzeigenetz.aufbereiten(d[wahl], weite, 260_000)
                pu.append(q.punkte)
                no.append(q.normalen)
                ze.append(q.zellen + ab)
                vt.append(np.full(len(q.punkte), i, np.int32))
                ct.append(np.full(len(q.zellen), i, np.int32))
                if mit_kanten:
                    ka.append(q.kanten)
                    kt.append(np.full(len(q.kanten), i, np.int32))
                    zahl_k += len(q.kanten)
                ab += len(q.punkte)
                zahl_z += len(q.zellen)
            wo[t.nr] = t.dreiecke, t.art, (beginn[0], ab), (beginn[1], zahl_z), (beginn[2], zahl_k)
        ka, kt = ka or [np.zeros((0, 2, 3), np.float32)], kt or [np.zeros(0, np.int32)]
        aus.append(Gruppe(art, *(np.concatenate(x) for x in (pu, no, ze, ka, vt, ct, kt))))
        # die Dreiecke festhalten, sonst könnte ihre Kennung neu vergeben werden
        vorrat[art] = kennung, aus[-1], [t.dreiecke for _, t in n], wo, gr
    return aus


def leser_bauen(gruppe: Gruppe, netz, teile) -> Ableser:
    """Verknüpft die Punkte des Anzeigenetzes mit den Zellen ihres Teils. Teile, die das Gitter nicht auflöst, zeigen die Platine darunter."""
    nach = {t.nr: i for i, t in enumerate(netz.teile)}
    brett = [netz.bretter[min(t.brett, len(netz.bretter) - 1)] for t in teile]
    ersatz = np.array([b if t.art == "kupfer" else nach.get(t.nr, b) for t, b in zip(teile, brett)], np.int32)
    p = gruppe.punkte.astype(np.float64)
    a = Ableser(netz, p, ersatz[gruppe.vt])
    if not a.ok.all():                                    # weit weg von der nächsten Zelle (dünne Stifte): nächste Zelle desselben Teils suchen
        from scipy.spatial import cKDTree
        g = netz.g
        i, j, k = netz.zelle.T
        orte = np.stack([m[q] for m, q in zip(g.mitten(), (i, j, k))], 1)
        for nr in np.unique(gruppe.vt[~a.ok]):
            f = np.flatnonzero(~a.ok & (gruppe.vt == nr))
            c = np.flatnonzero(netz.teil == ersatz[nr])
            c = c if len(c) else np.flatnonzero(netz.teil == brett[nr])
            c = c if len(c) else np.flatnonzero(netz.teil == netz.brett)
            a.ix[f, 0], a.w[f, 0] = c[cKDTree(orte[c]).query(p[f])[1]], 1.0
        a.ok[:] = True
    return a


@dataclass
class Messbild:
    """Wärmebild, Lage und Nachrechnung für die Darstellung auf der Platine."""
    bild: object
    lage: object
    netz: object = None
    feld: np.ndarray | None = None
    mit_kk: bool = False                     # Kühlkörper war bei der Aufnahme montiert
    leser: dict = field(default_factory=dict)


@njit(cache=True, nogil=True)
def _waermeschritt(p, alter, x, y, z_, idx, luft, q, qref, weg, tempo):
    """Wärmeteilchen ein Stück entlang des Wärmestroms bewegen. alter = 1e3, wenn es die Oberfläche erreicht hat."""
    for n_ in range(len(p)):
        n = np.int64(n_)
        i = np.searchsorted(x, p[n, 0], side="right") - 1
        j = np.searchsorted(y, p[n, 1], side="right") - 1
        k = np.searchsorted(z_, p[n, 2], side="right") - 1
        if i < 0 or j < 0 or k < 0 or i >= len(x) - 1 or j >= len(y) - 1 or k >= len(z_) - 1:
            alter[n] = 1e3
            continue
        c = idx[i, j, k]
        if c < 0 or luft[c]:
            alter[n] = 1e3
            continue
        b = np.sqrt(q[c, 0] ** 2 + q[c, 1] ** 2 + q[c, 2] ** 2)
        tempo[n] = b
        if b < 1e-6 * qref:
            continue
        s = weg * min(max((b / qref) ** 0.35, 0.18), 1.3) / b
        for a in range(3):
            p[n, a] += q[c, a] * s


class Ansicht3D(QWidget):
    geklickt = Signal(object, object, object)            # Punkt [mm], Normale, Teilenummer oder None (Schnittebene)
    zeit_geaendert = Signal(float)

    def __init__(self, unsichtbar=None):
        """unsichtbar: (Breite, Höhe) – zeichnet ohne Fenster in ein Bild dieser Größe (für die Videoaufnahme)."""
        super().__init__()
        self.mass = min(unsichtbar[0] / 1200, unsichtbar[1] / 720) if unsichtbar else 1.0
        if unsichtbar:
            self.vtk = self.iren = None
            self.rw = vtkRenderWindow()
            self.rw.SetOffScreenRendering(1)
            self.rw.SetSize(*unsichtbar)
        else:
            lay = QVBoxLayout(self)
            lay.setContentsMargins(0, 0, 0, 0)
            self.vtk = Bildflaeche(self) if ALS_BILD else QVTKRenderWindowInteractor(self)
            lay.addWidget(self.vtk)
            self.rw = self.vtk.GetRenderWindow()
        self.strich = self.mass * (self.devicePixelRatioF() if ALS_BILD and not unsichtbar else 1.0)
        self.ren = vtkRenderer()
        self.ren.SetBackground(*theme.rgb("#0B0E12"))
        self.ren.SetBackground2(*theme.rgb("#1A2028"))
        self.ren.GradientBackgroundOn()
        self.ren.SetUseFXAA(True)
        self.rw.SetMultiSamples(0)
        self.rw.AddRenderer(self.ren)
        self.vorn = vtkRenderer()                        # zweite Ebene: Beschriftungen und Wärmefluss liegen immer vor dem Modell
        self.vorn.SetLayer(1)
        self.vorn.InteractiveOff()
        self.vorn.SetActiveCamera(self.ren.GetActiveCamera())
        self.rw.SetNumberOfLayers(2)
        self.rw.AddRenderer(self.vorn)
        if not unsichtbar:
            self.iren = self.rw.GetInteractor()
            self.stil = vtkInteractorStyleTrackballCamera()
            self.iren.SetInteractorStyle(self.stil)
            self.stil.AddObserver("LeftButtonPressEvent", self._druck)
            self.stil.AddObserver("LeftButtonReleaseEvent", self._los)
            self.stil.AddObserver("EndInteractionEvent", lambda *_: self._schnittseite())
        self.bereit = bool(unsichtbar)                   # vor ``starten`` wird nicht gezeichnet
        self.sucher = vtkCellPicker()
        self.sucher.SetTolerance(0.0006)
        self._start = None

        self.hinweis = self._textfeld(20, theme.TEXT_GEDAEMPFT, True)
        self.hinweis.SetInput("Platine als STEP-Datei hierher ziehen\noder links ein Beispiel laden")
        self.hinweis.SetPosition(0.5, 0.5)
        self.ren.AddViewProp(self.hinweis)
        self.titel = self._textfeld(15, theme.TEXT, False)
        self.titel.SetPosition(0.015, 0.98)
        self.titel.VisibilityOff()
        self.vorn.AddViewProp(self.titel)

        self.gruppen, self.aktoren, self.kanten, self.vorrat = [], [], [], {}
        self.teile, self.erg, self.mess = [], None, None
        self.lo, self.hi, self.gr = np.zeros(3), np.ones(3) * 0.1, 0.17
        self.auf = np.array([0, 0, 1.0])
        self.modus = MODELL
        self.palette = "Glut"
        self.bereich = None                              # feste Farbgrenzen oder None
        self.zeige = dict(luft=False, fluss=False, schnitt=False, gehaeuse=True, kuehlkoerper=True, bauteile=True, kanten=True, punkte=True)
        self.gehaeuse_deckung = 0.18
        self.schnitt_achse, self.schnitt_lage = 1, 0.5
        self.zeit = -1.0                                 # s, -1 = Endzustand
        self.laeuft = False
        self.laufzeit = 14.0                             # s für den ganzen Verlauf
        self.lufttempo = 0.45
        self.pause = 0.0
        self.takt, self.zuletzt = 0, 0.0
        self.fuehler = []                                # (Name, Punkt m, Teil oder None, Text)
        self.schilder, self._werte = [], []
        self.wahl = None
        self.a_wahl = self._aktor(self.vorn, breite=2.0)
        self.a_wahl.GetProperty().SetColor(*theme.rgb(theme.TEAL))
        self.a_wahl.GetMapper().ScalarVisibilityOff()
        self.a_luft = self._aktor(self.ren, breite=1.7)
        self.a_fluss = self._aktor(self.vorn, breite=2.0)
        self.a_schnitt = self._aktor(self.ren, waehlbar=True)
        self.a_schnittluft = self._aktor(self.ren, waehlbar=True)
        self.ebene = vtkPlane()
        self._schnitt = self._luft = self._waerme = None
        self._blick = ("", np.zeros(3))
        self._verdeckt = None, {}
        self.titeltext = ""
        self.uhr = QTimer(self)
        self.uhr.setInterval(33)
        self.uhr.timeout.connect(self._tick)

    # ------------------------------------------------------------------ Grundgerüst
    def _textfeld(self, groesse, farbe, mitte):
        a = vtkTextActor()
        t = a.GetTextProperty()
        t.SetFontSize(int(groesse * self.mass))
        t.SetColor(*theme.rgb(farbe))
        t.SetLineSpacing(1.35)
        if mitte:
            t.SetJustificationToCentered()
            t.SetVerticalJustificationToCentered()
        else:
            t.SetVerticalJustificationToTop()
        a.GetPositionCoordinate().SetCoordinateSystemToNormalizedViewport()
        return a

    def _aktor(self, ren, breite=1.0, waehlbar=False):
        m = vtkPolyDataMapper()
        m.SetInputData(vtkPolyData())
        m.SetColorModeToDirectScalars()
        a = vtkActor()
        a.SetMapper(m)
        a.SetPickable(waehlbar)
        q = a.GetProperty()
        q.SetLineWidth(breite * self.strich)
        q.LightingOff()
        a.VisibilityOff()
        ren.AddActor(a)
        return a

    def starten(self):
        self.bereit = True
        if ALS_BILD:
            self.vtk.starten()
            return
        self.vtk.Initialize()
        self.vtk.Start()

    def zeichne(self):
        if not self.bereit:
            return
        if self.gruppen:
            r = 2.2 * self.gr
            self.ren.ResetCameraClippingRange([float(x) for a, b in zip(self.lo, self.hi) for x in (a - r, b + r)])
            self._schilder_ordnen()
        if ALS_BILD and self.vtk is not None:
            self.vtk.auffrischen()
        else:
            self.rw.Render()

    # ------------------------------------------------------------------ Modell
    def modell_setzen(self, teile, gruppen=None, kamera=True, auf=None):
        self.ergebnis_setzen(None, malen=False)
        for a in self.aktoren + self.kanten:
            self.ren.RemoveActor(a)
        self.aktoren, self.kanten = [], []
        self.teile = list(teile)
        self.mess = None
        if auf is not None:
            self.auf = np.asarray(auf, float)
        if not self.teile:
            self.gruppen = []
            self.hinweis.VisibilityOn()
            self.zeichne()
            return
        self.hinweis.VisibilityOff()
        self.gruppen = vorbereiten(self.teile, self.vorrat) if gruppen is None else gruppen
        self.lo = np.min([g.punkte.min(0) for g in self.gruppen], 0).astype(float)
        self.hi = np.max([g.punkte.max(0) for g in self.gruppen], 0).astype(float)
        self.gr = float(np.linalg.norm(self.hi - self.lo))
        for g in self.gruppen:
            pd = vtkPolyData()
            pd.SetPoints(_punkte(g.punkte))
            pd.GetPointData().SetNormals(nps.numpy_to_vtk(g.normalen, deep=True))
            pd.SetPolys(_zellen(3, len(g.zellen), g.zellen))
            m = vtkPolyDataMapper()
            m.SetInputData(pd)
            m.SetColorModeToDirectScalars()
            a = vtkActor()
            a.SetMapper(m)
            self.ren.AddActor(a)
            self.aktoren.append(a)
            li = vtkPolyData()
            li.SetPoints(_punkte(g.kanten.reshape(-1, 3)))
            li.SetLines(_zellen(2, len(g.kanten)))
            km = vtkPolyDataMapper()
            km.SetInputData(li)
            km.ScalarVisibilityOff()
            k = vtkActor()
            k.SetMapper(km)
            k.PickableOff()
            k.GetProperty().SetColor(*theme.rgb("#0E1116"))
            k.GetProperty().SetLineWidth(1.1 * self.strich)
            k.GetProperty().LightingOff()
            self.ren.AddActor(k)
            self.kanten.append(k)
        self.waehle(None, False)
        self._sichtbarkeit()
        self.einfaerben()
        if kamera:
            self.blick("iso", False)
        self._schilder_bauen()
        self.zeichne()

    def _sichtbarkeit(self):
        schnitt = self.zeige["schnitt"]
        for g, a, k in zip(self.gruppen, self.aktoren, self.kanten):
            an = self.zeige.get(g.art, True)
            a.SetVisibility(an)
            k.SetVisibility(an and self.zeige["kanten"])
            q = a.GetProperty()
            d = 1.0
            if g.art == "gehaeuse":
                d = self.gehaeuse_deckung
                k.GetProperty().SetColor(*theme.rgb("#5F6A78" if d < 0.6 else "#0E1116"))
                k.GetProperty().SetOpacity(0.55 if d < 0.6 else 1.0)
                q.SetBackfaceCulling(d < 0.99)
                a.SetPickable(an and d > 0.45)
            q.SetOpacity(d)
            for m in (a.GetMapper(), k.GetMapper()):
                m.RemoveAllClippingPlanes()
                if schnitt:
                    m.AddClippingPlane(self.ebene)

    def schalten(self, was, an, malen=True):
        self.zeige[was] = an
        self._sichtbarkeit()
        if was == "schnitt":
            self._schnitt_bauen()
        if was == "luft":
            self._luft = None
        if was == "fluss":
            self._waerme = None
        if was == "punkte":
            self._schilder_bauen()
        self.a_luft.SetVisibility(False)
        self.a_fluss.SetVisibility(False)
        self._uhr()
        if malen:
            self.zeichne()

    def waehle(self, nr, malen=True):
        """Hebt ein Teil mit farbigen Kanten hervor."""
        self.wahl = nr
        k = [g.kanten[g.kt == nr] for g in self.gruppen] if nr is not None else []
        k = np.concatenate(k) if k else np.zeros((0, 2, 3), np.float32)
        self.a_wahl.SetVisibility(len(k) > 0)
        if len(k):
            pd = vtkPolyData()
            pd.SetPoints(_punkte(k.reshape(-1, 3)))
            pd.SetLines(_zellen(2, len(k)))
            self.a_wahl.GetMapper().SetInputData(pd)
        if malen:
            self.zeichne()

    # ------------------------------------------------------------------ Ergebnis
    def ergebnis_setzen(self, erg, malen=True):
        self.erg = erg
        self._schnitt = self._luft = self._waerme = None
        for a in (self.a_luft, self.a_fluss, self.a_schnitt, self.a_schnittluft):
            a.VisibilityOff()
        if erg is None:
            for g in self.gruppen:
                g.leser = None
            self.zeit, self.laeuft = -1.0, False
            if self.modus in (TEMP, FLUSS):
                self.modus = MODELL
        else:
            for g in self.gruppen:
                g.leser = leser_bauen(g, erg.netz, self.teile)
            b = float(max(np.nanmax(erg.hoechst), np.nanmax(erg.hoechst_ende)))
            a = float(min(erg.umgebung.min(), erg.ende_umgebung, min(float(f.min()) for f in (erg.felder[0], erg.felder[-1], erg.ende))))
            self._auto = (a, max(b, a + 1.0))
        if malen and self.gruppen:
            if self.zeige["schnitt"]:
                self._schnitt_bauen()
            self.einfaerben()
            self._werte_auffrischen()
            self.zeichne()
        self._uhr()

    def messbild_setzen(self, m: Messbild | None):
        self.mess, zeigt = m, self.modus in (MESSUNG, NACHRECHNUNG, ABWEICHUNG)
        if m is None and zeigt:
            self.modus = MODELL
        if m is not None and m.feld is not None:
            dabei = {t.nr for t in m.netz.teile}
            for n, g in enumerate(self.gruppen):
                if g.art == "platine" or g.art == "kuehlkoerper" and all(self.teile[i].nr in dabei for i in np.unique(g.vt)):
                    m.leser[n] = leser_bauen(g, m.netz, self.teile)
        if zeigt and self.gruppen:                              # sonst läge das Bild nach dem Verschieben des Rahmens noch auf der alten Stelle
            self.einfaerben()
            self.zeichne()

    def grenzen(self):
        """Farbgrenzen der gerade gezeigten Größe."""
        if self.modus == FLUSS:
            return 0.0, getattr(self, "_fluss_max", 1.0)
        if self.modus == ABWEICHUNG:
            g = getattr(self, "_abw_max", 5.0)
            return -g, g
        if self.bereich is not None:
            return self.bereich
        if self.modus in (MESSUNG, NACHRECHNUNG) and self.mess is not None:
            a, b = self.mess.bild.spanne()
            return a, max(b, a + 1)
        if self.erg is not None:
            return self._auto
        return 20.0, 80.0

    def legende(self):
        """(Titel, Skala, Marken) für die Farbleiste oder None."""
        a, b = self.grenzen()
        if self.modus == MODELL:
            return None
        if self.modus == FLUSS:
            return "Wärmestromdichte", theme.SKALA_FLUSS, [(0, "0"), (0.5, f"{z(b * 0.25 / 1e4, 2)}"), (1, f"{z(b / 1e4, 2)} W/cm²")]
        if self.modus == ABWEICHUNG:
            return "Rechnung minus Wärmebild", theme.SKALA_ABW, [(0, f"{z(a, 1)} K"), (0.5, "0"), (1, f"+{z(b, 1)} K")]
        name = {TEMP: "Temperatur", MESSUNG: "Wärmebild, gemessen", NACHRECHNUNG: "Wärmebild, nachgerechnet"}[self.modus]
        return name, theme.SKALEN[self.palette], [(0, grad(a, 0)), (0.5, z((a + b) / 2, 0)), (1, grad(b, 0))]

    def luftlegende(self):
        if self.erg is None or not self.zeige["luft"] or self.erg.luft_ende is None:
            return None
        tu = self.erg.ende_umgebung
        h = self._lufthub()
        return "Lufttemperatur", theme.SKALA_LUFT, [(0, grad(tu, 0)), (0.5, z(tu + h / 2, 0)), (1, grad(tu + h, 0))]

    def _lufthub(self):
        f = self.erg.luft_ende
        return max(float(np.percentile(f.t[f.luft > 0], 99.7)) - f.tu, 2.0)

    # ------------------------------------------------------------------ Einfärben
    def einfaerben(self):
        a_, b_ = None, None
        if self.modus in (TEMP, FLUSS) and self.erg is None or self.modus in (MESSUNG, NACHRECHNUNG, ABWEICHUNG) and self.mess is None:
            self.modus = MODELL
        if self.modus == FLUSS:
            t, _ = self.erg.feld(self.zeit)
            q = np.linalg.norm(self.erg.netz.fluss(t.astype(np.float64)), axis=1).astype(np.float32)
            q[self.erg.netz.luft] = 0
            self._fluss_max = float(np.percentile(q[~self.erg.netz.luft], 99.5)) or 1.0
        for n, (g, a) in enumerate(zip(self.gruppen, self.aktoren)):
            pd = a.GetMapper().GetInput()
            pr = a.GetProperty()
            licht = (0.34, 0.80, 0.18)
            if self.modus == TEMP:
                a_, b_ = self.grenzen()
                f = farben(g.leser.werte(self.erg.feld(self.zeit)[0]), theme.SKALEN[self.palette], a_, b_)
                licht = (0.62, 0.42, 0.05)
            elif self.modus == FLUSS:
                f = farben(np.sqrt(np.maximum(g.leser.werte(q), 0) / self._fluss_max), theme.SKALA_FLUSS, 0, 1)
                licht = (0.62, 0.42, 0.05)
            elif self.modus in (MESSUNG, NACHRECHNUNG, ABWEICHUNG):
                if g.art != "platine" and not (g.art == "kuehlkoerper" and self.mess.mit_kk):
                    f = np.full((len(g.punkte), 3), (70, 76, 86), np.uint8)
                else:
                    f = self._messfarben(n, g)
                    licht = (0.70, 0.34, 0.04)
            else:
                tab = np.array([t.farbe() for t in self.teile]) * 255
                f = tab[g.vt].astype(np.uint8)
            pr.SetAmbient(licht[0])
            pr.SetDiffuse(licht[1])
            pr.SetSpecular(licht[2])
            pr.SetSpecularPower(28)
            _faerben(pd, f)

    def _messfarben(self, n, g):
        m, s = self.mess, self.mess.lage.seite
        gem = m.lage.temperatur(m.bild, g.punkte[:, :2] * 1e3).astype(np.float32)
        gem[g.normalen[:, 2] * s < -0.3] = np.nan               # Rückseite sieht die Kamera nicht
        k = s, m.mit_kk, tuple((id(t.dreiecke), t.aktiv, t.art) for t in self.teile)
        if self._verdeckt[0] != k:                              # und nichts, was unter einer anderen Platine oder einem Kühlkörper liegt
            self._verdeckt = k, {}
        if n not in self._verdeckt[1]:
            self._verdeckt[1][n] = verdeckt(g.punkte * 1e3, g.vt, [t if t.art != "kuehlkoerper" or m.mit_kk else replace(t, aktiv=False) for t in self.teile], s)
        gem[self._verdeckt[1][n]] = np.nan
        a, b = self.grenzen()
        if self.modus == MESSUNG:
            return farben(gem, theme.SKALEN[self.palette], a, b)
        if m.leser.get(n) is None:
            return farben(np.full(len(gem), np.nan), theme.SKALA_ABW, 0, 1)
        r = m.leser[n].werte(m.feld.astype(np.float32))
        if self.modus == NACHRECHNUNG:
            return farben(r, theme.SKALEN[self.palette], a, b)
        d = np.where(np.isfinite(gem), r - gem, np.nan)
        oben = np.isfinite(d) & (g.normalen[:, 2] * s > 0.7)
        self._abw_max = float(np.clip(np.percentile(np.abs(d[oben]), 90), 1.0, 40.0)) if oben.any() else 5.0
        return farben(np.where(oben, d, np.nan), theme.SKALA_ABW, -self._abw_max, self._abw_max)

    def modus_setzen(self, m, malen=True):
        self.modus = m
        self.einfaerben()
        if self.zeige["schnitt"]:
            self._schnitt_malen()
        if malen:
            self.zeichne()

    # ------------------------------------------------------------------ Zeit
    def zeit_setzen(self, t, malen=True):
        self.zeit = float(t)
        if self.modus in (TEMP, FLUSS):
            self.einfaerben()
        if self.zeige["schnitt"]:
            self._schnitt_malen()
        self._werte_auffrischen()
        if malen:
            self.zeichne()

    def spielen(self, an):
        self.laeuft = an and self.erg is not None
        if self.laeuft and (self.zeit < 0 or self.zeit >= self.erg.zeiten[-1]):
            self.zeit = 0.0
        self.pause = 0.0
        self._uhr()

    def _uhr(self):
        braucht = self.erg is not None and (self.laeuft or self.zeige["luft"] and self.erg.luft_ende is not None or self.zeige["fluss"])
        if braucht and not self.uhr.isActive() and self.vtk is not None:
            self.zuletzt = time.monotonic()
            self.uhr.start()
        elif not braucht and self.uhr.isActive():
            self.uhr.stop()

    def _tick(self):
        if self.erg is None or not self.isVisible():
            return
        jetzt = time.monotonic()
        self.weiter(float(np.clip(jetzt - self.zuletzt, 0.4 * BILD, 5 * BILD)))
        self.zuletzt = jetzt
        self.zeichne()

    def weiter(self, schritt):
        """Rückt die Animation um schritt Sekunden Anzeigezeit weiter, ohne zu zeichnen."""
        self.takt += 1
        if self.laeuft:
            ende = float(self.erg.zeiten[-1])
            if self.zeit >= ende:
                self.pause += schritt
                if self.pause > NACHLAUF:
                    self.pause = 0.0
                    self.zeit_setzen(0.0, False)
                    self.zeit_geaendert.emit(self.zeit)
            else:
                self.zeit_setzen(min(max(self.zeit, 0) + ende * schritt / self.laufzeit, ende), False)
                self.zeit_geaendert.emit(self.zeit)
        if self.zeige["luft"] and self.erg.luft_ende is not None:
            self._luft_schritt(schritt)
        if self.zeige["fluss"]:
            self._waerme_schritt(schritt)

    # ------------------------------------------------------------------ Luftströmung
    def _luft_anlegen(self):
        f = self.erg.luft_ende
        v = np.linalg.norm(f.v, axis=0)
        w = (v / max(f.vmax, 1e-6)) ** 0.8 + 0.5 * np.clip((f.t - f.tu) / self._lufthub(), 0, 1) ** 0.7 + 0.01
        w[f.luft == 0] = 0
        innen = f.luft > 1
        if innen.any():                                       # Gehäuseluft ist langsam und bekommt trotzdem ihren Anteil
            w[innen] *= 0.45 / 0.55 * w[~innen].sum() / max(w[innen].sum(), 1e-9)
        self._saat = np.cumsum(w.ravel())
        n = N_LUFT
        r = np.random.default_rng(1)
        p = self._saeen(n, r)
        self._luft = dict(p=p, alter=r.uniform(0, 1.8, n), leben=r.uniform(0.9, 2.4, n), spur=np.repeat(p[:, None], SCHWEIF, 1),
                          temp=np.zeros((n, SCHWEIF)), v=np.zeros((n, SCHWEIF)))
        i = np.arange(n * SCHWEIF).reshape(n, SCHWEIF)
        pd = vtkPolyData()
        pd.SetLines(_zellen(SCHWEIF, n, i))
        self._luft["pd"] = pd
        self.a_luft.GetMapper().SetInputData(pd)
        for _ in range(SCHWEIF):
            self._luft_schritt(BILD, False)

    def _saeen(self, n, r):
        f = self.erg.luft_ende
        c = np.searchsorted(self._saat, r.random(n) * self._saat[-1])
        i = np.stack(np.unravel_index(np.minimum(c, f.luft.size - 1), f.luft.shape), 1)
        return f.ursprung + (i + r.random((n, 3))) * f.dx

    def _luft_schritt(self, schritt, malen=True):
        if self._luft is None:
            self._luft_anlegen()
            return
        q, e = self._luft, self.erg
        f = e.luft_ende
        dt = schritt * self.lufttempo
        teil = int(np.clip(np.ceil(f.vmax * dt / (0.8 * f.dx)), 1, 6))
        for _ in range(teil):
            t, v = e.luftwerte(q["p"], self.zeit)
            _, v2 = e.luftwerte(q["p"] + 0.5 * dt / teil * v, self.zeit)
            q["p"] = q["p"] + v2 * dt / teil
        q["alter"] += schritt
        c = np.floor((q["p"] - f.ursprung) / f.dx).astype(int)
        drin = ((c >= 0) & (c < f.luft.shape)).all(1)
        fest = np.zeros(len(c), bool)
        fest[drin] = f.luft[tuple(c[drin].T)] == 0
        tot = ~drin | fest | (q["alter"] > q["leben"])
        r = np.random.default_rng(self.takt + 7)
        if tot.any():
            q["p"][tot] = self._saeen(int(tot.sum()), r)
            q["alter"][tot] = 0
            q["leben"][tot] = r.uniform(0.9, 2.4, int(tot.sum()))
        for k, w in (("spur", q["p"]), ("temp", t), ("v", np.linalg.norm(v2, axis=1))):
            q[k][:, 1:] = q[k][:, :-1].copy()
            q[k][:, 0] = w
        q["spur"][tot] = q["p"][tot, None]
        if not malen:
            return
        tu = e.feld(self.zeit)[1]
        pd = q["pd"]
        pd.SetPoints(_punkte(q["spur"].reshape(-1, 3)))
        fb = farben((q["temp"].reshape(-1) - tu), theme.SKALA_LUFT, 0, self._lufthub())
        blende = np.clip(np.minimum(q["alter"] / 0.25, (q["leben"] - q["alter"]) / 0.4), 0, 1)
        stark = 0.18 + 0.82 * np.clip(q["v"] / max(0.35 * f.vmax, 1e-6), 0, 1) ** 0.8
        if (f.luft > 1).any():                                 # im Gehäuse gilt ein eigener Maßstab
            c = np.clip(np.floor((q["spur"] - f.ursprung) / f.dx).astype(int), 0, np.array(f.luft.shape) - 1)
            innen = f.luft[c[..., 0], c[..., 1], c[..., 2]] > 1
            stark = np.where(innen, 0.35 + 0.65 * np.clip(q["v"] / max(0.12 * f.vmax, 1e-6), 0, 1), stark)
        al = np.linspace(1, 0.0, SCHWEIF)[None] ** 1.1 * blende[:, None] * stark * 225
        _faerben(pd, np.concatenate([fb, al.reshape(-1, 1)], 1))
        self.a_luft.VisibilityOn()

    # ------------------------------------------------------------------ Wärmefluss
    def _waerme_anlegen(self):
        n = self.erg.netz
        zellen, gew = [], []
        for nr, t in enumerate(self.teile):
            if t.aktiv and t.leistung > 0:
                c, w = n.quellzellen(nr)
                zellen.append(c)
                gew.append(w * t.leistung)
        if not zellen:
            self._waerme = {}
            return
        c, w = np.concatenate(zellen), np.concatenate(gew)
        self._wsaat = n.zelle[c], np.cumsum(w)
        r = np.random.default_rng(2)
        p = self._waerme_saeen(N_WAERME, r)
        self._waerme = dict(p=p, alter=r.uniform(0, 3, N_WAERME), leben=r.uniform(2.0, 4.5, N_WAERME), tempo=np.zeros(N_WAERME), spur=np.repeat(p[:, None], SCHWEIF, 1),
                            stark=np.zeros((N_WAERME, SCHWEIF)), q=None, qzeit=None)
        pd = vtkPolyData()
        pd.SetLines(_zellen(SCHWEIF, N_WAERME))
        self._waerme["pd"] = pd
        self.a_fluss.GetMapper().SetInputData(pd)
        for _ in range(60):
            self._waerme_schritt(BILD, False)

    def _waerme_saeen(self, n, r):
        z_, w = self._wsaat
        g = self.erg.netz.g
        i = z_[np.minimum(np.searchsorted(w, r.random(n) * w[-1]), len(w) - 1)]
        u = r.random((n, 3))
        return np.stack([a[i[:, e]] + u[:, e] * (a[i[:, e] + 1] - a[i[:, e]]) for e, a in enumerate((g.x, g.y, g.z))], 1)

    def _waerme_schritt(self, schritt, malen=True):
        if self._waerme is None:
            self._waerme_anlegen()
        q = self._waerme
        if not q:
            return
        n, g = self.erg.netz, self.erg.netz.g
        if q["q"] is None or q["qzeit"] != self.zeit and self.takt % 4 == 0:
            q["q"] = n.fluss(self.erg.feld(self.zeit)[0].astype(np.float64))
            b = np.linalg.norm(q["q"][~n.luft], axis=1)
            ende = np.linalg.norm(n.fluss(self.erg.ende.astype(np.float64))[~n.luft], axis=1) if self.zeit >= 0 else b
            q["ref"], q["qzeit"] = max(float(np.percentile(ende, 97)), 1.0), self.zeit
        weg = 0.42 * float((self.hi - self.lo).max()) * schritt * 0.5
        for _ in range(3):
            _waermeschritt(q["p"], q["alter"], g.x, g.y, g.z, n.idx, n.luft, q["q"], q["ref"], weg / 3, q["tempo"])
        q["alter"] += schritt
        r = np.random.default_rng(self.takt + 99)
        tot = q["alter"] > q["leben"]
        if tot.any():
            q["p"][tot] = self._waerme_saeen(int(tot.sum()), r)
            q["alter"][tot] = 0
        for k, w in (("spur", q["p"]), ("stark", np.clip((q["tempo"] / q["ref"]) ** 0.4, 0, 1))):
            q[k][:, 1:] = q[k][:, :-1].copy()
            q[k][:, 0] = w
        q["spur"][tot] = q["p"][tot, None]
        if not malen:
            return
        pd = q["pd"]
        pd.SetPoints(_punkte(q["spur"].reshape(-1, 3)))
        s = q["stark"].reshape(-1)
        fb = np.stack([np.interp(s, [0, 0.5, 1], c) for c in ((255, 255, 255), (140, 190, 240), (70, 90, 200))], 1)
        blende = np.clip(np.minimum(q["alter"] / 0.3, (q["leben"] - q["alter"]) / 0.6), 0, 1)
        al = (np.linspace(1, 0, SCHWEIF)[None] ** 1.2 * blende[:, None]).reshape(-1) * (45 + 125 * s)
        _faerben(pd, np.concatenate([fb, al[:, None]], 1))
        self.a_fluss.VisibilityOn()

    # ------------------------------------------------------------------ Schnitt
    def schnitt_setzen(self, achse=None, lage=None, malen=True):
        """achse 0, 1, 2 (x, y, z); lage 0..1 im Umriss des Modells."""
        if achse is not None:
            self.schnitt_achse = achse
        if lage is not None:
            self.schnitt_lage = lage
        if self.zeige["schnitt"]:
            self._schnitt_bauen()
            if malen:
                self.zeichne()

    def schnittort(self) -> float:
        a = self.schnitt_achse
        return float(self.lo[a] + np.clip(self.schnitt_lage, 0.002, 0.998) * (self.hi[a] - self.lo[a]))

    def _schnittseite(self):
        """Die Hälfte zur Kamera hin wird weggeschnitten."""
        if not self.zeige["schnitt"] or not self.gruppen:
            for a in self.schilder:
                a.VisibilityOn()
            return
        a, o = self.schnitt_achse, np.zeros(3)
        cam = self.ren.GetActiveCamera()
        s = -1.0 if cam.GetPosition()[a] > self.schnittort() else 1.0
        n = np.zeros(3)
        n[a] = s
        o[a] = self.schnittort() + s * 1e-5
        self.ebene.SetOrigin(*o)
        self.ebene.SetNormal(*n)
        for (_, _, p, _, _), i in zip(self._werte, range(0, len(self.schilder), 2)):      # Messpunkte in der weggeschnittenen Hälfte ausblenden
            for x in self.schilder[i:i + 2]:
                x.SetVisibility(bool((p[a] - self.schnittort()) * s > -0.6e-3))

    def _schnitt_bauen(self):
        an = self.zeige["schnitt"] and self.erg is not None
        self.a_schnitt.SetVisibility(an)
        self.a_schnittluft.SetVisibility(an)
        self._schnittseite()
        if not an:
            self._schnitt = None
            return
        a, ort = self.schnitt_achse, self.schnittort()
        s, t = [e for e in range(3) if e != a]

        def netz(lo, hi, n):
            w = max((hi - lo)[s], (hi - lo)[t]) / n
            u = np.linspace(lo[s], hi[s], max(int((hi - lo)[s] / w), 2) + 1)
            v = np.linspace(lo[t], hi[t], max(int((hi - lo)[t] / w), 2) + 1)
            p = np.zeros((len(u), len(v), 3))
            p[..., s], p[..., t], p[..., a] = u[:, None], v[None], ort
            i = np.arange(len(u) * len(v)).reshape(len(u), len(v))
            q = np.stack([i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]], -1).reshape(-1, 4)
            pd = vtkPolyData()
            pd.SetPoints(_punkte(p.reshape(-1, 3)))
            return pd, p.reshape(-1, 3), q
        # Festkörper fein
        pd, p, q = netz(self.lo, self.hi, 440)
        fest = self.erg.ist_fest(p)
        q = q[fest[q].all(1)]
        pd.SetPolys(_zellen(4, len(q), q))
        leser = Ableser(self.erg.netz, p[fest], None, 0)
        self.a_schnitt.GetMapper().SetInputData(pd)
        # Luft grob, über das ganze Strömungsgebiet
        f = self.erg.luft_ende
        if f is not None:
            lo, hi = f.ursprung.copy(), f.ursprung + np.array(f.luft.shape) * f.dx
            pl, pp, ql = netz(lo + 0.5 * f.dx, hi - 0.5 * f.dx, 170)
            innen = self.erg.ist_fest(pp)
            ql = ql[~innen[ql].all(1)]
            pl.SetPolys(_zellen(4, len(ql), ql))
            versatz = np.zeros(3)                               # knapp hinter die Körper, damit die Kanten sauber bleiben
            versatz[a] = 2e-5 if self.ren.GetActiveCamera().GetPosition()[a] < ort else -2e-5
            pl.SetPoints(_punkte(pp + versatz))
            self.a_schnittluft.GetMapper().SetInputData(pl)
        else:
            pl = pp = None
            self.a_schnittluft.VisibilityOff()
        self._schnitt = dict(pd=pd, fest=fest, leser=leser, pl=pl, pp=pp)
        self._schnitt_malen()

    def _schnitt_malen(self):
        s = self._schnitt
        if s is None:
            return
        t, tu = self.erg.feld(self.zeit)
        skala = theme.SKALEN[self.palette]
        a, b = self.grenzen() if self.modus == TEMP else (self.bereich or self._auto)
        f = np.zeros((len(s["fest"]), 4), np.uint8)
        f[s["fest"], :3] = farben(s["leser"].werte(t), skala, a, b)
        f[s["fest"], 3] = 255
        _faerben(s["pd"], f)
        if s["pl"] is not None:
            w, _ = self.erg.luftwerte(s["pp"], self.zeit)
            f = np.empty((len(w), 4), np.uint8)
            f[:, :3] = farben(w, skala, a, b)
            f[:, 3] = 235 * np.clip(1.7 * np.abs(w - tu) / max(self._lufthub(), 1.0), 0, 0.92)
            _faerben(s["pl"], f)

    # ------------------------------------------------------------------ Messpunkte
    def fuehler_setzen(self, liste, malen=True):
        """liste: (Name, Ort in mm, Teil-Stelle oder None, Zusatztext)."""
        self.fuehler = list(liste)
        self._schilder_bauen()
        if malen:
            self.zeichne()

    def _schilder_bauen(self):
        for a in self.schilder:
            self.vorn.RemoveActor(a)
        self.schilder, self._werte = [], []
        if not self.zeige["punkte"] or not self.gruppen:
            return
        for name, ort, teil, zusatz in self.fuehler:
            p = np.asarray(ort, float) * 1e-3
            k = vtkSphereSource()
            k.SetRadius(self.gr * 0.0052)
            k.SetThetaResolution(16)
            k.SetPhiResolution(12)
            m = vtkPolyDataMapper()
            m.SetInputConnection(k.GetOutputPort())
            a = vtkActor()
            a.SetMapper(m)
            a.SetPosition(*p)
            a.PickableOff()
            a.GetProperty().SetColor(*theme.rgb(theme.TEXT if teil is not None else theme.BLAU))
            a.GetProperty().LightingOff()
            t = vtkBillboardTextActor3D()
            t.SetPosition(*p)
            t.SetDisplayOffset(int(11 * self.mass), int(11 * self.mass))
            q = t.GetTextProperty()
            q.SetFontSize(int(13 * self.mass))
            q.BoldOn()
            q.SetColor(*theme.rgb(theme.TEXT))
            q.SetBackgroundColor(*theme.rgb(theme.FELD))
            q.SetBackgroundOpacity(0.74)
            t.PickableOff()
            for x in (a, t):
                self.vorn.AddActor(x)
                self.schilder.append(x)
            self._werte.append((t, name, p, teil, zusatz))
        self._werte_auffrischen()
        self._schnittseite()

    def _schilder_ordnen(self):
        """Beschriftungen so versetzen, dass sie sich nicht überdecken."""
        w = [q for q in self._werte if q[0].GetVisibility()]
        if not w:
            return
        belegt, m = [], self.mass * (self.strich / self.mass if ALS_BILD and self.vtk is not None else 1.0)
        orte = []
        for t, _, p, _, _ in w:
            self.ren.SetWorldPoint(*p, 1.0)
            self.ren.WorldToDisplay()
            orte.append(self.ren.GetDisplayPoint()[:2])
        for i in sorted(range(len(w)), key=lambda i: -orte[i][1]):
            t, (x, y) = w[i][0], orte[i]
            b, h = 7.4 * m * max(len(t.GetInput()), 4), 19 * m
            best = None
            for dx, dy in ((11, 11), (11, -26), (-11 - b / m, 11), (-11 - b / m, -26), (11, 34), (-11 - b / m, 34), (11, -50), (-11 - b / m, -50), (30, 58), (-30 - b / m, 58), (30, -74)):
                k = (x + dx * m, y + dy * m, x + dx * m + b, y + dy * m + h)
                f = sum(max(min(k[2], q[2]) - max(k[0], q[0]), 0) * max(min(k[3], q[3]) - max(k[1], q[1]), 0) for q in belegt)
                f += 0.6 * sum(k[0] - 4 < u < k[2] + 4 and k[1] - 4 < v < k[3] + 4 for u, v in orte) * h * h      # fremde Messpunkte nicht verdecken
                if best is None or f < best[0] - 1:
                    best = f, k, (dx, dy)
                if best[0] < 1:
                    break
            belegt.append(best[1])
            t.SetDisplayOffset(int(best[2][0] * m), int(best[2][1] * m))

    def _werte_auffrischen(self):
        for t, name, p, teil, zusatz in self._werte:
            if self.erg is not None:
                t.SetInput(f" {name}  {z(self.erg.messen(p, self.zeit, teil), 1)} °C ")
            else:
                t.SetInput(f" {name}{'  ' + zusatz if zusatz else ''} ")
        if self.erg is None:
            self.titel_setzen("")
            return
        f, tu = self.erg.feld(self.zeit)
        wo = "Endzustand" if self.zeit < 0 else f"nach {dauer(self.zeit)}"
        self.titel_setzen(f"{wo}\nhöchstens {grad(float(f[~self.erg.netz.luft].max()))}, Umgebung {grad(tu)}")

    def titel_setzen(self, t):
        self.titeltext = t
        self.titel.SetInput(t)
        self.titel.SetVisibility(bool(t) and self.vtk is not None)       # im Video malt Qt den Text

    # ------------------------------------------------------------------ Blick und Klick
    def blick(self, name, malen=True):
        if not self.gruppen:
            return
        zz, auf = np.array([0, 0, 1.0]), self.auf
        if abs(auf[2]) > 0.5:
            iso, hoch = auf * 0.80 + np.array([-0.50, -0.86, 0]), auf
        else:
            iso, hoch = zz + 0.38 * auf - 0.55 * np.cross(auf, zz), auf
        steht = auf if abs(auf[2]) < 0.5 else np.array([0, 1.0, 0])
        richt = {"iso": (iso, hoch), "oben": (zz, steht), "unten": (-zz, steht), "vorn": ((0, -1.0, 0), zz), "hinten": ((0, 1.0, 0), zz),
                 "links": ((-1.0, 0, 0), zz), "rechts": ((1.0, 0, 0), zz), "iso_unten": (iso * [1.0, 1.0, -1.0], hoch)}
        d, hoch = (np.array(q, float) for q in richt[name])
        d /= np.linalg.norm(d)
        if abs(hoch @ d) > 0.98:
            hoch = np.array([0, 1.0, 0])
        c = (self.lo + self.hi) / 2
        if self.zeige["luft"]:
            c = c + 0.10 * self.gr * auf
        cam = self.ren.GetActiveCamera()
        b, h = self.rw.GetSize()
        eng = max(1.0, 1.15 * h / max(b, 1))
        cam.SetFocalPoint(*c)
        cam.SetPosition(*(c + d * self.gr * (2.05 if not self.zeige["luft"] else 2.5) * eng))
        cam.SetViewUp(*hoch)
        self._schnittseite()
        if malen:
            self.zeichne()

    def seite_zeigen(self, seite):
        """Dreht die Ansicht nur dann, wenn die gewünschte Seite der Platine gerade abgewandt ist."""
        cam = self.ren.GetActiveCamera()
        if self.gruppen and (cam.GetPosition()[2] - cam.GetFocalPoint()[2]) * seite <= 0:
            self.blick("iso")
            if (cam.GetPosition()[2] - cam.GetFocalPoint()[2]) * seite <= 0:
                self.blick("iso_unten")

    def _druck(self, *_):
        self._start = self.iren.GetEventPosition()
        self.stil.OnLeftButtonDown()

    def _los(self, *_):
        self.stil.OnLeftButtonUp()
        p, self._start = self._start, None
        if p is None or not self.gruppen:
            return
        q = self.iren.GetEventPosition()
        if abs(p[0] - q[0]) + abs(p[1] - q[1]) > 4 or not self.sucher.Pick(q[0], q[1], 0, self.ren):
            return
        a = self.sucher.GetActor()
        ort = np.array(self.sucher.GetPickPosition()) * 1e3
        n = np.array(self.sucher.GetPickNormal())
        for g, b in zip(self.gruppen, self.aktoren):
            if a is b:
                self.geklickt.emit(ort, n, int(g.ct[self.sucher.GetCellId()]))
                return
        if a in (self.a_schnitt, self.a_schnittluft):
            self.geklickt.emit(ort, n, None)

    # ------------------------------------------------------------------ Bild und Video
    def bild_speichern(self, pfad, faktor=1):
        f = vtkWindowToImageFilter()
        f.SetInput(self.rw)
        f.SetScale(faktor)
        f.SetInputBufferTypeToRGB()
        f.ReadFrontBufferOff()
        still = ALS_BILD and self.vtk is not None
        if still:
            self.iren.EnableRenderOn()
        f.Update()
        if still:
            self.iren.EnableRenderOff()
        w = vtkPNGWriter()
        w.SetFileName(pfad)
        w.SetInputConnection(f.GetOutputPort())
        w.Write()

    def kopie(self, breite, hoehe) -> "Ansicht3D":
        """Zweite Ansicht ohne Fenster mit demselben Inhalt, Blick und denselben Schaltern."""
        from dataclasses import replace
        a = Ansicht3D((breite, hoehe))
        a.zeige, a.palette, a.bereich, a.gehaeuse_deckung = dict(self.zeige), self.palette, self.bereich, self.gehaeuse_deckung
        a.schnitt_achse, a.schnitt_lage, a.lufttempo, a.laufzeit = self.schnitt_achse, self.schnitt_lage, self.lufttempo, self.laufzeit
        a.zeige["schnitt"] = False
        a.modell_setzen(self.teile, [replace(g, leser=None) for g in self.gruppen], False, self.auf)
        q, k = self.ren.GetActiveCamera(), a.ren.GetActiveCamera()
        for w in ("FocalPoint", "Position", "ViewUp"):
            getattr(k, "Set" + w)(*getattr(q, "Get" + w)())
        k.SetViewAngle(q.GetViewAngle())
        b, h = self.rw.GetSize()
        eng = min(b / max(h, 1), 1.6) / (breite / hoehe)
        if eng > 1:
            f, o = np.array(k.GetFocalPoint()), np.array(k.GetPosition())
            k.SetPosition(*(f + (o - f) * eng))
        a.zeige["schnitt"] = self.zeige["schnitt"]
        a.fuehler = list(self.fuehler)
        a.zeit, a.modus = self.zeit, self.modus
        a.ergebnis_setzen(self.erg, False)
        a.zeit, a.modus = self.zeit, self.modus
        if self.mess is not None:
            a.messbild_setzen(self.mess)
        a._sichtbarkeit()
        if a.zeige["schnitt"]:
            a._schnitt_bauen()
        a.einfaerben()
        a._schilder_bauen()
        return a

    def pixel(self) -> np.ndarray:
        """Zeichnet und liefert das Bild als (Höhe, Breite, 3) uint8, oberste Zeile zuerst."""
        self.zeichne()
        b, h = self.rw.GetSize()
        a = vtkUnsignedCharArray()
        self.rw.GetPixelData(0, 0, b - 1, h - 1, 0, a, 0)
        return nps.vtk_to_numpy(a).reshape(h, b, 3)[::-1]

    def drehen(self, winkel):
        """Kamera um die Senkrechte durch den Blickpunkt drehen."""
        cam = self.ren.GetActiveCamera()
        f, p, u = (np.array(x()) for x in (cam.GetFocalPoint, cam.GetPosition, cam.GetViewUp))
        w, h = np.radians(winkel), self.auf
        k = np.array([[0, -h[2], h[1]], [h[2], 0, -h[0]], [-h[1], h[0], 0]])
        r = np.eye(3) + np.sin(w) * k + (1 - np.cos(w)) * k @ k
        cam.SetPosition(*(f + r @ (p - f)))
        cam.SetViewUp(*(r @ u))
        self._schnittseite()

    def schliessen(self):
        self.uhr.stop()
        self.rw.Finalize()
