"""STEP-Dateien mit Baugruppen, Namen und Farben einlesen und in Dreiecke umwandeln (Open CASCADE).

Das Einlesen läuft in einem eigenen Prozess (``lade_im_prozess``): Open CASCADE blockiert den Python-Interpreter während des Lesens, und
eine beschädigte Datei darf das Programm nicht mitreißen. Große Dateien teilt ``step_gross`` in Pakete für mehrere Prozessorkerne auf.
Stürzt ein Weg ab, wird der andere versucht.
"""
from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
import traceback
from dataclasses import dataclass, field

import numpy as np
from numba import njit

ENDUNGEN = (".stp", ".step")
KENNZEICHEN = re.compile(r"^([A-Za-z]{1,4}\d{1,4}[A-Za-z]?)(?![A-Za-z0-9])")       # U1, R12, LED3 …
NACHGESTELLT = re.compile(r"^(.{2,}):([A-Z]{1,4}\d{1,4}[A-Z]?)$")                  # 0805:C1 (Fusion 360, Eagle)
NICHTSSAGEND = re.compile(r"^(nauo\d*|=>.*|\s*|compound|solid|shape|assembly|open cascade.*|component\d*|part\d*|no_?name|none|unnamed|body\d*|\d+)$", re.I)
protokolldatei = ""                          # setzt das Programm beim Start; hier landen Einzelheiten zu misslungenen Dateien


class LadeFehler(Exception):
    pass


@dataclass
class Rohteil:
    """Ein Bauteil der Datei, bestehend aus einem oder mehreren Körpern."""
    name: str
    typ: str
    koerper: np.ndarray                      # Nummern der Körper


@dataclass
class Rohmodell:
    """Dreiecke in Millimetern, Koordinaten wie in der STEP-Datei, nach Körpern geordnet."""
    dreiecke: np.ndarray                     # (n, 3, 3)
    koerper: np.ndarray                      # (n,) Körpernummer
    volumen: np.ndarray                      # (k,) mm³
    farben: np.ndarray                       # (k, 3) 0..1, -1 = ohne Farbe
    namen: list = field(default_factory=list)      # Name je Körper (kann leer sein)
    teile: list = field(default_factory=list)      # Rohteil
    datei: str = ""
    ersetzt: int = 0                         # Körper, die nicht lesbar waren und als Quader übernommen wurden

    @property
    def grenzen(self):
        p = self.dreiecke.reshape(-1, 3)
        return p.min(0), p.max(0)

    @property
    def ab(self) -> np.ndarray:
        """Erstes Dreieck je Körper (k + 1)."""
        if getattr(self, "_ab", None) is None:
            self._ab = np.concatenate([[0], np.cumsum(np.bincount(self.koerper, minlength=len(self.volumen)))])
        return self._ab

    def auswahl(self, nummern) -> tuple[np.ndarray, np.ndarray]:
        """Dreiecke der genannten Körper und dazu ihre Stelle in ``nummern``."""
        a = self.ab
        i = [np.arange(a[k], a[k + 1]) for k in nummern]
        zahl = [len(x) for x in i]
        i = np.concatenate(i) if i else np.zeros(0, np.int64)
        return self.dreiecke[i], np.repeat(np.arange(len(nummern)), zahl)

    def kaesten(self):
        """Umfang je Körper (k, 3), (k, 3); leere Körper haben inf."""
        return kaesten(self.dreiecke, self.ab)


@njit(cache=True, nogil=True)
def kaesten(t, ab):
    n = len(ab) - 1
    lo, hi = np.full((n, 3), np.inf), np.full((n, 3), -np.inf)
    for k in range(n):
        for i in range(ab[k], ab[k + 1]):
            for e in range(3):
                for a in range(3):
                    v = float(t[i, e, a])
                    lo[k, a] = min(lo[k, a], v)
                    hi[k, a] = max(hi[k, a], v)
    return lo, hi


# ------------------------------------------------------------------ Vernetzen
def _flaechen(form):
    from OCP.TopAbs import TopAbs_FACE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS
    e = TopExp_Explorer(form, TopAbs_FACE)
    while e.More():
        yield TopoDS.Face(e.Current())
        e.Next()


def zahl_dreiecke(form) -> int:
    from OCP.BRep import BRep_Tool
    from OCP.TopLoc import TopLoc_Location
    return sum(n.NbTriangles() for f in _flaechen(form) if (n := BRep_Tool.Triangulation_s(f, TopLoc_Location())) is not None)


def dreiecke_von(form) -> np.ndarray:
    from OCP.BRep import BRep_Tool
    from OCP.StlAPI import StlAPI_Writer
    from OCP.TopAbs import TopAbs_REVERSED
    from OCP.TopLoc import TopLoc_Location
    netze = [(f, o, n) for f in _flaechen(form) if (n := BRep_Tool.Triangulation_s(f, o := TopLoc_Location())) is not None and n.NbTriangles()]
    zahl = sum(n.NbTriangles() for _, _, n in netze)
    if zahl > 1500:                          # der Umweg über eine STL-Datei ist viel schneller als Punkt für Punkt aus Python
        with tempfile.TemporaryDirectory(prefix="platinenthermik_", ignore_cleanup_errors=True) as ordner:
            datei = os.path.join(ordner, "n.stl")
            w = StlAPI_Writer()
            w.ASCIIMode = False
            if w.Write(form, datei) and os.path.getsize(datei) == 84 + 50 * zahl:
                roh = np.fromfile(datei, np.dtype([("n", "<f4", 3), ("p", "<f4", (3, 3)), ("a", "<u2")]), offset=84)
                return roh["p"].astype(np.float32)
    aus = [np.zeros((0, 3, 3), np.float32)]
    for flaeche, ort, tri in netze:
        trsf, gleich = ort.Transformation(), ort.IsIdentity()
        punkte = np.empty((tri.NbNodes(), 3))
        for i in range(1, len(punkte) + 1):
            p = tri.Node(i)
            if not gleich:
                p = p.Transformed(trsf)
            punkte[i - 1] = (p.X(), p.Y(), p.Z())
        idx = np.array([tri.Triangle(i).Get() for i in range(1, tri.NbTriangles() + 1)], np.int64) - 1
        if flaeche.Orientation() == TopAbs_REVERSED:
            idx = idx[:, [0, 2, 1]]
        aus.append(punkte[idx].astype(np.float32))
    return np.concatenate(aus)


def umfang(form) -> float:
    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib
    k = Bnd_Box()
    BRepBndLib.Add_s(form, k, True)
    return 0.0 if k.IsVoid() else float(k.CornerMin().Distance(k.CornerMax()))


STUFEN = 5                                   # 0 = fein … 4 = grob


def vernetzen(form, diag, stufe=0, parallel=True):
    """Netz erzeugen. Kleinteile bekommen gröbere Rundungen, damit Platinen mit Tausenden Beinchen handlich bleiben."""
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.IMeshTools import IMeshTools_Parameters
    eigen = max(umfang(form), 1e-6)
    p = IMeshTools_Parameters()
    p.Deflection = p.DeflectionInterior = float(np.clip(eigen * 2.5e-3 * 1.7**stufe, 0.004, 0.15 * 1.5**stufe))
    p.MinSize = p.Deflection / 4
    p.Angle = min((0.35 if eigen > 0.08 * diag else 0.6) * 1.3**stufe, 1.1)
    p.AngleInterior = 2 * p.Angle
    p.InParallel = parallel
    BRepMesh_IncrementalMesh(form, p)


# ------------------------------------------------------------------ Baum mit Namen und Farben
def name_saeubern(n: str) -> str:
    n = n.strip()
    try:                                     # Umlaute kommen je nach Programm als einzelne UTF-8-Bytes an
        n = n.encode("latin-1").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        pass
    n = " ".join(n.split())
    return "" if NICHTSSAGEND.match(n) else n[:120]


def _name(label) -> str:
    from OCP.TDataStd import TDataStd_Name
    a = TDataStd_Name()
    # Erst fragen, dann holen: Hat ein Eintrag keinen Namen, stürzt FindAttribute den ganzen Prozess ab
    if label.IsAttribute(TDataStd_Name.GetID_s()) and label.FindAttribute(TDataStd_Name.GetID_s(), a):
        return name_saeubern(a.Get().ToExtString())
    return ""


def _baum(pfad):
    """Liest die Datei und liefert (Liste der Knoten, Farbfunktion, Dokument). Knoten: dict(name, typ, form, ort, kinder)."""
    from OCP.collections import Sequence_TDF_Label as TDF_LabelSequence
    from OCP.IFSelect import IFSelect_ReturnStatus
    from OCP.Quantity import Quantity_Color, Quantity_TypeOfColor
    from OCP.STEPCAFControl import STEPCAFControl_Reader
    from OCP.TCollection import TCollection_ExtendedString
    from OCP.TDF import TDF_Label
    from OCP.TDocStd import TDocStd_Document
    from OCP.XCAFDoc import XCAFDoc_ColorTool, XCAFDoc_ColorType, XCAFDoc_DocumentTool, XCAFDoc_ShapeTool

    dok = TDocStd_Document(TCollection_ExtendedString("XmlXCAF"))
    leser = STEPCAFControl_Reader()
    leser.SetNameMode(True)
    leser.SetColorMode(True)
    leser.SetLayerMode(False)
    if leser.ReadFile(pfad) != IFSelect_ReturnStatus.IFSelect_RetDone:
        raise LadeFehler("Die Datei ist keine lesbare STEP-Datei.")
    if not leser.Transfer(dok):
        raise LadeFehler("Die STEP-Datei enthält keine Geometrie.")
    formen = XCAFDoc_DocumentTool.ShapeTool_s(dok.Main())
    farbwerk = XCAFDoc_DocumentTool.ColorTool_s(dok.Main())
    arten = (XCAFDoc_ColorType.XCAFDoc_ColorSurf, XCAFDoc_ColorType.XCAFDoc_ColorGen, XCAFDoc_ColorType.XCAFDoc_ColorCurv)

    def werte(c):                            # der CAD-Kern rechnet intern mit linearen Werten, angezeigt sähe das zu dunkel aus
        return tuple(float(x) for x in c.Values(Quantity_TypeOfColor.Quantity_TOC_sRGB))

    def label_farbe(lab):
        c = Quantity_Color()
        for a in arten:
            if XCAFDoc_ColorTool.GetColor_s(lab, a, c):
                return werte(c)
        return None

    def form_farbe(form):
        c = Quantity_Color()
        for a in arten:
            if farbwerk.GetColor(form, a, c):
                return werte(c)
        return None

    def knoten(lab, ort, erbe, tiefe=0):
        ziel = lab
        inst = _name(lab)
        if XCAFDoc_ShapeTool.IsReference_s(lab):
            ziel = TDF_Label()
            XCAFDoc_ShapeTool.GetReferredShape_s(lab, ziel)
        f = label_farbe(lab) or label_farbe(ziel) or erbe
        o = ort.Multiplied(XCAFDoc_ShapeTool.GetLocation_s(lab)) if ort is not None else XCAFDoc_ShapeTool.GetLocation_s(lab)
        k = dict(name=inst, typ=_name(ziel) if ziel is not lab else inst, kinder=[], farbe=f, ort=o, form=None)
        if XCAFDoc_ShapeTool.IsAssembly_s(ziel) and tiefe < 40:
            folge = TDF_LabelSequence()
            XCAFDoc_ShapeTool.GetComponents_s(ziel, folge, False)
            for i in range(1, folge.Length() + 1):
                k["kinder"].append(knoten(folge.Value(i), o, f, tiefe + 1))
        else:
            form = XCAFDoc_ShapeTool.GetShape_s(ziel)
            k["form"] = None if form is None or form.IsNull() else form
            k["sub"] = {}
            folge = TDF_LabelSequence()                    # Farben und Namen einzelner Körper unterhalb des Bauteils
            XCAFDoc_ShapeTool.GetSubShapes_s(ziel, folge)
            for i in range(1, folge.Length() + 1):
                u = folge.Value(i)
                s = XCAFDoc_ShapeTool.GetShape_s(u)
                if s is not None and not s.IsNull():
                    k["sub"][s.TShape()] = (_name(u), label_farbe(u))
        return k

    frei = TDF_LabelSequence()
    formen.GetFreeShapes(frei)
    if not frei.Length():
        raise LadeFehler("Die STEP-Datei enthält keine Geometrie.")
    return [knoten(frei.Value(i), None, None) for i in range(1, frei.Length() + 1)], form_farbe, dok


@dataclass
class Einbau:
    """Alle Körper mit ihrer Lage. ``quelle`` zeigt auf ein Netz oder, negativ, auf eine Marke (-1 = Marke 0, siehe ``step_gross``)."""
    netze: list = field(default_factory=list)              # (n, 3, 3) mm, gleiche Bauteile nur einmal
    quelle: list = field(default_factory=list)
    lage: list = field(default_factory=list)               # (3, 4)
    farbe: list = field(default_factory=list)
    name: list = field(default_factory=list)
    baum: list = field(default_factory=list)               # dict(name, typ, nr, kinder), nr = Stellen in quelle


def _matrix(ort) -> np.ndarray:
    t = ort.Transformation()
    return np.array([[t.Value(i, j) for j in range(1, 5)] for i in range(1, 4)] + [[0, 0, 0, 1.0]])


def einlesen(pfad: str, marken=None) -> Einbau:
    """Liest eine Datei am Stück. marken(form) -> (Liste (Nummer, Matrix 3x4), übrige Formen) für Körper, die ``step_gross`` getrennt liest."""
    from OCP.TopAbs import TopAbs_SOLID
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopLoc import TopLoc_Location

    wurzeln, form_farbe, dok = _baum(pfad)
    aus, merken, diag = Einbau(), {}, 0.0                  # merken: gleiche Bauteile (zehnmal derselbe Widerstand) nur einmal vernetzen
    if marken is None:
        def groesse(k):
            eigene = umfang(k["form"]) if k["form"] is not None else 0.0
            return max([eigene + float(np.linalg.norm(_matrix(k["ort"])[:3, 3])) * (eigene > 0), *(groesse(u) for u in k["kinder"])])
        diag = max(groesse(w) for w in wurzeln)

    def koerper_von(form):
        s = form.TShape()
        if s in merken:
            return merken[s]
        lokal = form.Located(TopLoc_Location())            # ohne eigene Lage
        liste, formen = marken(lokal) if marken is not None else ([], [lokal])
        liste = [(-1 - nr, lage, None, None) for nr, lage in liste]
        teile = []
        for f in formen:
            e, n = TopExp_Explorer(f, TopAbs_SOLID), len(teile)
            while e.More():
                teile.append(e.Current())
                e.Next()
            if len(teile) == n:                            # reines Flächenmodell: als ein Körper nehmen
                teile.append(f)
        for q in teile:
            vernetzen(q, diag or umfang(lokal))
            f = form_farbe(q)
            if f is None:
                for fl in _flaechen(q):
                    if (f := form_farbe(fl)) is not None:
                        break
            aus.netze.append(dreiecke_von(q))
            liste.append((len(aus.netze) - 1, np.eye(4)[:3], f, q.TShape()))
        merken[s] = liste
        return liste

    def sammeln(k):
        eigene = []
        if k["form"] is not None:
            a, b = _matrix(k["ort"]), _matrix(k["form"].Location())
            basis = a if np.allclose(a, b) else a @ b      # beide gleich: die Lage steht bei freien Teilen an beiden Stellen
            for q, lage, f, s in koerper_von(k["form"]):
                un, uf = k["sub"].get(s, ("", None)) if s is not None else ("", None)
                aus.quelle.append(q)
                aus.lage.append((basis @ np.vstack([lage, [0, 0, 0, 1]]))[:3])
                aus.farbe.append(uf or f or k["farbe"] or (-1.0, -1.0, -1.0))
                aus.name.append(un)
                eigene.append(len(aus.quelle) - 1)
        return dict(name=k["name"], typ=k["typ"], nr=eigene, kinder=[sammeln(u) for u in k["kinder"]])
    aus.baum = [sammeln(w) for w in wurzeln]
    del dok
    return aus


# ------------------------------------------------------------------ Zusammensetzen
def zusammensetzen(e: Einbau, datei: str, ersetzt=0) -> Rohmodell:
    """Setzt alle Körper an ihren Platz und fasst sie zu Bauteilen zusammen."""
    from .koerperwerte import koerperwerte, ohne_entartete
    zahl = np.array([len(e.netze[q]) for q in e.quelle], np.int64)
    if not zahl.sum():
        raise LadeFehler("Aus der STEP-Datei ließ sich kein Netz erzeugen.")
    t, ab = np.empty((int(zahl.sum()), 3, 3), np.float32), np.concatenate([[0], np.cumsum(zahl)])
    for i, (q, m) in enumerate(zip(e.quelle, e.lage)):
        t[ab[i]:ab[i + 1]] = (e.netze[q].reshape(-1, 3).astype(np.float64) @ m[:, :3].T + m[:, 3]).reshape(-1, 3, 3)
    k = np.repeat(np.arange(len(zahl), dtype=np.int32), zahl)
    ok = np.isfinite(t).all((1, 2))
    if not ok.all():
        t, k = t[ok], k[ok]
    t, k = ohne_entartete(t, k)
    vol, _ = koerperwerte(t, k, len(zahl))
    m = Rohmodell(t, k, vol, np.array(e.farbe, float).reshape(-1, 3), list(e.name), [], datei, ersetzt)
    m.teile = _teile_bilden(m, e.baum)
    return m


def lade_step(pfad: str) -> Rohmodell:
    """Liest die Datei am Stück und direkt in diesem Prozess."""
    if not os.path.isfile(pfad):
        raise LadeFehler("Die Datei wurde nicht gefunden.")
    return zusammensetzen(einlesen(pfad), os.path.basename(pfad))


def kennzeichen(name: str, typ: str = "") -> str:
    """Bezeichnung in der Schaltung (U1, R12 …) oder ""."""
    if m := NACHGESTELLT.match(name):
        return m[2]
    m = KENNZEICHEN.match(name) or KENNZEICHEN.match(typ)
    return m[1] if m else ""


@njit(cache=True, nogil=True)
def _beruehrend(lo, hi, rand):
    """Gruppen von Quadern, die sich berühren. Liefert je Quader die Nummer seiner Gruppe."""
    n = len(lo)
    gruppe = np.arange(n)
    folge = np.argsort(lo[:, 0])

    def kopf(i):
        while gruppe[i] != i:
            gruppe[i] = gruppe[gruppe[i]]
            i = gruppe[i]
        return i
    for x in range(n):
        i = folge[x]
        for y in range(x + 1, n):
            j = folge[y]
            if lo[j, 0] > hi[i, 0] + rand:
                break
            if lo[i, 1] <= hi[j, 1] + rand and lo[j, 1] <= hi[i, 1] + rand and lo[i, 2] <= hi[j, 2] + rand and lo[j, 2] <= hi[i, 2] + rand:
                gruppe[kopf(i)] = kopf(j)
    for i in range(n):
        gruppe[i] = kopf(i)
    return gruppe


def _teile_bilden(m: Rohmodell, baum) -> list:
    """Baumknoten zu Bauteilen zusammenfassen: große Baugruppen sind Behälter, kleine sind Bauteile."""
    lo, hi = m.kaesten()
    ok = np.isfinite(lo).all(1)
    ganz = float(np.linalg.norm(hi[ok].max(0) - lo[ok].min(0)))
    teile = []

    def alle(k):
        k["alle"] = [i for i in k["nr"] if ok[i]] + [i for u in k["kinder"] for i in alle(u)]
        # Baugruppen mit R…, C…, U… sind bestückte Platinen und damit nie selbst ein Bauteil
        arten = {re.match("[A-Za-z]+", x)[0] for u in k["kinder"] if (x := kennzeichen(u["name"], u["typ"]))}
        k["bestueckt"] = len(arten) > 2 or any(u["bestueckt"] for u in k["kinder"])
        return k["alle"]

    def gehen(k, geerbt=""):
        nr = np.array(k["alle"], int)
        if not len(nr):
            return
        diag = float(np.linalg.norm(hi[nr].max(0) - lo[nr].min(0)))
        kinder = [u for u in k["kinder"] if u["alle"]]
        kennung = KENNZEICHEN.match(k["name"]) or NACHGESTELLT.match(k["name"]) or KENNZEICHEN.match(k["typ"])
        if kinder and (k["bestueckt"] and not kennung or diag > 0.55 * ganz and not (kennung and len(kinder) < 40 and diag < 0.8 * ganz) or len(kinder) == 1 and not kennung):
            for u in kinder:
                gehen(u, k["name"] or geerbt)
            eigene = np.array([i for i in k["nr"] if ok[i]], int)
            if len(eigene):
                teile.append(Rohteil(k["name"] or k["typ"] or geerbt, k["typ"], eigene))
            return
        name, typ = k["name"], k["typ"]
        if a := NACHGESTELLT.match(name):
            name, typ = a[2], a[1]
        elif (a := KENNZEICHEN.match(typ)) and not KENNZEICHEN.match(name):
            name = a[1]
        elif a := KENNZEICHEN.match(name):
            typ = typ if typ != name else name[len(a[1]):].strip(" _-:")
            name = a[1]
        if len(nr) > 1 and not kinder and diag > 0.55 * ganz:
            lose_teile(nr, name or typ or geerbt)
        else:
            teile.append(Rohteil(name or typ or geerbt, typ, nr))

    def lose_teile(nr, name):
        """Datei ohne Baugruppen: Körper, deren Hüllquader sich berühren, bilden ein Bauteil. Der größte Körper bleibt für sich."""
        gross = np.linalg.norm(hi[nr] - lo[nr], axis=1) > 0.55 * ganz
        for i in nr[gross]:
            teile.append(Rohteil(m.namen[i] or name, name, np.array([i])))
        rest = nr[~gross]
        if not len(rest):
            return
        k = _beruehrend(lo[rest], hi[rest], 0.03)
        folge = np.argsort(k, kind="stable")
        for nn in np.split(rest[folge], np.nonzero(np.diff(k[folge]))[0] + 1):
            haupt = nn[np.argmax(m.volumen[nn])]
            teile.append(Rohteil(m.namen[haupt], "", nn))
    for w in baum:
        alle(w)
        gehen(w)
    zahl = 0
    for t in teile:
        if not t.name:
            zahl += 1
            t.name = f"Teil {zahl}"
    # doppelte Namen durchnummerieren
    gesehen = {}
    for t in teile:
        gesehen[t.name] = gesehen.get(t.name, 0) + 1
    lauf = {}
    for t in teile:
        if gesehen[t.name] > 1:
            lauf[t.name] = lauf.get(t.name, 0) + 1
            t.name = f"{t.name} ({lauf[t.name]})"
    return teile


# ------------------------------------------------------------------ Ablage auf der Platte
def speichern(m: Rohmodell, ziel):
    np.savez(ziel, dreiecke=m.dreiecke.astype(np.float32), koerper=m.koerper, volumen=m.volumen, farben=m.farben, ersetzt=m.ersetzt,
             namen=np.array(m.namen, dtype=str), t_name=np.array([t.name for t in m.teile], dtype=str),
             t_typ=np.array([t.typ for t in m.teile], dtype=str), t_zahl=np.array([len(t.koerper) for t in m.teile]),
             t_koerper=np.concatenate([t.koerper for t in m.teile]) if m.teile else np.zeros(0, int))


def oeffnen(ziel: str, datei: str) -> Rohmodell:
    with np.load(ziel) as d:
        m = Rohmodell(d["dreiecke"], d["koerper"], d["volumen"], d["farben"], [str(x) for x in d["namen"]], [], datei,
                      int(d["ersetzt"]) if "ersetzt" in d.files else 0)
        if len(m.koerper) and (np.diff(m.koerper) < 0).any():          # Projekte aus v1.0.0 sind schon geordnet, doch darauf baut hier alles auf
            i = np.argsort(m.koerper, kind="stable")
            m.dreiecke, m.koerper = m.dreiecke[i], m.koerper[i]
        ab, namen, typen, nr = np.concatenate([[0], np.cumsum(d["t_zahl"])]), d["t_name"], d["t_typ"], d["t_koerper"]
        for i, (n, t) in enumerate(zip(namen, typen)):
            m.teile.append(Rohteil(str(n), str(t), nr[ab[i]:ab[i + 1]]))
        return m


# ------------------------------------------------------------------ eigener Prozess
def notieren(ordner: str, text: str):
    """Einzelheiten für die Fehlersuche. Darf nie selbst zum Fehler werden."""
    try:
        with open(os.path.join(ordner, "protokoll.txt"), "a", encoding="utf-8") as f:
            f.write(text.rstrip() + "\n")
    except OSError:
        pass


def pid_merken(ordner: str, nummer=""):
    """Damit das Programm beim Abbrechen auch wirklich alle Prozesse beenden kann."""
    try:
        with open(os.path.join(ordner, f"pid_{os.getpid()}"), "w", encoding="ascii") as f:
            f.write(nummer)
    except OSError:
        pass


def arbeiter(quelle: str, ordner: str, weg: str) -> int:
    """Wird als Unterprozess aufgerufen: ``--step-lesen quelle ordner weg``. weg: "pakete" oder "ganz"."""
    ziel = os.path.join(ordner, "netz.npz")
    pid_merken(ordner)

    def melde(anteil, text):
        try:
            with open(os.path.join(ordner, "stand.tmp"), "w", encoding="utf-8") as f:
                json.dump([anteil, text], f)
            os.replace(os.path.join(ordner, "stand.tmp"), os.path.join(ordner, "stand.json"))
        except OSError:                      # wird gerade gelesen; die nächste Meldung kommt bestimmt
            pass
    try:
        m = None
        if weg == "pakete":
            from . import step_gross
            try:
                m = step_gross.lade(quelle, ordner, _aufruf, melde)
            except LadeFehler:
                raise
            except Exception:  # noqa: BLE001  (dann eben am Stück)
                notieren(ordner, traceback.format_exc())
            if m is None:
                notieren(ordner, "Paketweises Lesen nicht möglich, die Datei wird am Stück gelesen.")
                melde(0.1, "Datei wird am Stück gelesen, das dauert länger")
        if m is None:
            m = lade_step(quelle)
        speichern(m, ziel)
        return 0
    except LadeFehler as e:
        meldung = str(e)
    except MemoryError:
        meldung = "Der Arbeitsspeicher reicht für diese STEP-Datei nicht aus."
    except Exception as e:  # noqa: BLE001
        notieren(ordner, traceback.format_exc())
        meldung = f"Unerwarteter Fehler beim Einlesen: {type(e).__name__}: {e}"
    with open(os.path.join(ordner, "fehler.txt"), "w", encoding="utf-8") as f:
        f.write(meldung)
    return 1


def _aufruf(*argumente) -> list[str]:
    if getattr(sys, "frozen", False):
        return [sys.executable, *argumente]
    wurzel = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    return [sys.executable, os.path.join(wurzel, "run.py"), *argumente]


def starten(befehl):
    flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    return subprocess.Popen(befehl, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=flags,
                            env={**os.environ, "PYINSTALLER_SUPPRESS_SPLASH_SCREEN": "1"})


def _beenden(p, ordner):
    p.kill()
    p.wait()
    for x in os.listdir(ordner):
        if x.startswith("pid_"):
            try:
                os.kill(int(x[4:]), signal.SIGTERM if sys.platform == "win32" else signal.SIGKILL)
            except (OSError, ValueError):
                pass


def lade_im_prozess(pfad: str, abbruch=None, melde=None, wege=None) -> Rohmodell:
    """Liest die Datei außerhalb des Programmprozesses. ``abbruch()`` darf True liefern, ``melde(Anteil, Text)`` berichtet den Fortschritt.

    wege: Reihenfolge der Versuche ("pakete", "ganz"), sonst nach Dateigröße.
    """
    from . import step_gross, step_merken
    if not pfad.lower().endswith(ENDUNGEN):
        raise LadeFehler("Bitte eine STEP-Datei (.stp oder .step) wählen.")
    if not os.path.isfile(pfad):
        raise LadeFehler("Die Datei wurde nicht gefunden.")
    melde, name = melde or (lambda *_: None), os.path.basename(pfad)
    beginn = time.time()
    try:
        groesse = os.path.getsize(pfad)
        schluessel = step_merken.schluessel(pfad)
    except OSError as e:
        raise LadeFehler(f"Die Datei lässt sich nicht lesen: {e.strerror or e}") from None
    if (m := step_merken.holen(schluessel, name)) is not None:
        return m
    if wege is None:
        wege = ("pakete", "ganz") if groesse >= step_gross.AB_GROESSE else ("ganz", "pakete")
    verlauf = []
    for weg in wege:
        with tempfile.TemporaryDirectory(prefix="platinenthermik_", ignore_cleanup_errors=True) as ordner:
            code = _versuch(pfad, ordner, weg, abbruch, melde)
            if code == 0 and os.path.isfile(os.path.join(ordner, "netz.npz")):
                m = oeffnen(os.path.join(ordner, "netz.npz"), name)
                if time.time() - beginn > 4 and not m.ersetzt:
                    step_merken.ablegen(schluessel, os.path.join(ordner, "netz.npz"))
                return m
            notizen = ""
            if os.path.isfile(os.path.join(ordner, "protokoll.txt")):
                with open(os.path.join(ordner, "protokoll.txt"), encoding="utf-8", errors="replace") as f:
                    notizen = f.read()
            fehler = ""
            if os.path.isfile(os.path.join(ordner, "fehler.txt")):
                with open(os.path.join(ordner, "fehler.txt"), encoding="utf-8", errors="replace") as f:
                    fehler = f.read()
            verlauf.append((weg, code, fehler, notizen))
            if fehler and not fehler.startswith("Unerwarteter"):       # klare Aussage über die Datei, ein zweiter Versuch ändert nichts
                break
            melde(0.05, "Erster Versuch misslungen, die Datei wird auf anderem Weg gelesen")
    abgelegt = _protokollieren(name, groesse, verlauf)
    klar = next((f for _, _, f, _ in verlauf if f), "")
    if klar and not klar.startswith("Unerwarteter"):
        raise LadeFehler(klar + ("" if _vollstaendig(pfad) else " Ihr Ende fehlt, vermutlich wurde das Exportieren oder Kopieren abgebrochen."))
    code = verlauf[-1][1] & 0xFFFFFFFF
    raise LadeFehler((klar or f"Der CAD-Kern ist beim Lesen dieser STEP-Datei abgestürzt (Code {code:#x}).") +
                     (f"\nEinzelheiten stehen in {protokolldatei}" if abgelegt else ""))


def _vollstaendig(pfad) -> bool:
    try:
        with open(pfad, "rb") as f:
            f.seek(max(0, os.path.getsize(pfad) - 4096))
            return b"END-ISO-10303-21" in f.read()
    except OSError:
        return True


def _versuch(pfad, ordner, weg, abbruch, melde) -> int:
    p = starten(_aufruf("--step-lesen", os.path.abspath(pfad), ordner, weg))
    stand, zuletzt = os.path.join(ordner, "stand.json"), None
    while True:
        try:
            return p.wait(0.1)
        except subprocess.TimeoutExpired:
            pass
        if abbruch is not None and abbruch():
            _beenden(p, ordner)
            raise LadeFehler("Abgebrochen.")
        try:
            with open(stand, encoding="utf-8") as f:
                neu = json.load(f)
            if neu != zuletzt:
                zuletzt = neu
                melde(float(neu[0]), str(neu[1]))
        except (OSError, ValueError):
            pass


def _protokollieren(name, groesse, verlauf) -> bool:
    if not protokolldatei:
        return False
    from .. import __version__
    try:
        os.makedirs(os.path.dirname(protokolldatei), exist_ok=True)
        with open(protokolldatei, "w", encoding="utf-8") as f:
            f.write(f"Platinen-Thermik-MK1 {__version__}, {sys.platform}, {time.strftime('%d.%m.%Y %H:%M')}\nDatei: {name}, {groesse / 1e6:.1f} MB\n")
            for weg, code, fehler, notizen in verlauf:
                f.write(f"\nWeg „{weg}“: Code {code & 0xFFFFFFFF:#x} {fehler}\n{notizen}")
        return True
    except OSError:
        return False
