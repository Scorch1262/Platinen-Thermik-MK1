"""STEP-Dateien mit Baugruppen, Namen und Farben einlesen und in Dreiecke umwandeln (Open CASCADE).

Das Einlesen läuft in einem eigenen Prozess (``lade_im_prozess``): Open CASCADE blockiert den Python-Interpreter
während des Lesens, und eine beschädigte Datei darf das Programm nicht mitreißen.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field

import numpy as np

ENDUNGEN = (".stp", ".step")
KENNZEICHEN = re.compile(r"^([A-Za-z]{1,4}\d{1,4}[A-Za-z]?)(?![A-Za-z0-9])")       # U1, R12, LED3 …
NICHTSSAGEND = re.compile(r"^(nauo\d*|=>.*|\s*|compound|solid|shape|assembly|open cascade.*|component\d*|part\d*|no_?name|unnamed)$", re.I)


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
    """Dreiecke in Millimetern, Koordinaten wie in der STEP-Datei."""
    dreiecke: np.ndarray                     # (n, 3, 3)
    koerper: np.ndarray                      # (n,) Körpernummer
    volumen: np.ndarray                      # (k,) mm³
    farben: np.ndarray                       # (k, 3) 0..1, -1 = ohne Farbe
    namen: list = field(default_factory=list)      # Name je Körper (kann leer sein)
    teile: list = field(default_factory=list)      # Rohteil
    datei: str = ""

    @property
    def grenzen(self):
        p = self.dreiecke.reshape(-1, 3)
        return p.min(0), p.max(0)


# ------------------------------------------------------------------ Vernetzen
def _flaechen(form):
    from OCP.TopAbs import TopAbs_FACE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS
    e = TopExp_Explorer(form, TopAbs_FACE)
    while e.More():
        yield TopoDS.Face(e.Current())
        e.Next()


def _dreiecke(form) -> np.ndarray:
    from OCP.BRep import BRep_Tool
    from OCP.StlAPI import StlAPI_Writer
    from OCP.TopAbs import TopAbs_REVERSED
    from OCP.TopLoc import TopLoc_Location
    netze = [(f, o, n) for f in _flaechen(form) if (n := BRep_Tool.Triangulation_s(f, o := TopLoc_Location())) is not None and n.NbTriangles()]
    zahl = sum(n.NbTriangles() for _, _, n in netze)
    if zahl > 1500:                          # der Umweg über eine STL-Datei ist viel schneller als Punkt für Punkt aus Python
        with tempfile.TemporaryDirectory(prefix="platinenthermik_") as ordner:
            datei = os.path.join(ordner, "n.stl")
            w = StlAPI_Writer()
            w.ASCIIMode = False
            if w.Write(form, datei) and os.path.getsize(datei) == 84 + 50 * zahl:
                roh = np.fromfile(datei, np.dtype([("n", "<f4", 3), ("p", "<f4", (3, 3)), ("a", "<u2")]), offset=84)
                return roh["p"].astype(np.float64)
    aus = [np.zeros((0, 3, 3))]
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
        aus.append(punkte[idx])
    return np.concatenate(aus)


def _umfang(form) -> float:
    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib
    k = Bnd_Box()
    BRepBndLib.Add_s(form, k, True)
    return 0.0 if k.IsVoid() else float(k.CornerMin().Distance(k.CornerMax()))


def _vernetzen(form, diag):
    """Netz erzeugen. Kleinteile bekommen gröbere Rundungen, damit Platinen mit Tausenden Beinchen handlich bleiben."""
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.IMeshTools import IMeshTools_Parameters
    eigen = max(_umfang(form), 1e-6)
    p = IMeshTools_Parameters()
    p.Deflection = p.DeflectionInterior = float(np.clip(eigen * 2.5e-3, 0.004, 0.15))
    p.MinSize = p.Deflection / 4
    p.Angle = 0.35 if eigen > 0.08 * diag else 0.6
    p.AngleInterior = 2 * p.Angle
    p.InParallel = True
    BRepMesh_IncrementalMesh(form, p)


# ------------------------------------------------------------------ Baum mit Namen und Farben
def _name(label) -> str:
    from OCP.TDataStd import TDataStd_Name
    a = TDataStd_Name()
    if label.FindAttribute(TDataStd_Name.GetID_s(), a):
        n = a.Get().ToExtString().strip()
        try:                                 # Umlaute kommen je nach Programm als einzelne UTF-8-Bytes an
            n = n.encode("latin-1").decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            pass
        return "" if NICHTSSAGEND.match(n) else n
    return ""


def _baum(pfad):
    """Liest die Datei und liefert (Liste der Knoten, Farbfunktion). Knoten: dict(name, typ, form, kinder)."""
    from OCP.IFSelect import IFSelect_ReturnStatus
    from OCP.Quantity import Quantity_Color
    from OCP.STEPCAFControl import STEPCAFControl_Reader
    from OCP.TCollection import TCollection_ExtendedString
    from OCP.collections import Sequence_TDF_Label as TDF_LabelSequence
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

    def label_farbe(lab):
        c = Quantity_Color()
        for a in arten:
            try:
                if XCAFDoc_ColorTool.GetColor_s(lab, a, c):
                    return (c.Red(), c.Green(), c.Blue())
            except TypeError:
                return None
        return None

    def form_farbe(form):
        c = Quantity_Color()
        for a in arten:
            if farbwerk.GetColor(form, a, c):
                return (c.Red(), c.Green(), c.Blue())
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
            k["form"] = XCAFDoc_ShapeTool.GetShape_s(ziel)
            k["sub"] = {}
            folge = TDF_LabelSequence()                    # Farben und Namen einzelner Körper unterhalb des Bauteils
            XCAFDoc_ShapeTool.GetSubShapes_s(ziel, folge)
            for i in range(1, folge.Length() + 1):
                u = folge.Value(i)
                s = XCAFDoc_ShapeTool.GetShape_s(u)
                k["sub"][s.TShape()] = (_name(u), label_farbe(u))
        return k

    frei = TDF_LabelSequence()
    formen.GetFreeShapes(frei)
    if not frei.Length():
        raise LadeFehler("Die STEP-Datei enthält keine Geometrie.")
    return [knoten(frei.Value(i), None, None) for i in range(1, frei.Length() + 1)], form_farbe, dok


def lade_step(pfad: str) -> Rohmodell:
    """Liest die Datei direkt in diesem Prozess."""
    from OCP.TopAbs import TopAbs_SOLID
    from OCP.TopExp import TopExp_Explorer

    from .koerperwerte import koerperwerte, ohne_entartete

    if not os.path.isfile(pfad):
        raise LadeFehler("Die Datei wurde nicht gefunden.")
    wurzeln, form_farbe, dok = _baum(pfad)
    t_liste, k_liste, farben, namen, blatt_koerper = [np.zeros((0, 3, 3))], [np.zeros(0, np.int64)], [], [], {}
    n = 0
    merken = {}                              # gleiche Bauteile (zehnmal derselbe Widerstand) nur einmal vernetzen
    diag = [0.0]

    def groesse(k):
        if k["form"] is not None:
            diag[0] = max(diag[0], _umfang(k["form"].Located(k["ort"]) if not k["ort"].IsIdentity() else k["form"]))
        for u in k["kinder"]:
            groesse(u)
    for w in wurzeln:
        groesse(w)

    def matrix(ort):
        t = ort.Transformation()
        return np.array([[t.Value(i, j) for j in range(1, 5)] for i in range(1, 4)])

    def koerper_von(form):
        s = form.TShape()
        if s in merken:
            return merken[s]
        lokal = form.Located(type(form.Location())())        # ohne eigene Lage
        teile, e = [], TopExp_Explorer(lokal, TopAbs_SOLID)
        while e.More():
            teile.append(e.Current())
            e.Next()
        if not teile:                                        # reines Flächenmodell: als ein Körper nehmen
            teile = [lokal]
        aus = []
        for q in teile:
            _vernetzen(q, diag[0])
            f = form_farbe(q)
            if f is None:
                for fl in _flaechen(q):
                    if (f := form_farbe(fl)) is not None:
                        break
            aus.append((_dreiecke(q), f, q.TShape()))
        merken[s] = aus
        return aus

    def sammeln(k):
        nonlocal n
        nummern = []
        if k["form"] is not None:
            basis = np.vstack([matrix(k["ort"]), [0, 0, 0, 1]]) @ np.vstack([matrix(k["form"].Location()), [0, 0, 0, 1]])
            if k["ort"].IsIdentity() is False and k["form"].Location().IsIdentity() is False and np.allclose(matrix(k["ort"]), matrix(k["form"].Location())):
                basis = np.vstack([matrix(k["ort"]), [0, 0, 0, 1]])
            for t, f, s in koerper_von(k["form"]):
                if not len(t):
                    continue
                un, uf = k.get("sub", {}).get(s, ("", None))
                t_liste.append(t @ basis[:3, :3].T + basis[:3, 3])
                k_liste.append(np.full(len(t), n))
                farben.append(uf or f or k["farbe"] or (-1, -1, -1))
                namen.append(un)
                nummern.append(n)
                n += 1
        for u in k["kinder"]:
            nummern += sammeln(u)
        blatt_koerper[id(k)] = nummern
        return nummern
    for w in wurzeln:
        sammeln(w)
    if n == 0:
        raise LadeFehler("Aus der STEP-Datei ließ sich kein Netz erzeugen.")
    t, k = ohne_entartete(np.concatenate(t_liste), np.concatenate(k_liste))
    vol, _ = koerperwerte(t, k, n)
    m = Rohmodell(t, k.astype(np.int32), vol, np.array(farben, float).reshape(-1, 3), namen, [], os.path.basename(pfad))
    m.teile = _teile_bilden(m, wurzeln, blatt_koerper)
    del dok
    return m


def _kaesten(m: Rohmodell):
    n = len(m.volumen)
    lo, hi = np.full((n, 3), np.inf), np.full((n, 3), -np.inf)
    a, b = m.dreiecke.min(1), m.dreiecke.max(1)
    np.minimum.at(lo, m.koerper, a)
    np.maximum.at(hi, m.koerper, b)
    return lo, hi


def _teile_bilden(m: Rohmodell, wurzeln, blatt_koerper) -> list:
    """Baumknoten zu Bauteilen zusammenfassen: große Baugruppen sind Behälter, kleine sind Bauteile."""
    lo, hi = _kaesten(m)
    ok = np.isfinite(lo).all(1)
    ganz = float(np.linalg.norm(hi[ok].max(0) - lo[ok].min(0)))
    teile = []

    def gehen(k, geerbt=""):
        nr = np.array([i for i in blatt_koerper[id(k)] if ok[i]], int)
        if not len(nr):
            return
        diag = float(np.linalg.norm(hi[nr].max(0) - lo[nr].min(0)))
        kinder = [u for u in k["kinder"] if blatt_koerper[id(u)]]
        kennung = KENNZEICHEN.match(k["name"]) or KENNZEICHEN.match(k["typ"])
        if kinder and (diag > 0.55 * ganz and not (kennung and len(kinder) < 40 and diag < 0.8 * ganz) or len(kinder) == 1 and not kennung):
            for u in kinder:
                gehen(u, k["name"] or geerbt)
            return
        name, typ = k["name"], k["typ"]
        if (a := KENNZEICHEN.match(typ)) and not KENNZEICHEN.match(name):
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
        gross = np.array([np.linalg.norm(hi[i] - lo[i]) > 0.55 * ganz for i in nr])
        for i in nr[gross]:
            teile.append(Rohteil(m.namen[i] or name, name, np.array([i])))
        rest = nr[~gross]
        gruppe = np.arange(len(rest))

        def kopf(i):
            while gruppe[i] != i:
                gruppe[i] = gruppe[gruppe[i]]
                i = gruppe[i]
            return i
        order = np.argsort(lo[rest, 0])
        rand = 0.03
        for x, i in enumerate(order):
            for j in order[x + 1:]:
                if lo[rest[j], 0] > hi[rest[i], 0] + rand:
                    break
                if (lo[rest[i]] <= hi[rest[j]] + rand).all() and (lo[rest[j]] <= hi[rest[i]] + rand).all():
                    gruppe[kopf(i)] = kopf(j)
        k = np.array([kopf(i) for i in range(len(rest))], int)
        for g in np.unique(k):
            nn = rest[k == g]
            haupt = nn[np.argmax(m.volumen[nn])]
            teile.append(Rohteil(m.namen[haupt], "", nn))
    for w in wurzeln:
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


# ------------------------------------------------------------------ eigener Prozess
def speichern(m: Rohmodell, ziel: str):
    np.savez(ziel, dreiecke=m.dreiecke.astype(np.float32), koerper=m.koerper, volumen=m.volumen, farben=m.farben,
             namen=np.array(m.namen, dtype=str), t_name=np.array([t.name for t in m.teile], dtype=str),
             t_typ=np.array([t.typ for t in m.teile], dtype=str), t_zahl=np.array([len(t.koerper) for t in m.teile]),
             t_koerper=np.concatenate([t.koerper for t in m.teile]) if m.teile else np.zeros(0, int))


def oeffnen(ziel: str, datei: str) -> Rohmodell:
    with np.load(ziel) as d:
        m = Rohmodell(d["dreiecke"].astype(np.float64), d["koerper"], d["volumen"], d["farben"], [str(x) for x in d["namen"]], [], datei)
        ab = np.concatenate([[0], np.cumsum(d["t_zahl"])])
        for i, (n, t) in enumerate(zip(d["t_name"], d["t_typ"])):
            m.teile.append(Rohteil(str(n), str(t), d["t_koerper"][ab[i]:ab[i + 1]]))
        return m


def arbeiter(quelle: str, ziel: str) -> int:
    """Wird als Unterprozess aufgerufen: ``--step-lesen quelle ziel``."""
    try:
        speichern(lade_step(quelle), ziel)
        return 0
    except LadeFehler as e:
        meldung = str(e)
    except Exception as e:  # noqa: BLE001
        meldung = f"Unerwarteter Fehler beim Einlesen: {type(e).__name__}: {e}"
    with open(ziel + ".fehler.txt", "w", encoding="utf-8") as f:
        f.write(meldung)
    return 1


def _aufruf(*argumente) -> list[str]:
    if getattr(sys, "frozen", False):
        return [sys.executable, *argumente]
    wurzel = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    return [sys.executable, os.path.join(wurzel, "run.py"), *argumente]


def lade_im_prozess(pfad: str, abbruch=None) -> Rohmodell:
    """Liest die Datei außerhalb des Programmprozesses. ``abbruch()`` darf True liefern, um abzubrechen."""
    if not pfad.lower().endswith(ENDUNGEN):
        raise LadeFehler("Bitte eine STEP-Datei (.stp oder .step) wählen.")
    if not os.path.isfile(pfad):
        raise LadeFehler("Die Datei wurde nicht gefunden.")
    with tempfile.TemporaryDirectory(prefix="platinenthermik_", ignore_cleanup_errors=True) as ordner:
        ziel = os.path.join(ordner, "netz.npz")
        flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        p = subprocess.Popen(_aufruf("--step-lesen", os.path.abspath(pfad), ziel), stdin=subprocess.DEVNULL,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=flags,
                             env={**os.environ, "PYINSTALLER_SUPPRESS_SPLASH_SCREEN": "1"})
        while True:
            try:
                p.wait(0.1)
                break
            except subprocess.TimeoutExpired:
                if abbruch is not None and abbruch():
                    p.kill()
                    p.wait()
                    raise LadeFehler("Abgebrochen.") from None
        if os.path.isfile(ziel + ".fehler.txt"):
            with open(ziel + ".fehler.txt", encoding="utf-8") as f:
                raise LadeFehler(f.read())
        if p.returncode != 0 or not os.path.isfile(ziel):
            raise LadeFehler("Die STEP-Datei konnte nicht verarbeitet werden (Einlesen abgestürzt).")
        return oeffnen(ziel, os.path.basename(pfad))
