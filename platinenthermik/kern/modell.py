"""Platine, Bauteile, Kühlkörper und Gehäuse als gemeinsames Modell.

Koordinaten der Szene in Millimetern: Mitte der Platine im Ursprung, Oberseite der Platine bei z = 0, z zeigt von der
Bestückungsseite weg. Kühlkörper und Gehäuse aus derselben CAD-Baugruppe übernehmen dieselbe Verschiebung und passen damit sofort.
"""
from __future__ import annotations

import colorsys
import itertools
import math
import re
from dataclasses import dataclass, field

import numpy as np
from numba import njit

from . import werkstoffe as ws
from .step_lader import KENNZEICHEN, Rohmodell, kennzeichen

ARTEN = {"platine": "Platine", "bauteil": "Bauteil", "kupfer": "Leiterbahnen", "kuehlkoerper": "Kühlkörper", "gehaeuse": "Gehäuse"}
_zaehler = itertools.count(1)


class ModellFehler(Exception):
    pass


@dataclass(eq=False)                          # Teile sind nur mit sich selbst gleich, Felder mit Netzen lassen sich nicht vergleichen
class Teil:
    name: str
    typ: str
    art: str
    dreiecke: np.ndarray                     # (n, 3, 3) mm, Szene
    koerper: np.ndarray                      # (n,) Körper 0..k-1
    volumen: np.ndarray                      # (k,) mm³
    farben: np.ndarray                       # (k, 3), -1 = ohne
    werkstoff: str = ""
    stoffe: list = field(default_factory=list)       # je Körper, "" = Werkstoff des Teils
    leistung: float = 0.0                    # W
    quelle: str = ""                         # "hand" oder "bild"
    anbindung: str = ""
    grenze: float = 0.0                      # °C
    vias: int = 0                            # Thermovias unter dem Bauteil
    aktiv: bool = True
    nr: int = field(default_factory=lambda: next(_zaehler))
    nummern: np.ndarray | None = None        # Nummern der Körper in der STEP-Datei

    @property
    def kasten(self):
        q = getattr(self, "_kasten", None)
        if q is None or q[0] is not self.dreiecke:                   # merken, bis sich das Netz ändert: Platinen haben Tausende Teile
            p = self.dreiecke.reshape(-1, 3)
            q = self._kasten = self.dreiecke, p.min(0), p.max(0)
        return q[1].copy(), q[2].copy()

    @property
    def mitte(self):
        a, b = self.kasten
        return (a + b) / 2

    def stoff(self, k: int) -> str:
        return (self.stoffe[k] if k < len(self.stoffe) else "") or self.werkstoff

    def farbe(self) -> tuple:
        f = self.farben[int(np.argmax(self.volumen))]
        if f[0] >= 0:
            return tuple(float(x) for x in f)
        w = ws.ALLE.get(self.werkstoff)
        h = (w.farbe if w else "#8D97A5").lstrip("#")
        return tuple(int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))


@dataclass(eq=False)
class Einfuhr:
    """Eine eingelesene STEP-Datei mit ihrer Lage in der Szene."""
    roh: Rohmodell
    art: str
    basis: np.ndarray                        # (3, 4) Datei -> Szene ohne die eigene Lage
    versatz: np.ndarray = field(default_factory=lambda: np.zeros(3))
    drehung: np.ndarray = field(default_factory=lambda: np.zeros(3))         # Grad um x, y, z (in dieser Reihenfolge)
    teile: list = field(default_factory=list)
    inhalt: bytes = b""                      # Original für die Projektdatei
    kontakt: str = ""
    nr: int = field(default_factory=lambda: next(_zaehler))
    aus_platine: bool = False                # in der Datei der Platine markiert statt eigens geladen
    vorher: list = field(default_factory=list)       # Bauteile, aus denen der markierte Kühlkörper entstanden ist
    _lokal: list = field(default_factory=list)

    @property
    def name(self) -> str:
        return re.sub(r"\.(stp|step)$", "", self.roh.datei, flags=re.I)

    def stellen(self):
        """Dreiecke der Teile aus Datei, Basis und Lage neu berechnen."""
        if self.art == "platine":                                     # liegt fest, die Ausgangslage muss niemand aufheben
            if not self._lokal:
                for t in self.teile:
                    t.dreiecke = t.dreiecke @ self.basis[:, :3].T + self.basis[:, 3]
                self._lokal = [True]
            return
        if not self._lokal:
            self._lokal = [t.dreiecke @ self.basis[:, :3].T + self.basis[:, 3] for t in self.teile]
            p = np.concatenate([d.reshape(-1, 3) for d in self._lokal])
            self._mitte = (p.min(0) + p.max(0)) / 2
        r = drehmatrix(self.drehung)
        for t, d in zip(self.teile, self._lokal):
            t.dreiecke = (d - self._mitte) @ r.T + self._mitte + self.versatz

    @property
    def kasten(self):
        a = [t.kasten for t in self.teile]
        return np.min([x[0] for x in a], 0), np.max([x[1] for x in a], 0)


def drehmatrix(grad) -> np.ndarray:
    a, b, c = np.radians(grad)
    x = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
    y = np.array([[math.cos(b), 0, math.sin(b)], [0, 1, 0], [-math.sin(b), 0, math.cos(b)]])
    z = np.array([[math.cos(c), -math.sin(c), 0], [math.sin(c), math.cos(c), 0], [0, 0, 1]])
    m = z @ y @ x
    return np.where(np.abs(m) < 1e-12, 0.0, m)


def winkel(m) -> np.ndarray:
    """Umkehrung von ``drehmatrix``: Winkel in Grad."""
    b = math.asin(max(-1.0, min(1.0, -m[2, 0])))
    if abs(math.cos(b)) > 1e-6:
        a, c = math.atan2(m[2, 1], m[2, 2]), math.atan2(m[1, 0], m[0, 0])
    else:
        a, c = math.atan2(-m[1, 2], m[1, 1]), 0.0
    return np.round(np.degrees([a, b, c]), 6) + 0.0


def _normalen(t):
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    a = np.linalg.norm(n, axis=1)
    return n / np.maximum(a, 1e-30)[:, None], a / 2


def _drehung_nach_z(n) -> np.ndarray:
    """Drehmatrix, die n auf +z dreht. Achsparallele Lagen bleiben achsparallel."""
    n = np.asarray(n, float) / np.linalg.norm(n)
    for i in range(3):
        if abs(abs(n[i]) - 1) < 2e-4:
            n = np.sign(n[i]) * np.eye(3)[i]
    if n[2] > 1 - 1e-9:
        return np.eye(3)
    if n[2] < -1 + 1e-9:
        return np.diag([1.0, -1.0, -1.0])
    v = np.cross(n, [0, 0, 1.0])
    k = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    m = np.eye(3) + k + k @ k / (1 + n[2])
    return np.where(np.abs(m) < 1e-12, 0.0, m)


def _hauptnormale(t) -> np.ndarray:
    """Richtung mit der größten ebenen Fläche (die Platinenseiten)."""
    n, a = _normalen(t)
    n = np.where((n @ [1.0, 1.7, 2.9] < 0)[:, None], -n, n)
    r = np.round(n, 2)
    u, inv = np.unique(r, axis=0, return_inverse=True)
    s = np.bincount(inv.ravel(), a)
    m = inv.ravel() == int(np.argmax(s))
    q = (n[m] * a[m, None]).sum(0)
    return q / np.linalg.norm(q)


@njit(cache=True, nogil=True)
def _inhalte(t):
    """Fläche je Dreieck."""
    aus = np.empty(len(t))
    for i in range(len(t)):
        a0, a1, a2 = float(t[i, 1, 0]) - t[i, 0, 0], float(t[i, 1, 1]) - t[i, 0, 1], float(t[i, 1, 2]) - t[i, 0, 2]
        b0, b1, b2 = float(t[i, 2, 0]) - t[i, 0, 0], float(t[i, 2, 1]) - t[i, 0, 1], float(t[i, 2, 2]) - t[i, 0, 2]
        aus[i] = np.sqrt((a1 * b2 - a2 * b1) ** 2 + (a2 * b0 - a0 * b2) ** 2 + (a0 * b1 - a1 * b0) ** 2) / 2
    return aus


@njit(cache=True, nogil=True)
def _kaesten_gedreht(t, ab, r):
    n = len(ab) - 1
    lo, hi = np.full((n, 3), np.inf), np.full((n, 3), -np.inf)
    for k in range(n):
        for i in range(ab[k], ab[k + 1]):
            for e in range(3):
                for a in range(3):
                    v = r[a, 0] * t[i, e, 0] + r[a, 1] * t[i, e, 1] + r[a, 2] * t[i, e, 2]
                    lo[k, a] = min(lo[k, a], v)
                    hi[k, a] = max(hi[k, a], v)
    return lo, hi


KUPFERNAME = re.compile(r"(copper|kupfer|track|trace|_cu\b|\bcu\b|zone|\bpad|_pad|\bvia|leiterbahn|conductor)", re.I)
LACKNAME = re.compile(r"(mask|silk|lack|bestueckungsdruck|bestückungsdruck|legend|paste|overlay)", re.I)


def _metallisch(f) -> bool:
    if f[0] < 0:
        return False
    h, s, v = colorsys.rgb_to_hsv(*f)
    return v > 0.52 and (s < 0.16 or 0.05 < h < 0.17 and s > 0.25)


def _stoffe_je_koerper(vol, farben) -> list:
    """Kleine metallische Körper eines Bauteils sind seine Anschlüsse."""
    aus = [""] * len(vol)
    if len(vol) < 2:
        return aus
    haupt = int(np.argmax(vol))
    ohne = (farben[:, 0] < 0).all()
    for i in range(len(vol)):
        if i != haupt and vol[i] < 0.35 * vol.sum() and (_metallisch(farben[i]) or ohne and len(vol) > 3 and vol[i] < 0.1 * vol[haupt]):
            aus[i] = "Anschlussbein (Kupfer)"
    return aus


def _teil(roh: Rohmodell, name, typ, nummern, art, drehen=None) -> Teil:
    nummern = np.asarray(nummern, np.int64)
    t, k = roh.auswahl(nummern)
    return Teil(name, typ, art, t.astype(np.float64), k, roh.volumen[nummern].copy(), roh.farben[nummern].copy(), nummern=nummern)


def _platine_suchen(roh: Rohmodell, frei) -> tuple[list, np.ndarray]:
    """Findet die Platine unter den freien Körpern. Liefert (Nummern ihrer Schichten, Matrix (3, 4) Datei -> Szene)."""
    k_zahl = len(roh.volumen)
    p = roh.dreiecke
    # Kandidat: flacher Körper mit der größten Fläche. Die Dicke folgt aus Volumen und Fläche und gilt damit auch in Schräglage.
    flaeche = np.bincount(roh.koerper, _inhalte(p), k_zahl) / 2
    dicke = roh.volumen / np.maximum(flaeche, 1e-9)
    benannt = np.zeros(k_zahl, bool)
    for t in roh.teile:
        if re.search(r"\b(pcb|board|platine|leiterplatte)\b|_pcb|pcb_", f"{t.name} {t.typ}", re.I):
            benannt[t.koerper] = True
    ok = (dicke > 0.08) & (dicke < 8) & (flaeche > 20 * dicke**2) & frei
    if not ok.any():
        raise ModellFehler("In der STEP-Datei wurde keine Platine gefunden. Gesucht wird ein flacher Körper, 0,1 bis 8 mm dick.")
    wert = np.where(ok, flaeche * np.where(benannt, 3.0, 1.0), 0)
    haupt = int(np.argmax(wert))
    n = _hauptnormale(roh.auswahl([haupt])[0].astype(np.float64))
    r = _drehung_nach_z(n)
    lo, hi = _kaesten_gedreht(p, roh.ab, r)
    # weitere Schichten derselben Platine (manche Programme geben Kern, Prepreg und Lack einzeln aus)
    g = hi - lo
    fl = g[:, 0] * g[:, 1]
    schicht = [haupt]
    for i in np.argsort(lo[:, 2]):
        if i == haupt or not frei[i] or g[i, 2] > 4 or fl[i] < 0.7 * fl[haupt] or roh.volumen[i] < 0.45 * fl[i] * g[i, 2]:
            continue
        nah = max(lo[i, 2] - hi[haupt, 2], lo[haupt, 2] - hi[i, 2])
        if nah < 0.3 + g[haupt, 2] and not benannt[haupt] or nah < 0.05 and g[i, 2] < 1.0:
            schicht.append(int(i))
    unten, oben = lo[schicht, 2].min(), hi[schicht, 2].max()
    # Bestückungsseite: wo mehr Bauteilvolumen liegt
    rest = np.setdiff1d(np.nonzero(frei)[0], schicht)
    vo = (roh.volumen[rest] * ((lo[rest, 2] + hi[rest, 2]) / 2 > (unten + oben) / 2)).sum()
    if vo < 0.5 * roh.volumen[rest].sum() and len(rest):
        r = np.diag([1.0, -1.0, -1.0]) @ r
        lo, hi = _kaesten_gedreht(p, roh.ab, r)
        unten, oben = lo[schicht, 2].min(), hi[schicht, 2].max()
    m = (lo[haupt] + hi[haupt]) / 2
    return schicht, np.hstack([r, [[-m[0]], [-m[1]], [-oben]]])


def platine_einfuegen(roh: Rohmodell, ohne=(), basis=None, schicht=None) -> Einfuhr:
    """Erkennt die Platine in der Datei, legt sie flach und ordnet alle übrigen Körper als Bauteile zu.

    ohne: Nummern der Körper, die als Kühlkörper oder Gehäuse markiert sind. basis, schicht: schon bekannte Lage und Schichten der Platine.
    """
    frei = np.ones(len(roh.volumen), bool)
    frei[np.asarray(list(ohne), np.int64)] = False
    if basis is None or schicht is None:
        gefunden, lage = _platine_suchen(roh, frei)
        schicht = gefunden if schicht is None else schicht
        basis = lage if basis is None else basis
    lo, hi = _kaesten_gedreht(roh.dreiecke, roh.ab, np.ascontiguousarray(basis[:, :3]))
    unten, oben = lo[schicht, 2].min(), hi[schicht, 2].max()
    dick = oben - unten

    teile = [_teil(roh, "Platine", "", schicht, "platine")]
    teile[0].werkstoff, teile[0].grenze = "FR4", 130.0
    kupfer, lack = [], []
    for t in roh.teile:
        nr = np.setdiff1d(t.koerper, schicht)
        nr = nr[frei[nr]]
        if not len(nr):
            continue
        a, b = lo[nr].min(0), hi[nr].max(0)
        name = f"{t.name} {t.typ} " + " ".join(roh.namen[i] for i in nr[:3])
        flach = b[2] - a[2] < 0.2 and (abs(a[2] - oben) < 0.25 or abs(b[2] - unten) < 0.25 or unten - 0.01 < a[2] < oben)
        durch = b[2] - a[2] < dick + 0.4 and a[2] < unten + 0.1 and b[2] > oben - 0.1 and max(b[0] - a[0], b[1] - a[1]) < 3
        if KENNZEICHEN.match(t.name) and not (flach and KUPFERNAME.search(name)):
            flach = durch = False
        f = roh.farben[nr[0]]
        if flach and LACKNAME.search(name):
            lack.extend(nr)
        elif KUPFERNAME.search(name) and (flach or b[2] - a[2] < dick + 0.4) or flach and (f[0] > f[1] + 0.05 > f[2]):
            kupfer.extend(nr)
        elif flach:
            lack.extend(nr)
        elif durch and KUPFERNAME.search(name):
            kupfer.extend(nr)
        else:
            b_teil = _teil(roh, t.name, t.typ, nr, "bauteil")
            b_teil.werkstoff, b_teil.anbindung, b_teil.grenze = ws.bauteil_vorschlag(t.name, t.typ, b - a, roh.volumen[nr].sum())
            b_teil.stoffe = _stoffe_je_koerper(b_teil.volumen, b_teil.farben)
            teile.append(b_teil)
    if kupfer:
        k = _teil(roh, "Leiterbahnen", "", kupfer, "kupfer")
        k.werkstoff = "Kupfer blank"
        teile.append(k)
    e = Einfuhr(roh, "platine", np.asarray(basis, float), teile=teile)
    e.stellen()
    return e


# ------------------------------------------------------------------ Kühlkörper und Gehäuse, die schon in der Datei der Platine stecken
KUEHLNAME = re.compile(r"heat[\s_-]*sink|k(ü|ue)hlk(ö|oe)rper|k(ü|ue)hl(blech|platte|rippe)|cooling[\s_-]*(plate|block|fin)", re.I)


def kuehlkoerper_vorschlag(roh: Rohmodell) -> list:
    """Teile, die dem Namen nach Kühlkörper sind (je ein Feld mit Körpernummern).

    Ein Halbleiter mit „Heatsink“ in der Gehäusebezeichnung (U5, SOIC-8_HeatSink) ist keiner.
    """
    aus = []
    for t in roh.teile:
        k = re.match("[A-Za-z]*", kennzeichen(t.name, t.typ))[0].upper()
        if k == "HS" or k in ("", "H", "HK", "KK", "MP") and KUEHLNAME.search(f"{t.name} {t.typ}"):
            aus.append(np.asarray(t.koerper, np.int64))
    return aus


def herausloesen(platine: Einfuhr, nummern, art: str, name: str = "") -> Einfuhr:
    """Körper aus der Datei der Platine als eigenen Kühlkörper oder eigenes Gehäuse. Die Platine selbst ändert ``neu_ordnen``."""
    roh, nummern = platine.roh, np.unique(np.asarray(nummern, np.int64))
    vorher = [t for t in platine.teile if np.isin(t.nummern, nummern).any()]
    gross = max(vorher, key=lambda t: t.volumen[np.isin(t.nummern, nummern)].sum(), default=None)
    ganz = gross is not None and np.isin(gross.nummern, nummern).all() and gross.art == "bauteil"
    if not name:
        haupt = nummern[np.argmax(roh.volumen[nummern])]
        # Körpernamen wie „Imported1“ oder „Boss-Extrude3“ sagen nichts, das Bauteil darunter schon
        eigener = roh.namen[haupt] if KUEHLNAME.search(roh.namen[haupt]) else ""
        name = gross.name if ganz else eigener or f"{ARTEN[art]} {gross.name if gross is not None and gross.art == 'bauteil' else ''}".strip()
    t = _teil(roh, name, gross.typ if ganz else "", nummern, art)
    t.werkstoff, t.grenze = _anbau_werkstoff(art, t.farbe() if t.farben[int(np.argmax(t.volumen))][0] >= 0 else None, f"{name} {t.typ}")
    if ganz:
        t.nr = gross.nr                                               # Messpunkte darauf bleiben erhalten
    e = Einfuhr(roh, art, platine.basis.copy(), teile=[t], kontakt=ws.STANDARD_KONTAKT[art], aus_platine=True, vorher=vorher)
    e.stellen()
    return e


def platine_mit_kuehlkoerpern(roh: Rohmodell) -> tuple[Einfuhr, list]:
    """Platine und dazu die Kühlkörper, die sich am Namen erkennen lassen."""
    liste = kuehlkoerper_vorschlag(roh)
    if not liste:
        return platine_einfuegen(roh), []
    alles = platine_einfuegen(roh)
    try:
        platine = platine_einfuegen(roh, np.concatenate(liste))
    except ModellFehler:                                              # ohne diese Teile bleibt keine Platine übrig
        return alles, []
    aus = []
    for n in liste:
        e = herausloesen(alles, n, "kuehlkoerper")
        if not np.allclose(platine.basis, alles.basis):
            mitziehen(e, alles.basis, platine.basis)
        aus.append(e)
    return platine, aus


def _anbau_werkstoff(art, farbe=None, name="") -> tuple[str, float]:
    if art == "gehaeuse":
        return "PLA", ws.grenze_gehaeuse("PLA")
    if farbe is not None:
        h, s, v = colorsys.rgb_to_hsv(*farbe)
        if 0.03 < h < 0.09 and s > 0.4 and v > 0.4 or re.search(r"kupfer|copper", name, re.I):
            return "Kupfer blank", 90.0
    return "Aluminium eloxiert (schwarz)", 90.0


def neu_ordnen(platine: Einfuhr, ohne, vorlagen=()) -> Einfuhr:
    """Platine und Bauteile ohne die genannten Körper. Eingaben an den Bauteilen und die Lage der Platine bleiben erhalten.

    vorlagen: frühere Bauteile, deren Eingaben wieder gelten sollen, wenn ihre Körper zurückkommen.
    """
    ohne = np.unique(np.asarray(list(ohne), np.int64))
    brett = platine.teile[0].nummern
    if np.isin(brett, ohne).any():                                    # ein Teil der „Platine“ war in Wahrheit ein Kühlkörper: neu suchen
        neu = platine_einfuegen(platine.roh, ohne)
    else:
        neu = platine_einfuegen(platine.roh, ohne, platine.basis, brett)
    alte = [t for t in (*platine.teile, *vorlagen) if t.art != "platine"]
    genau = {t.nummern.tobytes(): t for t in reversed(alte)}
    wo = {}
    for t in alte:
        for k in t.nummern:
            wo.setdefault(int(k), []).append(t)
    vergeben = set()
    neu.teile[0].nr, neu.teile[0].leistung, neu.teile[0].quelle = platine.teile[0].nr, platine.teile[0].leistung, platine.teile[0].quelle
    neu.teile[0].grenze = platine.teile[0].grenze
    gleiche_lage = np.allclose(neu.basis, platine.basis)
    if gleiche_lage and np.array_equal(neu.teile[0].nummern, brett):
        neu.teile[0].dreiecke = platine.teile[0].dreiecke
    for t in neu.teile[1:]:
        a = genau.get(t.nummern.tobytes())
        if a is None:                                                 # Teil hat Körper abgegeben oder zurückbekommen
            kand = {id(q): q for k in t.nummern for q in wo.get(int(k), ())}.values()
            a = max(kand, key=lambda q: q.volumen[np.isin(q.nummern, t.nummern)].sum(), default=None)
            if a is None or a.art != t.art:
                continue
            stoff = dict(zip(a.nummern.tolist(), a.stoffe))
            t.stoffe = [stoff.get(int(k), s) for k, s in zip(t.nummern, t.stoffe)]
            c, d = a.kasten
            if t.art == "bauteil" and (a.werkstoff, a.anbindung, a.grenze) != ws.bauteil_vorschlag(a.name, a.typ, d - c, a.volumen.sum()):
                t.werkstoff, t.anbindung, t.grenze = a.werkstoff, a.anbindung, a.grenze
        else:
            t.werkstoff, t.anbindung, t.grenze, t.stoffe = a.werkstoff, a.anbindung, a.grenze, list(a.stoffe)
            if gleiche_lage:                                          # dasselbe Feld behalten: spart Speicher und die 3D-Ansicht erkennt das Teil wieder
                t.dreiecke = a.dreiecke
        t.leistung, t.quelle, t.vias, t.aktiv = a.leistung, a.quelle, a.vias, a.aktiv
        if a.nr not in vergeben:
            t.nr = a.nr
            vergeben.add(a.nr)
    return neu


def mitziehen(e: Einfuhr, alt, neu):
    """Die Platine liegt jetzt anders in der Szene (Matrizen (3, 4) vorher und nachher): Kühlkörper oder Gehäuse an derselben Stelle halten."""
    r = neu[:, :3] @ alt[:, :3].T
    v = neu[:, 3] - r @ alt[:, 3]
    soll = r @ np.concatenate([t.dreiecke.reshape(-1, 3) for t in e.teile]).mean(0) + v
    fuer_lokal = e.basis
    e.basis = np.hstack([r @ fuer_lokal[:, :3], (r @ fuer_lokal[:, 3] + v)[:, None]])
    e._lokal = [d @ r.T + v for d in e._lokal]
    p = np.concatenate([d.reshape(-1, 3) for d in e._lokal])
    e._mitte = (p.min(0) + p.max(0)) / 2
    e.drehung = winkel(r @ drehmatrix(e.drehung) @ r.T)
    e.versatz = np.zeros(3)
    e.stellen()
    e.versatz = soll - np.concatenate([t.dreiecke.reshape(-1, 3) for t in e.teile]).mean(0)
    e.versatz[np.abs(e.versatz) < 1e-9] = 0.0
    e.stellen()


@njit(cache=True, nogil=True)
def _naechstes(t, x, y, z):
    """Dreieck mit dem kleinsten Abstand zum Punkt."""
    best, wo = np.inf, 0
    for i in range(len(t)):
        ab = (t[i, 1, 0] - t[i, 0, 0], t[i, 1, 1] - t[i, 0, 1], t[i, 1, 2] - t[i, 0, 2])
        ac = (t[i, 2, 0] - t[i, 0, 0], t[i, 2, 1] - t[i, 0, 1], t[i, 2, 2] - t[i, 0, 2])
        ap = (x - t[i, 0, 0], y - t[i, 0, 1], z - t[i, 0, 2])
        d1, d2 = ab[0] * ap[0] + ab[1] * ap[1] + ab[2] * ap[2], ac[0] * ap[0] + ac[1] * ap[1] + ac[2] * ap[2]
        aa, bb, cc = ab[0] ** 2 + ab[1] ** 2 + ab[2] ** 2, ac[0] ** 2 + ac[1] ** 2 + ac[2] ** 2, ab[0] * ac[0] + ab[1] * ac[1] + ab[2] * ac[2]
        n = aa * bb - cc * cc
        u, v = ((bb * d1 - cc * d2) / n, (aa * d2 - cc * d1) / n) if n > 1e-30 else (0.0, 0.0)
        if u < 0 or v < 0 or u + v > 1:                               # nächster Punkt liegt auf einer der drei Kanten
            q = np.inf
            for a, b in ((0, 1), (1, 2), (2, 0)):
                e = (t[i, b, 0] - t[i, a, 0], t[i, b, 1] - t[i, a, 1], t[i, b, 2] - t[i, a, 2])
                g = (x - t[i, a, 0], y - t[i, a, 1], z - t[i, a, 2])
                l = e[0] ** 2 + e[1] ** 2 + e[2] ** 2                 # noqa: E741
                s = min(max((e[0] * g[0] + e[1] * g[1] + e[2] * g[2]) / l, 0.0), 1.0) if l > 0 else 0.0
                q = min(q, (g[0] - s * e[0]) ** 2 + (g[1] - s * e[1]) ** 2 + (g[2] - s * e[2]) ** 2)
        else:
            q = (ap[0] - u * ab[0] - v * ac[0]) ** 2 + (ap[1] - u * ab[1] - v * ac[1]) ** 2 + (ap[2] - u * ab[2] - v * ac[2]) ** 2
        if q < best:
            best, wo = q, i
    return wo


def koerper_an(t: Teil, ort) -> int:
    """Nummer des Körpers (in der STEP-Datei), der an der Stelle ``ort`` [mm] liegt."""
    x, y, z = (float(q) for q in ort)
    return int(t.nummern[t.koerper[_naechstes(np.ascontiguousarray(t.dreiecke), x, y, z)]])


def gleichfarbig(t: Teil, k: int) -> np.ndarray:
    """Alle Körper des Teils in der Farbe des Körpers k: Grundplatte und Rippen eines Kühlkörpers sind oft einzeln gezeichnet."""
    f = t.farben[np.nonzero(t.nummern == k)[0][0]]
    return t.nummern[np.abs(t.farben - f).max(1) < 0.02] if f[0] >= 0 else np.array([k])


def teil_einfuegen(roh: Rohmodell, art: str, platine: Einfuhr) -> tuple[Einfuhr, bool]:
    """Kühlkörper oder Gehäuse. Liefert (Einfuhr, True, wenn die Lage aus der Datei schon zur Platine passt)."""
    teile = [_teil(roh, t.name, t.typ, t.koerper, art) for t in roh.teile]
    for t in teile:
        t.werkstoff, t.grenze = _anbau_werkstoff(art)
    e = Einfuhr(roh, art, platine.basis.copy(), teile=teile)
    e.kontakt = ws.STANDARD_KONTAKT[art]
    e.stellen()
    a, b = e.kasten
    pa, pb = platine.kasten
    if art == "gehaeuse":
        passt = (a[:2] < pa[:2] + 1).all() and (b[:2] > pb[:2] - 1).all() and a[2] < pb[2] and b[2] > pa[2]
    else:
        ueber = np.minimum(b, pb)[:2] - np.maximum(a, pa)[:2]
        abstand = max(a[2] - pb[2], pa[2] - b[2])
        passt = (ueber > 0.3 * np.minimum(b - a, pb - pa)[:2]).all() and -3 < abstand < 1.0 and max(abs(e.kasten[0][2]), abs(e.kasten[1][2])) > 0.2
        if passt:                                      # Durchdringung mit Bauteilen spricht gegen „passt schon“
            for t in platine.teile[1:]:
                c, d = t.kasten
                if t.art == "bauteil" and (np.minimum(b, d) - np.maximum(a, c) > 0.8).all():
                    passt = False
    return e, bool(passt)


def kontaktseite(e: Einfuhr) -> np.ndarray:
    """Achsrichtung (Szene) der größten ebenen Außenfläche: die Montageseite eines Kühlkörpers."""
    t = np.concatenate([x.dreiecke for x in e.teile])
    n, a = _normalen(t)
    lo, hi = e.kasten
    best, wert = np.array([0, 0, -1.0]), -1.0
    m = t.mean(1)
    for ax in range(3):
        for s in (-1, 1):
            grenze = (hi if s > 0 else lo)[ax]
            w = a[(n[:, ax] * s > 0.999) & (np.abs(m[:, ax] - grenze) < 0.05)].sum() * (1.001 if (ax, s) == (2, -1) else 1)
            if w > wert:
                best, wert = s * np.eye(3)[ax], w
    return best


def aufsetzen(e: Einfuhr, punkt, normale, seite=None):
    """Setzt den Körper mit seiner Kontaktseite auf den Punkt; die Kontaktseite zeigt danach gegen die Normale."""
    s = kontaktseite(e) if seite is None else np.asarray(seite, float)
    n = np.asarray(normale, float) / np.linalg.norm(normale)
    if s @ n > -0.999:
        r = _drehung_nach_z(-n).T @ _drehung_nach_z(s)           # s -> z -> -n
        e.drehung = winkel(r @ drehmatrix(e.drehung))
        e.stellen()
    lo, hi = e.kasten
    mitte = (lo + hi) / 2
    halb = np.abs(n) @ (hi - lo) / 2
    if np.abs(n).max() < 0.999:                                 # schräg: Abstand aus den Ecken statt aus dem Quader
        p = np.concatenate([t.dreiecke.reshape(-1, 3) for t in e.teile])
        halb = float(mitte @ n - (p @ n).min())
    e.versatz = e.versatz + (np.asarray(punkt, float) + n * halb - mitte)
    e.stellen()


def um_platine(e: Einfuhr, platine: Einfuhr):
    """Gehäuse mittig um Platine und Bauteile legen."""
    a, b = e.kasten
    c, d = platine.kasten
    e.versatz = e.versatz + (c + d) / 2 - (a + b) / 2
    e.stellen()


def teil_unter(teile, x, y, seite=1, arten=("bauteil",)):
    """Oberstes Bauteil an der Stelle (x, y) mm, von der gewählten Platinenseite gesehen. None = blanke Platine."""
    best, hoch = None, -1e9
    for t in teile:
        if t.art not in arten or not t.aktiv:
            continue
        a, b = t.kasten
        h = b[2] if seite > 0 else -a[2]
        if a[0] <= x <= b[0] and a[1] <= y <= b[1] and h > hoch and (b[2] > 0.05 if seite > 0 else True):
            best, hoch = t, h
    return best
