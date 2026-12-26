"""Ebene Flächen mit vielen Löchern selbst in Dreiecke zerlegen.

Der CAD-Kern braucht dafür Zeit und Arbeitsspeicher, die mit dem Quadrat der Lochzahl wachsen: Bei einer Platine mit 6000 Bohrungen reichen
8 GB nicht. Hier wird der Rand jeder Fläche direkt aus dem STEP-Text gelesen und mit einer Delaunay-Zerlegung in Dreiecke geteilt.
"""
from __future__ import annotations

import math
import re

import numpy as np

from .step_text import kennung

LOECHER = 40                                 # ab so vielen Rändern lohnt sich der eigene Weg
_TEIL = re.compile(rb"'(?:[^']|'')*'|#\d+|\.\w+\.|[A-Z_][A-Z_0-9]*|[-+]?\d+\.?\d*(?:[eE][-+]?\d+)?|[()$*,]")


class NichtEben(Exception):
    """Die Fläche passt nicht ins Schema und bleibt beim CAD-Kern."""


def _werte(s, e) -> list:
    """Angaben eines Eintrags als verschachtelte Liste. Verweise bleiben Text (#12)."""
    stapel = [[]]
    for q in _TEIL.findall(s.b[s.arg[e]:s.bis[e]].tobytes()):
        if q == b"(":
            stapel.append([])
        elif q == b")":
            if len(stapel) == 1:
                raise NichtEben
            fertig = stapel.pop()
            stapel[-1].append(fertig)
        elif q != b",":
            c = q[:1]
            stapel[-1].append(float(q) if c in b"+-0123456789" else q)
    if len(stapel) != 1 or not stapel[0] or not isinstance(stapel[0][0], list):
        raise NichtEben
    return stapel[0][0]


def zerlegen(ringe):
    """Fläche zwischen geschlossenen Linienzügen (je (n, 2)) in Dreiecke teilen. Liefert (Punkte, Dreiecke).

    Die Punkte werden nach Delaunay verbunden. Fehlt dabei ein Stück Rand, wird es halbiert, bis alle Ränder im Netz liegen. Danach zählt,
    wie viele Ränder zwischen einem Dreieck und außen liegen: ungerade = Material.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import breadth_first_order, connected_components
    from scipy.spatial import Delaunay, QhullError
    p = np.concatenate(ringe)
    mitte, weite = (p.min(0) + p.max(0)) / 2, float(np.ptp(p, axis=0).max())
    p = (p - mitte) / weite
    ab = np.cumsum([0] + [len(r) for r in ringe])
    k = np.concatenate([np.column_stack([np.arange(a, b), np.append(np.arange(a + 1, b), a)]) for a, b in zip(ab[:-1], ab[1:])])
    p, inv = np.unique(np.round(p, 10), axis=0, return_inverse=True)
    k = np.sort(inv.ravel()[k], axis=1)
    k = k[k[:, 0] != k[:, 1]]
    k, zahl = np.unique(k, axis=0, return_counts=True)
    k = k[zahl % 2 == 1]                                                                    # doppelt vorhandene Ränder heben sich auf
    for _ in range(30):
        try:
            d = Delaunay(p)
        except (QhullError, ValueError):
            raise NichtEben from None
        n = len(p)
        kanten = np.sort(d.simplices[:, [[1, 2], [2, 0], [0, 1]]], axis=2)                  # Kante i liegt der Ecke i gegenüber
        schluessel = kanten[..., 0].astype(np.int64) * n + kanten[..., 1]
        rand = k[:, 0].astype(np.int64) * n + k[:, 1]
        fehlt = ~np.isin(rand, schluessel)
        if not fehlt.any():
            break
        neu = np.arange(n, n + int(fehlt.sum()))
        f = k[fehlt]
        p = np.concatenate([p, (p[f[:, 0]] + p[f[:, 1]]) / 2])
        k = np.concatenate([k[~fehlt], np.column_stack([f[:, 0], neu]), np.column_stack([f[:, 1], neu])])
        if len(p) > 3_000_000:
            raise NichtEben
    else:
        raise NichtEben
    m = len(d.simplices)
    ist_rand = np.isin(schluessel, rand)
    nachbar = np.where(d.neighbors < 0, m, d.neighbors)                                     # m = außen
    i = np.repeat(np.arange(m), 3).reshape(m, 3)
    offen = ~ist_rand
    zahl, gebiet = connected_components(coo_matrix((np.ones(int(offen.sum()), np.int8), (i[offen], nachbar[offen])), (m + 1, m + 1)), directed=False)
    a, b = gebiet[i[ist_rand]], gebiet[nachbar[ist_rand]]
    g = coo_matrix((np.ones(len(a), np.int32), (a, b)), (zahl, zahl)).tocsr()
    folge, vorher = breadth_first_order(g, gebiet[m], directed=False)
    tiefe = np.zeros(zahl, np.int64)
    for q in folge[1:]:
        tiefe[q] = tiefe[vorher[q]] + 1
    return p * weite + mitte, d.simplices[tiefe[gebiet[:m]] % 2 == 1].astype(np.int64)


class Ebenenleser:
    def __init__(self, s, winkel=0.45):
        self.s, self.winkel, self.teilung = s, winkel, winkel
        self.t = {n: kennung(n) for n in ("ADVANCED_FACE", "PLANE", "EDGE_LOOP", "ORIENTED_EDGE", "EDGE_CURVE", "LINE", "CIRCLE", "ELLIPSE", "SURFACE_CURVE",
                                          "SEAM_CURVE", "INTERSECTION_CURVE", "B_SPLINE_CURVE_WITH_KNOTS", "CARTESIAN_POINT", "DIRECTION", "AXIS2_PLACEMENT_3D",
                                          "VERTEX_POINT", "POLYLINE")}
        self._punkte = {}

    def ist(self, e, *namen) -> bool:
        return e >= 0 and any(self.s.typ[e] == self.t[n] for n in namen)

    def xyz(self, e) -> np.ndarray:
        """Punkt oder Richtung."""
        p = self._punkte.get(e)
        if p is None:
            if not self.ist(e, "CARTESIAN_POINT", "DIRECTION"):
                raise NichtEben
            w = _werte(self.s, e)[1]
            if len(w) != 3:
                raise NichtEben
            p = self._punkte[e] = np.array(w, float)
        return p

    def achsen(self, e):
        """AXIS2_PLACEMENT_3D -> Ursprung, x, y, z"""
        if not self.ist(e, "AXIS2_PLACEMENT_3D"):
            raise NichtEben
        v = [int(q) for q in self.s.verweise(e)]
        w = _werte(self.s, e)
        o = self.xyz(v[0])
        rest = v[1:]
        z = self.xyz(rest.pop(0)) if w[2] != b"$" else np.array([0, 0, 1.0])
        x = self.xyz(rest.pop(0)) if len(w) > 3 and w[3] != b"$" else np.array([1.0, 0, 0])
        z = z / np.linalg.norm(z)
        x = x - z * (x @ z)
        if np.linalg.norm(x) < 1e-9:
            x = np.eye(3)[int(np.argmin(np.abs(z)))]
            x = x - z * (x @ z)
        x = x / np.linalg.norm(x)
        return o, x, np.cross(z, x), z

    def kante(self, e) -> np.ndarray:
        """Punkte einer Kante vom Anfang bis kurz vor das Ende."""
        s = self.s
        if not self.ist(e, "EDGE_CURVE"):
            raise NichtEben
        v = [int(q) for q in s.verweise(e)]
        if len(v) != 3 or min(v) < 0:
            raise NichtEben
        a, b = (self.xyz(int(s.verweise(q)[0])) for q in v[:2])
        k = v[2]
        if self.ist(k, "SURFACE_CURVE", "SEAM_CURVE", "INTERSECTION_CURVE"):
            k = int(s.verweise(k)[0])
        vor = _werte(s, e)[-1] == b".T."
        if self.ist(k, "LINE"):
            return a[None]
        if self.ist(k, "CIRCLE", "ELLIPSE"):
            w = _werte(s, k)
            o, x, y, _ = self.achsen(int(s.verweise(k)[0]))
            r1, r2 = float(w[2]), float(w[-1])
            f = lambda p: math.atan2((p - o) @ y / r2, (p - o) @ x / r1)                        # noqa: E731
            t0, t1 = f(a), f(b)
            ganz = v[0] == v[1] or np.linalg.norm(a - b) < 1e-9 * max(r1, 1)
            if ganz:
                t1 = t0 + (2 * math.pi if vor else -2 * math.pi)
            elif vor and t1 <= t0:
                t1 += 2 * math.pi
            elif not vor and t1 >= t0:
                t1 -= 2 * math.pi
            n = max(int(math.ceil(abs(t1 - t0) / self.teilung - 1e-9)), 1)
            t = t0 + (t1 - t0) * np.arange(n) / n
            aus = o + np.outer(np.cos(t) * r1, x) + np.outer(np.sin(t) * r2, y)
            aus[0] = a
            return aus
        if self.ist(k, "POLYLINE"):
            p = np.array([self.xyz(int(q)) for q in s.verweise(k)])
            p = p if vor else p[::-1]
            if np.linalg.norm(p[0] - a) > 1e-4 or np.linalg.norm(p[-1] - b) > 1e-4:
                raise NichtEben
            return p[:-1]
        if self.ist(k, "B_SPLINE_CURVE_WITH_KNOTS"):
            return self._spline(k, a, b, vor)
        raise NichtEben

    def _spline(self, k, a, b, vor):
        from scipy.interpolate import BSpline
        w = _werte(self.s, k)
        grad = int(w[1])
        pol = np.array([self.xyz(int(q)) for q in self.s.verweise(k)])
        zahl, knoten = w[-3], w[-2]
        t = np.repeat(np.array(knoten, float), np.array(zahl, int))
        if len(t) != len(pol) + grad + 1:
            raise NichtEben
        kurve = BSpline(t, pol, grad)
        n = max(12, 3 * len(pol))
        u = np.linspace(t[grad], t[-grad - 1], n + 1)
        p = kurve(u)
        i, j = (int(np.argmin(np.linalg.norm(p - q, axis=1))) for q in ((a, b) if vor else (b, a)))
        nah = 0.05 * np.linalg.norm(np.diff(p, axis=0), axis=1).sum() + 1e-6
        if np.linalg.norm(p[i] - (a if vor else b)) > nah or np.linalg.norm(p[j] - (b if vor else a)) > nah:
            raise NichtEben
        if j <= i:
            if np.linalg.norm(a - b) > 1e-6:
                raise NichtEben
            i, j = 0, n                                                                     # geschlossene Kurve
        p = p[i:j + 1]
        p = p if vor else p[::-1]
        return np.concatenate([a[None], p[1:-1]])

    def flaeche(self, f) -> np.ndarray:
        """Dreiecke (n, 3, 3) einer ebenen Fläche in Dateieinheiten, nach außen gedreht wie in der Datei."""
        s = self.s
        v = [int(q) for q in s.verweise(f)]
        if not self.ist(f, "ADVANCED_FACE") or not self.ist(v[-1], "PLANE"):
            raise NichtEben
        o, x, y, _ = self.achsen(int(s.verweise(v[-1])[0]))
        self.teilung = min(max(self.winkel * (len(v) / 1500) ** 0.35, self.winkel), 1.05)          # Tausende winzige Bohrungen brauchen nur ein Sechseck
        ringe = []
        for rand in v[:-1]:
            ring = int(s.verweise(rand)[0]) if rand >= 0 and len(s.verweise(rand)) == 1 else -1
            if not self.ist(ring, "EDGE_LOOP"):
                raise NichtEben
            p = []
            for q in s.verweise(ring):
                q = int(q)
                if not self.ist(q, "ORIENTED_EDGE") or len(s.verweise(q)) != 1:
                    raise NichtEben
                ka = int(s.verweise(q)[0])
                if _werte(s, q)[-1] == b".T.":
                    p.append(self.kante(ka))
                else:                                                                       # rückwärts: Ende zuerst, ohne den Anfang
                    ende = self.xyz(int(s.verweise(int(s.verweise(ka)[1]))[0]))
                    p.append(np.concatenate([ende[None], self.kante(ka)[:0:-1]]))
            p = np.concatenate(p) - o
            ringe.append(np.column_stack([p @ x, p @ y]))
        fl = [abs(self._inhalt(r)) for r in ringe]
        aussen = int(np.argmax(fl))
        ringe = [ringe[aussen]] + [r for i, r in enumerate(ringe) if i != aussen and len(r) > 2 and fl[i] > 0]
        p, nr = zerlegen(ringe)
        t = p[nr]
        u, v = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
        a = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
        soll = fl[aussen] - (sum(fl) - fl[aussen])
        if not len(t) or abs(np.abs(a).sum() / 2 - soll) > 1e-3 * fl[aussen]:                 # Ränder überschneiden sich
            raise NichtEben
        vor = _werte(s, f)[-1] == b".T."
        dreh = (a > 0) != vor
        nr[dreh] = nr[dreh][:, [0, 2, 1]]
        return (o + p[:, :1] * x + p[:, 1:] * y)[nr]

    @staticmethod
    def _inhalt(r) -> float:
        a, b = r[:, 0], r[:, 1]
        return float(a @ np.roll(b, -1) - b @ np.roll(a, -1)) / 2
