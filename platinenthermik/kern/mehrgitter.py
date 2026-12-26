"""Konjugierte Gradienten mit Mehrgitter-Vorkonditionierung auf mehreren Prozessorkernen.

Die Gitterhierarchie (geglättete Aggregation) baut pyamg auf. Der V-Zyklus läuft hier in übersetztem Code mit blockweisem
Gauß-Seidel: je Block nacheinander, die Blöcke gleichzeitig, vorwärts vor und rückwärts nach der Grobgitterkorrektur (symmetrisch).
"""
from __future__ import annotations

import warnings

import numpy as np
from numba import njit, prange

BLOCK = 6000


@njit(cache=True, parallel=True, nogil=True)
def mal(ip, ix, a, x, y):
    n = len(ip) - 1
    for i in prange(n):
        s = 0.0
        for q in range(ip[i], ip[i + 1]):
            s += a[q] * x[ix[q]]
        y[i] = s


@njit(cache=True, parallel=True, nogil=True)
def _vor(ip, ix, a, d, b, x, bl):
    """Erste Glättung mit Startwert null, vorwärts."""
    n = len(b)
    for q in prange((n + bl - 1) // bl):
        u, v = q * bl, min((q + 1) * bl, n)
        for i in range(u, v):
            s = b[i]
            for m in range(ip[i], ip[i + 1]):
                j = ix[m]
                if u <= j < i:
                    s -= a[m] * x[j]
            x[i] = s * d[i]


@njit(cache=True, parallel=True, nogil=True)
def _rest(ip, ix, a, b, x, r):
    for i in prange(len(b)):
        s = b[i]
        for m in range(ip[i], ip[i + 1]):
            s -= a[m] * x[ix[m]]
        r[i] = s


@njit(cache=True, parallel=True, nogil=True)
def _nach(ip, ix, a, d, b, x, alt, bl):
    """Letzte Glättung, rückwärts."""
    n = len(b)
    for i in prange(n):
        alt[i] = x[i]
    for q in prange((n + bl - 1) // bl):
        u, v = q * bl, min((q + 1) * bl, n)
        for i in range(v - 1, u - 1, -1):
            s = b[i]
            e = 0.0
            for m in range(ip[i], ip[i + 1]):
                j = ix[m]
                if j == i:
                    e = a[m]
                elif u <= j < v:
                    s -= a[m] * x[j]
                else:
                    s -= a[m] * alt[j]
            x[i] = s * d[i] if e != 0 else x[i]


@njit(cache=True, parallel=True, nogil=True)
def _dazu(ip, ix, a, x, y):
    for i in prange(len(ip) - 1):
        s = 0.0
        for q in range(ip[i], ip[i + 1]):
            s += a[q] * x[ix[q]]
        y[i] += s


@njit(cache=True, parallel=True, nogil=True)
def punkt(a, b):
    s = 0.0
    for i in prange(len(a)):
        s += a[i] * b[i]
    return s


@njit(cache=True, parallel=True, nogil=True)
def _schritt(x, r, p, q, a):
    s = 0.0
    for i in prange(len(x)):
        x[i] += a * p[i]
        r[i] -= a * q[i]
        s += r[i] * r[i]
    return s


@njit(cache=True, parallel=True, nogil=True)
def _richtung(p, z, b):
    for i in prange(len(p)):
        p[i] = z[i] + b * p[i]


class Mehrgitter:
    def __init__(self, m, theta=0.08):
        import pyamg
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ml = pyamg.smoothed_aggregation_solver(m, strength=("symmetric", {"theta": theta}), smooth=("jacobi", {"omega": 4 / 3}), max_coarse=300,
                                                   presmoother=None, postsmoother=None, improve_candidates=None)
        self.stufen = []
        for s in ml.levels[:-1]:
            a, p, r = s.A.tocsr(), s.P.tocsr(), s.R.tocsr()
            n = a.shape[0]
            self.stufen.append(dict(a=self._f(a), p=self._f(p), r=self._f(r), d=(1 / a.diagonal()).astype(np.float32), x=np.zeros(n, np.float32),
                                    rest=np.zeros(n, np.float32), alt=np.zeros(n, np.float32), b=np.zeros(p.shape[1], np.float32)))
        grob = ml.levels[-1].A.toarray()
        self.grob = np.linalg.pinv(grob, hermitian=True).astype(np.float32)
        self.stufenzahl = len(ml.levels)

    @staticmethod
    def _f(m):
        return m.indptr.astype(np.int32), m.indices.astype(np.int32), m.data.astype(np.float32)

    def zyklus(self, b, tiefe=0):
        if tiefe == len(self.stufen):
            return self.grob @ b
        s = self.stufen[tiefe]
        _vor(*s["a"], s["d"], b, s["x"], BLOCK)
        _rest(*s["a"], b, s["x"], s["rest"])
        mal(*s["r"], s["rest"], s["b"])
        _dazu(*s["p"], self.zyklus(s["b"], tiefe + 1), s["x"])
        _nach(*s["a"], s["d"], b, s["x"], s["alt"], BLOCK)
        return s["x"]

    def __call__(self, r):
        g = float(np.abs(r).max()) or 1.0
        return self.zyklus((r / g).astype(np.float32)).astype(np.float64) * g


def loese(matrix, b, x, vor, tol=1e-7, rang=(), hoechstens=200, umgebung=None):
    """PCG. rang: Vektoren g; vom Produkt wird je g gᵀ/Summe(g) abgezogen (Strahlungsaustausch über eine gemeinsame Temperatur).

    Liefert (Lösung, Iterationen).
    """
    ip, ix, a = matrix.indptr, matrix.indices, matrix.data
    summen = [float(g.sum()) for g in rang]

    def produkt(v, y):
        mal(ip, ix, a, v, y)
        for g, s in zip(rang, summen):
            y -= g * (punkt(g, v) / s)
        return y
    x = x.copy()
    q = np.empty(len(b))
    r = b - produkt(x, q)
    norm = punkt(b, b) ** 0.5 or 1.0
    if punkt(r, r) ** 0.5 <= tol * norm:
        return x, 0
    z = vor(r)
    p, rz = z.copy(), punkt(r, z)
    for it in range(1, hoechstens + 1):
        produkt(p, q)
        rr = _schritt(x, r, p, q, rz / punkt(p, q))
        if rr**0.5 <= tol * norm:
            break
        z = vor(r)
        neu = punkt(r, z)
        _richtung(p, z, neu / rz)
        rz = neu
    return x, it
