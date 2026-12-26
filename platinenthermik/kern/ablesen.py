"""Temperaturen an beliebigen Punkten aus dem Zellfeld, ohne über Körpergrenzen zu mitteln.

Die Oberfläche liest ab, während im Hintergrund gerechnet wird. Deshalb laufen diese Funktionen bewusst auf nur einem Kern:
Die einzige Thread-Verwaltung, die numba auf dem Mac mitbringt, verträgt keine zwei parallelen Rechnungen gleichzeitig.
"""
from __future__ import annotations

import numpy as np
from numba import njit


@njit(cache=True, nogil=True)
def _gewichte(p, soll, x, y, z, idx, gruppe, weit, ix, w):
    nx, ny, nz = idx.shape
    for n_ in range(len(p)):
        n = np.int64(n_)
        a, b, c = p[n, 0], p[n, 1], p[n, 2]
        i = min(max(np.searchsorted(x, a, side="right") - 1, 0), nx - 1)
        j = min(max(np.searchsorted(y, b, side="right") - 1, 0), ny - 1)
        k = min(max(np.searchsorted(z, c, side="right") - 1, 0), nz - 1)
        q = idx[i, j, k]
        s = soll[n]
        if q < 0 or s > -9 and gruppe[q] != s:                 # nächste passende Zelle in der Nähe
            best, bi = 1e30, -1
            for r in range(1, weit + 1):
                for u in range(max(i - r, 0), min(i + r + 1, nx)):
                    for v in range(max(j - r, 0), min(j + r + 1, ny)):
                        for t in range(max(k - r, 0), min(k + r + 1, nz)):
                            if max(abs(u - i), abs(v - j), abs(t - k)) != r:
                                continue
                            m = idx[u, v, t]
                            if m < 0 or s > -9 and gruppe[m] != s or s <= -9 and gruppe[m] < 0:
                                continue
                            e0 = max(x[u] - a, a - x[u + 1], 0.0)
                            e1 = max(y[v] - b, b - y[v + 1], 0.0)
                            e2 = max(z[t] - c, c - z[t + 1], 0.0)
                            e = e0 * e0 + e1 * e1 + e2 * e2
                            if e < best:
                                best, bi = e, (u * ny + v) * nz + t
                if bi >= 0:
                    break
            if bi < 0:
                continue
            i, j, k = bi // (ny * nz), (bi // nz) % ny, bi % nz
            q = idx[i, j, k]
        g = gruppe[q]
        fx = (a - (x[i] + x[i + 1]) / 2)
        fy = (b - (y[j] + y[j + 1]) / 2)
        fz = (c - (z[k] + z[k + 1]) / 2)
        u, v, t = i + (1 if fx > 0 else -1), j + (1 if fy > 0 else -1), k + (1 if fz > 0 else -1)
        fx = min(abs(fx) * 2 / (x[i + 1] - x[i] + x[u + 1] - x[u]), 1.0) if 0 <= u < nx else 0.0
        fy = min(abs(fy) * 2 / (y[j + 1] - y[j] + y[v + 1] - y[v]), 1.0) if 0 <= v < ny else 0.0
        fz = min(abs(fz) * 2 / (z[k + 1] - z[k] + z[t + 1] - z[t]), 1.0) if 0 <= t < nz else 0.0
        # Nachbarn aus einem anderen Körper zählen nicht, sonst bliebe an dessen Grenze gar kein Gewicht übrig
        if fx > 0 and (idx[u, j, k] < 0 or gruppe[idx[u, j, k]] != g):
            fx = 0.0
        if fy > 0 and (idx[i, v, k] < 0 or gruppe[idx[i, v, k]] != g):
            fy = 0.0
        if fz > 0 and (idx[i, j, t] < 0 or gruppe[idx[i, j, t]] != g):
            fz = 0.0
        su = 0.0
        for m in range(8):
            e = (fx if m & 1 else 1 - fx) * (fy if m & 2 else 1 - fy) * (fz if m & 4 else 1 - fz)
            if e <= 0:
                continue
            r = idx[u if m & 1 else i, v if m & 2 else j, t if m & 4 else k]
            if r < 0 or gruppe[r] != g:
                continue
            ix[n, m], w[n, m] = r, e
            su += e
        if su <= 1e-9:
            ix[n, 0], w[n, 0], su = q, 1.0, 1.0
        for m in range(8):
            w[n, m] /= su


class Ableser:
    """Gewichte für feste Punkte; ``werte`` liest damit beliebig viele Temperaturfelder."""

    def __init__(self, netz, punkte, teile=None, weit=4):
        """punkte: (n, 3) in Metern. teile: gewünschtes Teil je Punkt (-10 = beliebiger Festkörper oder Gehäuseluft)."""
        g = netz.g
        punkte = np.atleast_2d(np.asarray(punkte, float))
        n = len(punkte)
        soll = np.full(n, -10, np.int32) if teile is None else np.broadcast_to(np.asarray(teile, np.int32), n).copy()
        gruppe = np.where(netz.luft, -1 - netz.raum.astype(np.int32), netz.teil)
        self.ix, self.w = np.full((n, 8), 0, np.int32), np.zeros((n, 8), np.float32)
        _gewichte(np.ascontiguousarray(punkte), soll, g.x, g.y, g.z, netz.idx, gruppe.astype(np.int32), weit, self.ix, self.w)
        self.ok = self.w.sum(1) > 0

    def werte(self, t) -> np.ndarray:
        return _summe(self.ix, self.w, np.asarray(t, np.float32), self.ok)


@njit(cache=True, nogil=True)
def _summe(ix, w, t, ok):
    aus = np.empty(len(ix), np.float32)
    for n in range(len(ix)):
        s = 0.0
        for m in range(8):
            s += w[n, m] * t[ix[n, m]]
        aus[n] = s if ok[n] else np.nan
    return aus
