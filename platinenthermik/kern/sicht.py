"""Was sieht die Kamera? Verdeckte Stellen finden und den Umriss einer Platine als Linien."""
from __future__ import annotations

import numpy as np
from numba import njit


@njit(cache=True, nogil=True)
def _teil_eintragen(t, seite, x0, y0, weite, nx, ny, tief, liste, erst, wer, zweit, n):
    """Unterseite eines Teils (von der Kamera aus gesehen) in das Raster eintragen.

    Je Rasterfeld bleiben die höchste Unterseite, ihr Teil und die höchste eines anderen Teils stehen. Mehr braucht es nicht, um für jeden Punkt
    zu sagen, ob irgendein anderes Teil über ihm schwebt.
    """
    zahl = 0
    for q in range(len(t)):
        ax, ay, bx, by, cx, cy = t[q, 0, 0], t[q, 0, 1], t[q, 1, 0], t[q, 1, 1], t[q, 2, 0], t[q, 2, 1]
        i0, i1 = max(int(np.ceil((min(ax, bx, cx) - x0) / weite - 0.5)), 0), min(int(np.floor((max(ax, bx, cx) - x0) / weite - 0.5)), nx - 1)
        j0, j1 = max(int(np.ceil((min(ay, by, cy) - y0) / weite - 0.5)), 0), min(int(np.floor((max(ay, by, cy) - y0) / weite - 0.5)), ny - 1)
        if i1 < i0 or j1 < j0:
            continue
        d = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay)
        if abs(d) < 1e-12:
            continue
        for i in range(i0, i1 + 1):
            px = x0 + (i + 0.5) * weite
            for j in range(j0, j1 + 1):
                py = y0 + (j + 0.5) * weite
                u = ((px - ax) * (cy - ay) - (cx - ax) * (py - ay)) / d
                v = ((bx - ax) * (py - ay) - (px - ax) * (by - ay)) / d
                if u < 0 or v < 0 or u + v > 1:
                    continue
                h = seite * (t[q, 0, 2] + u * (t[q, 1, 2] - t[q, 0, 2]) + v * (t[q, 2, 2] - t[q, 0, 2]))
                s = i * ny + j
                if tief[s] == np.inf:
                    liste[zahl] = s
                    zahl += 1
                if h < tief[s]:
                    tief[s] = h
    for k in range(zahl):
        s = liste[k]
        h, tief[s] = tief[s], np.inf
        if h > erst[s]:
            zweit[s], erst[s], wer[s] = erst[s], h, n
        elif h > zweit[s]:
            zweit[s] = h


@njit(cache=True, nogil=True)
def _nachsehen(punkte, teil, seite, x0, y0, weite, nx, ny, erst, wer, zweit, luft, aus):
    for p in range(len(punkte)):
        i, j = int(np.floor((punkte[p, 0] - x0) / weite)), int(np.floor((punkte[p, 1] - y0) / weite))
        if 0 <= i < nx and 0 <= j < ny:
            s = i * ny + j
            aus[p] = (zweit[s] if wer[s] == teil[p] else erst[s]) > seite * punkte[p, 2] + luft


def verdeckt(punkte, teil, teile, seite=1, luft=0.8) -> np.ndarray:
    """Punkte (n, 3) in mm, über denen ein anderes Teil mit Abstand liegt, von der gewählten Seite gesehen.

    teil: Stelle in ``teile`` je Punkt. Was dicht aufliegt (ein Chip auf seiner Platine), verdeckt nicht: Sonst bekäme es graue Ränder.
    """
    p = np.ascontiguousarray(punkte, np.float64)
    aus = np.zeros(len(p), bool)
    wahl = [i for i, t in enumerate(teile) if t.art in ("platine", "bauteil", "kuehlkoerper") and t.aktiv and len(t.dreiecke)]
    if not len(p) or not wahl:
        return aus
    k = np.array([teile[i].kasten for i in wahl])
    lo, hi = k[:, 0].min(0), k[:, 1].max(0)
    weite = max(float((hi - lo)[:2].max()) / 900, 0.15)
    nx, ny = (int(np.ceil(x / weite)) + 1 for x in (hi - lo)[:2])
    tiefster = float((seite * p[:, 2]).min())
    tief, liste = np.full(nx * ny, np.inf), np.empty(nx * ny, np.int64)
    erst, wer, zweit = np.full(nx * ny, -np.inf), np.full(nx * ny, -1, np.int64), np.full(nx * ny, -np.inf)
    for i, (a, b) in zip(wahl, k):
        if (a[2] if seite > 0 else -b[2]) > tiefster + luft:                    # nur was überhaupt über etwas schweben kann
            _teil_eintragen(np.ascontiguousarray(teile[i].dreiecke, np.float64), float(seite), lo[0], lo[1], weite, nx, ny, tief, liste, erst, wer, zweit, i)
    _nachsehen(p, np.asarray(teil, np.int64), float(seite), lo[0], lo[1], weite, nx, ny, erst, wer, zweit, float(luft), aus)
    return aus


def umrisslinien(t, seite=1, kleinste=4.0) -> np.ndarray:
    """Rand der Platine auf der gewählten Seite als Strecken (n, 2, 2) in mm, mit Ausschnitten, aber ohne Bohrungen."""
    merk = getattr(t, "_umriss", None)
    if merk is not None and merk[0] is t.dreiecke and merk[1] == seite:
        return merk[2]
    a, b = t.kasten
    rechteck = np.array([[a[0], a[1]], [b[0], a[1]], [b[0], b[1]], [a[0], b[1]]])
    aus = np.stack([rechteck, np.roll(rechteck, -1, 0)], 1)
    d = t.dreiecke
    n = np.cross(d[:, 1] - d[:, 0], d[:, 2] - d[:, 0])
    oben = (n[:, 2] * seite > 0.95 * np.linalg.norm(n, axis=1)) & (np.abs(d[:, :, 2] - (b if seite > 0 else a)[2]).max(1) < 0.2)
    if oben.any():
        p, nr = np.unique(np.round(d[oben][:, :, :2].reshape(-1, 2), 3), axis=0, return_inverse=True)
        nr = nr.reshape(-1, 3)
        k = np.sort(np.concatenate([nr[:, [0, 1]], nr[:, [1, 2]], nr[:, [2, 0]]]), axis=1)
        k, zahl = np.unique(k[k[:, 0] != k[:, 1]], axis=0, return_counts=True)
        k = k[zahl == 1]
        if len(k):
            from scipy.sparse import coo_matrix
            from scipy.sparse.csgraph import connected_components
            _, g = connected_components(coo_matrix((np.ones(len(k)), (k[:, 0], k[:, 1])), (len(p), len(p))), directed=False)
            lo, hi = np.full((g.max() + 1, 2), np.inf), np.full((g.max() + 1, 2), -np.inf)
            np.minimum.at(lo, g, p)
            np.maximum.at(hi, g, p)
            gross = np.linalg.norm(hi - lo, axis=1) > kleinste
            if gross[g[k[:, 0]]].any():
                aus = p[k[gross[g[k[:, 0]]]]]
    t._umriss = d, seite, aus
    return aus
