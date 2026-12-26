"""Rechengitter: achsparallele Zellen, deren Linien auf den wichtigen Flächen der Körper liegen (wie in FloTHERM oder Icepak).

Längen in Metern. ``koerper`` enthält je Zelle die Nummer des Körpers oder -1 für Luft, ``bereich`` die Art der Luft:
0 = Festkörper, 1 = Außenluft, 2 und höher = Luft im Gehäuse.
"""
from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass, field

import numpy as np
from numba import njit, prange

STUFEN = {"schnell": 45_000, "mittel": 160_000, "fein": 600_000}
MIN_Z = 0.22e-3


@dataclass
class Koerper:
    teil: int                                # Stelle in der Teileliste
    nr: int                                  # Körper innerhalb des Teils
    stoff: str
    volumen: float                           # m³
    flaeche: float = 0.0                     # m²


@dataclass
class Gitter:
    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    nummer: np.ndarray                       # (nx, ny, nz) int32
    bereich: np.ndarray                      # (nx, ny, nz) int8
    koerper: list = field(default_factory=list)
    dicke: float = 1.6e-3                    # Platine
    platine: int = 0
    h: float = 0.0

    @property
    def form(self):
        return self.nummer.shape

    def breiten(self):
        return np.diff(self.x), np.diff(self.y), np.diff(self.z)

    def mitten(self):
        return tuple((a[1:] + a[:-1]) / 2 for a in (self.x, self.y, self.z))


# ------------------------------------------------------------------ Linien
@njit(cache=True, nogil=True)
def _vermessen(t):
    """Umfang und Oberfläche eines Netzes, dazu je Achse die achsparallelen Flächen: (lo, hi, Fläche, Lagen (3, n), Flächen (3, n), Zahl (3,))."""
    m = len(t)
    lo, hi, ganz = np.full(3, np.inf), np.full(3, -np.inf), 0.0
    lage, inhalt, zahl = np.empty((3, m)), np.empty((3, m)), np.zeros(3, np.int64)
    for i in range(m):
        for e in range(3):
            for a in range(3):
                lo[a], hi[a] = min(lo[a], t[i, e, a]), max(hi[a], t[i, e, a])
        a0, a1, a2 = t[i, 1, 0] - t[i, 0, 0], t[i, 1, 1] - t[i, 0, 1], t[i, 1, 2] - t[i, 0, 2]
        b0, b1, b2 = t[i, 2, 0] - t[i, 0, 0], t[i, 2, 1] - t[i, 0, 1], t[i, 2, 2] - t[i, 0, 2]
        n = (abs(a1 * b2 - a2 * b1), abs(a2 * b0 - a0 * b2), abs(a0 * b1 - a1 * b0))
        l = np.sqrt(n[0] ** 2 + n[1] ** 2 + n[2] ** 2)                                 # noqa: E741
        ganz += l / 2
        for a in range(3):
            if n[a] > 0.9995 * l and l > 0:
                lage[a, zahl[a]], inhalt[a, zahl[a]] = np.round(t[i, 0, a] * 1e7) / 1e7, l / 2
                zahl[a] += 1
    for a in range(3):                                                                 # gleiche Lagen zusammenfassen
        if zahl[a] < 2:
            continue
        folge = np.argsort(lage[a, :zahl[a]])
        u, v = lage[a, folge], inhalt[a, folge]
        n = 0
        for i in range(len(u)):
            if n and u[i] == lage[a, n - 1]:
                inhalt[a, n - 1] += v[i]
            else:
                lage[a, n], inhalt[a, n] = u[i], v[i]
                n += 1
        zahl[a] = n
    return lo, hi, ganz, lage, inhalt, zahl


def _linien(lagen, gewichte, pflicht, lo, hi, hmin, hmax):
    """Linien aus den Kandidaten auswählen (wichtige zuerst) und zu große Lücken füllen."""
    fest = sorted({float(q) for q in np.round([lo, hi, *pflicht], 8)})
    for i in np.argsort(-np.asarray(gewichte)) if len(lagen) else ():
        p = float(lagen[i])
        j = bisect_left(fest, p)
        if (j == 0 or p - fest[j - 1] >= hmin) and (j == len(fest) or fest[j] - p >= hmin):
            fest.insert(j, p)
    aus = [fest[0]]
    for a, b in zip(fest[:-1], fest[1:]):
        n = max(1, int(np.ceil((b - a) / hmax - 1e-6)))
        aus.extend(a + (b - a) * np.arange(1, n + 1) / n)
    return np.array(aus)


# ------------------------------------------------------------------ Körper eintragen
@njit(cache=True, nogil=True)
def _eintragen(t, x, y, z, nummer, nr, nur_luft):
    """Zellmitten im Körper über Durchstoßpunkte entlang z. Liefert die Zahl der gesetzten Zellen."""
    nx, ny, nz = len(x), len(y), len(z)
    lo0, hi0, lo1, hi1 = 1e30, -1e30, 1e30, -1e30
    for i in range(len(t)):
        for e in range(3):
            lo0, hi0 = min(lo0, t[i, e, 0]), max(hi0, t[i, e, 0])
            lo1, hi1 = min(lo1, t[i, e, 1]), max(hi1, t[i, e, 1])
    i0, i1 = np.searchsorted(x, lo0), np.searchsorted(x, hi0)
    j0, j1 = np.searchsorted(y, lo1), np.searchsorted(y, hi1)
    bi, bj = i1 - i0, j1 - j0
    if bi <= 0 or bj <= 0:
        return 0
    zahl = np.zeros(bi * bj + 1, np.int64)
    for lauf in range(2):
        if lauf == 1:
            for s in range(bi * bj):
                zahl[s + 1] += zahl[s]
            tief = np.empty(zahl[-1])
            frei = zahl[:-1].copy()
        for q in range(len(t)):
            ax, ay = t[q, 0, 0], t[q, 0, 1]
            bx, by = t[q, 1, 0], t[q, 1, 1]
            cx, cy = t[q, 2, 0], t[q, 2, 1]
            d = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay)
            if abs(d) < 1e-18:
                continue
            u0, u1 = np.searchsorted(x, min(ax, bx, cx)), np.searchsorted(x, max(ax, bx, cx))
            v0, v1 = np.searchsorted(y, min(ay, by, cy)), np.searchsorted(y, max(ay, by, cy))
            for i in range(u0, u1):
                for j in range(v0, v1):
                    px, py = x[i], y[j]
                    w1 = ((px - ax) * (cy - ay) - (cx - ax) * (py - ay)) / d
                    w2 = ((bx - ax) * (py - ay) - (px - ax) * (by - ay)) / d
                    if w1 < 0 or w2 < 0 or w1 + w2 > 1:
                        continue
                    s = (i - i0) * bj + (j - j0)
                    if lauf == 0:
                        zahl[s + 1] += 1
                    else:
                        tief[frei[s]] = t[q, 0, 2] + w1 * (t[q, 1, 2] - t[q, 0, 2]) + w2 * (t[q, 2, 2] - t[q, 0, 2])
                        frei[s] += 1
    gesetzt = 0
    for s in range(bi * bj):
        a, b = zahl[s], zahl[s + 1]
        if b - a < 2 or (b - a) % 2:
            continue
        r = np.sort(tief[a:b])
        i, j = i0 + s // bj, j0 + s % bj
        for q in range(0, b - a, 2):
            for k in range(np.searchsorted(z, r[q]), np.searchsorted(z, r[q + 1])):
                if nur_luft and nummer[i, j, k] >= 0:
                    continue
                nummer[i, j, k] = nr
                gesetzt += 1
    return gesetzt


@njit(cache=True, nogil=True)
def _fluten(frei, bereich, wert, saat):
    """Zusammenhängende freie Zellen ab den Saatzellen markieren."""
    nx, ny, nz = frei.shape
    stapel = np.empty(nx * ny * nz, np.int64)
    n = 0
    for s in saat:
        i, j, k = s // (ny * nz), (s // nz) % ny, s % nz
        if frei[i, j, k] and bereich[i, j, k] == 0:
            bereich[i, j, k] = wert
            stapel[n] = s
            n += 1
    zahl = n
    while n:
        n -= 1
        s = stapel[n]
        i, j, k = s // (ny * nz), (s // nz) % ny, s % nz
        for di, dj, dk in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
            a, b, c = i + di, j + dj, k + dk
            if 0 <= a < nx and 0 <= b < ny and 0 <= c < nz and frei[a, b, c] and bereich[a, b, c] == 0:
                bereich[a, b, c] = wert
                stapel[n] = (a * ny + b) * nz + c
                n += 1
                zahl += 1
    return zahl


@njit(cache=True, nogil=True)
def strahl(x, y, z, sperre, i, j, k, p0, p1, p2, d0, d1, d2):
    """Läuft vom Punkt p in Richtung d durch das Gitter. Liefert (Weg bis zur Sperre, Zellnummer) oder (Weg, -1) ins Freie."""
    nx, ny, nz = sperre.shape
    i, j, k = np.int64(i), np.int64(j), np.int64(k)              # prange zählt vorzeichenlos, das ergäbe sonst Kommazahlen
    s0, s1, s2 = (1 if d0 > 0 else -1), (1 if d1 > 0 else -1), (1 if d2 > 0 else -1)
    e = 1e-12
    t0 = ((x[i + 1] if d0 > 0 else x[i]) - p0) / d0 if abs(d0) > e else 1e30
    t1 = ((y[j + 1] if d1 > 0 else y[j]) - p1) / d1 if abs(d1) > e else 1e30
    t2 = ((z[k + 1] if d2 > 0 else z[k]) - p2) / d2 if abs(d2) > e else 1e30
    while True:
        if t0 <= t1 and t0 <= t2:
            t = t0
            i += s0
            if i < 0 or i >= nx:
                return t, -1
            t0 = ((x[i + 1] if d0 > 0 else x[i]) - p0) / d0
        elif t1 <= t2:
            t = t1
            j += s1
            if j < 0 or j >= ny:
                return t, -1
            t1 = ((y[j + 1] if d1 > 0 else y[j]) - p1) / d1
        else:
            t = t2
            k += s2
            if k < 0 or k >= nz:
                return t, -1
            t2 = ((z[k + 1] if d2 > 0 else z[k]) - p2) / d2
        if sperre[i, j, k]:
            return t, (i * ny + j) * nz + k


@njit(cache=True, parallel=True, nogil=True)
def _umschlossen(x, y, z, frei, wand, richtungen, aus):
    """Anteil der Blickrichtungen, die auf das Gehäuse treffen."""
    nx, ny, nz = frei.shape
    for i in prange(nx):
        for j in range(ny):
            for k in range(nz):
                if not frei[i, j, k]:
                    continue
                m = 0
                a, b, c = (x[i] + x[i + 1]) / 2, (y[j] + y[j + 1]) / 2, (z[k] + z[k + 1]) / 2
                for r in range(len(richtungen)):
                    _, ziel = strahl(x, y, z, wand, i, j, k, a, b, c, richtungen[r, 0], richtungen[r, 1], richtungen[r, 2])
                    m += ziel >= 0
                aus[i, j, k] = m / len(richtungen)


def kugelrichtungen(n) -> np.ndarray:
    """Gleichmäßig verteilte Richtungen (Fibonacci-Kugel)."""
    i = np.arange(n) + 0.5
    phi, u = np.pi * (1 + 5**0.5) * i, 1 - 2 * i / n
    r = np.sqrt(1 - u * u)
    return np.stack([np.cos(phi) * r, np.sin(phi) * r, u], 1)


def _netz_je_koerper(teile):
    for nr, t in enumerate(teile):
        if not t.aktiv or t.art == "kupfer":
            continue
        folge = np.argsort(t.koerper, kind="stable") if (np.diff(t.koerper) < 0).any() else None
        d = t.dreiecke if folge is None else t.dreiecke[folge]
        ab = np.concatenate([[0], np.cumsum(np.bincount(t.koerper, minlength=len(t.volumen)))])
        for k in range(len(t.volumen)):
            if ab[k + 1] > ab[k] and t.volumen[k] > 1e-9:
                yield nr, t, k, d[ab[k]:ab[k + 1]] * 1e-3


RANG = {"platine": 0, "gehaeuse": 1, "kuehlkoerper": 2, "bauteil": 3}


def aussenlage(dicke: float) -> float:
    """Höhe der Zellen, in denen die äußeren Kupferlagen einer Platine liegen [m]."""
    return min(0.25e-3, dicke / 3)


def baue_gitter(teile, zellen=160_000, melde=None) -> Gitter:
    """teile: Liste ``modell.Teil``. zellen: gewünschte Zahl der Zellen in Körpern und Gehäuseluft."""
    netze = sorted(_netz_je_koerper(teile), key=lambda q: (RANG[q[1].art], -q[1].volumen[q[2]]))
    bretter = [t for t in teile if t.art == "platine" and t.aktiv]
    brett = next(q for q in netze if q[1] is bretter[0])
    pa, pb = (x * 1e-3 for x in bretter[0].kasten)
    netze = [(nr, t, k, np.ascontiguousarray(d)) for nr, t, k, d in netze]
    masse = [_vermessen(q[3]) for q in netze]
    los, his = np.array([m[0] for m in masse]), np.array([m[1] for m in masse])
    lo, hi = los.min(0), his.max(0)
    ganz = {id(q[1]): q[1].volumen.sum() for q in netze}
    faktor = []
    for _, t, k, _ in netze:
        f = {"platine": 8.0, "gehaeuse": 1.0, "kuehlkoerper": 3.0, "bauteil": 4.0}[t.art]
        if t.art == "bauteil" and (t.leistung or t.quelle):
            f *= 5
        faktor.append(f * (0.05 if t.volumen[k] < 0.05 * ganz[id(t)] else 1.0))
    faktor, kand = np.array(faktor), []
    for ax in range(3):
        b, c = [i for i in range(3) if i != ax]
        hf = 0.3 * (his[:, b] - los[:, b]) * (his[:, c] - los[:, c]) * faktor
        zahl = [m[5][ax] for m in masse]
        kand.append((np.concatenate([*(m[3][ax, :n] for m, n in zip(masse, zahl)), los[:, ax], his[:, ax]]),
                     np.concatenate([*(m[4][ax, :n] * f for m, n, f in zip(masse, zahl, faktor)), hf, hf])))
    flaechen = [m[2] for m in masse]
    del masse
    dick = pb[2] - pa[2]
    # Platine in drei Schichten: Außenlage oben, Kern, Außenlage unten
    pflicht = [[], [], []]

    def linien(achse, werte):                                        # fast gleiche Höhen zweier Platinen ergäben hauchdünne Zellen
        pflicht[achse] += [w for w in werte if all(abs(w - v) > 0.08e-3 for v in pflicht[achse])]
    for t in bretter:
        (a, b), n = (x * 1e-3 for x in t.kasten), int(np.argmax(np.abs(t.normale))) if t.normale is not None else 2
        if n == 2:
            aussen = aussenlage(b[2] - a[2])
            linien(2, [a[2], b[2], a[2] + aussen, b[2] - aussen])
        elif abs(t.normale[n]) > 0.99:                               # steht senkrecht auf der ersten: zwei Zellen über die Dicke
            linien(n, [a[n], b[n], (a[n] + b[n]) / 2])
    gross = float((hi - lo).max())
    kleinste = min((pb - pa)[0], (pb - pa)[1])
    h = min(kleinste / 12, gross / 25)
    erg = None
    for lauf in range(5):
        hz = float(np.clip(1.4 * h, 0.6e-3, 6e-3))
        ab = [_linien(*kand[0], pflicht[0], lo[0], hi[0], 0.24 * h, h), _linien(*kand[1], pflicht[1], lo[1], hi[1], 0.24 * h, h),
              _linien(*kand[2], pflicht[2], lo[2], hi[2], max(MIN_Z, 0.12 * h), hz)]
        # eine Schicht Außenluft rundum
        ab = [np.concatenate([[a[0] - 2 * h], a, [a[-1] + 2 * h]]) for a in ab]
        if np.prod([len(a) - 1.0 for a in ab]) > 40 * zellen + 4e6 and lauf < 4:
            h *= 1.35
            continue
        erg = _fuellen(netze, ab, teile, brett, flaechen)
        n = int((erg.bereich != 1).sum())
        if melde:
            melde(f"Gitter mit {n:,} Zellen".replace(",", " "))
        erg.h = h
        if 0.72 * zellen < n < 1.3 * zellen or lauf == 4:
            break
        neu = h * float(np.clip((n / zellen) ** (1 / 2.3), 0.4, 2.2))
        neu = float(np.clip(neu, kleinste / 400, kleinste / 8))
        if abs(neu / h - 1) < 0.04:
            break
        h = neu
    erg.dicke = float(dick)
    return erg


def _fuellen(netze, ab, teile, brett, flaechen) -> Gitter:
    x, y, z = ab
    mx, my, mz = ((a[1:] + a[:-1]) / 2 for a in ab)
    # winziger Versatz, damit kein Prüfstrahl genau durch eine Dreieckskante läuft
    mx, my = mx + 1.37e-8, my + 2.91e-8
    nummer = np.full((len(mx), len(my), len(mz)), -1, np.int32)
    liste, wand = [], np.zeros(len(netze) + 1, bool)
    ganz = {id(q[1]): q[1].volumen.sum() for q in netze}
    for n, (nr, t, k, d) in enumerate(netze):
        liste.append(Koerper(nr, k, t.stoff(k), float(t.volumen[k]) * 1e-9, float(flaechen[n])))
        wand[n] = t.art == "gehaeuse"
        # Beinchen verdrängen kein Gehäuse ihres Bauteils, sonst zerfällt die Wärmequelle
        _eintragen(d, mx, my, mz, nummer, n, t.art == "bauteil" and t.volumen[k] < 0.35 * ganz[id(t)])
    platine = next(i for i, q in enumerate(netze) if q[1] is brett[1])
    _spalte_schliessen(nummer, z, liste, teile, brett)
    frei = nummer < 0
    bereich = np.zeros(nummer.shape, np.int8)
    rand = np.zeros(nummer.shape, bool)
    for a in range(3):
        rand.swapaxes(0, a)[[0, -1]] = True
    _fluten(frei, bereich, 1, np.flatnonzero(rand & frei))
    if wand.any():
        # Öffnungen im Gehäuse: Zellen, die fast überall Gehäusewand sehen, gehören trotzdem zum Innenraum
        anteil = np.zeros(nummer.shape, np.float32)
        _umschlossen(x, y, z, bereich == 1, wand[nummer] & (nummer >= 0), kugelrichtungen(62), anteil)
        innen = (bereich == 1) & (anteil > 0.78)
        if innen.any():
            bereich[innen] = 0
    offen = np.flatnonzero(frei & (bereich == 0))
    w = 2
    while len(offen):
        n = _fluten(frei & (bereich == 0), bereich, w, offen[:1])
        if n < 4:                                                # Einzelzellen in Ritzen zur letzten Luft schlagen
            bereich[bereich == w] = 1
        elif w < 120:
            w += 1
        offen = offen[bereich.reshape(-1)[offen] == 0]
    return Gitter(x, y, z, nummer, bereich, liste, platine=platine)


def _spalte_schliessen(nummer, z, liste, teile, brett):
    """Schmale Luftspalte (bis 0,45 mm) zwischen Bauteil und Platine sowie Kühlkörper und Bauteil sind Lot oder Wärmeleitmittel."""
    art = np.array([RANG[teile[k.teil].art] for k in liste])
    dz = np.diff(z)
    _spalt_z(nummer, dz, art, 0.45e-3)


@njit(cache=True, parallel=True, nogil=True)
def _spalt_z(nummer, dz, art, grenze):
    nx, ny, nz = nummer.shape
    for i in prange(nx):
        for j in range(ny):
            k = 0
            while k < nz - 1:
                if nummer[i, j, k] >= 0 and nummer[i, j, k + 1] < 0:
                    e, weg = k + 1, 0.0
                    while e < nz and nummer[i, j, e] < 0:
                        weg += dz[e]
                        e += 1
                    if e < nz and weg <= grenze:
                        a, b = art[nummer[i, j, k]], art[nummer[i, j, e]]
                        if a != b and a + b in (3, 5):         # Platine-Bauteil (0+3), Kühlkörper-Bauteil (2+3)
                            wer = nummer[i, j, e] if b == 3 else nummer[i, j, k]
                            for q in range(k + 1, e):
                                nummer[i, j, q] = wer
                    k = e
                else:
                    k += 1


# ------------------------------------------------------------------ Kupferbild
def abdeckung(dreiecke, x, y, fein=4) -> np.ndarray:
    """Flächenanteil je Zelle (nx, ny), den nach oben zeigende Dreiecke bedecken (für Leiterbahnen aus der STEP-Datei)."""
    n = np.cross(dreiecke[:, 1] - dreiecke[:, 0], dreiecke[:, 2] - dreiecke[:, 0])
    t = np.ascontiguousarray(dreiecke[n[:, 2] > 0.9 * np.linalg.norm(n, axis=1)])

    def unter(a):
        return (a[:-1, None] + np.diff(a)[:, None] * (np.arange(fein) + 0.5) / fein).ravel() + 1.3e-8
    bild = np.zeros(((len(x) - 1) * fein, (len(y) - 1) * fein), np.uint8)
    _malen(t, unter(x), unter(y), bild)
    return bild.reshape(len(x) - 1, fein, len(y) - 1, fein).mean((1, 3))


@njit(cache=True, nogil=True)
def _malen(t, x, y, bild):
    for q in range(len(t)):
        ax, ay, bx, by, cx, cy = t[q, 0, 0], t[q, 0, 1], t[q, 1, 0], t[q, 1, 1], t[q, 2, 0], t[q, 2, 1]
        d = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay)
        if abs(d) < 1e-18:
            continue
        for i in range(np.searchsorted(x, min(ax, bx, cx)), np.searchsorted(x, max(ax, bx, cx))):
            for j in range(np.searchsorted(y, min(ay, by, cy)), np.searchsorted(y, max(ay, by, cy))):
                w1 = ((x[i] - ax) * (cy - ay) - (cx - ax) * (y[j] - ay)) / d
                w2 = ((bx - ax) * (y[j] - ay) - (x[i] - ax) * (by - ay)) / d
                if w1 >= 0 and w2 >= 0 and w1 + w2 <= 1:
                    bild[i, j] = 1
