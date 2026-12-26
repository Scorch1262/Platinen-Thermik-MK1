"""Luftströmung um und in der Baugruppe: Auftrieb erwärmter Luft und Fremdbelüftung.

Zeitschritte mit Projektionsverfahren auf einem gleichmäßigen, versetzten Gitter (Boussinesq-Näherung). Die Wände kommen aus dem
Gitter der Wärmerechnung: Eine Verbindung zwischen zwei Luftzellen ist gesperrt, sobald dazwischen Festkörper liegt. So bleiben auch
Wände dicht, die dünner sind als eine Strömungszelle. Die Wandtemperaturen sind vorgegeben.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
from numba import njit, prange

from .mehrgitter import Mehrgitter, loese
from .umgebung import G, Umgebung, stoffwerte

STUFEN = {"schnell": 70_000, "mittel": 180_000, "fein": 500_000}
RHO, CP = 1.15, 1007.0
LAGE = ((0.0, 0.5, 0.5), (0.5, 0.0, 0.5), (0.5, 0.5, 0.0))


@dataclass
class Luftfeld:
    """Ergebnis an den Zellmitten."""
    ursprung: np.ndarray                     # Ecke des Gitters [m]
    dx: float
    v: np.ndarray                            # (3, nx, ny, nz) float32 [m/s]
    t: np.ndarray                            # (nx, ny, nz) float32 [°C]
    luft: np.ndarray                         # (nx, ny, nz) int8: 0 fest, 1 außen, 2.. Gehäuse
    tu: float = 25.0
    konvektion: float = 0.0                  # W, an die Außenluft
    nusselt: dict = field(default_factory=dict)
    lueftung: dict = field(default_factory=dict)       # m³/s
    vmax: float = 0.0
    zeit: float = 0.0                        # Zeitpunkt im Verlauf

    def ablesen(self, p):
        """Temperatur und Geschwindigkeit an Punkten (n, 3) in Metern. Außerhalb des Gitters: Umgebung. NaN, wo das Gitter keine Luft auflöst."""
        p = np.atleast_2d(np.asarray(p, float))
        t, v = np.full(len(p), self.tu), np.zeros((len(p), 3))
        _ablesen(p, self.ursprung, self.dx, self.v, self.t, self.luft, t, v)
        return t, v


@njit(cache=True, nogil=True)
def _ablesen(p, o, dx, v, t, luft, at, av):
    nx, ny, nz = t.shape
    for n_ in range(len(p)):
        n = np.int64(n_)
        gx, gy, gz = (p[n, 0] - o[0]) / dx - 0.5, (p[n, 1] - o[1]) / dx - 0.5, (p[n, 2] - o[2]) / dx - 0.5
        if gx < -0.5 or gy < -0.5 or gz < -0.5 or gx > nx - 0.5 or gy > ny - 0.5 or gz > nz - 0.5:
            continue
        i, j, k = min(max(int(np.floor(gx)), 0), nx - 2), min(max(int(np.floor(gy)), 0), ny - 2), min(max(int(np.floor(gz)), 0), nz - 2)
        fx, fy, fz = min(max(gx - i, 0.0), 1.0), min(max(gy - j, 0.0), 1.0), min(max(gz - k, 0.0), 1.0)
        nah = luft[min(max(int(gx + 0.5), 0), nx - 1), min(max(int(gy + 0.5), 0), ny - 1), min(max(int(gz + 0.5), 0), nz - 1)]
        s = ts = a = b = c = 0.0
        for q in range(8):
            u, w, r = i + (q & 1), j + ((q >> 1) & 1), k + (q >> 2)
            g = (fx if q & 1 else 1 - fx) * (fy if (q >> 1) & 1 else 1 - fy) * (fz if q >> 2 else 1 - fz)
            m = luft[u, w, r]
            if m == 0 or nah > 0 and m != nah:
                continue
            s += g
            ts += g * t[u, w, r]
            a += g * v[0, u, w, r]
            b += g * v[1, u, w, r]
            c += g * v[2, u, w, r]
        if s > 1e-3:
            at[n] = ts / s
            av[n, 0], av[n, 1], av[n, 2] = a, b, c
        else:
            at[n] = np.nan


@njit(cache=True, parallel=True, nogil=True)
def _wandsuche(cx, cy, cz, ix, iy, iz, gx, gy, gz, bereich, idx, luft, wand, abst):
    """Je Luftzelle und Richtung: aktive Zelle der Wand vor der Nachbarmitte und ihr Abstand, sonst -1."""
    nx, ny, nz = luft.shape
    mx, my, mz = bereich.shape
    for i_ in prange(nx):
        i = np.int64(i_)
        for j in range(ny):
            for k in range(nz):
                for s in range(6):
                    wand[s, i, j, k] = -1
                if luft[i, j, k] == 0:
                    continue
                a, b, c = ix[i], iy[j], iz[k]
                for s in range(6):
                    ax, vor = s // 2, s % 2
                    if ax == 0:
                        z = ix[min(max(i + (1 if vor else -1), 0), nx - 1)]
                        if b < 0 or b >= my or c < 0 or c >= mz:
                            continue
                        q = a
                        while q != z:
                            q += 1 if vor else -1
                            if 0 <= q < mx and bereich[q, b, c] == 0:
                                wand[s, i, j, k] = idx[q, b, c]
                                abst[s, i, j, k] = abs((gx[q] if vor else gx[q + 1]) - cx[i])
                                break
                    elif ax == 1:
                        z = iy[min(max(j + (1 if vor else -1), 0), ny - 1)]
                        if a < 0 or a >= mx or c < 0 or c >= mz:
                            continue
                        q = b
                        while q != z:
                            q += 1 if vor else -1
                            if 0 <= q < my and bereich[a, q, c] == 0:
                                wand[s, i, j, k] = idx[a, q, c]
                                abst[s, i, j, k] = abs((gy[q] if vor else gy[q + 1]) - cy[j])
                                break
                    else:
                        z = iz[min(max(k + (1 if vor else -1), 0), nz - 1)]
                        if a < 0 or a >= mx or b < 0 or b >= my:
                            continue
                        q = c
                        while q != z:
                            q += 1 if vor else -1
                            if 0 <= q < mz and bereich[a, b, q] == 0:
                                wand[s, i, j, k] = idx[a, b, q]
                                abst[s, i, j, k] = abs((gz[q] if vor else gz[q + 1]) - cz[k])
                                break


@njit(cache=True, inline="always")
def _mac(f, x, y, z):
    """Lineare Interpolation eines Feldes an der Gitterstelle (x, y, z), Rand festgehalten."""
    nx, ny, nz = f.shape
    x, y, z = min(max(x, 0.0), nx - 1.0), min(max(y, 0.0), ny - 1.0), min(max(z, 0.0), nz - 1.0)
    i, j, k = min(int(x), nx - 2), min(int(y), ny - 2), min(int(z), nz - 2)
    a, b, c = x - i, y - j, z - k
    return (((f[i, j, k] * (1 - c) + f[i, j, k + 1] * c) * (1 - b) + (f[i, j + 1, k] * (1 - c) + f[i, j + 1, k + 1] * c) * b) * (1 - a) +
            ((f[i + 1, j, k] * (1 - c) + f[i + 1, j, k + 1] * c) * (1 - b) + (f[i + 1, j + 1, k] * (1 - c) + f[i + 1, j + 1, k + 1] * c) * b) * a)


@njit(cache=True, inline="always")
def _tempo(U, V, W, x, y, z):
    """Geschwindigkeit an der Stelle (x, y, z) in Zellen, 0 = Ecke des Gitters."""
    return _mac(U, x, y - 0.5, z - 0.5), _mac(V, x - 0.5, y, z - 0.5), _mac(W, x - 0.5, y - 0.5, z)


@njit(cache=True, inline="always")
def _mac_grenzen(f, x, y, z):
    """Wie ``_mac``, dazu kleinster und größter beteiligter Wert."""
    nx, ny, nz = f.shape
    x, y, z = min(max(x, 0.0), nx - 1.0), min(max(y, 0.0), ny - 1.0), min(max(z, 0.0), nz - 1.0)
    i, j, k = min(int(x), nx - 2), min(int(y), ny - 2), min(int(z), nz - 2)
    s, lo, hi = 0.0, 1e9, -1e9
    a, b, c = x - i, y - j, z - k
    for m in range(8):
        w = f[i + (m & 1), j + ((m >> 1) & 1), k + (m >> 2)]
        s += w * (a if m & 1 else 1 - a) * (b if m & 2 else 1 - b) * (c if m & 4 else 1 - c)
        lo, hi = min(lo, w), max(hi, w)
    return s, lo, hi


@njit(cache=True, parallel=True, nogil=True)
def _versetze(F, U, V, W, offen, ox, oy, oz, s, aussen, N, tief, hoch):
    """Geschwindigkeitskomponente F mit der Strömung versetzen (Rückverfolgung zweiter Ordnung). s = Zeitschritt / Zellweite, s < 0 läuft rückwärts.

    ox, oy, oz: Lage der Werte in ihrer Zelle, 0 auf der eigenen Achse und 0,5 auf den anderen. aussen: Wert der einströmenden Außenluft.
    """
    gx, gy, gz = V.shape[0] + 0.01, U.shape[1] + 0.01, U.shape[2] + 0.01
    for i_ in prange(F.shape[0]):
        i = np.int64(i_)
        for j in range(F.shape[1]):
            for k in range(F.shape[2]):
                if not offen[i, j, k]:
                    N[i, j, k] = tief[i, j, k] = hoch[i, j, k] = 0
                    continue
                x, y, z = i + ox, j + oy, k + oz
                a, b, c = _tempo(U, V, W, x, y, z)
                a, b, c = _tempo(U, V, W, x - 0.5 * s * a, y - 0.5 * s * b, z - 0.5 * s * c)
                x, y, z = x - s * a, y - s * b, z - s * c
                if x < -0.01 or y < -0.01 or z < -0.01 or x > gx or y > gy or z > gz:
                    N[i, j, k] = tief[i, j, k] = hoch[i, j, k] = aussen
                else:
                    N[i, j, k], tief[i, j, k], hoch[i, j, k] = _mac_grenzen(F, x - ox, y - oy, z - oz)


@njit(cache=True, parallel=True, nogil=True)
def _advektion_t(T, U, V, W, OU, OV, OW, luft, s, tu, N, tief, hoch):
    """Temperatur versetzen, ohne über eine Wand hinweg zu mitteln. s < 0 läuft rückwärts (für die Fehlerkorrektur)."""
    nx, ny, nz = T.shape
    for i_ in prange(nx):
        i = np.int64(i_)
        for j in range(ny):
            for k in range(nz):
                if luft[i, j, k] == 0:
                    N[i, j, k] = tu
                    continue
                x, y, z = i + 0.5, j + 0.5, k + 0.5
                a, b, c = _tempo(U, V, W, x, y, z)
                a, b, c = _tempo(U, V, W, x - 0.5 * s * a, y - 0.5 * s * b, z - 0.5 * s * c)
                x, y, z = x - s * a, y - s * b, z - s * c
                if x < 0 or y < 0 or z < 0 or x >= nx or y >= ny or z >= nz:
                    N[i, j, k] = tief[i, j, k] = hoch[i, j, k] = tu
                    continue
                p, q, r = int(x), int(y), int(z)
                if luft[p, q, r] != luft[i, j, k] and (luft[p, q, r] == 0 or abs(p - i) + abs(q - j) + abs(r - k) == 0):
                    N[i, j, k] = tief[i, j, k] = hoch[i, j, k] = T[i, j, k]
                    continue
                fx, fy, fz = x - p - 0.5, y - q - 0.5, z - r - 0.5
                di, dj, dk = (1 if fx > 0 else -1), (1 if fy > 0 else -1), (1 if fz > 0 else -1)
                fx, fy, fz = abs(fx), abs(fy), abs(fz)
                if not (0 <= p + di < nx and OU[p + (di > 0), q, r]):
                    fx, di = 0.0, 0
                if not (0 <= q + dj < ny and OV[p, q + (dj > 0), r]):
                    fy, dj = 0.0, 0
                if not (0 <= r + dk < nz and OW[p, q, r + (dk > 0)]):
                    fz, dk = 0.0, 0
                su = w = 0.0
                lo, hi = 1e9, -1e9
                for m in range(8):
                    e = (fx if m & 1 else 1 - fx) * (fy if m & 2 else 1 - fy) * (fz if m & 4 else 1 - fz)
                    if e <= 0:
                        continue
                    u, v, o = p + di * (m & 1), q + dj * ((m >> 1) & 1), r + dk * (m >> 2)
                    if luft[u, v, o] == 0:
                        continue
                    t = T[u, v, o]
                    w += e
                    su += e * t
                    lo, hi = min(lo, t), max(hi, t)
                N[i, j, k], tief[i, j, k], hoch[i, j, k] = su / w, lo, hi


@njit(cache=True, parallel=True, nogil=True)
def _korrektur(T, vor, zurueck, tief, hoch, N):
    """MacCormack: halber Fehler des Hin- und Rücklaufs wird abgezogen und auf den Bereich der Nachbarn begrenzt."""
    nx, ny, nz = T.shape
    for i_ in prange(nx):
        i = np.int64(i_)
        for j in range(ny):
            for k in range(nz):
                N[i, j, k] = min(max(vor[i, j, k] + 0.5 * (T[i, j, k] - zurueck[i, j, k]), tief[i, j, k]), hoch[i, j, k])


@njit(cache=True, parallel=True, nogil=True)
def _waerme(T, OU, OV, OW, luft, wand, abst, tw, a, dt, dx, tu, N):
    """Leitung in der Luft und Wärmeübergang an den Wänden (dort implizit)."""
    nx, ny, nz = T.shape
    r = a * dt / dx**2
    for i_ in prange(nx):
        i = np.int64(i_)
        for j in range(ny):
            for k in range(nz):
                if luft[i, j, k] == 0:
                    N[i, j, k] = tu
                    continue
                t = T[i, j, k]
                z, n = t, 1.0
                for s in range(6):
                    w = wand[s, i, j, k]
                    if w >= 0:
                        g = a * dt / (dx * max(abst[s, i, j, k], 0.3 * dx))
                        z += g * tw[w]
                        n += g
                        continue
                    u, v, q = i + (s == 1) - (s == 0), j + (s == 3) - (s == 2), k + (s == 5) - (s == 4)
                    if 0 <= u < nx and 0 <= v < ny and 0 <= q < nz:
                        if luft[u, v, q]:
                            z += r * (T[u, v, q] - t)
                    else:
                        z += r * (tu - t)
                N[i, j, k] = z / n


@njit(cache=True, parallel=True, nogil=True)
def _kraefte(U, V, W, OU, OV, OW, T, luft, wand, auf, beta, tu, nu, dt, dx, NU, NV, NW):
    """Auftrieb und Reibung (Wandreibung implizit)."""
    nx, ny, nz = T.shape
    r = nu * dt / dx**2
    g = G * beta * dt / 2
    for i_ in prange(nx + 1):
        i = np.int64(i_)
        for j in range(ny):
            for k in range(nz):
                if not OU[i, j, k]:
                    NU[i, j, k] = 0
                    continue
                a, b = max(i - 1, 0), min(i, nx - 1)
                u, z, n = U[i, j, k], U[i, j, k], 1.0
                if auf[0]:
                    z += auf[0] * g * (T[a, j, k] + T[b, j, k] - 2 * tu)
                for s, jj, kk in ((2, j - 1, k), (3, j + 1, k), (4, j, k - 1), (5, j, k + 1)):
                    if wand[s, a, j, k] >= 0 or wand[s, b, j, k] >= 0:
                        n += 2 * r
                    elif 0 <= jj < ny and 0 <= kk < nz:
                        z += r * (U[i, jj, kk] - u)
                NU[i, j, k] = z / n
    for i_ in prange(nx):
        i = np.int64(i_)
        for j in range(ny + 1):
            for k in range(nz):
                if not OV[i, j, k]:
                    NV[i, j, k] = 0
                    continue
                a, b = max(j - 1, 0), min(j, ny - 1)
                u, z, n = V[i, j, k], V[i, j, k], 1.0
                if auf[1]:
                    z += auf[1] * g * (T[i, a, k] + T[i, b, k] - 2 * tu)
                for s, ii, kk in ((0, i - 1, k), (1, i + 1, k), (4, i, k - 1), (5, i, k + 1)):
                    if wand[s, i, a, k] >= 0 or wand[s, i, b, k] >= 0:
                        n += 2 * r
                    elif 0 <= ii < nx and 0 <= kk < nz:
                        z += r * (V[ii, j, kk] - u)
                NV[i, j, k] = z / n
    for i_ in prange(nx):
        i = np.int64(i_)
        for j in range(ny):
            for k in range(nz + 1):
                if not OW[i, j, k]:
                    NW[i, j, k] = 0
                    continue
                a, b = max(k - 1, 0), min(k, nz - 1)
                u, z, n = W[i, j, k], W[i, j, k], 1.0
                if auf[2]:
                    z += auf[2] * g * (T[i, j, a] + T[i, j, b] - 2 * tu)
                for s, ii, jj in ((0, i - 1, j), (1, i + 1, j), (2, i, j - 1), (3, i, j + 1)):
                    if wand[s, i, j, a] >= 0 or wand[s, i, j, b] >= 0:
                        n += 2 * r
                    elif 0 <= ii < nx and 0 <= jj < ny:
                        z += r * (W[ii, jj, k] - u)
                NW[i, j, k] = z / n


@njit(cache=True, parallel=True, nogil=True)
def _quelle(U, V, W, nr, b):
    nx, ny, nz = nr.shape
    for i_ in prange(nx):
        i = np.int64(i_)
        for j in range(ny):
            for k in range(nz):
                if nr[i, j, k] >= 0:
                    b[nr[i, j, k]] = -(U[i + 1, j, k] - U[i, j, k] + V[i, j + 1, k] - V[i, j, k] + W[i, j, k + 1] - W[i, j, k])


@njit(cache=True, parallel=True, nogil=True)
def _druck_anwenden(U, V, W, OU, OV, OW, FU, FV, FW, nr, p):
    """Druckgefälle abziehen. F*: 1 = vorgegebene Geschwindigkeit (Zuluft), bleibt stehen."""
    nx, ny, nz = nr.shape
    for i_ in prange(nx + 1):
        i = np.int64(i_)
        for j in range(ny):
            for k in range(nz):
                if OU[i, j, k] and not FU[i, j, k]:
                    a = p[nr[i - 1, j, k]] if i > 0 else 0.0
                    b = p[nr[i, j, k]] if i < nx else 0.0
                    U[i, j, k] -= (b - a) * (2.0 if i == 0 or i == nx else 1.0)
    for i_ in prange(nx):
        i = np.int64(i_)
        for j in range(ny + 1):
            for k in range(nz):
                if OV[i, j, k] and not FV[i, j, k]:
                    a = p[nr[i, j - 1, k]] if j > 0 else 0.0
                    b = p[nr[i, j, k]] if j < ny else 0.0
                    V[i, j, k] -= (b - a) * (2.0 if j == 0 or j == ny else 1.0)
    for i_ in prange(nx):
        i = np.int64(i_)
        for j in range(ny):
            for k in range(nz + 1):
                if OW[i, j, k] and not FW[i, j, k]:
                    a = p[nr[i, j, k - 1]] if k > 0 else 0.0
                    b = p[nr[i, j, k]] if k < nz else 0.0
                    W[i, j, k] -= (b - a) * (2.0 if k == 0 or k == nz else 1.0)


@njit(cache=True, nogil=True)
def _wandwaerme(T, luft, wand, abst, tw, k_luft, dx, aus, herein):
    """Wärme von den Wänden an die Luft je Luftraum: netto und nur die abgebenden Flächen [W]."""
    nx, ny, nz = T.shape
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                r = luft[i, j, k]
                if r == 0:
                    continue
                for s in range(6):
                    w = wand[s, i, j, k]
                    if w >= 0:
                        q = k_luft * (tw[w] - T[i, j, k]) / max(abst[s, i, j, k], 0.3 * dx) * dx * dx
                        aus[r] += q
                        herein[r] += max(q, 0.0)


class Stroemung:
    """Hält Geometrie, Druckmatrix und den aktuellen Zustand; ``rechne`` lässt sich mit neuen Wandtemperaturen fortsetzen."""

    def __init__(self, gitter, idx, umgebung: Umgebung, zellen=180_000):
        self.u, self.auf = umgebung, umgebung.auf
        wind = umgebung.wind
        self.wind = wind
        tempo = float(np.linalg.norm(wind))
        lo = np.array([a[1] for a in (gitter.x, gitter.y, gitter.z)])
        hi = np.array([a[-2] for a in (gitter.x, gitter.y, gitter.z)])
        gr = float(np.clip((hi - lo).max(), 0.03, 1.0))
        um = np.full(3, 0.38 * gr)
        a, b = lo - um, hi + um
        self.boden = umgebung.auflage != "frei"
        for e in range(3):
            if self.auf[e] > 0:
                b[e] = hi[e] + 1.15 * gr
                a[e] = lo[e] if self.boden else lo[e] - 0.35 * gr
            elif self.auf[e] < 0:
                a[e] = lo[e] - 1.15 * gr
                b[e] = hi[e] if self.boden else hi[e] + 0.35 * gr
            if wind[e] > 0:
                b[e] = max(b[e], hi[e] + 1.0 * gr)
            elif wind[e] < 0:
                a[e] = min(a[e], lo[e] - 1.0 * gr)
        dx = float((np.prod(b - a) / zellen) ** (1 / 3))
        n = np.maximum(np.ceil((b - a) / dx).astype(int), 6)
        if self.boden:                                     # Boden genau unter der Baugruppe
            e = int(np.argmax(np.abs(self.auf)))
            o = (a + b) / 2 - n * dx / 2
            o[e] = a[e] if self.auf[e] > 0 else b[e] - n[e] * dx
        else:
            o = (a + b) / 2 - n * dx / 2
        self.o, self.dx, self.n = o, dx, tuple(int(x) for x in n)
        c = [o[e] + (np.arange(n[e]) + 0.5) * dx for e in range(3)]
        linien = (gitter.x, gitter.y, gitter.z)
        i = [np.searchsorted(linien[e], c[e], side="right") - 1 for e in range(3)]
        drin = [np.clip(i[e], 0, len(linien[e]) - 2) for e in range(3)]
        luft = gitter.bereich[np.ix_(*drin)].copy()
        for e in range(3):
            w = (i[e] < 0) | (i[e] > len(linien[e]) - 2)
            s = [None] * 3
            s[e] = slice(None)
            luft[np.broadcast_to(w[tuple(s)], luft.shape)] = 1
        self.luft = luft
        self.wand = np.empty((6, *self.n), np.int32)
        self.abst = np.zeros((6, *self.n), np.float32)
        _wandsuche(*c, *[x.astype(np.int64) for x in i], *linien, gitter.bereich, idx, luft, self.wand, self.abst)
        self._oeffnungen(tempo)
        self._druckmatrix()
        nx, ny, nz = self.n
        self.U, self.V, self.W = np.zeros((nx + 1, ny, nz), np.float32), np.zeros((nx, ny + 1, nz), np.float32), np.zeros((nx, ny, nz + 1), np.float32)
        for f, o_, w in ((self.U, self.OU, wind[0]), (self.V, self.OV, wind[1]), (self.W, self.OW, wind[2])):
            f[o_] = w
        aussen = self.luft == 1
        if tempo and (~aussen).any():                      # im Gehäuse beginnt die Luft in Ruhe
            for e, f in enumerate((self.U, self.V, self.W)):
                g = np.zeros(self.n, bool) | (self.luft > 1)
                sl = [slice(None)] * 3
                sl[e] = slice(0, self.n[e])
                f[tuple(sl)][g] = 0
                sl[e] = slice(1, self.n[e] + 1)
                f[tuple(sl)][g] = 0
        self.T = None
        self.gelaufen = 0.0

    def _oeffnungen(self, tempo):
        nx, ny, nz = self.n
        l, w = self.luft > 0, self.wand                                             # noqa: E741
        self.OU, self.OV, self.OW = np.zeros((nx + 1, ny, nz), bool), np.zeros((nx, ny + 1, nz), bool), np.zeros((nx, ny, nz + 1), bool)
        self.OU[1:-1] = l[:-1] & l[1:] & (w[1, :-1] < 0)
        self.OV[:, 1:-1] = l[:, :-1] & l[:, 1:] & (w[3, :, :-1] < 0)
        self.OW[:, :, 1:-1] = l[:, :, :-1] & l[:, :, 1:] & (w[5, :, :, :-1] < 0)
        self.OU[0], self.OU[-1] = l[0], l[-1]
        self.OV[:, 0], self.OV[:, -1] = l[:, 0], l[:, -1]
        self.OW[:, :, 0], self.OW[:, :, -1] = l[:, :, 0], l[:, :, -1]
        self.FU, self.FV, self.FW = np.zeros_like(self.OU), np.zeros_like(self.OV), np.zeros_like(self.OW)
        for e, f, q in ((0, self.FU, self.OU), (1, self.FV, self.OV), (2, self.FW, self.OW)):
            f, q = np.moveaxis(f, e, 0), np.moveaxis(q, e, 0)
            if self.wind[e] > 0:
                f[0] = True
            elif self.wind[e] < 0:
                f[-1] = True
            if self.boden and self.auf[e]:                 # undurchlässiger Boden
                q[0 if self.auf[e] > 0 else -1] = False

    def _druckmatrix(self):
        nx, ny, nz = self.n
        l = self.luft > 0                                  # noqa: E741
        self.nr = np.full(self.n, -1, np.int32)
        n = int(l.sum())
        self.nr[l] = np.arange(n)
        a, b, d = [], [], np.zeros(n)
        for e, o, f in ((0, self.OU, self.FU), (1, self.OV, self.FV), (2, self.OW, self.FW)):
            o, f, nr = np.moveaxis(o, e, 0), np.moveaxis(f, e, 0), np.moveaxis(self.nr, e, 0)
            m = o[1:-1]
            p, q = nr[:-1][m], nr[1:][m]
            a.append(p)
            b.append(q)
            d += np.bincount(p, minlength=n) + np.bincount(q, minlength=n)
            for r, z in ((0, 0), (-1, -1)):
                m = o[r] & ~f[r]
                d += 2.0 * np.bincount(nr[z][m], minlength=n)
        a, b = np.concatenate(a), np.concatenate(b)
        i = np.arange(n, dtype=np.int32)
        allein = d == 0
        d[allein] = 1.0
        # abgeschlossene Räume: winziger Zusatz, damit der Druck eindeutig bleibt
        eps = np.where(self.luft[l] > 1, 1e-6, 0.0)
        g = np.ones(len(a))
        self.M = sp.csr_matrix((np.concatenate([d + eps, -g, -g]), (np.concatenate([i, a, b]), np.concatenate([i, b, a]))), shape=(n, n))
        self.M.sort_indices()
        self.vor = Mehrgitter(self.M, 0.0)
        self.p = np.zeros(n)

    def _projektion(self, tol=2e-3):
        b = np.empty(self.M.shape[0])
        _quelle(self.U, self.V, self.W, self.nr, b)
        self.p, self.it = loese(self.M, b, self.p, self.vor, tol, hoechstens=25)
        _druck_anwenden(self.U, self.V, self.W, self.OU, self.OV, self.OW, self.FU, self.FV, self.FW, self.nr, self.p)

    def rechne(self, tw, tu, dauer, start=None, abbruch=None, melde=None) -> Luftfeld:
        """dauer: Strömungszeit in s. tw: Temperatur je aktiver Zelle der Wärmerechnung. start: (nx,ny,nz) Anfangstemperatur der Gehäuseluft."""
        dx = self.dx
        tw = np.ascontiguousarray(tw, np.float32)
        if self.T is None:
            self.T = np.full(self.n, tu, np.float32)
            if start is not None:
                m = self.luft > 1
                self.T[m] = start[m]
            self.tu = tu
        else:
            self.T += np.float32(tu - self.tu)
            self.tu = tu
        warm = float(np.abs(tw - tu).max()) if len(tw) else 0.0
        k_luft, nu = stoffwerte(tu + 0.4 * warm)
        a, beta = nu / 0.71, 1 / (tu + 273.15 + 0.3 * warm)
        w0 = float(np.linalg.norm(self.wind))
        F = [np.zeros_like(x) for x in (self.U, self.V, self.W)]
        N, R, lo, hi = (np.zeros(self.n, np.float32) for _ in range(4))
        summe, zahl = None, 0
        t, takt = 0.0, 0
        wind = self.wind.astype(np.float32)
        while t < dauer:
            if abbruch and abbruch():
                from .waerme import Abbruch
                raise Abbruch
            vmax = max(float(np.abs(x).max()) for x in (self.U, self.V, self.W))
            erwartet = (G * beta * max(warm, 0.5) * 6 * dx) ** 0.5
            dt = min((2.6 if w0 > 0.3 else 1.4) * dx / max(vmax, 0.5 * erwartet, w0, 0.02), 0.05, dauer - t + 1e-6)
            if not np.isfinite(vmax) or vmax > 60:
                raise RuntimeError("Die Strömungsrechnung ist instabil geworden.")
            s = dt / dx
            _advektion_t(self.T, self.U, self.V, self.W, self.OU, self.OV, self.OW, self.luft, s, tu, N, lo, hi)
            h1, h2 = np.empty_like(lo), np.empty_like(hi)
            _advektion_t(N, self.U, self.V, self.W, self.OU, self.OV, self.OW, self.luft, -s, tu, R, h1, h2)
            _korrektur(self.T, N, R, lo, hi, h1)
            _waerme(h1, self.OU, self.OV, self.OW, self.luft, self.wand, self.abst, tw, a, dt, dx, tu, self.T)
            for f, n, o, l, w in zip((self.U, self.V, self.W), F, (self.OU, self.OV, self.OW), LAGE, wind):          # noqa: E741
                vor, zur, g1, g2, r1, r2 = (np.empty_like(f) for _ in range(6))
                _versetze(f, self.U, self.V, self.W, o, *l, s, w, vor, g1, g2)
                _versetze(vor, self.U, self.V, self.W, o, *l, -s, w, zur, r1, r2)
                _korrektur(f, vor, zur, g1, g2, n)
            _kraefte(*F, self.OU, self.OV, self.OW, self.T, self.luft, self.wand, self.auf, beta, tu, nu, dt, dx, self.U, self.V, self.W)
            for f, e, w in ((self.FU, 0, self.U), (self.FV, 1, self.V), (self.FW, 2, self.W)):
                if self.wind[e]:
                    w[f] = self.wind[e]
            self._projektion()
            t += dt
            takt += 1
            if t > 0.7 * dauer:                            # Mittel über das letzte Drittel
                if summe is None:
                    summe = [x.astype(np.float64) for x in (self.U, self.V, self.W, self.T)]
                else:
                    for q, x in zip(summe, (self.U, self.V, self.W, self.T)):
                        q += x
                zahl += 1
            if melde and takt % 10 == 0:
                melde(min(t / dauer, 1.0))
        self.gelaufen += t
        self.takte = takt
        U, V, W, T = ((q / zahl).astype(np.float32) for q in summe)
        v = np.stack([(U[:-1] + U[1:]) / 2, (V[:, :-1] + V[:, 1:]) / 2, (W[:, :, :-1] + W[:, :, 1:]) / 2])
        v[:, self.luft == 0] = 0
        aus, herein = np.zeros(128), np.zeros(128)
        _wandwaerme(T, self.luft, self.wand, self.abst, tw, k_luft, dx, aus, herein)
        f = Luftfeld(self.o.copy(), dx, v, T, self.luft, tu, float(aus[1]), vmax=float(np.linalg.norm(v, axis=0).max()))
        for r in np.unique(self.luft):
            if r > 1:
                ruhe = self._nur_leitung(int(r), tw, tu, k_luft)
                f.nusselt[int(r)] = float(np.clip(herein[r] / max(ruhe, 1e-9), 1.0, 40.0)) if ruhe > 1e-6 else 1.0
                f.lueftung[int(r)] = self._austausch(int(r), U, V, W)
        return f

    def _nur_leitung(self, r, tw, tu, k_luft):
        """Wärme, die derselbe Luftraum mit denselben Wänden ohne Luftbewegung überträgt."""
        m = self.luft == r
        nr = np.full(self.n, -1, np.int32)
        n = int(m.sum())
        nr[m] = np.arange(n)
        d, b, a_, b_ = np.zeros(n), np.zeros(n), [], []
        dx = self.dx
        for s in range(6):
            w = self.wand[s][m]
            g = np.where(w >= 0, dx / np.maximum(self.abst[s][m], 0.3 * dx), 0)
            d += g
            b += g * np.where(w >= 0, tw[np.maximum(w, 0)], 0)
        for e, o in ((0, self.OU), (1, self.OV), (2, self.OW)):
            o, q = np.moveaxis(o, e, 0)[1:-1], np.moveaxis(nr, e, 0)
            i, j = q[:-1], q[1:]
            f = o & (i >= 0) & (j >= 0)
            a_.append(i[f])
            b_.append(j[f])
            for x, y in ((i, j), (j, i)):                  # Öffnungen nach außen
                f = o & (x >= 0) & (y < 0)
                g = np.bincount(x[f], minlength=n)
                d += g
                b += g * tu
        a_, b_ = np.concatenate(a_), np.concatenate(b_)
        d += np.bincount(a_, minlength=n) + np.bincount(b_, minlength=n) + 1e-9
        i, g = np.arange(n), np.ones(len(a_))
        M = sp.csr_matrix((np.concatenate([d, -g, -g]), (np.concatenate([i, a_, b_]), np.concatenate([i, b_, a_]))), shape=(n, n))
        M.sort_indices()
        t = np.full(self.n, tu, np.float32)
        t[m] = loese(M, b, np.full(n, float(tw.mean())), Mehrgitter(M, 0.0), 1e-6)[0]
        aus, herein = np.zeros(128), np.zeros(128)
        _wandwaerme(t, np.where(m, self.luft, 0).astype(self.luft.dtype), self.wand, self.abst, tw, k_luft, dx, aus, herein)
        return herein[r]

    def _austausch(self, r, U, V, W) -> float:
        """Luftmenge, die durch Öffnungen in den Raum r strömt [m³/s]."""
        q = 0.0
        for e, o, f in ((0, self.OU, U), (1, self.OV, V), (2, self.OW, W)):
            o, f, l = np.moveaxis(o, e, 0)[1:-1], np.moveaxis(f, e, 0)[1:-1], np.moveaxis(self.luft, e, 0)      # noqa: E741
            m = o & (l[:-1] == 1) & (l[1:] == r)
            q += float(np.maximum(f[m], 0).sum())
            m = o & (l[:-1] == r) & (l[1:] == 1)
            q += float(np.maximum(-f[m], 0).sum())
        return q * self.dx**2

    def dauer_schaetzen(self, warm) -> float:
        """Strömungszeit, bis sich ein Zustand einstellt."""
        h = max(self.n) * self.dx
        v = max((G / 300 * max(warm, 1.0) * 0.5 * h) ** 0.5 * 0.5, float(np.linalg.norm(self.wind)) * 0.8)
        t = float(np.clip(3.2 * h / v, 0.4, 9.0))
        return max(t, 6.0 if self.u.ort != "luftstrom" else 2.5) if (self.luft > 1).any() else t
