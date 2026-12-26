"""Wärmerechnung: Leitung in Körpern und Gehäuseluft, Übergangswiderstände, Konvektion und Strahlung, stationär und über die Zeit.

Finite Volumen auf dem Gitter aus ``gitter``. Gelöst wird mit konjugierten Gradienten und algebraischem Mehrgitter (pyamg).
Alle Größen in SI-Einheiten, Temperaturen in °C.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
from numba import njit, prange

from . import werkstoffe as ws
from .gitter import RANG, Gitter, abdeckung, strahl
from .mehrgitter import Mehrgitter, loese
from .umgebung import AUFLAGEN, G, PR, SIGMA, Umgebung, h_frei, h_kanal, h_kanal_frei, h_platte, stoffwerte

RHO_LUFT, C_LUFT = 1.15, 1007.0
K_STIFT = 110.0                              # W/(m K), Messing und Bronze in Steckverbindern


class Abbruch(Exception):
    pass


# ------------------------------------------------------------------ Kopplungen
@njit(cache=True, nogil=True)
def _kopplungen(idx, teil, luft, kx, ky, rauf, runter, dx, dy, dz, kontakt, a, b, g, ist_luft):
    """Leitwerte zwischen Nachbarzellen [W/K]. ist_luft: 1, wenn Gehäuseluft beteiligt ist (deren Leitwert sich später ändert)."""
    nx, ny, nz = idx.shape
    n = 0
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                p = idx[i, j, k]
                if p < 0:
                    continue
                for r in range(3):
                    u, v, w = i + (r == 0), j + (r == 1), k + (r == 2)
                    if u >= nx or v >= ny or w >= nz:
                        continue
                    q = idx[u, v, w]
                    if q < 0:
                        continue
                    if r == 0:
                        f, wd = dy[j] * dz[k], dx[i] / (2 * kx[p]) + dx[u] / (2 * kx[q])
                    elif r == 1:
                        f, wd = dx[i] * dz[k], dy[j] / (2 * ky[p]) + dy[v] / (2 * ky[q])
                    else:
                        f, wd = dx[i] * dy[j], rauf[p] + runter[q]
                    if not luft[p] and not luft[q] and teil[p] != teil[q]:
                        wd += kontakt[teil[p], teil[q]]
                    a[n], b[n], g[n], ist_luft[n] = p, q, f / wd, luft[p] or luft[q]
                    n += 1
    return n


@njit(cache=True, nogil=True)
def _raender_zaehlen(idx, bereich):
    nx, ny, nz = idx.shape
    n = 0
    for i in range(1, nx - 1):
        for j in range(1, ny - 1):
            for k in range(1, nz - 1):
                if idx[i, j, k] >= 0:
                    n += (bereich[i - 1, j, k] == 1) + (bereich[i + 1, j, k] == 1) + (bereich[i, j - 1, k] == 1) + \
                         (bereich[i, j + 1, k] == 1) + (bereich[i, j, k - 1] == 1) + (bereich[i, j, k + 1] == 1)
    return n


@njit(cache=True, nogil=True)
def _raender(idx, bereich, ort, seite):
    nx, ny, nz = idx.shape
    n = 0
    for i in range(1, nx - 1):
        for j in range(1, ny - 1):
            for k in range(1, nz - 1):
                if idx[i, j, k] < 0:
                    continue
                for s in range(6):
                    u, v, w = i + (s == 1) - (s == 0), j + (s == 3) - (s == 2), k + (s == 5) - (s == 4)
                    if bereich[u, v, w] == 1:
                        ort[n, 0], ort[n, 1], ort[n, 2], seite[n] = i, j, k, s
                        n += 1


@njit(cache=True, parallel=True, nogil=True)
def _sicht(x, y, z, fest, ort, seite, r1, r2, frei, spalt):
    """Je Außenfläche: Anteil der Strahlung, der ins Freie geht, und Abstand zur Wand gegenüber (1e3 = keine)."""
    for n in prange(len(ort)):
        i, j, k = np.int64(ort[n, 0]), np.int64(ort[n, 1]), np.int64(ort[n, 2])
        s = seite[n]
        ax, vz = s // 2, 1.0 if s % 2 else -1.0
        u, v, w = i + (s == 1) - (s == 0), j + (s == 3) - (s == 2), k + (s == 5) - (s == 4)
        m0, m1, m2 = (x[u] + x[u + 1]) / 2, (y[v] + y[v + 1]) / 2, (z[w] + z[w + 1]) / 2
        if ax == 0:
            m0 = x[i + (s == 1)] + vz * 1e-9
        elif ax == 1:
            m1 = y[j + (s == 3)] + vz * 1e-9
        else:
            m2 = z[k + (s == 5)] + vz * 1e-9
        treffer = 0
        dreh = 6.283185307 * ((n * 0.61803398875) % 1.0)
        for q in range(len(r1)):                          # Richtungen nach dem Lambert-Gesetz verteilt
            wu, ph = np.sqrt(r1[q]), 6.283185307 * r2[q] + dreh
            e0, e1, e2 = wu * np.cos(ph), wu * np.sin(ph), np.sqrt(1 - r1[q]) * vz
            if ax == 0:
                d0, d1, d2 = e2, e0, e1
            elif ax == 1:
                d0, d1, d2 = e0, e2, e1
            else:
                d0, d1, d2 = e0, e1, e2
            _, ziel = strahl(x, y, z, fest, u, v, w, m0, m1, m2, d0, d1, d2)
            treffer += ziel < 0
        frei[n] = treffer / len(r1)
        weg, ziel = strahl(x, y, z, fest, u, v, w, m0, m1, m2, vz * (ax == 0), vz * (ax == 1), vz * (ax == 2))
        spalt[n] = weg if ziel >= 0 else 1e3


@njit(cache=True, parallel=True, nogil=True)
def _uebergang(tw, tu, lage, lang_frei, lang_wind, spalt, sicht, eps, v_quer, ort, faktor, tempo, medium, hc, hr):
    """Konvektion und Strahlung je Außenfläche [W/(m² K)]."""
    for n in prange(len(tw)):
        t = tw[n]
        if ort == 1:                                     # Luft ist beteiligt
            if spalt[n] < 0.025 and medium == 0:
                h = h_kanal_frei(t, tu, spalt[n], lang_frei[n])
                h = min(h, h_frei(t, tu, lang_frei[n], lage[n], 0))
                if lage[n] != 0:                         # waagrechter Spalt: Luft steht
                    h *= 0.5
            else:
                h = h_frei(t, tu, lang_frei[n], lage[n], medium)
            h *= faktor
            if tempo > 0:
                if spalt[n] < 0.025:
                    e = h_kanal(tempo * v_quer[n], spalt[n], lang_wind[n], (t + tu) / 2)
                else:
                    e = h_platte(tempo * v_quer[n], lang_wind[n], (t + tu) / 2)
                h = (h**3 + e**3) ** (1 / 3)
            hc[n] = h
        else:
            hc[n] = 0.0
        a, b = t + 273.15, tu + 273.15
        hr[n] = 0.0 if medium == 1 else eps[n] * sicht[n] * SIGMA * (a * a + b * b) * (a + b)


@dataclass
class Bilanz:
    konvektion: float = 0.0
    strahlung: float = 0.0
    auflage: float = 0.0
    lueftung: float = 0.0
    quellen: float = 0.0
    je_teil: np.ndarray = field(default_factory=lambda: np.zeros(0))       # abgegebene Leistung je Teil [W]


@dataclass
class Zustand:
    """Temperaturfeld zu einem Zeitpunkt."""
    t: np.ndarray                            # °C je aktiver Zelle
    zeit: float = 0.0
    umgebung: float = 25.0


class Waermenetz:
    """Baut aus Gitter, Teilen und Umgebung das Gleichungssystem auf."""

    def __init__(self, gitter: Gitter, teile, aufbau: ws.Platinenaufbau, umgebung: Umgebung, kontakte=None, eigene=None, genau_sicht=40):
        """kontakte: Übergangswiderstand je Teil (m² K/W) für Kühlkörper und Gehäuse. eigene: zusätzliche Werkstoffe."""
        self.g, self.teile, self.aufbau, self.u = gitter, teile, aufbau, umgebung
        self.stoffe = {**ws.ALLE, **(eigene or {})}
        self.h_faktor = 1.0                               # Abgleich mit dem Wärmebild
        self.nu_innen = {}                                # Verstärkung der Leitung in Gehäuseluft durch Luftbewegung
        self.lueftung = {}                                # Luftaustausch je Gehäuseraum [m³/s]
        self._ml = None
        self._zellen()
        self._kontakte(kontakte or {})
        self._leitung()
        self._raender_bauen(genau_sicht)

    # ---------------------------------------------------------------- Zellen und Stoffwerte
    def _zellen(self):
        g = self.g
        aktiv = g.bereich != 1
        self.idx = np.full(g.form, -1, np.int32)
        self.n = int(aktiv.sum())
        self.idx[aktiv] = np.arange(self.n)
        dx, dy, dz = g.breiten()
        self.zelle = np.stack(np.nonzero(aktiv), 1).astype(np.int32)
        i, j, k = self.zelle.T
        self.vol = dx[i] * dy[j] * dz[k]
        self.nummer = g.nummer[aktiv]
        self.raum = np.where(self.nummer < 0, g.bereich[aktiv], 0).astype(np.int8)
        self.luft = self.nummer < 0
        teil_von = np.array([q.teil for q in g.koerper], np.int32)
        self.teil = np.where(self.luft, -1, teil_von[np.maximum(self.nummer, 0)]).astype(np.int32)
        w = [self.stoffe[q.stoff] for q in g.koerper]
        kxy, kz, rc, eps = (np.array([f(m) for m in w]) for f in (lambda m: m.k, lambda m: m.quer, lambda m: m.rho * m.c, lambda m: m.eps))
        nn = np.maximum(self.nummer, 0)
        # Masse der Körper erhalten, auch wenn das Gitter ihr Volumen nicht genau trifft
        self.v_zellen = np.bincount(nn[~self.luft], self.vol[~self.luft], len(w))
        soll = np.array([q.volumen for q in g.koerper])
        korr = np.where(self.v_zellen > 0, soll / np.maximum(self.v_zellen, 1e-18), 1.0)
        self.cap = np.where(self.luft, RHO_LUFT * C_LUFT, rc[nn] * np.clip(korr[nn], 0.3, 3.0)) * self.vol
        self.kx = np.where(self.luft, 0.026, kxy[nn])
        self.ky = self.kx.copy()
        kzz = np.where(self.luft, 0.026, kz[nn])
        self.eps = np.where(self.luft, 0.0, eps[nn])
        self.rauf = dz[k] / (2 * kzz)
        self.runter = self.rauf.copy()
        self._platine(dx, dy, dz)

    def _platine(self, dx, dy, dz):
        """Kupferlagen, Isolierschicht und Durchkontaktierungen in die Platinenzellen einarbeiten, für jede Platine mit ihrem eigenen Aufbau."""
        self.bretter = [n for n, t in enumerate(self.teile) if t.art == "platine"]
        self.brett = self.bretter[0]
        self.platine_oben, self.platine_unten = np.zeros(self.n, bool), np.zeros(self.n, bool)
        self.kupfer_aus_datei = False
        for n in self.bretter:
            m = self.teil == n
            if not m.any():
                if n == self.brett:
                    raise ValueError("Die Platine liegt nicht im Rechengitter.")
                continue
            t, lagen = self.teile[n], np.unique(self.zelle[m, 2])
            if (t.normale is None or abs(t.normale[2]) > 0.99) and len(lagen) > 1:
                self._platine_liegend(n, m, dx, dy, dz)
            else:
                self._platine_geneigt(n, m, dz)

    def aufbau_von(self, n) -> ws.Platinenaufbau:
        return self.teile[n].aufbau or self.aufbau

    def _platine_geneigt(self, n, m, dz):
        """Senkrecht oder schräg stehende Platine: Kupfer und Träger als ein Stoff, der längs gut und quer schlecht leitet."""
        a, t = self.aufbau_von(n), self.teile[n]
        w = self.stoffe[a.traeger]
        g, metall = t.kasten, ws.METALLKERN.get(a.traeger, (0.0, 1.0))
        dicke = max(float(np.abs(t.normale) @ (g[1] - g[0])) if np.abs(t.normale).max() > 0.99 else float(2 * t.volumen.sum() / self._oberflaeche(n)), 0.1) * 1e-3
        cu = (a.kupfer_um * (a.deckung_oben + (a.deckung_unten if a.lagen >= 2 else 0)) + max(a.lagen - 2, 0) * a.kupfer_innen_um * a.deckung_innen) * 1e-6
        laengs = w.k + cu * ws.K_KUPFER / dicke
        quer = dicke / (dicke / (w.quer + (0 if metall[0] else a.via_leitwert)) + metall[0] / metall[1])
        q = t.normale**2
        kx, ky, kz = laengs * (1 - q) + quer * q
        self.kx[m], self.ky[m] = kx, ky
        self.rauf[m] = self.runter[m] = (dz[self.zelle[:, 2]] / (2 * kz))[m]
        self.cap[m] += (cu * ws.RHO_KUPFER * ws.C_KUPFER / dicke * self.vol)[m]

    def _oberflaeche(self, n) -> float:
        return sum(k.flaeche for k in self.g.koerper if k.teil == n) * 1e6 or 1.0

    def _platine_liegend(self, n, m, dx, dy, dz):
        g, a = self.g, self.aufbau_von(n)
        w = self.stoffe[a.traeger]
        i, j, k = self.zelle.T
        zu, zo = (q[2] * 1e-3 for q in self.teile[n].kasten)
        dicke = zo - zu
        # Die Kupferlagen stecken in der obersten und untersten Zellschicht der Platine. Linien einer zweiten Platine können sie dünner machen
        oben, unten = m & (k == k[m].max()), m & (k == k[m].min())
        kern = m & ~oben & ~unten
        i_dick, i_k = ws.METALLKERN.get(a.traeger, (0.0, 1.0))
        metall = i_dick > 0
        cu_o = a.kupfer_um * 1e-6 * a.deckung_oben
        cu_u = a.kupfer_um * 1e-6 * a.deckung_unten if a.lagen >= 2 else 0.0
        do, du = np.full(self.n, cu_o), np.full(self.n, cu_u)
        for t in self.teile:                               # Leiterbahnen aus der STEP-Datei ersetzen den Pauschalwert
            if t.art != "kupfer" or not t.aktiv or not len(t.dreiecke) or self.bretter[min(t.brett, len(self.bretter) - 1)] != n:
                continue
            d = t.dreiecke * 1e-3
            z0 = d[:, :, 2].min(1) - zo
            for ziel, wahl in ((do, z0 > -0.25 * dicke), (du, z0 < -0.75 * dicke)):
                if wahl.sum() < 4:
                    continue
                bild = abdeckung(d[wahl], g.x, g.y)
                if bild.sum() > 0:
                    ziel[:] = bild[i, j] * a.kupfer_um * 1e-6
                    self.kupfer_aus_datei = True
        dzz = dz[k]
        k_quer = np.full(self.n, w.quer + (0 if metall else a.via_leitwert))
        for t in self.teile:                               # Thermovias unter einzelnen Bauteilen
            if t.vias and t.art == "bauteil" and not metall and self.bretter[min(t.brett, len(self.bretter) - 1)] == n:
                (x0, y0, _), (x1, y1, _) = (q * 1e-3 for q in t.kasten)
                xm, ym, _ = g.mitten()
                f = (xm[i] >= x0) & (xm[i] <= x1) & (ym[j] >= y0) & (ym[j] <= y1)
                k_quer[f] += ws.K_KUPFER * np.pi * 0.3e-3 * 25e-6 * t.vias / max((x1 - x0) * (y1 - y0), 1e-9)
        for lage, cu in ((oben, do), (unten, du)):
            k_fl = (cu * ws.K_KUPFER + (0 if metall else np.maximum(dzz - cu, 0) * w.k)) / dzz
            self.kx[lage] = self.ky[lage] = np.maximum(k_fl, 1e-3)[lage]
        innen = max(a.lagen - 2, 0) * a.kupfer_innen_um * 1e-6 * a.deckung_innen
        kernhoehe = max(dicke - dz[k[m].max()] - dz[k[m].min()], 1e-6)
        k_kern = w.k * (dicke / kernhoehe if metall else 1.0) + innen * ws.K_KUPFER / kernhoehe
        self.kx[kern] = self.ky[kern] = k_kern
        # Außenlagen: Der Rechenpunkt liegt in der Kupferebene, also außen in der Zelle
        voll = dzz / k_quer + (i_dick / i_k if metall else 0)
        self.rauf[oben], self.runter[oben] = 2e-7, voll[oben]
        self.runter[unten], self.rauf[unten] = 2e-7, voll[unten]
        self.rauf[kern] = self.runter[kern] = (dzz / (2 * k_quer))[kern]
        rc_cu = ws.RHO_KUPFER * ws.C_KUPFER
        self.cap[oben] += (do * rc_cu / dzz * self.vol)[oben]
        self.cap[unten] += (du * rc_cu / dzz * self.vol)[unten]
        self.cap[kern] += innen * rc_cu / kernhoehe * self.vol[kern]
        self.platine_oben |= oben
        self.platine_unten |= unten

    def _kontakte(self, kontakte):
        n = len(self.teile)
        art = np.array([t.art for t in self.teile])
        kk, gh, rang = art == "kuehlkoerper", art == "gehaeuse", np.array([RANG.get(a, 0) for a in art])
        r = np.full((n, n), 1e-3)                                     # Zeile: das Teil, das den Übergang bestimmt
        bt = np.nonzero(rang == 3)[0]
        r[np.ix_(bt, rang == 0)] = np.array([ws.ANBINDUNG.get(self.teile[i].anbindung, 4e-4) for i in bt]).reshape(-1, 1)
        r[np.ix_(rang == 0, bt)] = r[np.ix_(bt, rang == 0)].T
        for i in np.nonzero(gh)[0]:
            r[i, :] = r[:, i] = kontakte.get(self.teile[i].nr, 1e-3)
        r[np.ix_(gh, gh)] = 1.5e-4
        eigen = {i: kontakte.get(self.teile[i].nr, 1.7e-5) for i in np.nonzero(kk)[0]}
        for i, w in eigen.items():
            r[i, :] = r[:, i] = w
        for i, w in eigen.items():
            for j, v in eigen.items():
                r[i, j] = (w + v) / 2
        np.fill_diagonal(r, 0.0)
        self.kontakt = (r + r.T) / 2

    def _leitung(self):
        g = self.g
        gross = 3 * self.n
        a, b, w, l = np.empty(gross, np.int32), np.empty(gross, np.int32), np.empty(gross), np.empty(gross, np.bool_)  # noqa: E741
        n = _kopplungen(self.idx, np.maximum(self.teil, 0), self.luft, self.kx, self.ky, self.rauf, self.runter, *g.breiten(), self.kontakt, a, b, w, l)
        self._nachbarn = n                                 # so viele Kopplungen verbinden Nachbarzellen, danach kommen die Steckverbinder
        va, vb, vg = self._verbindungen()
        self.ka, self.kb = np.concatenate([a[:n], va]).astype(np.int32), np.concatenate([b[:n], vb]).astype(np.int32)
        self.kg, self.kl = np.concatenate([w[:n], vg]), np.concatenate([l[:n], np.zeros(len(va), bool)])
        self._matrix = None

    def _verbindungen(self):
        """Wärmeweg von Platine zu Platine: über die Metallstifte der Steckverbinder und quer durch den Spalt zwischen gestapelten Platinen.

        Die Stifte sind dünner als eine Gitterzelle. Ihr Leitwert k·A/L kommt deshalb als direkte Kopplung zwischen den Platinen dazu.
        """
        aus = [], [], []
        self.stege = []                                    # (Platine, Platine, Leitwert W/K) zum Nachlesen und Prüfen
        if len(self.bretter) > 1:
            kasten = [t.kasten for t in self.teile]
            teile = [n for n, t in enumerate(self.teile) if t.art == "bauteil" and t.aktiv]
            nah = lambda p, q, w=0.35: bool((np.maximum(kasten[p][0], kasten[q][0]) - np.minimum(kasten[p][1], kasten[q][1]) < w).all())      # noqa: E731
            an = {b: [n for n in teile if nah(n, b)] for b in self.bretter}
            for x, p in enumerate(self.bretter):
                for q in self.bretter[x + 1:]:
                    wege = [(n,) for n in an[p] if n in an[q]]
                    schon = {n for w in wege for n in w}
                    wege += [(n, m) for n in an[p] for m in an[q] if n not in schon and m not in schon and nah(n, m)]      # Stift- und Buchsenleiste
                    summe = 0.0
                    for w in wege:
                        summe += self._steg(p, q, w, kasten, aus)
                    if wege:
                        self.stege.append((p, q, summe))
            self._spalt(aus)
        return tuple(np.concatenate(a) if a else np.zeros(0) for a in aus)

    def _spalt(self, aus):
        """Strahlung und Leitung durch die Luft zwischen zwei Flächen, die sich über einen Spalt bis 30 mm gegenüberliegen und zu verschiedenen Platinen gehören."""
        g, brett = self.g, np.array([t.brett if t.art in ("platine", "bauteil", "kupfer") else -1 for t in self.teile])
        fest = self.idx >= 0
        nz = g.form[2]
        weiter = np.where(fest, np.arange(nz), nz)
        weiter = np.minimum.accumulate(weiter[:, :, ::-1], 2)[:, :, ::-1]                   # nächste feste Zelle ab hier nach oben
        i, j, k = np.nonzero(fest[:, :, :-1] & ~fest[:, :, 1:] & (weiter[:, :, 1:] < nz))
        o = weiter[i, j, k + 1]
        a, b = self.idx[i, j, k], self.idx[i, j, o]
        weite = g.z[o] - g.z[k + 1]
        ba, bb = brett[np.maximum(self.teil[a], 0)], brett[np.maximum(self.teil[b], 0)]
        ok = ~self.luft[a] & ~self.luft[b] & (ba >= 0) & (bb >= 0) & (ba != bb) & (weite < 0.03) & (weite > 1e-5)
        a, b, i, j, weite = a[ok], b[ok], i[ok], j[ok], weite[ok]
        if not len(a) or self.u.ort == "wasser":
            return
        flaeche = (g.x[i + 1] - g.x[i]) * (g.y[j + 1] - g.y[j])
        blick = 1 / (1 + 2 * weite / max(float(flaeche.sum()) ** 0.5, 1e-3))                 # was nicht seitlich hinausgeht (parallele Platten)
        strahlung = 4 * SIGMA * 330.0**3 * blick / (1 / np.maximum(self.eps[a], 0.03) + 1 / np.maximum(self.eps[b], 0.03) - 1)
        luft = 0.0 if self.u.ort == "vakuum" or self.u.ort == "luftstrom" and self.u.tempo > 0.05 else 0.027 / np.maximum(weite, 2e-4)
        aus[0].append(a)
        aus[1].append(b)
        aus[2].append(flaeche * (strahlung + luft))

    def _steg(self, p, q, weg, kasten, aus) -> float:
        ka, kb = kasten[p], kasten[q]
        luecke = np.maximum(np.maximum(ka[0], kb[0]) - np.minimum(ka[1], kb[1]), 0)          # Abstand der Platinen je Achse [mm]
        lo, hi = np.min([kasten[n][0] for n in weg], 0), np.max([kasten[n][1] for n in weg], 0)
        metall, voll, ml, mh = 0.0, 0.0, np.full(3, np.inf), np.full(3, -np.inf)
        for n in weg:
            t = self.teile[n]
            voll += float(t.volumen.sum())
            stift = np.array([t.stoff(i).startswith("Anschlussbein") for i in range(len(t.volumen))])
            if stift.any():
                metall += float(t.volumen[stift].sum())
                d = t.dreiecke[stift[t.koerper]]
                ml, mh = np.minimum(ml, d.min((0, 1))), np.maximum(mh, d.max((0, 1)))
        quer = int(np.argmax(luecke)) if luecke.max() > 0.3 else int(np.argmin(hi - lo))      # Richtung von Platine zu Platine
        abstand = float(np.linalg.norm(luecke))
        if metall > 0.004 * voll:                          # Querschnitt aus dem Volumen der Stifte, Weg von Lötstelle zu Lötstelle
            lang = max(float((mh - ml)[quer]), abstand, 1.0)
            weglaenge = max((abstand + lang) / 2, 1.0)
        else:                                              # ohne gezeichnete Stifte: übliche Steckverbinder bestehen zu wenigen Prozent aus Metall
            metall = 0.02 * voll
            lang = weglaenge = max(float((hi - lo)[quer]), abstand, 1.0)
        leitwert = K_STIFT * metall * 1e-3 / (lang * weglaenge)       # k A / L, Volumen in mm³ und Längen in mm
        zellen = []
        for b in (p, q):
            c = np.flatnonzero(self.teil == b)
            m = np.stack([a[self.zelle[c, e]] for e, a in enumerate(self.g.mitten())], 1) * 1e3
            weit = np.maximum(np.maximum(lo - m, m - hi), 0).sum(1)
            zellen.append(c[weit <= weit.min() + 1.0])
        achse = int(np.argmax(hi - lo))
        zahl = min(48, *map(len, zellen))
        paar = []
        for c in zellen:                                   # entlang des Steckers gleichmäßig verteilen
            c = c[np.argsort(self.zelle[c, achse], kind="stable")]
            paar.append(c[(2 * np.arange(zahl) + 1) * len(c) // max(2 * zahl, 1)])
        aus[0].append(paar[0])
        aus[1].append(paar[1])
        aus[2].append(np.full(zahl, leitwert / max(zahl, 1)))
        return leitwert

    def _matrix_bauen(self):
        """Dünnbesetzte Matrix der Wärmeleitung; der Platz der Diagonale wird gemerkt, damit Übergänge schnell dazukommen."""
        g = self.kg
        if self.kl.any():                                  # Gehäuseluft: Leitwert mal Nusselt-Zahl, in Reihe mit der festen Wand bleibt klein
            nu = np.ones(128)
            for r, v in self.nu_innen.items():
                nu[r] = v
            fuell = self._innenstoff()
            ra, rb = self.raum[self.ka], self.raum[self.kb]
            q = np.where(self.kl, nu[np.maximum(ra, rb)] * fuell, 1.0)
            g = g * q
        d = np.bincount(self.ka, g, self.n) + np.bincount(self.kb, g, self.n)
        i = np.arange(self.n, dtype=np.int32)
        m = sp.csr_matrix((np.concatenate([d, -g, -g]), (np.concatenate([i, self.ka, self.kb]), np.concatenate([i, self.kb, self.ka]))), shape=(self.n, self.n))
        m.sort_indices()
        zeile = np.repeat(i, np.diff(m.indptr))
        self._diag = np.flatnonzero(m.indices == zeile)
        self._matrix = m
        self._leitdiag = m.data[self._diag].copy()

    def _innenstoff(self) -> float:
        """Leitfähigkeit des Innenraums im Verhältnis zu ruhender Luft (Verguss oder Vakuum)."""
        s = self.u.innenraum
        if s == "luft":
            return 1.0
        if s == "vakuum":
            return 1e-4
        return self.stoffe[s].k / 0.026

    # ---------------------------------------------------------------- Außenflächen
    def _raender_bauen(self, strahlen):
        g = self.g
        n = _raender_zaehlen(self.idx, g.bereich)
        ort, seite = np.empty((n, 3), np.int32), np.empty(n, np.int8)
        _raender(self.idx, g.bereich, ort, seite)
        i, j, k = ort.T
        dx, dy, dz = g.breiten()
        ax = seite // 2
        f = np.where(ax == 0, dy[j] * dz[k], np.where(ax == 1, dx[i] * dz[k], dx[i] * dy[j]))
        zelle = self.idx[i, j, k]
        halb = np.where(ax == 0, dx[i] / (2 * self.kx[zelle]), np.where(ax == 1, dy[j] / (2 * self.ky[zelle]),
                                                                        np.where(seite == 5, self.rauf[zelle], self.runter[zelle])))
        luft = self.luft[zelle]
        self.of_ort, self.of_seite = ort[luft], seite[luft]                                  # Öffnungen des Gehäuses
        self.of_zelle, self.of_flaeche = zelle[luft], f[luft]
        m = ~luft
        self.r_ort, self.r_seite, self.r_zelle, self.r_halb = ort[m], seite[m], zelle[m], halb[m]
        flaeche = f[m]
        num = self.nummer[self.r_zelle]
        # Treppenstufen an runden und schrägen Körpern haben zu viel Oberfläche, die wahre kommt aus dem Netz
        self.r_flaeche = flaeche * self._flaechenfaktor()[num]
        sr = np.random.default_rng(3)
        q = np.arange(strahlen)
        r1, r2 = (q + 0.5) / strahlen, (q * 0.61803398875 + sr.random() * 0) % 1.0
        self.r_sicht, self.r_spalt = np.empty(m.sum()), np.empty(m.sum())
        _sicht(g.x, g.y, g.z, g.bereich != 1, self.r_ort, self.r_seite, r1, r2, self.r_sicht, self.r_spalt)
        self.r_eps, self.r_teil = self.eps[self.r_zelle], self.teil[self.r_zelle]
        self._umgebung_anwenden()

    def _flaechenfaktor(self):
        g = self.g
        dx, dy, dz = g.breiten()
        n = len(g.koerper)
        ist = np.zeros(n)
        v = g.nummer
        for ax, f in ((0, dy[None, :, None] * dz[None, None, :]), (1, dx[:, None, None] * dz[None, None, :]), (2, dx[:, None, None] * dy[None, :, None])):
            a, b = np.take(v, range(v.shape[ax] - 1), ax), np.take(v, range(1, v.shape[ax]), ax)
            ff = np.broadcast_to(f, v.shape)
            ff = np.take(ff, range(v.shape[ax] - 1), ax)
            m = a != b
            for w in (a, b):
                q = m & (w >= 0)
                ist += np.bincount(w[q], ff[q], n)
        soll = np.array([k.flaeche for k in g.koerper])
        return np.clip(np.where(ist > 0, soll / np.maximum(ist, 1e-15), 1.0), 0.6, 1.25)

    def _umgebung_anwenden(self):
        """Längen, Lagen und Randarten aus der Einbaulage ableiten."""
        g, u = self.g, self.u
        ax, vz = self.r_seite // 2, np.where(self.r_seite % 2, 1.0, -1.0)
        normal = np.zeros((len(ax), 3))
        normal[np.arange(len(ax)), ax] = vz
        auf = u.auf
        self.r_lage = np.round(normal @ auf).astype(np.int8)
        wind = u.wind
        tempo = float(np.linalg.norm(wind))
        wr = wind / tempo if tempo > 0 else np.array([1.0, 0, 0])
        kasten = []
        for t in self.teile:
            a, b = t.kasten
            kasten.append((b - a) * 1e-3)
        lf, lw = np.empty(len(self.teile)), np.empty(len(self.teile))
        lh = np.empty((len(self.teile), 3))
        for n, t in enumerate(self.teile):
            q = kasten[self.bretter[min(t.brett, len(self.bretter) - 1)]] if t.art in ("bauteil", "platine", "kupfer") else kasten[n]
            q = np.maximum(q, 1e-3)
            lf[n] = max(float(q @ np.abs(auf)), 0.004)
            lw[n] = max(float(q @ np.abs(wr)), 0.004)
            for e in range(3):                                                   # waagrechte Flächen: Fläche durch Umfang
                r = np.delete(q, e)
                lh[n, e] = max(r[0] * r[1] / (2 * (r[0] + r[1])), 0.002)
        self.r_lang = np.where(self.r_lage == 0, lf[self.r_teil], lh[self.r_teil, ax])
        eng = self.r_spalt < 0.025
        # Rippenkanäle: Länge in Richtung der aufsteigenden Luft, bei liegendem Kühlkörper die halbe Rippenlänge
        lk = np.empty(len(self.teile))
        for n, q in enumerate(kasten):
            s = np.sort(np.maximum(q, 1e-3))
            lk[n] = lf[n] if abs(auf[2]) < 0.5 else max(s[1] / 2, 0.5 * float(q @ np.abs(auf)))
        self.r_lang = np.where(eng, lk[self.r_teil], self.r_lang)
        self.r_lw = lw[self.r_teil]
        self.r_quer = np.where(np.abs(normal @ wr) > 0.5, np.where(normal @ wr < 0, 1.0, 0.45), 1.0)       # Rückseite liegt im Windschatten
        # Dämmung: Um einen kleinen Quader leitet sie über Kanten und Ecken mehr als eine ebene Schicht (Formfaktor S = A/d + 0,54 L + 1,2 d)
        lo = np.array([a[1] for a in (g.x, g.y, g.z)])
        hi = np.array([a[-2] for a in (g.x, g.y, g.z)])
        a_, b_, c_ = np.maximum(hi - lo, 1e-3)
        d = max(u.daemm_dicke * 1e-3, 1e-4)
        fl = 2 * (a_ * b_ + b_ * c_ + a_ * c_)
        formfaktor = fl / d + 0.54 * 4 * (a_ + b_ + c_) + 1.2 * d
        a2, b2, c2 = a_ + 2 * d, b_ + 2 * d, c_ + 2 * d
        self.u_daemm = 1 / (fl / (u.daemm_k * formfaktor) + fl / (8.0 * 2 * (a2 * b2 + b2 * c2 + a2 * c2)))          # außen rund 8 W/(m² K) zur Luft
        # Auflage: unterste Flächen, die nach unten zeigen
        self.r_auflage = np.zeros(len(ax), bool)
        if u.auflage != "frei":
            hoehe = np.stack([a[self.r_ort[:, e] + (self.r_seite == 2 * e + 1)] for e, a in enumerate((g.x, g.y, g.z))], 1) @ auf
            unten = self.r_lage == -1
            if unten.any():
                self.r_auflage = unten & (hoehe < hoehe[unten].min() + 0.6e-3)

    def rand_leitwerte(self, tw, tu, trennen=False):
        """Leitwert je Außenfläche zur Umgebung [W/K], aus der Wandtemperatur tw."""
        u = self.u
        n = len(self.r_zelle)
        hc, hr = np.empty(n), np.empty(n)
        faktor = {"schrank": 0.65}.get(u.ort, 1.0) * self.h_faktor
        _uebergang(tw, tu, self.r_lage, self.r_lang, self.r_lw, self.r_spalt, self.r_sicht, self.r_eps, self.r_quer,
                   0 if u.ort in ("vakuum", "isoliert") else 1, faktor, float(np.linalg.norm(u.wind)), 1 if u.ort == "wasser" else 0, hc, hr)
        if u.ort == "isoliert":
            hc[:] = self.u_daemm
            hr[:] = 0
            hc[self.r_spalt < 0.025] *= 0.1
        elif u.ort == "wasser":
            hr[:] = 0
        ha = np.zeros(n)
        if self.r_auflage.any():
            hc[self.r_auflage] = hr[self.r_auflage] = 0
            ha[self.r_auflage] = AUFLAGEN[u.auflage][1]
        ges = hc + hr + ha
        g = self.r_flaeche / (1 / np.maximum(ges, 1e-9) + self.r_halb)
        if trennen:
            q = g / np.maximum(ges, 1e-9)
            return g, q * hc, q * hr, q * ha
        return g

    # ---------------------------------------------------------------- Gehäuseluft: Strahlung und Lüftung
    def raeume(self):
        return [int(r) for r in np.unique(self.raum) if r > 0]

    def _innenflaechen(self):
        """Wandflächen der Gehäuseräume: (Zelle der Wand, Raum, Fläche)."""
        if getattr(self, "_innen", None) is None:
            m = self.kl & (self.luft[self.ka] != self.luft[self.kb])
            a, b = self.ka[m], self.kb[m]
            wand, luft = np.where(self.luft[a], b, a), np.where(self.luft[a], a, b)
            d = np.abs(self.zelle[a] - self.zelle[b]).argmax(1)
            i, j, k = self.zelle[wand].T
            dx, dy, dz = self.g.breiten()
            f = np.where(d == 0, dy[j] * dz[k], np.where(d == 1, dx[i] * dz[k], dx[i] * dy[j]))
            self._innen = wand, self.raum[luft], f * self._flaechenfaktor()[self.nummer[wand]]
        return self._innen

    def _innenstrahlung(self, t):
        """Strahlungsaustausch im Gehäuse über eine gemeinsame Strahlungstemperatur je Raum: Liste (Zellen, Leitwerte)."""
        aus = []
        if self.u.innenraum not in ("luft", "vakuum"):
            return aus
        wand, raum, f = self._innenflaechen()
        for r in self.raeume():
            m = raum == r
            if not m.any():
                continue
            c = wand[m]
            tm = float(np.average(t[c], weights=f[m])) + 273.15
            tk = t[c] + 273.15
            g = np.bincount(c, f[m] * self.eps[c] * SIGMA * (tk**2 + tm**2) * (tk + tm), self.n)
            aus.append(g)
        return aus

    def nusselt_schaetzen(self, t):
        """Näherung für die Luftbewegung im Gehäuse aus Spaltweite und Temperaturunterschied, bis die Strömungsrechnung vorliegt."""
        aus = {}
        wand, raum, f = self._innenflaechen()
        for r in self.raeume():
            m = raum == r
            if self.u.innenraum != "luft" or not m.any():
                aus[r] = 1.0
                continue
            tw = t[wand[m]]
            o = np.argsort(tw)
            s = np.cumsum(f[m][o])
            dt = tw[o][np.searchsorted(s, 0.92 * s[-1])] - tw[o][np.searchsorted(s, 0.15 * s[-1])]
            spalt = 2 * self.vol[self.raum == r].sum() / s[-1]
            tm = float(tw.mean())
            _, nu = stoffwerte(tm)
            ra = G / (tm + 273.15) * max(dt, 0.1) * spalt**3 / nu**2 * PR
            aus[r] = float(np.clip(0.18 * ra**0.27, 1.0, 12.0))
        return aus

    def _lueftung_leitwerte(self, t, tu):
        """Luftaustausch durch Gehäuseöffnungen: (Zellen, Leitwerte zur Umgebung)."""
        if not len(self.of_zelle) or self.u.innenraum != "luft" or self.u.ort in ("vakuum",):
            return np.zeros(0, np.int64), np.zeros(0)
        r = self.raum[self.of_zelle]
        g = np.zeros(len(r))
        for q in np.unique(r):
            m = r == q
            a = self.of_flaeche[m].sum()
            if q in self.lueftung:
                v = self.lueftung[q]
            else:                                          # Kaminwirkung: halbe Öffnung herein, halbe hinaus
                ti = float(np.average(t[self.raum == q], weights=self.vol[self.raum == q]))
                hoch = float(np.ptp(self.g.z)) * 0.5
                v = 0.6 * a / 2 * np.sqrt(2 * G * hoch * max(ti - tu, 0.05) / (tu + 273.15)) * 0.5
                if self.u.ort == "luftstrom":
                    v = max(v, 0.25 * a / 2 * self.u.tempo)
            if self.u.ort == "isoliert":
                v = 0
            g[m] = (RHO_LUFT * C_LUFT * v + 0.026 / 0.01 * a) * self.of_flaeche[m] / a
        return self.of_zelle, g

    # ---------------------------------------------------------------- Lösen
    def quellvektor(self, leistungen) -> np.ndarray:
        """Leistungen je Teil [W] auf die Zellen verteilen."""
        b = np.zeros(self.n)
        for nr, p in enumerate(leistungen):
            if p:
                c, w = self.quellzellen(nr)
                b[c] += p * w
        return b

    def quellzellen(self, nr):
        """Zellen und Anteile, in denen die Leistung eines Teils entsteht. Fehlt das Teil im Gitter, heizt es die Platine darunter."""
        if not hasattr(self, "_quell"):
            self._quell = {}
        if nr in self._quell:
            return self._quell[nr]
        t = self.teile[nr]
        gr = t.volumen.max() if len(t.volumen) else 0
        haupt = [n for n, k in enumerate(self.g.koerper) if k.teil == nr and t.volumen[k.nr] >= 0.35 * gr]
        c = np.flatnonzero(np.isin(self.nummer, haupt)) if t.art != "platine" else np.flatnonzero((self.platine_oben | self.platine_unten) & (self.teil == nr))
        if not len(c):
            c = np.flatnonzero(self.teil == nr)
        if not len(c):
            (x0, y0, z0), (x1, y1, z1) = (q * 1e-3 for q in t.kasten)
            xm, ym, _ = self.g.mitten()
            b = self.bretter[min(t.brett, len(self.bretter) - 1)]
            c0, c1 = (q[2] * 1e-3 for q in self.teile[b].kasten)
            alle = np.flatnonzero((self.platine_oben if (z0 + z1) / 2 > (c0 + c1) / 2 else self.platine_unten) & (self.teil == b))
            alle = alle if len(alle) else np.flatnonzero(self.teil == b)
            alle = alle if len(alle) else np.flatnonzero(self.platine_oben)
            i, j, _ = self.zelle[alle].T
            d = np.maximum(np.abs(xm[i] - (x0 + x1) / 2) - (x1 - x0) / 2, 0) + np.maximum(np.abs(ym[j] - (y0 + y1) / 2) - (y1 - y0) / 2, 0)
            c = alle[d <= d.min() + 1e-9]
        w = self.vol[c] / self.vol[c].sum()
        self._quell[nr] = (c, w)
        return c, w

    def _loesen(self, diag, b, x0, tol=1e-7, raeume=()):
        """(Leitung + diag) x = b, dazu je Raum der Strahlungsaustausch als Matrix vom Rang eins."""
        m = self._matrix
        d = self._leitdiag + diag
        for g in raeume:
            d = d + g
        m.data[self._diag] = d
        neu = self._ml is None
        if neu:
            self._ml = Mehrgitter(m)
        x, it = loese(m, b, x0, self._ml, tol, raeume)
        self.schritte = it
        if neu:
            self._ml_gut = it
        elif it > 2 * self._ml_gut + 5:                    # Vorkonditionierer passt nicht mehr, beim nächsten Mal neu aufbauen
            self._ml = None
        return x

    def _rand_vektoren(self, t, tu):
        """Diagonale und rechte Seite der Außenflächen."""
        g = self.rand_leitwerte(t[self.r_zelle], tu)
        platte = self.u.auflage == "platte"
        ziel = np.where(self.r_auflage & platte, self.u.platten_temp, tu)
        d = np.bincount(self.r_zelle, g, self.n)
        b = np.bincount(self.r_zelle, g * ziel, self.n)
        c, gl = self._lueftung_leitwerte(t, tu)
        if len(c):
            d += np.bincount(c, gl, self.n)
            b += np.bincount(c, gl * tu, self.n)
        return d, b

    def stationaer(self, leistungen, tu, t0=None, abbruch=None, melde=None, toleranz=0.02) -> Zustand:
        """Endzustand bei gleichbleibender Leistung und Umgebung."""
        q = self.quellvektor(leistungen)
        t = t0.copy() if t0 is not None else np.full(self.n, tu + 12.0 * min(1, q.sum()))
        if self._matrix is None:
            self._matrix_bauen()
        nu_fest = bool(self.nu_innen) and not getattr(self, "_nu_geschaetzt", True)
        for it in range(25):
            if abbruch and abbruch():
                raise Abbruch
            if self.kl.any() and not nu_fest and it in (0, 2, 5):
                self.nu_innen = self.nusselt_schaetzen(t)
                self._nu_geschaetzt = True
                self._matrix_bauen()
                self._ml = None
            d, b = self._rand_vektoren(t, tu)
            neu = self._loesen(d, q + b, t, raeume=self._innenstrahlung(t))
            fehler = float(np.abs(neu - t).max())
            t = neu if it < 2 else 0.25 * t + 0.75 * neu
            if melde:
                melde(it, fehler)
            if fehler < toleranz and it > 2:
                break
        return Zustand(t, 0.0, tu)

    def verlauf(self, leistung, umgebung, dauer, bilder=90, start=None, abbruch=None, melde=None):
        """Erwärmung über die Zeit. leistung(t) -> Leistungen je Teil, umgebung(t) -> °C. Liefert nacheinander ``Zustand``.

        Zeitverfahren SDIRK2 (zweite Ordnung, beliebig steif), Übergänge aus der vorgerechneten Temperatur.
        """
        if self._matrix is None:
            self._matrix_bauen()
        gam = 1 - 1 / np.sqrt(2)
        t = np.full(self.n, float(umgebung(0.0))) if start is None else start.copy()
        yield Zustand(t.copy(), 0.0, float(umgebung(0.0)))
        zeiten = np.linspace(0, dauer, bilder + 1)
        zeiten = np.unique(np.concatenate([zeiten, zeiten[1] * np.array([0.1, 0.3, 0.6])]))          # am Anfang ändert sich am meisten
        knicke = np.asarray(getattr(self, "knicke", np.zeros(0)))
        alt = np.zeros(self.n)
        takt_nu = max(1, bilder // 12)
        nu_fest = bool(self.nu_innen) and not getattr(self, "_nu_geschaetzt", True)
        self._ml = None
        for nr in range(1, len(zeiten)):
            a, b = zeiten[nr - 1], zeiten[nr]
            stellen = [a, b]
            if nr == 1:
                stellen = [a, *(a + (b - a) * np.array([0.2, 0.5])), b]
            for k in knicke[(knicke > a + 1e-6) & (knicke < b - 1e-6)]:
                stellen += [k, min(k + 0.1 * (b - a), b)]
            if ((knicke > a - 1e-6) & (knicke <= a + 1e-6)).any() and nr > 1:
                stellen += [a + 0.12 * (b - a), a + 0.4 * (b - a)]
            stellen = np.unique(np.round(stellen, 9))
            if self.kl.any() and not nu_fest and (nr == 2 or nr % takt_nu == 0):
                self.nu_innen = self.nusselt_schaetzen(t)
                self._nu_geschaetzt = True
                self._matrix_bauen()
                self._ml = None
            for u, v in zip(stellen[:-1], stellen[1:]):
                if v - u < 1e-9:
                    continue
                if abbruch and abbruch():
                    raise Abbruch
                h = v - u
                c = self.cap / (gam * h)
                t1, t2 = u + gam * h, v
                tu1, tu2 = float(umgebung(t1)), float(umgebung(t2 - 1e-7 * h))
                schaetz = t + alt * gam * h
                raeume = self._innenstrahlung(schaetz)
                d, bb = self._rand_vektoren(schaetz, tu1)
                k1 = self._loesen(d + c, self.quellvektor(leistung(t1)) + bb + c * t, schaetz, 1e-6, raeume)
                f1 = (k1 - t) / (gam * h)
                y = t + (1 - gam) * h * f1
                schaetz = t + f1 * h
                d, bb = self._rand_vektoren(schaetz, tu2)
                neu = self._loesen(d + c, self.quellvektor(leistung(t2 - 1e-7 * h)) + bb + c * y, schaetz, 1e-6, raeume)
                alt = (neu - t) / h
                t = neu
            if melde:
                melde(nr, len(zeiten) - 1)
            yield Zustand(t.copy(), float(b), float(umgebung(b)))

    # ---------------------------------------------------------------- Auswertung
    def wandtemperatur(self, t, tu):
        """Oberflächentemperatur je Außenfläche (zwischen Zellmitte und Luft)."""
        g = self.rand_leitwerte(t[self.r_zelle], tu)
        return t[self.r_zelle] - g * (t[self.r_zelle] - tu) * self.r_halb / np.maximum(self.r_flaeche, 1e-15)

    def bilanz(self, z: Zustand, leistungen) -> Bilanz:
        t, tu = z.t, z.umgebung
        _, gc, gr, ga = self.rand_leitwerte(t[self.r_zelle], tu, True)
        d = t[self.r_zelle] - tu
        ziel = self.u.platten_temp if self.u.auflage == "platte" else tu
        q = gc * d + gr * d + ga * (t[self.r_zelle] - ziel)
        c, gl = self._lueftung_leitwerte(t, tu)
        return Bilanz(float((gc * d).sum()), float((gr * d).sum()), float((ga * (t[self.r_zelle] - ziel)).sum()),
                      float((gl * (t[c] - tu)).sum()) if len(c) else 0.0, float(np.sum(leistungen)), np.bincount(self.r_teil, q, len(self.teile)))

    def fluss(self, t) -> np.ndarray:
        """Wärmestromdichte je Zelle [W/m²] als Vektor (n, 3)."""
        n = self._nachbarn
        return _fluss(self.n, self.ka[:n], self.kb[:n], self._wirksame_leitwerte()[:n], self.zelle, *self.g.breiten(), t)

    def _wirksame_leitwerte(self):
        g = self.kg
        if self.kl.any():
            nu = np.ones(128)
            for r, v in self.nu_innen.items():
                nu[r] = v
            g = np.where(self.kl, g * nu[np.maximum(self.raum[self.ka], self.raum[self.kb])] * self._innenstoff(), g)
        return g


@njit(cache=True, nogil=True)
def _fluss(n, a, b, g, zelle, dx, dy, dz, t):
    q = np.zeros((n, 3))
    for m in range(len(a)):
        p, r = a[m], b[m]
        w = g[m] * (t[p] - t[r])
        i, j, k = zelle[p, 0], zelle[p, 1], zelle[p, 2]
        if zelle[r, 0] != i:
            e, f = 0, dy[j] * dz[k]
        elif zelle[r, 1] != j:
            e, f = 1, dx[i] * dz[k]
        else:
            e, f = 2, dx[i] * dy[j]
        q[p, e] += w / f / 2
        q[r, e] += w / f / 2
    return q
