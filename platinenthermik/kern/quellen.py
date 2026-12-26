"""Verlustleistungen aus dem Wärmebild berechnen (inverse Rechnung).

Zu jeder möglichen Wärmequelle liefert die Wärmerechnung die Erwärmung bei 1 W. Gesucht sind die Leistungen, deren Überlagerung dem
Wärmebild am nächsten kommt, jede mindestens null (NNLS). Weil Konvektion und Strahlung von der Temperatur abhängen, wird dreimal gerechnet.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import werkstoffe as ws
from .ausrichten import Ausrichtung, paare_nach_namen
from .modell import Teil, _metallisch, brett_unter, sitzt_auf, teil_dahinter, teil_unter


@dataclass
class Punktvergleich:
    name: str
    teil: str
    ort: np.ndarray                          # mm auf der Platine
    gemessen: float
    gerechnet: float


@dataclass
class Abgleich:
    leistungen: dict = field(default_factory=dict)         # Teil.nr -> W
    punkte: list = field(default_factory=list)
    streuung: float = 0.0                    # K, mittlere Abweichung über das ganze Bild
    h_faktor: float = 1.0
    summe: float = 0.0
    feld: np.ndarray | None = None
    neue: list = field(default_factory=list)


def ersatzquelle(name, x, y, seite, brett, breite=4.0) -> Teil:
    """Kleiner Heizkörper für einen warmen Messpunkt auf der Platine ``brett``, an dem die STEP-Datei kein Bauteil enthält."""
    h = 0.8
    u, o = (q[2] for q in brett.kasten)
    z0, z1 = (o, o + h) if seite > 0 else (u - h, u)
    b = breite / 2
    e = np.array([[x + sx * b, y + sy * b, q] for q in (z0, z1) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
    f = [(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7), (0, 1, 5), (0, 5, 4), (1, 2, 6), (1, 6, 5), (2, 3, 7), (2, 7, 6), (3, 0, 4), (3, 4, 7)]
    t = Teil(name, "Ersatz aus dem Wärmebild", "bauteil", e[np.array(f)], np.zeros(12, int), np.array([breite**2 * h]), np.array([[0.55, 0.32, 0.20]]))
    t.werkstoff, t.anbindung, t.grenze, t.brett = "IC-Gehäuse (Epoxid)", "Lötfläche (sehr gut)", 125.0, brett.brett
    return t


def fehlende_quellen(bild, lage: Ausrichtung, teile, tu) -> list:
    """Ersatzquellen für warme Messpunkte auf blanker Platine."""
    aus = []
    bretter = [t for t in teile if t.art == "platine"]
    spanne = max(bild.spanne()[1] - tu, 1.0)
    benannt = {id(m) for m, _ in paare_nach_namen(bild.marken, teile)}
    for m in bild.marken:
        if id(m) in benannt:
            continue
        p = lage.auf_platine([bild.ort(m)])[0]
        brett = brett_unter(bretter, *p, lage.seite)
        if brett is None or teil_unter(teile, *p, lage.seite) is not None or teil_dahinter(teile, *p, lage.seite) is not None:
            continue
        r = 9.0                                             # nur wenn der Punkt wärmer ist als seine Umgebung
        ring = lage.temperatur(bild, p + r * np.stack([np.cos(np.linspace(0, 6.28, 16)), np.sin(np.linspace(0, 6.28, 16))], 1))
        if bild.wert(m) - np.nanmedian(ring) > max(0.06 * spanne, 1.0):
            aus.append(ersatzquelle(m.name, *p, lage.seite, brett))
    return aus


def _oberste_zelle(netz, x, y, seite):
    """Zelle, die man an der Stelle (m) von der gewählten Seite sieht."""
    g = netz.g
    i = np.clip(np.searchsorted(g.x, x, side="right") - 1, 0, g.form[0] - 1)
    j = np.clip(np.searchsorted(g.y, y, side="right") - 1, 0, g.form[1] - 1)
    s = netz.idx[i, j]                                      # (n, nz)
    ok = s >= 0
    ok &= ~netz.luft[np.maximum(s, 0)]
    k = s.shape[1] - 1 - np.argmax(ok[:, ::-1], 1) if seite > 0 else np.argmax(ok, 1)
    aus = s[np.arange(len(k)), k]
    return np.where(ok.any(1), aus, -1)


def _darunter(teile, kk) -> list:
    """Bauteile, auf denen ein Kühlkörper aufliegt. Kleinteile, die ihn nur am Rand berühren, zählen nicht."""
    a, b = kk.kasten
    aus = []
    for i, t in enumerate(teile):
        if t.art != "bauteil" or not t.aktiv:
            continue
        c, d = t.kasten
        ueber = np.minimum(b, d) - np.maximum(a, c)
        if (ueber[:2] > 0).all() and ueber[2] > -0.6:
            aus.append((float(ueber[0] * ueber[1]), i))
    gross = max((f for f, _ in aus), default=0.0)
    return [i for f, i in aus if f > 0.15 * gross]


def ermitteln(netz, bild, lage: Ausrichtung, tu, gesamt=None, fest=None, abbruch=None, melde=None) -> Abgleich:
    """netz: Wärmenetz im Zustand der Aufnahme. gesamt: bekannte Gesamtleistung [W] oder None. fest: bekannte Leistungen {Teil.nr: W}."""
    from scipy.optimize import nnls
    from .waerme import Abbruch
    teile, seite = netz.teile, lage.seite
    melde = melde or (lambda *_: None)
    # ---------------------------------------------------------- Messwerte
    ew = lage.welt
    a, b = ew.min(0), ew.max(0)
    nx = int(np.clip(26 * (b - a)[0] / (b - a).max(), 8, 26))
    ny = int(np.clip(26 * (b - a)[1] / (b - a).max(), 8, 26))
    gx, gy = np.meshgrid(a[0] + (np.arange(nx) + 0.5) / nx * (b - a)[0], a[1] + (np.arange(ny) + 0.5) / ny * (b - a)[1])
    frei = np.stack([gx.ravel(), gy.ravel()], 1)
    zeilen, ziel, gew = [], [], []                          # je Messung: (Zellen), Temperatur, Gewicht
    kaesten = [(n, *t.kasten) for n, t in enumerate(teile) if t.art == "bauteil" and t.aktiv]
    nah = np.zeros(len(frei), bool)
    bretter = [teile[n] for n in netz.bretter]
    for c, d in [(c, d) for n, c, d in kaesten if sitzt_auf(teile[n], bretter, seite)] + [t.kasten for t in teile if t.art == "kuehlkoerper" and t.aktiv]:
        nah |= ((frei > c[:2] - 0.8) & (frei < d[:2] + 0.8)).all(1)
    t_frei = lage.temperatur(bild, frei)
    z_frei = _oberste_zelle(netz, frei[:, 0] * 1e-3, frei[:, 1] * 1e-3, seite)
    z_frei[~np.isin(netz.teil[np.maximum(z_frei, 0)], netz.bretter)] = -1          # nur, was man wirklich als blanke Platine sieht
    for p in np.flatnonzero(~nah & np.isfinite(t_frei) & (z_frei >= 0)):
        zeilen.append(np.array([z_frei[p]]))
        ziel.append(t_frei[p])
        gew.append(1.0)
    zahl_frei = max(len(zeilen), 1)
    spanne = max(bild.spanne()[1] - tu, 1.0)
    benannt = paare_nach_namen(bild.marken, teile)
    mit_marke = {t.nr for _, t in benannt}
    quellen = []
    for n, c, d in kaesten:
        t = teile[n]
        if not sitzt_auf(t, bretter, seite):               # Bauteil auf der abgewandten Seite: Auf der Platine zeichnet es sich als warmer Fleck ab
            qx, qy = np.meshgrid(np.linspace(c[0], d[0], 5), np.linspace(c[1], d[1], 5))
            q = np.stack([qx.ravel(), qy.ravel()], 1)
            zb = _oberste_zelle(netz, q[:, 0] * 1e-3, q[:, 1] * 1e-3, seite)
            if (netz.teil[np.maximum(zb, 0)][zb >= 0] == netz.bretter[min(t.brett, len(bretter) - 1)]).sum() > 12:
                w = np.linspace(0, 2 * np.pi, 25)[:-1]
                um = lage.temperatur(bild, (c + d)[:2] / 2 + np.stack([np.cos(w), np.sin(w)], 1) * ((d - c)[:2] / 2 + 5))
                tb = lage.temperatur(bild, q)
                if np.isfinite(tb).sum() > 12 and np.isfinite(um).sum() > 8 and np.nanmean(tb) - np.nanmedian(um) > max(0.05 * spanne, 0.7) or t.nr in mit_marke:
                    quellen.append(n)
            continue
        r = np.minimum(0.18 * (d - c)[:2], 1.0)
        qx, qy = np.meshgrid(np.linspace(c[0] + r[0], d[0] - r[0], 7), np.linspace(c[1] + r[1], d[1] - r[1], 7))
        q = np.stack([qx.ravel(), qy.ravel()], 1)
        tb, zb = lage.temperatur(bild, q), _oberste_zelle(netz, q[:, 0] * 1e-3, q[:, 1] * 1e-3, seite)
        ok = np.isfinite(tb) & (zb >= 0)
        ok[ok] &= netz.teil[zb[ok]] == n
        glaenzt = t.werkstoff in ("Elektrolytkondensator", "Quarz / Metallgehäuse") or _metallisch(t.farben[int(np.argmax(t.volumen))])
        if ok.sum() < 3 or glaenzt and t.nr not in mit_marke:  # blankes Metall spiegelt, seine Bildtemperatur stimmt nicht
            continue
        zeilen.append(zb[ok])
        ziel.append(float(np.mean(tb[ok])))
        gew.append((zahl_frei * 0.15) ** 0.5 if t.volumen.sum() > 8 else (zahl_frei * 0.04) ** 0.5)
        ring = np.stack([np.r_[np.linspace(c[0], d[0], 8), np.linspace(c[0], d[0], 8), np.full(8, c[0] - 2.5), np.full(8, d[0] + 2.5)],
                         np.r_[np.full(8, c[1] - 2.5), np.full(8, d[1] + 2.5), np.linspace(c[1], d[1], 8), np.linspace(c[1], d[1], 8)]], 1)
        um = lage.temperatur(bild, ring)
        um = um[np.isfinite(um)]
        waermer = len(um) > 3 and float(np.percentile(tb[ok], 80)) - float(np.median(um)) > max(0.035 * spanne, 0.7)
        if waermer or t.nr in mit_marke or (fest and t.nr in fest):
            quellen.append(n)
    # Kühlkörper verdecken ihre Wärmequelle: Ihre Temperatur zählt als Messwert, geheizt wird in den Bauteilen darunter
    for n, t in enumerate(teile):
        if t.art != "kuehlkoerper" or not t.aktiv:
            continue
        c, d = t.kasten
        qx, qy = np.meshgrid(np.linspace(c[0], d[0], 11)[1:-1], np.linspace(c[1], d[1], 11)[1:-1])
        q = np.stack([qx.ravel(), qy.ravel()], 1)
        tb, zb = lage.temperatur(bild, q), _oberste_zelle(netz, q[:, 0] * 1e-3, q[:, 1] * 1e-3, seite)
        ok = np.isfinite(tb) & (zb >= 0)
        ok[ok] &= netz.teil[zb[ok]] == n
        if ok.sum() < 4:
            continue
        w = ws.ALLE.get(t.werkstoff)
        if w is None or w.eps > 0.5 or t.nr in mit_marke:        # blankes Metall spiegelt
            zeilen.append(zb[ok])
            ziel.append(float(np.mean(tb[ok])))
            gew.append((zahl_frei * 0.25) ** 0.5)
        quellen.extend(i for i in _darunter(teile, t) if i not in quellen)
    marken = []
    for m in bild.marken:
        p = lage.auf_platine([bild.ort(m)])[0]
        z = _oberste_zelle(netz, p[:1] * 1e-3, p[1:] * 1e-3, seite)[0]
        w = bild.wert(m)
        if z < 0 or not np.isfinite(w):
            continue
        n = int(netz.teil[z])
        zellen = np.array([z])
        passt = next((t for q, t in benannt if q is m), None)
        if passt is not None and teile[n] is not passt:        # Punkt sitzt knapp neben seinem Bauteil
            n = next(i for i, t in enumerate(teile) if t is passt)
            c, d = passt.kasten
            zz = _oberste_zelle(netz, np.array([(c[0] + d[0]) / 2e3]), np.array([(c[1] + d[1]) / 2e3]), seite)
            zellen = zz if zz[0] >= 0 else zellen
        marken.append((m, n, p, w, zellen))
        zeilen.append(zellen)
        ziel.append(w)
        gew.append((zahl_frei * 0.25) ** 0.5)
        if teile[n].art == "bauteil" and n not in quellen:
            quellen.append(n)
    if not quellen:
        raise ValueError("Im Wärmebild wurde keine Wärmequelle gefunden. Bitte Messpunkte auf die warmen Bauteile setzen und die Ausrichtung prüfen.")
    gesehen = set(netz.teil[z_frei[z_frei >= 0]].tolist())
    quellen += [n for n in netz.bretter if n == netz.brett or n in gesehen]          # Verluste in den Leiterbahnen
    ziel, gew = np.array(ziel), np.array(gew)
    fest = {next(i for i, t in enumerate(teile) if t.nr == k): v for k, v in (fest or {}).items() if any(t.nr == k for t in teile)}
    suche = [q for q in quellen if q not in fest]

    # ---------------------------------------------------------- Rechnung
    def lesen(t):
        return np.array([t[z].mean() for z in zeilen])
    antwort = {}
    if netz._matrix is None:
        netz._matrix_bauen()
    grund = tu
    feld = np.full(netz.n, tu + 0.45 * spanne)
    netz.h_faktor = 1.0

    def runde(feld, schritt):
        g = netz.rand_leitwerte(feld[netz.r_zelle], tu)
        d = np.bincount(netz.r_zelle, g, netz.n)
        cc, gl = netz._lueftung_leitwerte(feld, tu)
        if len(cc):
            d = d + np.bincount(cc, gl, netz.n)
        raeume = netz._innenstrahlung(feld)
        netz._ml = None
        for nr, q in enumerate([*suche, *fest]):
            if abbruch and abbruch():
                raise Abbruch
            v = np.zeros(netz.n)
            c, w = netz.quellzellen(q)
            v[c] = w
            antwort[q] = netz._loesen(d, v, antwort.get(q, np.zeros(netz.n)), 1e-6, raeume)
            melde((schritt + (nr + 1) / len(quellen)))
        rest = ziel - grund - sum((p * lesen(antwort[q]) for q, p in fest.items()), np.zeros(len(ziel)))
        if netz.u.auflage == "platte":
            rest = rest                                       # Platte und Umgebung werden bei der Aufnahme gleich angenommen
        A = np.stack([lesen(antwort[q]) for q in suche], 1)
        # leichte Dämpfung, stärker für die Platine als Ganzes: die Wärme soll den Bauteilen zugeordnet werden, wo das Bild es hergibt
        skala = np.linalg.norm(A * gew[:, None], axis=0)
        daempf = np.diag(skala * np.where(np.isin(suche, netz.bretter), 0.10, 0.012))
        p = nnls(np.vstack([A * gew[:, None], daempf]), np.concatenate([rest * gew, np.zeros(len(suche))]))[0]
        neu = np.full(netz.n, float(grund))
        for q, x in zip(suche, p):
            neu += x * antwort[q]
        for q, x in fest.items():
            neu += x * antwort[q]
        return p, neu
    schritt = 0
    for _ in range(3):
        p, feld = runde(feld, schritt)
        schritt += 1
    if gesamt:                                                # bekannte Gesamtleistung: Wärmeübergang so anpassen, dass die Summe stimmt
        fs, ps = [1.0], [p.sum() + sum(fest.values())]
        for _ in range(4):
            if abs(ps[-1] / gesamt - 1) < 0.01 or ps[-1] <= 0:
                break
            if len(fs) < 2 or abs(ps[-1] - ps[-2]) < 1e-9:
                f = fs[-1] * (gesamt / ps[-1]) ** 1.5
            else:
                f = fs[-1] * (gesamt / ps[-1]) ** float(np.clip(np.log(fs[-1] / fs[-2]) / np.log(ps[-1] / ps[-2]), 0.5, 5))
            netz.h_faktor = float(np.clip(f, 0.3, 3.0))
            for _ in range(2):
                p, feld = runde(feld, schritt)
                schritt += 1
            fs.append(netz.h_faktor)
            ps.append(p.sum() + sum(fest.values()))
    aus = Abgleich(h_faktor=netz.h_faktor, feld=feld)
    for q, x in [*zip(suche, p), *fest.items()]:
        aus.leistungen[teile[q].nr] = float(x) if x > 1e-4 else 0.0
    aus.summe = float(sum(aus.leistungen.values()))
    e = lesen(feld) - ziel
    aus.streuung = float(np.sqrt(np.average(e**2, weights=gew**2)))
    for m, n, ort, w, z in marken:
        aus.punkte.append(Punktvergleich(m.name, teile[n].name, ort, w, float(feld[z].mean())))
    return aus
