"""Wärmebild und Platine zur Deckung bringen.

Die Lage steckt in vier Bildpunkten: dorthin fallen die Ecken der Platine (Reihenfolge: links unten, rechts unten, rechts oben, links oben,
von der Bestückungsseite gesehen). Alle Verfahren setzen nur diese vier Punkte, von Hand lassen sie sich danach verschieben.
"""
from __future__ import annotations

import re

import numpy as np


def homographie(von, nach, gewichte=None) -> np.ndarray:
    """Projektive Abbildung (3, 3) aus mindestens vier Punktpaaren."""
    von, nach = np.asarray(von, float), np.asarray(nach, float)
    mv, mn = von.mean(0), nach.mean(0)
    sv, sn = max(np.abs(von - mv).max(), 1e-9), max(np.abs(nach - mn).max(), 1e-9)
    a = []
    w = np.ones(len(von)) if gewichte is None else gewichte
    for (x, y), (u, v), g in zip((von - mv) / sv, (nach - mn) / sn, w):
        a.append(np.array([x, y, 1, 0, 0, 0, -u * x, -u * y, -u]) * g)
        a.append(np.array([0, 0, 0, x, y, 1, -v * x, -v * y, -v]) * g)
    h = np.linalg.svd(np.array(a))[2][-1].reshape(3, 3)
    tv, tn = np.array([[1 / sv, 0, -mv[0] / sv], [0, 1 / sv, -mv[1] / sv], [0, 0, 1]]), np.array([[sn, 0, mn[0]], [0, sn, mn[1]], [0, 0, 1]])
    h = tn @ h @ tv
    return h / h[2, 2]


def abbilden(h, p) -> np.ndarray:
    p = np.atleast_2d(np.asarray(p, float))
    q = np.concatenate([p, np.ones((len(p), 1))], 1) @ h.T
    return q[:, :2] / q[:, 2:]


def platinenecken(platine) -> np.ndarray:
    a, b = platine.kasten
    return np.array([[a[0], a[1]], [b[0], a[1]], [b[0], b[1]], [a[0], b[1]]])


def norm(t: str) -> str:
    return re.sub(r"[^a-z0-9]", "", t.lower())


def paare_nach_namen(marken, teile):
    """Messpunkte, deren Name zu einem Bauteil passt: Liste (Marke, Teil)."""
    nach = {}
    for t in sorted(teile, key=lambda t: t.art != "bauteil"):          # Bauteile gehen vor
        if t.art in ("bauteil", "kuehlkoerper"):
            nach.setdefault(norm(t.name), t)
    aus = []
    for m in marken:
        t = nach.get(norm(m.bezug or m.name))
        if t is None and not m.bezug:                      # „MOSFET Q1“ oder „U3 Regler“
            for w in re.split(r"[\s_\-:,;()/]+", m.name):
                if re.fullmatch(r"[A-Za-z]{1,4}\d{1,4}", w) and norm(w) in nach:
                    t = nach[norm(w)]
                    break
        if t is not None:
            aus.append((m, t))
    return aus


def aus_paaren(welt, bild, ecken_welt, seite=1):
    """Lage der Platinenecken im Bild aus Punktpaaren (mindestens zwei). Liefert (Ecken, mittlerer Fehler in Bildpunkten)."""
    w, b = np.asarray(welt, float), np.asarray(bild, float)
    if len(w) < 2 or np.ptp(w, 0).max() < 1e-6:
        return None
    # ähnlich: Drehung, Maßstab, Verschiebung. Von oben gesehen zeigt y im Bild nach unten, von unten kommt eine Spiegelung dazu.
    s = np.array([1.0, -1.0]) if seite > 0 else np.array([-1.0, -1.0])
    zw, zb = (w * s) @ [1, 1j], b @ [1, 1j]
    a = np.vdot(zw - zw.mean(), zb - zb.mean()) / max(np.vdot(zw - zw.mean(), zw - zw.mean()).real, 1e-12)

    def sim(p):
        q = a * ((np.asarray(p) * s) @ [1, 1j] - zw.mean()) + zb.mean()
        return np.stack([q.real, q.imag], 1)
    best, fehler = sim(ecken_welt), float(np.sqrt(((sim(w) - b) ** 2).sum(1).mean()))
    if len(w) >= 4:                                         # genug Punkte für Schrägsicht
        c = np.hstack([w, np.ones((len(w), 1))])
        if np.linalg.matrix_rank(c, 1e-3 * np.abs(c).max()) == 3:
            m = np.linalg.lstsq(c, b, rcond=None)[0]
            f = float(np.sqrt(((c @ m - b) ** 2).sum(1).sum() / max(len(w) - 3, 1)))
            if f < 0.65 * fehler and np.sign(np.linalg.det(m[:2])) == -np.sign(seite):
                best, fehler = np.hstack([ecken_welt, np.ones((4, 1))]) @ m, f
    if len(w) >= 6:
        h = homographie(w, b)
        f = float(np.sqrt(((abbilden(h, w) - b) ** 2).sum(1).sum() / max(len(w) - 4, 1)))
        if f < 0.6 * fehler:
            best, fehler = abbilden(h, ecken_welt), f
    return best, fehler


def umriss(temps):
    """Ecken des kleinsten Rechtecks um den warmen Bereich, oder None."""
    from scipy.ndimage import binary_closing, binary_opening, gaussian_filter, label
    from scipy.spatial import ConvexHull
    t = gaussian_filter(np.asarray(temps, float), max(min(temps.shape) / 160, 0.7))
    r = max(min(t.shape) // 25, 2)
    rand = np.concatenate([t[:r].ravel(), t[-r:].ravel(), t[:, :r].ravel(), t[:, -r:].ravel()])
    grund = float(np.median(rand))
    hub = float(np.percentile(t, 99.5)) - grund
    if hub < 1.5:
        return None
    best = None
    for anteil in (0.10, 0.16, 0.24):
        m = binary_opening(binary_closing(t > grund + anteil * hub, iterations=2), iterations=2)
        l, n = label(m)                                     # noqa: E741
        if not n:
            continue
        g = np.bincount(l.ravel())[1:]
        q = np.argwhere(l == 1 + int(np.argmax(g)))[:, ::-1] + 0.5
        if len(q) < 0.02 * t.size:
            continue
        h = q[ConvexHull(q).vertices]
        k = np.diff(np.vstack([h, h[:1]]), axis=0)
        bestes = None
        for w in np.unique(np.round(np.arctan2(k[:, 1], k[:, 0]) % (np.pi / 2), 3)):
            c, s = np.cos(w), np.sin(w)
            p = h @ np.array([[c, -s], [s, c]])
            a, b = p.min(0), p.max(0)
            f = float(np.prod(b - a))
            if bestes is None or f < bestes[0]:
                e = np.array([[a[0], b[1]], [b[0], b[1]], [b[0], a[1]], [a[0], a[1]]]) @ np.array([[c, s], [-s, c]])
                bestes = f, e
        fuelle = len(q) / bestes[0]                         # 1 = der warme Bereich ist wirklich rechteckig
        am_rand = (q.min(0) < 2).any() or q[:, 0].max() > t.shape[1] - 2 or q[:, 1].max() > t.shape[0] - 2
        wert = fuelle - 0.3 * am_rand
        if best is None or wert > best[0] + 0.02:
            best = wert, bestes[1]
    return None if best is None else best[1]


def nachfuehren(ecken, temps) -> np.ndarray:
    """Ecken so verschieben, dass die Ränder genau auf dem Temperatursprung zwischen warmer Platine und Hintergrund liegen."""
    from scipy.ndimage import gaussian_filter, map_coordinates
    t = gaussian_filter(np.asarray(temps, float), 0.6)
    e0 = np.asarray(ecken, float)
    gr = float(np.linalg.norm(np.ptp(e0, 0)))
    s = (np.arange(40) + 0.5) / 40

    def guete(e):
        a, b = e, np.roll(e, -1, 0)
        r = b - a
        n = np.stack([r[:, 1], -r[:, 0]], 1) / np.maximum(np.linalg.norm(r, axis=1), 1e-9)[:, None]
        if ((e.mean(0) - (a + b) / 2) * n).sum(1).mean() > 0:
            n = -n                                          # Normale zeigt nach außen
        p = a[:, None] + r[:, None] * s[None, :, None]
        d = 1.6
        innen, aussen = p - n[:, None] * d, p + n[:, None] * d
        w = [map_coordinates(t, [q[..., 1].ravel() - 0.5, q[..., 0].ravel() - 0.5], order=1, mode="nearest").reshape(p.shape[:2]) for q in (innen, aussen)]
        return float(np.minimum(w[0] - w[1], 0.25 * max(np.ptp(t), 1e-6)).mean())
    e, wert = e0.copy(), guete(e0)
    for h in (0.03 * gr, 0.015 * gr, 0.007 * gr, 1.0, 0.5, 0.25):
        for _ in range(12):
            besser = False
            schritte = [np.tile(v, (4, 1)) for v in ((h, 0), (-h, 0), (0, h), (0, -h))]
            for i in range(4):                              # einzelne Ecken und ganze Kanten
                for v in ((h, 0), (-h, 0), (0, h), (0, -h)):
                    for wer in ([i], [i, (i + 1) % 4]):
                        q = np.zeros((4, 2))
                        q[wer] = v
                        schritte.append(q)
            for q in schritte:
                g = guete(e + q)
                if g > wert + 1e-6 and np.abs(e + q - e0).max() < 0.10 * gr:
                    e, wert, besser = e + q, g, True
            if not besser:
                break
    return e if wert > 1.0 else e0


def drehen(ecken, viertel=1) -> np.ndarray:
    return np.roll(ecken, viertel, axis=0)


def spiegeln(ecken) -> np.ndarray:
    return np.asarray(ecken)[[1, 0, 3, 2]]


def _guete(ecken, bild, platine, teile, seite):
    """Wie gut passen warme Stellen und Messpunkte zu den Bauteilen?"""
    from .modell import teil_unter
    ew = platinenecken(platine)
    h = homographie(ew, ecken)
    ih = np.linalg.inv(h)
    wert = 0.0
    for m in bild.marken:
        p = abbilden(ih, [bild.ort(m)])[0]
        t = teil_unter(teile, *p, seite)
        wert += 0.6 if t is not None else (-0.4 if (p < ew.min(0) - 1).any() or (p > ew.max(0) + 1).any() else 0.0)
    a, b = platine.kasten
    gx, gy = np.meshgrid(np.linspace(a[0], b[0], 60), np.linspace(a[1], b[1], 60))
    p = np.stack([gx.ravel(), gy.ravel()], 1)
    q = abbilden(h, p).astype(int)
    hh, bb = bild.temps.shape
    t = bild.temps[np.clip(q[:, 1], 0, hh - 1), np.clip(q[:, 0], 0, bb - 1)]
    erw = np.zeros(len(p))
    for k in teile:
        if k.art != "bauteil":
            continue
        c, d = k.kasten
        if (d[2] < 0.05) if seite > 0 else (c[2] > platine.kasten[0][2] - 0.05):
            continue
        g = {"Leistungshalbleiter": 1.0, "Spule (Ferrit)": 0.7, "IC-Gehäuse (Epoxid)": 0.7, "LED-Gehäuse": 0.8,
             "Steckverbinder": -0.6, "Elektrolytkondensator": -0.3}.get(k.werkstoff, 0.1)
        r = np.maximum(np.maximum(c[0] - p[:, 0], p[:, 0] - d[0]), np.maximum(c[1] - p[:, 1], p[:, 1] - d[1]))
        erw += g * np.exp(-np.maximum(r, 0) / 6)
    if erw.std() > 1e-6 and t.std() > 1e-6:
        wert += 3 * float(np.corrcoef(erw, t)[0, 1])
    return wert


def vorschlag(bild, platine, teile, seite=1):
    """Automatische Ausrichtung. Liefert (Ecken im Bild, Erklärung)."""
    ew = platinenecken(platine)
    paare = paare_nach_namen(bild.marken, teile)
    if len({id(t) for _, t in paare}) >= 2:
        r = aus_paaren([t.mitte[:2] for _, t in paare], [bild.ort(m) for m, _ in paare], ew, seite)
        gr = np.linalg.norm(np.ptp(np.array([bild.ort(m) for m, _ in paare]), 0))
        if r is not None and r[1] < 0.12 * gr + 3:
            return nachfuehren(r[0], bild.temps), f"{len(paare)} Messpunkte passen dem Namen nach zu Bauteilen"
    e = umriss(bild.temps)
    if e is None:
        b, h = bild.groesse
        f = 0.8 * min(b / np.ptp(ew[:, 0]), h / np.ptp(ew[:, 1]))
        s = np.array([f, -f]) if seite > 0 else np.array([-f, -f])
        return (ew - ew.mean(0)) * s + [b / 2, h / 2], "Kein Umriss erkannt, bitte die Ecken von Hand setzen"
    if seite < 0:
        e = spiegeln(e)
    e = nachfuehren(e, bild.temps)
    kand = [drehen(e, n) for n in range(4)]
    soll = np.ptp(ew[:, 0]) / np.ptp(ew[:, 1])
    werte = []
    for k in kand:
        ist = np.linalg.norm(k[1] - k[0]) / max(np.linalg.norm(k[2] - k[1]), 1e-9)
        werte.append(_guete(k, bild, platine, teile, seite) - 4 * abs(np.log(ist / soll)))
    return kand[int(np.argmax(werte))], "Umriss der warmen Platine erkannt, Drehung bitte prüfen"


class Ausrichtung:
    """Umrechnung zwischen Platine (mm) und Bild (Bildpunkte)."""

    def __init__(self, ecken_bild, platine, seite=1):
        self.ecken, self.seite = np.asarray(ecken_bild, float), seite
        self.welt = platinenecken(platine)
        self.h = homographie(self.welt, self.ecken)
        self.inv = np.linalg.inv(self.h)

    def ins_bild(self, p):
        return abbilden(self.h, p)

    def auf_platine(self, p):
        return abbilden(self.inv, p)

    def temperatur(self, bild, p) -> np.ndarray:
        """Bildtemperatur an Stellen der Platine (n, 2) in mm, linear zwischen den Bildpunkten. Außerhalb NaN."""
        q = self.ins_bild(p) - 0.5
        h, b = bild.temps.shape
        i, j = np.floor(q[:, 0]).astype(int), np.floor(q[:, 1]).astype(int)
        ok = (q[:, 0] > -0.5) & (q[:, 1] > -0.5) & (q[:, 0] < b - 0.5) & (q[:, 1] < h - 0.5)
        i, j = np.clip(i, 0, b - 2), np.clip(j, 0, h - 2)
        fx, fy = np.clip(q[:, 0] - i, 0, 1), np.clip(q[:, 1] - j, 0, 1)
        t = bild.temps
        w = (t[j, i] * (1 - fx) + t[j, i + 1] * fx) * (1 - fy) + (t[j + 1, i] * (1 - fx) + t[j + 1, i + 1] * fx) * fy
        return np.where(ok, w, np.nan)
