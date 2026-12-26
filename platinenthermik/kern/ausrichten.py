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


def rahmenkasten(platine):
    """Umfang einer Platine oder mehrerer verbundener. Senkrecht stehende zählen nicht mit, von oben sind sie nur ein Strich."""
    liste = platine if isinstance(platine, (list, tuple)) else [platine]
    liegend = [t for t in liste if t.normale is None or abs(t.normale[2]) > 0.5] or liste
    k = [t.kasten for t in liegend]
    return np.min([q[0] for q in k], 0), np.max([q[1] for q in k], 0)


def platinenecken(platine) -> np.ndarray:
    """Ecken des Rahmens um die Platine (oder eine Liste von Platinen)."""
    a, b = rahmenkasten(platine)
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


def umrisse(temps) -> list:
    """Rechtecke um das Warme im Bild für verschiedene Schwellen: Liste (Ecken, Maske des warmen Bereichs).

    Zwei verbundene Platinen sind im Bild oft zwei getrennte Flecken und eine große Platine ist weitab der Bauteile kaum wärmer als der Tisch.
    Deshalb kommen neben dem größten Fleck auch alle zusammen und Schwellen bis dicht über das Rauschen in Frage.
    """
    from scipy.ndimage import binary_closing, binary_opening, gaussian_filter, label
    from scipy.spatial import ConvexHull
    t = gaussian_filter(np.asarray(temps, float), max(min(temps.shape) / 160, 0.7))
    r = max(min(t.shape) // 25, 2)
    rand = np.concatenate([t[:r].ravel(), t[-r:].ravel(), t[:, :r].ravel(), t[:, -r:].ravel()])
    grund = float(np.median(rand))
    rauschen = 1.48 * float(np.median(np.abs(rand - grund)))
    hub = float(np.percentile(t, 99.5)) - grund
    if hub < 1.5:
        return []
    aus = []
    for anteil in (0.02, 0.035, 0.06, 0.10, 0.16, 0.24):
        if anteil * hub < 4 * rauschen and anteil < 0.1:
            continue
        m = binary_opening(binary_closing(t > grund + anteil * hub, iterations=2), iterations=2)
        l, n = label(m)                                     # noqa: E741
        if not n:
            continue
        g = np.bincount(l.ravel())
        g[0] = 0
        gross = np.flatnonzero(g >= max(0.04 * g.max(), 0.002 * t.size))
        for wahl in ([int(np.argmax(g))], gross)[:1 + (len(gross) > 1)]:
            maske = np.isin(l, wahl)
            if maske.sum() < 0.02 * t.size:
                continue
            q = np.argwhere(maske)[:, ::-1] + 0.5
            h = q[ConvexHull(q).vertices]
            k = np.diff(np.vstack([h, h[:1]]), axis=0)
            bestes = None
            for w in np.unique(np.round(np.arctan2(k[:, 1], k[:, 0]) % (np.pi / 2), 3)):
                c, s = np.cos(w), np.sin(w)
                p = h @ np.array([[c, -s], [s, c]])
                a, b = p.min(0), p.max(0)
                f = float(np.prod(b - a))
                if bestes is None or f < bestes[0]:
                    bestes = f, np.array([[a[0], b[1]], [b[0], b[1]], [b[0], a[1]], [a[0], a[1]]]) @ np.array([[c, s], [-s, c]])
            aus.append((bestes[1], maske))
    return aus


def _deckung(ecken, maske, liegend, ew) -> float:
    """Wie gut decken sich die Platinen mit dem warmen Bereich? 1 = genau, 0 = gar nicht (Schnittfläche durch Gesamtfläche)."""
    y, x = (np.linspace(0, n - 1, 90).astype(int) for n in maske.shape)
    gx, gy = np.meshgrid(x, y)
    p = abbilden(np.linalg.inv(homographie(ew, ecken)), np.stack([gx.ravel() + 0.5, gy.ravel() + 0.5], 1))
    drin = np.zeros(len(p), bool)
    for t in liegend:
        a, b = t.kasten
        drin |= (p >= a[:2]).all(1) & (p <= b[:2]).all(1)
    warm = maske[gy.ravel(), gx.ravel()]
    return float((drin & warm).sum() / max((drin | warm).sum(), 1))


def _randmaske(liegend, ew) -> np.ndarray:
    """Wo liegt am Rahmen wirklich eine Platine? (4 Kanten, 40 Stellen). Bei versetzten Platinen bleiben Lücken."""
    s = (np.arange(40) + 0.5) / 40
    p = ew[:, None] + (np.roll(ew, -1, 0) - ew)[:, None] * s[None, :, None]
    p = p + 0.02 * (ew.mean(0) - p)
    aus = np.zeros(p.shape[:2], bool)
    for t in liegend:
        a, b = t.kasten
        aus |= ((p >= a[:2]) & (p <= b[:2])).all(2)
    return aus


def nachfuehren(ecken, temps, maske=None) -> np.ndarray:
    """Ecken so verschieben, dass die Ränder genau auf dem Temperatursprung zwischen warmer Platine und Hintergrund liegen.

    maske: (4, 40) Stellen der vier Kanten, an denen eine Platine den Rahmen berührt; nur sie zählen.
    """
    from scipy.ndimage import gaussian_filter, map_coordinates
    t = gaussian_filter(np.asarray(temps, float), 0.6)
    e0 = np.asarray(ecken, float)
    gr, hub = float(np.linalg.norm(np.ptp(e0, 0))), max(float(np.ptp(t)), 1e-6)
    s = (np.arange(40) + 0.5) / 40
    wo = np.ones((4, 40), bool) if maske is None or not maske.any(1).all() else maske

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
        # der kleine Abzug hält Ecken fest, an denen gar kein Temperatursprung ist (kalte zweite Platine); sonst wandern sie im Rauschen
        return float(np.minimum(w[0] - w[1], 0.25 * hub)[wo].mean()) - 0.02 * hub * float(np.linalg.norm(e - e0, axis=1).mean()) / (0.1 * gr)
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


def seite_aus_ecken(ecken) -> int:
    """Welche Seite der Platine der Rahmen zeigt: 1 oben, -1 unten. Von unten gesehen laufen die Ecken andersherum."""
    x, y = np.asarray(ecken, float).T
    return 1 if float(x @ np.roll(y, -1) - np.roll(x, -1) @ y) < 0 else -1


def andere_seite(ecken, bild, platine, teile, seite) -> np.ndarray:
    """Derselbe Rahmen im Bild, aber für die Seite ``seite``. Von den vier möglichen Drehungen gewinnt die, zu der die Bauteile am besten passen."""
    if seite_aus_ecken(ecken) == seite:
        return np.asarray(ecken, float)
    e, ew = spiegeln(ecken), platinenecken(platine)
    soll = np.ptp(ew[:, 0]) / np.ptp(ew[:, 1])

    erw = _Erwartung(platine, teile, seite)

    def wert(k):
        ist = np.linalg.norm(k[1] - k[0]) / max(np.linalg.norm(k[2] - k[1]), 1e-9)
        return _guete(k, bild, erw) - 4 * abs(np.log(ist / soll))
    return max((drehen(e, n) for n in range(4)), key=wert)


class _Erwartung:
    """Wo sollte es auf der Platine warm sein, und wo sitzen von der gewählten Seite gesehen Bauteile? Gilt für jede Lage des Rahmens."""

    def __init__(self, platine, teile, seite):
        from .modell import sitzt_auf
        self.ew = platinenecken(platine)
        self.bretter = [t for t in teile if t.art == "platine"]
        self.seite = seite
        a, b = self.ew.min(0), self.ew.max(0)
        gx, gy = np.meshgrid(np.linspace(a[0], b[0], 60), np.linspace(a[1], b[1], 60))
        self.p = np.stack([gx.ravel(), gy.ravel()], 1)
        self.warm, vorn = np.zeros(len(self.p)), []
        for k in teile:
            if k.art != "bauteil":
                continue
            c, d = k.kasten
            g = {"Leistungshalbleiter": 1.0, "Spule (Ferrit)": 0.7, "IC-Gehäuse (Epoxid)": 0.7, "LED-Gehäuse": 0.8,
                 "Steckverbinder": -0.6, "Elektrolytkondensator": -0.3}.get(k.werkstoff, 0.1)
            r = np.maximum(np.maximum(c[0] - self.p[:, 0], self.p[:, 0] - d[0]), np.maximum(c[1] - self.p[:, 1], self.p[:, 1] - d[1]))
            if sitzt_auf(k, self.bretter, seite):
                vorn.append((c, d))
                self.warm += g * np.exp(-np.maximum(r, 0) / 6)
            else:                                           # was auf der abgewandten Seite sitzt, heizt die Platine davor, nur verwaschener
                self.warm += 0.5 * max(g, 0) * np.exp(-np.maximum(r, 0) / 9)
        self.kasten = np.array(vorn).reshape(-1, 2, 3)

    def auf_teil(self, p) -> bool:
        from .modell import brett_unter
        b = brett_unter(self.bretter, *p, self.seite)
        k = self.kasten
        hoch = k[:, 1, 2] if self.seite > 0 else -k[:, 0, 2]
        ab = -np.inf if b is None else b.kasten[1][2] if self.seite > 0 else -b.kasten[0][2]
        return bool(((k[:, 0, :2] <= p) & (k[:, 1, :2] >= p)).all(1)[hoch > ab + 0.05].any())


def _guete(ecken, bild, erw: _Erwartung) -> float:
    """Wie gut passen warme Stellen und Messpunkte zu den Bauteilen?"""
    h = homographie(erw.ew, ecken)
    ih = np.linalg.inv(h)
    wert = 0.0
    a, b = erw.ew.min(0), erw.ew.max(0)
    for m in bild.marken:
        p = abbilden(ih, [bild.ort(m)])[0]
        wert += 0.6 if erw.auf_teil(p) else (-0.4 if (p < a - 1).any() or (p > b + 1).any() else 0.0)
    q = abbilden(h, erw.p).astype(int)
    hh, bb = bild.temps.shape
    t = bild.temps[np.clip(q[:, 1], 0, hh - 1), np.clip(q[:, 0], 0, bb - 1)]
    if erw.warm.std() > 1e-6 and t.std() > 1e-6:
        wert += 3 * float(np.corrcoef(erw.warm, t)[0, 1])
    return wert


def seite_vorschlag(bild, platine, teile) -> tuple[int, str]:
    """Welche Seite zeigt das Wärmebild? Liefert (1 oder -1, Begründung). Ohne klaren Hinweis die Bestückungsseite."""
    from .modell import sitzt_auf
    bretter = [t for t in teile if t.art == "platine"]
    paare = paare_nach_namen(bild.marken, teile)
    # Ab drei Punkten, die nicht auf einer Linie liegen, verrät ihre Anordnung die Seite: Von unten gesehen ist sie gespiegelt.
    # Zwei Punkte passen immer, dann muss sich der Rahmen aber noch mit dem warmen Bereich decken.
    if len({id(t) for _, t in paare}) >= 2:
        ew, w, b = platinenecken(platine), np.array([t.mitte[:2] for _, t in paare]), np.array([bild.ort(m) for m, _ in paare])
        f = {s: aus_paaren(w, b, ew, s) for s in (1, -1)}
        if all(f.values()):
            gut, schlecht = sorted((1, -1), key=lambda s: f[s][1])
            if f[schlecht][1] > 2.5 * f[gut][1] + 4:
                return gut, "an der Anordnung der benannten Messpunkte erkannt"
            liste = platine if isinstance(platine, (list, tuple)) else [platine]
            liegend = [t for t in liste if t.normale is None or abs(t.normale[2]) > 0.5] or liste
            masken = [m for _, m in umrisse(bild.temps)]
            d = {s: max((_deckung(f[s][0], m, liegend, ew) for m in masken), default=0.0) for s in (1, -1)}
            if abs(d[1] - d[-1]) > 0.15:
                return (1 if d[1] > d[-1] else -1), "an den benannten Messpunkten und dem Umriss erkannt"
    stimmen = [int(sitzt_auf(t, bretter, 1)) - int(sitzt_auf(t, bretter, -1)) for _, t in paare if t.art == "bauteil"]
    if sum(stimmen):
        return (1 if sum(stimmen) > 0 else -1), "an den benannten Messpunkten erkannt"
    werte = {s: _guete(vorschlag(bild, platine, teile, s)[0], bild, _Erwartung(platine, teile, s)) for s in (1, -1)}
    return (-1, "an den warmen Bauteilen erkannt") if werte[-1] > werte[1] + 0.8 else (1, "")


def vorschlag(bild, platine, teile, seite=1):
    """Automatische Ausrichtung. Liefert (Ecken im Bild, Erklärung)."""
    ew = platinenecken(platine)
    liste = platine if isinstance(platine, (list, tuple)) else [platine]
    liegend = [t for t in liste if t.normale is None or abs(t.normale[2]) > 0.5] or liste
    rand = _randmaske(liegend, ew)
    paare = paare_nach_namen(bild.marken, teile)
    if len({id(t) for _, t in paare}) >= 2:
        r = aus_paaren([t.mitte[:2] for _, t in paare], [bild.ort(m) for m, _ in paare], ew, seite)
        gr = np.linalg.norm(np.ptp(np.array([bild.ort(m) for m, _ in paare]), 0))
        if r is not None and r[1] < 0.12 * gr + 3:
            welt, soll = np.array([t.mitte[:2] for _, t in paare]), np.array([bild.ort(m) for m, _ in paare])
            e = nachfuehren(r[0], bild.temps, rand)
            f = float(np.sqrt(((abbilden(homographie(ew, e), welt) - soll) ** 2).sum(1).mean()))
            return e if f < 1.5 * r[1] + 1.5 else r[0], f"{len(paare)} Messpunkte passen dem Namen nach zu Bauteilen"
    soll, erw = np.ptp(ew[:, 0]) / np.ptp(ew[:, 1]), _Erwartung(platine, teile, seite)
    best = None
    for e, maske in umrisse(bild.temps):
        for n in range(4):
            k = drehen(e if seite > 0 else spiegeln(e), n)
            ist = np.linalg.norm(k[1] - k[0]) / max(np.linalg.norm(k[2] - k[1]), 1e-9)
            w = 8 * _deckung(k, maske, liegend, ew) - 4 * abs(np.log(ist / soll))
            if best is None or w > best[0] - 4:            # die Bauteile entscheiden nur zwischen ähnlich guten Rahmen
                w += _guete(k, bild, erw)
                if best is None or w > best[0]:
                    best = w, k
    if best is None:
        b, h = bild.groesse
        f = 0.8 * min(b / np.ptp(ew[:, 0]), h / np.ptp(ew[:, 1]))
        s = np.array([f, -f]) if seite > 0 else np.array([-f, -f])
        return (ew - ew.mean(0)) * s + [b / 2, h / 2], "Kein Umriss erkannt, bitte die Ecken von Hand setzen"
    return nachfuehren(best[1], bild.temps, rand), "Umriss des warmen Bereichs erkannt, Drehung bitte prüfen"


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
