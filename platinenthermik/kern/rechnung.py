"""Ablauf einer Simulation: Gitter, Endzustand, Luftströmung im Wechsel mit der Gehäuseluft, Verlauf über die Zeit, Strömungsbilder."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from . import gitter as gi
from . import stroemung as st
from . import werkstoffe as ws
from .ablesen import Ableser
from .kurve import Kurve
from .umgebung import Umgebung
from .waerme import Abbruch, Bilanz, Waermenetz


@dataclass
class Auftrag:
    teile: list
    aufbau: ws.Platinenaufbau = field(default_factory=ws.Platinenaufbau)
    umgebung: Umgebung = field(default_factory=Umgebung)
    leistung: Kurve = field(default_factory=lambda: Kurve.konstant(100.0))      # Prozent der Verlustleistung über die Zeit
    kontakte: dict = field(default_factory=dict)                                # Teil.nr -> m² K/W
    eigene: dict = field(default_factory=dict)                                  # zusätzliche Werkstoffe
    dauer: float = 0.0                       # s, 0 = automatisch
    betriebswarm: bool = False               # Start im eingeschwungenen Zustand statt kalt
    genauigkeit: str = "mittel"
    stroemung: bool = True
    bilder: int = 90
    h_faktor: float = 1.0


@dataclass
class Ergebnis:
    auftrag: Auftrag
    netz: Waermenetz
    zeiten: np.ndarray
    felder: list                             # je Bild float32 (n,)
    umgebung: np.ndarray                     # °C je Bild
    ende: np.ndarray                         # Endzustand (stationär), float32
    ende_umgebung: float
    bilanz: Bilanz
    bilanz_ende: Bilanz
    hoechst: np.ndarray                      # (Teile, Bilder) heißeste Zelle je Teil, NaN wenn nicht im Gitter
    hoechst_ende: np.ndarray
    luft: list = field(default_factory=list)     # Luftfeld je Strömungsbild, nach Zeit geordnet
    luft_ende: object = None
    dauer: float = 0.0                       # Rechenzeit

    @property
    def teile(self):
        return self.auftrag.teile

    def zeitkonstante(self) -> float:
        """Zeit bis 63 % der Enderwärmung der heißesten Stelle."""
        h = np.nanmax(self.hoechst, 0)
        a, b = h[0], h[-1]
        if abs(b - a) < 0.5:
            return float("nan")
        i = int(np.argmax((h - a) / (b - a) >= 0.632))
        return float(self.zeiten[i])

    def feld(self, t) -> tuple:
        """Temperaturfeld und Umgebung zur Zeit t [s], zwischen den gespeicherten Bildern gemischt. t < 0: Endzustand."""
        if t < 0:
            return self.ende, self.ende_umgebung
        i = int(np.clip(np.searchsorted(self.zeiten, t, side="right") - 1, 0, len(self.zeiten) - 2)) if len(self.zeiten) > 1 else 0
        if len(self.zeiten) < 2:
            return self.felder[0], float(self.umgebung[0])
        f = float(np.clip((t - self.zeiten[i]) / (self.zeiten[i + 1] - self.zeiten[i]), 0, 1))
        if f < 1e-3:
            return self.felder[i], float(self.umgebung[i])
        if f > 0.999:
            return self.felder[i + 1], float(self.umgebung[i + 1])
        return self.felder[i] * (1 - f) + self.felder[i + 1] * f, float(self.umgebung[i] * (1 - f) + self.umgebung[i + 1] * f)

    def _luft_misch(self, t):
        """Zwei Strömungsbilder, Mischanteil und Anlauffaktor für die Zeit t."""
        if t < 0 or not self.luft:
            return self.luft_ende, self.luft_ende, 0.0, 1.0
        z = [q.zeit for q in self.luft]
        i = int(np.searchsorted(z, t, side="right")) - 1
        if i < 0:                                           # vor dem ersten Bild wächst die Strömung mit der Erwärmung an
            a, _ = self.feld(t)
            b, _ = self.feld(z[0])
            u = self.feld(t)[1]
            f = float(np.clip((float(a.max()) - u) / max(float(b.max()) - self.luft[0].tu, 0.1), 0, 1))
            return self.luft[0], self.luft[0], 0.0, f
        if i >= len(z) - 1:
            return self.luft[-1], self.luft[-1], 0.0, 1.0
        return self.luft[i], self.luft[i + 1], (t - z[i]) / (z[i + 1] - z[i]), 1.0

    def luftwerte(self, p, t) -> tuple:
        """Lufttemperatur und Geschwindigkeit an Punkten (n, 3) in m zur Zeit t."""
        a, b, f, an = self._luft_misch(t)
        tu = self.feld(t)[1]
        n = len(np.atleast_2d(p))
        if a is None:
            return np.full(n, tu), np.zeros((n, 3))
        ta, va = a.ablesen(p)
        dt = ta - a.tu
        if b is not a and f > 0:
            tb, vb = b.ablesen(p)
            dt, va = dt * (1 - f) + (tb - b.tu) * f, va * (1 - f) + vb * f
        if np.isnan(dt).any():                              # Spalte, die das Strömungsgitter nicht auflöst: Gehäuseluft aus der Wärmerechnung
            f = np.flatnonzero(np.isnan(dt))
            dt[f] = 0.0
            q = np.atleast_2d(p)[f]
            for r in self.netz.raeume():
                w = Ableser(self.netz, q, [-1 - r], 1).werte(self.feld(t)[0]) - tu
                dt[f] = np.where(np.isfinite(w), w, dt[f])
        wind = self.auftrag.umgebung.wind
        return tu + dt * an, (va - wind) * an**0.5 + wind if np.linalg.norm(wind) > 0 and an < 1 else va * an**0.5

    # ---------------------------------------------------------------- Messen
    def ist_fest(self, p) -> np.ndarray:
        """True, wenn der Punkt (m) in einem Körper liegt."""
        g = self.netz.g
        p = np.atleast_2d(p)
        i, j, k = (np.searchsorted(a, p[:, e], side="right") - 1 for e, a in enumerate((g.x, g.y, g.z)))
        nx, ny, nz = g.form
        ok = (i >= 0) & (j >= 0) & (k >= 0) & (i < nx) & (j < ny) & (k < nz)
        b = np.zeros(len(p), bool)
        b[ok] = g.bereich[i[ok], j[ok], k[ok]] == 0
        return b

    def messen(self, p, t, teil=None) -> float:
        """Temperatur an einem Punkt (m), im Körper oder in der Luft."""
        p = np.atleast_2d(np.asarray(p, float))
        if teil is None and not self.ist_fest(p)[0]:
            return float(self.luftwerte(p, t)[0][0])
        a = Ableser(self.netz, p, None if teil is None else [teil])
        if not a.ok[0]:
            a = Ableser(self.netz, p, [self.netz.brett], 8)
        return float(a.werte(self.feld(t)[0])[0])

    def verlauf(self, p, teil=None) -> np.ndarray:
        """Temperatur an einem Punkt (m) zu allen gespeicherten Zeiten."""
        p = np.atleast_2d(np.asarray(p, float))
        if teil is None and not self.ist_fest(p)[0]:
            return np.array([self.luftwerte(p, z)[0][0] for z in self.zeiten])
        a = Ableser(self.netz, p, None if teil is None else [teil])
        if not a.ok[0]:
            a = Ableser(self.netz, p, [self.netz.brett], 8)
        return np.array([a.werte(f)[0] for f in self.felder])


def _hoechst(netz, t):
    aus = np.full(len(netz.teile), np.nan)
    m = netz.teil >= 0
    np.fmax.at(aus, netz.teil[m], t[m])
    fehlt = [n for n, q in enumerate(netz.teile) if np.isnan(aus[n]) and q.aktiv and q.art == "bauteil"]
    for n in fehlt:                                          # zu klein fürs Gitter: Temperatur der Platine an dieser Stelle
        c, _ = netz.quellzellen(n)
        aus[n] = t[c].max()
    return aus


def leistungen(teile):
    return np.array([t.leistung if t.aktiv else 0.0 for t in teile], float)


def rechne(a: Auftrag, melde=None, abbruch=None) -> Ergebnis:
    """melde(Anteil 0..1, Text). Wirft ``Abbruch``."""
    beginn = time.time()
    melde = melde or (lambda *_: None)
    pruefen = abbruch or (lambda: False)
    if not any(t.art == "platine" for t in a.teile):
        raise ValueError("Es ist keine Platine geladen.")
    p = leistungen(a.teile)
    melde(0.02, "Rechengitter wird aufgebaut")
    g = gi.baue_gitter(a.teile, gi.STUFEN[a.genauigkeit])
    if pruefen():
        raise Abbruch
    melde(0.06, f"{int((g.bereich != 1).sum()) / 1000:.0f} Tsd. Zellen, Sichtfaktoren und Übergänge")
    n = Waermenetz(g, a.teile, a.aufbau, a.umgebung, a.kontakte, a.eigene)
    n.h_faktor = a.h_faktor
    faktor = lambda t: a.leistung(t) / 100.0                               # noqa: E731
    # Endzustand: mittlere Leistung und Umgebung am Schluss (bei wiederholten Verläufen der Mittelwert)
    pend = _mittel(a.leistung) / 100
    tend = _mittel(a.umgebung.temperatur)
    melde(0.10, "Endzustand wird gerechnet")
    z = n.stationaer(p * pend, tend, abbruch=pruefen)
    dauer = a.dauer or schaetze_dauer(n, a, z.t - tend, float(p.sum() * pend))
    n.knicke = np.concatenate([a.leistung.knicke(dauer), a.umgebung.temperatur.knicke(dauer)])
    luft_an = a.stroemung and a.umgebung.ort not in ("vakuum", "wasser", "isoliert")
    s, luft_ende = None, None
    if luft_an:
        melde(0.16, "Luftströmung wird vorbereitet")
        s = st.Stroemung(g, n.idx, a.umgebung, st.STUFEN[a.genauigkeit])
        innen = [r for r in n.raeume() if (n.raum == r).sum() > 50] if a.umgebung.innenraum == "luft" else []
        start = _luft_start(s, n, z.t, tend)
        warm = float(z.t.max()) - tend
        zeit = s.dauer_schaetzen(warm)
        for runde in range(2 if innen else 1):
            ab, bis = (0.18, 0.40) if runde == 0 else (0.40, 0.50)
            luft_ende = s.rechne(z.t, tend, zeit if runde == 0 else 0.45 * zeit, start, pruefen,
                                 lambda f, ab=ab, bis=bis: melde(ab + (bis - ab) * f, "Luftströmung im Endzustand"))
            if innen:                                        # Rückwirkung der bewegten Gehäuseluft auf die Wärmerechnung
                for r in innen:
                    if r in luft_ende.nusselt:
                        n.nu_innen[r] = luft_ende.nusselt[r]
                        if luft_ende.lueftung.get(r, 0) > 0:
                            n.lueftung[r] = luft_ende.lueftung[r]
                n._nu_geschaetzt = False
                n._matrix = n._ml = None
                z = n.stationaer(p * pend, tend, t0=z.t, abbruch=pruefen)
        if innen:
            luft_ende.zeit = -1.0
    melde(0.52, "Erwärmung über die Zeit")
    if a.betriebswarm:
        t0 = float(a.umgebung.temperatur(0.0))
        anfang = n.stationaer(p * faktor(0.0), t0, t0=z.t - tend + t0, abbruch=pruefen).t
    else:
        anfang = None
    felder, zeiten, tu, hoch = [], [], [], []
    letzter = None
    bis = 0.80 if luft_an else 0.98
    for q in n.verlauf(lambda t: p * faktor(t), a.umgebung.temperatur, dauer, a.bilder, anfang, pruefen,
                       lambda i, k: melde(0.52 + (bis - 0.52) * i / k, "Erwärmung über die Zeit")):
        felder.append(q.t.astype(np.float32))
        zeiten.append(q.zeit)
        tu.append(q.umgebung)
        hoch.append(_hoechst(n, q.t))
        letzter = q
    e = Ergebnis(a, n, np.array(zeiten), felder, np.array(tu), z.t.astype(np.float32), tend, n.bilanz(letzter, p * faktor(letzter.zeit - 1e-6)),
                 n.bilanz(z, p * pend), np.array(hoch).T, _hoechst(n, z.t))
    if luft_an:
        e.luft_ende = luft_ende
        e.luft = _stroemungsbilder(e, a, s, pruefen, lambda f: melde(0.80 + 0.19 * f, "Strömungsbilder über die Zeit"))
    e.dauer = time.time() - beginn
    melde(1.0, "Fertig")
    return e


def _mittel(k: Kurve) -> float:
    """Wert am Ende, bei wiederholten Verläufen das zeitliche Mittel."""
    if k.periode > 0:
        return float(np.mean(k(np.linspace(0, k.periode, 400, endpoint=False))))
    return float(k(k.zeit[-1] + 1.0))


def schaetze_dauer(n: Waermenetz, a: Auftrag, hub, leistung) -> float:
    """Etwa fünf Zeitkonstanten der ganzen Baugruppe, auf eine runde Zahl gebracht; Verläufe werden ganz durchlaufen.

    hub: Erwärmung je Zelle im Endzustand. Gespeicherte Wärme durch Leistung ergibt die mittlere Zeitkonstante.
    """
    if leistung > 1e-6 and hub.max() > 0.5:
        tau = float((n.cap * np.maximum(hub, 0)).sum()) / leistung
    else:
        tau = float(n.cap.sum() / max(n.rand_leitwerte(np.full(len(n.r_zelle), 55.0), 25.0).sum(), 1e-4))
    d = 5 * tau
    for k in (a.umgebung.temperatur, a.leistung):
        if not k.fest:
            d = max(d if k.periode else 0.0, (2 * k.periode) if k.periode else k.zeit[-1] + (2 * tau if k is a.leistung else 0.5 * tau))
    stufen = np.array([10, 20, 30, 60, 120, 300, 600, 900, 1200, 1800, 2700, 3600, 5400, 7200, 10800, 14400, 21600, 28800, 43200, 64800, 86400, 129600, 172800, 259200])
    return float(stufen[min(int(np.searchsorted(stufen, 0.92 * d)), len(stufen) - 1)])


def _luft_start(s, n, t, tu):
    """Anfangstemperatur der Gehäuseluft aus der Wärmerechnung."""
    if not (s.luft > 1).any():
        return None
    aus = np.full(s.n, tu, np.float32)
    c = np.argwhere(s.luft > 1)
    p = s.o + (c + 0.5) * s.dx
    a = Ableser(n, p, -1 - s.luft[tuple(c.T)].astype(np.int32), 3)
    w = a.werte(t.astype(np.float32))
    aus[tuple(c.T)] = np.where(np.isfinite(w), w, float(t.mean()))
    return aus


def _stroemungsbilder(e: Ergebnis, a: Auftrag, s: st.Stroemung, pruefen, melde):
    """Strömung zu einigen Zeitpunkten, verteilt nach dem Fortschritt der Erwärmung. s: Strömung im Endzustand, sie dient als Ausgangspunkt."""
    zahl = {"schnell": 3, "mittel": 5, "fein": 6}.get(a.genauigkeit, 1)
    dt = np.nanmax(e.hoechst, 0) - e.umgebung
    weg = np.concatenate([[0], np.cumsum(np.abs(np.diff(dt)) + np.abs(np.diff(e.umgebung)) + 0.15 * max(np.ptp(dt), 1) / max(len(dt) - 1, 1))])
    ziel = np.linspace(weg[-1] / zahl, weg[-1], zahl) if weg[-1] > 0 else [0.0]
    wahl = np.unique(np.clip(np.searchsorted(weg, np.asarray(ziel) - 1e-9), 1, len(weg) - 1))
    aus = []
    for nr, i in enumerate(wahl):
        t, tu = e.felder[i], float(e.umgebung[i])
        zeit = s.dauer_schaetzen(max(float(t.max()) - tu, 1.0))
        f = s.rechne(t, tu, (0.6 if nr == 0 else 0.4) * zeit, None, pruefen,
                     lambda q, nr=nr: melde((nr + q) / len(wahl)))
        f.zeit = float(e.zeiten[i])
        aus.append(f)
    return aus
