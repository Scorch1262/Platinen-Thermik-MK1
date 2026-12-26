"""Kleine Proberechnung, damit numba alle Rechenfunktionen übersetzt, bevor sie gebraucht werden."""
from __future__ import annotations

import numpy as np

from . import werkstoffe as ws
from .modell import Teil
from .umgebung import Umgebung


def _quader(name, art, lo, hi, stoff):
    (a, b, c), (d, e, f) = lo, hi
    p = np.array([[a, b, c], [d, b, c], [d, e, c], [a, e, c], [a, b, f], [d, b, f], [d, e, f], [a, e, f]], float)
    n = [(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7), (0, 1, 5), (0, 5, 4), (1, 2, 6), (1, 6, 5), (2, 3, 7), (2, 7, 6), (3, 0, 4), (3, 4, 7)]
    t = Teil(name, "", art, p[np.array(n)], np.zeros(12, int), np.array([float(np.prod(np.subtract(hi, lo)))]), np.full((1, 3), -1.0), werkstoff=stoff)
    t.anbindung = next(iter(ws.ANBINDUNG))
    return t


def uebersetzen(arbeit=None) -> bool:
    """Rechnet ein winziges Modell mit Gehäuse, Luftströmung und Verlauf."""
    from . import anzeigenetz, modell, rechnung, sicht, stroemung
    from .gitter import STUFEN
    platine = _quader("P", "platine", (-20, -15, -1.6), (20, 15, 0), "FR4")
    chip = _quader("U1", "bauteil", (-4, -4, 0), (4, 4, 1.5), "IC-Gehäuse (Epoxid)")
    chip.leistung = 0.5
    aussen, innen = _quader("G", "gehaeuse", (-26, -21, -9), (26, 21, 12), "PLA"), _quader("G", "gehaeuse", (-24, -19, -7), (24, 19, 10), "PLA")
    aussen.dreiecke = np.concatenate([aussen.dreiecke, innen.dreiecke[:, ::-1]])
    aussen.koerper, aussen.volumen = np.zeros(24, int), aussen.volumen - innen.volumen
    alt = dict(STUFEN), dict(stroemung.STUFEN)
    STUFEN["vorlauf"], stroemung.STUFEN["vorlauf"] = 6000, 6000
    try:
        e = rechnung.rechne(rechnung.Auftrag([platine, chip, aussen], umgebung=Umgebung(), genauigkeit="vorlauf", bilder=3, dauer=60.0), None,
                            arbeit.abbruch if arbeit else None)
    finally:
        STUFEN.pop("vorlauf"), stroemung.STUFEN.pop("vorlauf")
        assert (dict(STUFEN), dict(stroemung.STUFEN)) == alt
    anzeigenetz.aufbereiten(platine.dreiecke * 1e-3, 2e-3, 5000)
    chip.nummern = np.array([0])
    modell.koerper_an(chip, (4.0, 0.0, 1.0))                  # sonst stockt der erste Klick beim Markieren
    sicht.verdeckt(platine.dreiecke.reshape(-1, 3), np.zeros(36, int), [platine, chip])
    e.luftwerte(np.zeros((2, 3)), -1.0)
    e.netz.fluss(e.ende.astype(np.float64))
    return True
