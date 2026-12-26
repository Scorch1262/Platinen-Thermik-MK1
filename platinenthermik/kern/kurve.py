"""Verlauf einer Größe über die Zeit (Umgebungstemperatur, Leistung)."""
from __future__ import annotations

import csv
import re
from dataclasses import dataclass, field

import numpy as np


class KurvenFehler(Exception):
    pass


@dataclass
class Kurve:
    """Stützstellen (Zeit in s, Wert). Dazwischen gerade Linien oder Stufen, vor dem ersten und nach dem letzten Punkt konstant."""
    zeit: list = field(default_factory=lambda: [0.0])
    wert: list = field(default_factory=lambda: [25.0])
    stufen: bool = False
    periode: float = 0.0                     # s, 0 = einmalig

    @classmethod
    def konstant(cls, w) -> "Kurve":
        return cls([0.0], [float(w)])

    @property
    def fest(self) -> bool:
        return len(set(self.wert)) <= 1

    def __call__(self, t):
        t = np.asarray(t, float)
        if self.periode > 0:
            t = np.where(t > 0, np.mod(t, self.periode), t)
        z, w = np.asarray(self.zeit, float), np.asarray(self.wert, float)
        if self.stufen:
            r = w[np.clip(np.searchsorted(z, t + 1e-9, side="right") - 1, 0, len(w) - 1)]
        else:
            r = np.interp(t, z, w)
        return float(r) if r.ndim == 0 else r

    def ordnen(self):
        o = np.argsort(self.zeit, kind="stable")
        self.zeit = [float(self.zeit[i]) for i in o]
        self.wert = [float(self.wert[i]) for i in o]
        return self

    def knicke(self, ende) -> np.ndarray:
        """Zeitpunkte, an denen die Kurve abknickt oder springt."""
        z = np.asarray(self.zeit, float)
        if self.periode > 0:
            z = np.concatenate([z + n * self.periode for n in range(min(int(ende / self.periode) + 1, 2000))])
        return z[(z > 0) & (z < ende)]

    def als_dict(self):
        return dict(zeit=self.zeit, wert=self.wert, stufen=self.stufen, periode=self.periode)

    @classmethod
    def aus_dict(cls, d):
        return cls([float(x) for x in d["zeit"]], [float(x) for x in d["wert"]], bool(d.get("stufen")), float(d.get("periode", 0)))


EINHEIT = {"s": 1.0, "min": 60.0, "h": 3600.0, "d": 86400.0}


def aus_text(inhalt: str, einheit="s") -> Kurve:
    """Zwei Spalten Zeit und Wert, getrennt durch Semikolon, Tab, Komma oder Leerzeichen; Dezimalkomma ist erlaubt.

    Steht in der Kopfzeile eine Zeiteinheit (z. B. „Zeit [min]“), gilt diese.
    """
    zeilen = [x.strip() for x in inhalt.replace("\ufeff", "").splitlines() if x.strip()]
    zeit, wert = [], []
    for n, zeile in enumerate(zeilen):
        if ";" in zeile or "\t" in zeile:
            sp = re.split(r"[;\t]", zeile)
        elif zeile.count(",") == 1 and "." in zeile or zeile.count(",") == 1 and " " not in zeile:
            sp = next(csv.reader([zeile]))
        else:
            sp = zeile.split()
        sp = [x.strip().replace(",", ".") for x in sp if x.strip()]
        try:
            zeit.append(float(sp[0]))
            wert.append(float(sp[1]))
        except (ValueError, IndexError):
            if zeit:
                raise KurvenFehler(f"Zeile {n + 1} ist nicht lesbar: {zeile[:60]}") from None
            if m := re.search(r"\b(s|sek|min|h|std|d|tage?)\b", zeile.lower()):
                einheit = {"sek": "s", "std": "h", "tag": "d", "tage": "d"}.get(m[1], m[1])
    if len(zeit) < 1:
        raise KurvenFehler("Keine Wertepaare gefunden. Erwartet werden zwei Spalten: Zeit und Wert.")
    f = EINHEIT[einheit]
    return Kurve([t * f for t in zeit], wert).ordnen()


def vorlage(art: str, t0=25.0, dauer=3600.0) -> Kurve:
    """Fertige Verläufe der Umgebungstemperatur um den Ausgangswert t0."""
    if art == "Aufheizen auf 60 °C und halten":
        return Kurve([0, dauer / 2], [t0, 60.0])
    if art == "Sommertag im Freien (18 bis 36 °C)":
        h = np.arange(0, 25)
        w = 27 - 9 * np.cos(2 * np.pi * (h - 4) / 24)
        return Kurve([float(x * 3600) for x in h], [round(float(x), 1) for x in w])
    if art == "Auto in der Sonne (25 bis 75 °C)":
        return Kurve([0, 1800, 5400, 14400, 18000, 21600], [25, 55, 72, 75, 45, 28])
    if art == "Temperaturwechsel −20 / +60 °C":
        return Kurve([0, 1800, 5400, 7200, 10800], [-20, -20, 60, 60, -20], periode=10800)
    if art == "Sprung von kalt nach warm (−10 auf 40 °C)":
        return Kurve([0, dauer / 3], [-10.0, 40.0], stufen=True)
    raise KeyError(art)


VORLAGEN = ("Aufheizen auf 60 °C und halten", "Sommertag im Freien (18 bis 36 °C)", "Auto in der Sonne (25 bis 75 °C)",
            "Temperaturwechsel −20 / +60 °C", "Sprung von kalt nach warm (−10 auf 40 °C)")
