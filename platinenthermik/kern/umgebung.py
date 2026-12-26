"""Verbauort: Einbaulage, Luftbewegung, Dämmung und Auflage, dazu die Wärmeübergangszahlen der Luft."""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

import numpy as np
from numba import njit

from .kurve import Kurve

SIGMA = 5.670374e-8
G = 9.80665
PR = 0.71

# Verbauort: Kennung -> (Name, Erklärung)
ORTE = {
    "ruhend": ("Ruhende Luft", "Frei im Raum, die Wärme steigt von selbst auf (freie Konvektion)"),
    "schrank": ("Enger, geschlossener Raum", "Schaltschrank oder Schublade: Luft steht fast, der Wärmeübergang ist etwa ein Drittel kleiner"),
    "luftstrom": ("Luftstrom / Lüfter", "Luft mit einstellbarer Geschwindigkeit und Richtung"),
    "isoliert": ("Thermisch isoliert", "Rundum in Dämmstoff eingepackt, Dicke und Leitwert einstellbar"),
    "vakuum": ("Vakuum", "Keine Luft, Wärme geht nur über Strahlung und Auflage weg"),
    "wasser": ("Unter Wasser", "Außenflächen in ruhendem Wasser"),
}
LAGEN = {
    "oben": ("Liegend, Bauteile oben", (0, 0, 1)),
    "unten": ("Liegend, Bauteile unten", (0, 0, -1)),
    "+y": ("Hochkant, +Y oben", (0, 1, 0)),
    "-y": ("Hochkant, −Y oben", (0, -1, 0)),
    "+x": ("Hochkant, +X oben", (1, 0, 0)),
    "-x": ("Hochkant, −X oben", (-1, 0, 0)),
}
RICHTUNGEN = {
    "+x": ("nach rechts (+X)", (1, 0, 0)), "-x": ("nach links (−X)", (-1, 0, 0)),
    "+y": ("nach hinten (+Y)", (0, 1, 0)), "-y": ("nach vorn (−Y)", (0, -1, 0)),
    "-z": ("von oben (−Z)", (0, 0, -1)), "+z": ("von unten (+Z)", (0, 0, 1)),
}
AUFLAGEN = {
    "frei": ("frei", 0.0),
    "tisch": ("auf Holz oder Kunststoff", 4.0),            # W/(m² K) zur Umgebung
    "metall": ("auf Metall verschraubt", 250.0),
    "platte": ("auf Kühlplatte", 2500.0),
}


@dataclass
class Umgebung:
    ort: str = "ruhend"
    lage: str = "oben"
    temperatur: Kurve = field(default_factory=lambda: Kurve.konstant(25.0))
    tempo: float = 1.0                       # m/s
    richtung: str = "+x"
    daemm_dicke: float = 20.0                # mm
    daemm_k: float = 0.035
    auflage: str = "frei"
    platten_temp: float = 25.0
    innenraum: str = "luft"                  # "luft", "vakuum" oder ein Werkstoffname (Verguss)

    @property
    def auf(self) -> np.ndarray:
        return np.array(LAGEN[self.lage][1], float)

    @property
    def wind(self) -> np.ndarray:
        return np.array(RICHTUNGEN[self.richtung][1], float) * self.tempo if self.ort == "luftstrom" else np.zeros(3)

    def als_dict(self):
        d = asdict(self)
        d["temperatur"] = self.temperatur.als_dict()
        return d

    @classmethod
    def aus_dict(cls, d):
        d = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        if "temperatur" in d:
            d["temperatur"] = Kurve.aus_dict(d["temperatur"])
        return cls(**d)

    def text(self) -> str:
        t = ORTE[self.ort][0]
        if self.ort == "luftstrom":
            t += f" {self.tempo:.1f} m/s".replace(".", ",")
        return t


@njit(cache=True)
def stoffwerte(t_c):
    """Luft bei 1 bar: Leitfähigkeit, kinematische Viskosität."""
    q = max(t_c + 273.15, 150.0) / 300.0
    return 0.0263 * q**0.8, 1.589e-5 * q**1.75


@njit(cache=True)
def h_frei(tw, tu, laenge, lage, medium):
    """Freie Konvektion [W/(m² K)]. lage: 0 senkrecht, 1 Fläche nach oben, -1 nach unten. laenge: Höhe bzw. Fläche/Umfang."""
    d = abs(tw - tu)
    if d < 1e-3:
        d = 1e-3
    tf = (tw + tu) / 2
    if medium == 1:                          # Wasser
        k, nu, beta, pr = 0.61, 0.75e-6, 2.6e-4 + 6e-6 * max(tf - 25, -15), 5.5
    else:
        k, nu = stoffwerte(tf)
        beta, pr = 1 / max(tf + 273.15, 150.0), PR
    ra = G * beta * d * laenge**3 / nu**2 * pr
    if tw < tu:
        lage = -lage
    if lage == 0:                            # Churchill und Chu
        nus = 0.68 + 0.670 * ra**0.25 / (1 + (0.492 / pr) ** 0.5625) ** (4 / 9)
    elif lage > 0:
        nus = max(0.54 * ra**0.25, 0.15 * ra ** (1 / 3) if ra > 1e7 else 0.0, 1.0)
    else:
        nus = max(0.27 * ra**0.25, 1.0)
    return nus * k / laenge


@njit(cache=True)
def h_kanal_frei(tw, tu, spalt, laenge):
    """Freie Konvektion zwischen zwei Rippen (Elenbaas), bezogen auf Wand minus Umgebung."""
    tf = (tw + tu) / 2
    k, nu = stoffwerte(tf)
    ra = G / max(tf + 273.15, 150.0) * max(abs(tw - tu), 1e-3) * spalt**4 / (nu**2 * laenge) * PR
    return k / spalt * ra / 24 * (1 - math.exp(-35 / max(ra, 1e-9))) ** 0.75


@njit(cache=True)
def h_platte(v, laenge, tf):
    """Längs angeströmte Platte, Mittelwert."""
    k, nu = stoffwerte(tf)
    re = max(v * laenge / nu, 1e-9)
    n = 0.664 * re**0.5 * PR ** (1 / 3)
    if re > 2e5:
        n = max(n, (0.037 * re**0.8 - 871) * PR ** (1 / 3))
    return n * k / laenge


@njit(cache=True)
def h_kanal(v, spalt, laenge, tf):
    """Durchströmter Spalt zwischen zwei Rippen (Teertstra), bezogen auf Wand minus Zuluft."""
    k, nu = stoffwerte(tf)
    r = max(v * spalt / nu * spalt / laenge, 1e-9)
    a = r * PR / 2
    b = 0.664 * r**0.5 * PR ** (1 / 3) * (1 + 3.65 / r**0.5) ** 0.5
    return k / spalt * (a**-3 + b**-3) ** (-1 / 3)
