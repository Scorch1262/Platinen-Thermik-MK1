"""Werkstoffe mit Wärmeleitfähigkeit, Dichte, Wärmekapazität und Emissionsgrad.

Richtwerte aus Tabellenwerken und Datenblättern bei Raumtemperatur. Eigene Werkstoffe legt das Programm im Projekt ab.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

K_KUPFER = 390.0            # W/(m K), Leiterbahnkupfer
RHO_KUPFER, C_KUPFER = 8940.0, 385.0


@dataclass(frozen=True)
class Werkstoff:
    name: str
    k: float                # Wärmeleitfähigkeit in der Fläche [W/(m K)]
    rho: float              # Dichte [kg/m³]
    c: float                # Wärmekapazität [J/(kg K)]
    eps: float              # Emissionsgrad der Oberfläche
    kz: float = 0.0         # Leitfähigkeit quer zur Fläche (nur Platinen), 0 = wie k
    gruppe: str = ""
    farbe: str = "#8D97A5"

    @property
    def quer(self) -> float:
        return self.kz or self.k

    def als_dict(self):
        return asdict(self)


def _w(*a, **k):
    w = Werkstoff(*a, **k)
    return w.name, w


# Trägermaterial der Platine ohne Kupfer. Bei Metallkern-Platinen kommt die Isolierschicht dazu (siehe METALLKERN).
PLATINEN = dict([
    _w("FR4", 0.36, 1850, 1100, 0.90, 0.30, "Platine", "#2F7D4F"),
    _w("FR4 High-Tg", 0.42, 1900, 1050, 0.90, 0.35, "Platine", "#2B6E57"),
    _w("FR4 wärmeleitend (1,0 W/mK)", 1.0, 1950, 1000, 0.90, 0.90, "Platine", "#2B6E6A"),
    _w("CEM-1", 0.30, 1700, 1100, 0.90, 0.25, "Platine", "#B9A36B"),
    _w("CEM-3", 0.40, 1800, 1100, 0.90, 0.33, "Platine", "#A8A37A"),
    _w("FR2 (Hartpapier)", 0.24, 1350, 1400, 0.90, 0.21, "Platine", "#9A6B3F"),
    _w("Polyimid (flexibel)", 0.20, 1420, 1090, 0.88, 0.15, "Platine", "#C7862F"),
    _w("Rogers RO4350B", 0.69, 1860, 1000, 0.90, 0.69, "Platine", "#C9C4A8"),
    _w("PTFE (Teflon)", 0.25, 2200, 1000, 0.90, 0.22, "Platine", "#D6D3C8"),
    _w("Alu-Kern (IMS)", 150.0, 2700, 900, 0.90, 150.0, "Platine", "#C4C9CF"),
    _w("Kupfer-Kern (IMS)", 385.0, 8940, 385, 0.90, 385.0, "Platine", "#C98A52"),
    _w("Keramik Al₂O₃", 24.0, 3800, 880, 0.88, 24.0, "Platine", "#E4E1DA"),
    _w("Keramik AlN", 170.0, 3260, 740, 0.88, 170.0, "Platine", "#CFCDC6"),
])
# Isolierschicht zwischen Kupfer und Metallkern: Dicke [m], Leitfähigkeit [W/(m K)]
METALLKERN = {"Alu-Kern (IMS)": (100e-6, 2.0), "Kupfer-Kern (IMS)": (100e-6, 3.0)}

METALLE = dict([
    _w("Aluminium 6060 blank", 200, 2700, 900, 0.09, 0, "Metall", "#B9C0C8"),
    _w("Aluminium eloxiert (natur)", 200, 2700, 900, 0.80, 0, "Metall", "#AEB6BF"),
    _w("Aluminium eloxiert (schwarz)", 200, 2700, 900, 0.88, 0, "Metall", "#3A3F46"),
    _w("Aluminium-Druckguss", 100, 2700, 900, 0.20, 0, "Metall", "#A5ADB6"),
    _w("Kupfer blank", 390, 8940, 385, 0.05, 0, "Metall", "#C98A52"),
    _w("Kupfer oxidiert / geschwärzt", 390, 8940, 385, 0.75, 0, "Metall", "#7A5236"),
    _w("Messing", 115, 8500, 380, 0.10, 0, "Metall", "#C9AE5D"),
    _w("Stahl verzinkt", 50, 7850, 470, 0.25, 0, "Metall", "#98A0A8"),
    _w("Stahl lackiert", 50, 7850, 470, 0.90, 0, "Metall", "#6E7780"),
    _w("Edelstahl 1.4301", 15, 7900, 500, 0.25, 0, "Metall", "#A3AAB1"),
    _w("Titan", 21, 4500, 520, 0.30, 0, "Metall", "#8F939A"),
    _w("Graphit", 120, 1850, 710, 0.85, 0, "Metall", "#3B3E43"),
    _w("Zink-Druckguss", 113, 6700, 390, 0.25, 0, "Metall", "#9FA6AD"),
])
KUNSTSTOFFE = dict([
    _w("PLA", 0.13, 1240, 1800, 0.92, 0, "Kunststoff", "#D9DDE2"),
    _w("PETG", 0.20, 1270, 1200, 0.92, 0, "Kunststoff", "#9FC3D9"),
    _w("ABS", 0.18, 1050, 1400, 0.92, 0, "Kunststoff", "#C9CDD3"),
    _w("ASA", 0.18, 1070, 1400, 0.92, 0, "Kunststoff", "#B8BDC4"),
    _w("PA6", 0.25, 1140, 1700, 0.92, 0, "Kunststoff", "#D8D2C2"),
    _w("PA6 GF30", 0.32, 1360, 1500, 0.92, 0, "Kunststoff", "#4A4F56"),
    _w("PA12 (SLS/MJF)", 0.23, 1010, 1700, 0.92, 0, "Kunststoff", "#7C828A"),
    _w("PA-CF", 0.50, 1200, 1500, 0.92, 0, "Kunststoff", "#34383D"),
    _w("PC", 0.20, 1200, 1200, 0.92, 0, "Kunststoff", "#C5D3DE"),
    _w("PC-ABS", 0.20, 1120, 1300, 0.92, 0, "Kunststoff", "#AEB5BD"),
    _w("PP", 0.20, 905, 1800, 0.92, 0, "Kunststoff", "#DADFE3"),
    _w("POM", 0.31, 1410, 1470, 0.92, 0, "Kunststoff", "#E3E4E2"),
    _w("PMMA", 0.19, 1190, 1470, 0.92, 0, "Kunststoff", "#CFE0EA"),
    _w("TPU", 0.21, 1210, 1700, 0.92, 0, "Kunststoff", "#5E6771"),
    _w("PEEK", 0.25, 1300, 1340, 0.92, 0, "Kunststoff", "#B79C70"),
    _w("Resin (SLA)", 0.19, 1180, 1500, 0.92, 0, "Kunststoff", "#8E99A6"),
    _w("Wärmeleitender Kunststoff (5 W/mK)", 5.0, 1700, 1100, 0.92, 0, "Kunststoff", "#5C636B"),
])
SONSTIGE = dict([
    _w("Glas", 1.0, 2500, 800, 0.92, 0, "Sonstige", "#BFD6DA"),
    _w("Vergussmasse (Epoxid)", 0.7, 1550, 1200, 0.92, 0, "Sonstige", "#2E3136"),
    _w("Vergussmasse wärmeleitend (2 W/mK)", 2.0, 2200, 1000, 0.92, 0, "Sonstige", "#44484F"),
    _w("Holz", 0.15, 600, 1700, 0.90, 0, "Sonstige", "#A9814F"),
    _w("Schaumstoff", 0.035, 30, 1400, 0.90, 0, "Sonstige", "#D9D6CC"),
])
# Bauteile als Ersatzwerkstoff für das ganze Gehäuse samt Innenleben
BAUTEILE = dict([
    _w("IC-Gehäuse (Epoxid)", 6.0, 2000, 900, 0.92, 0, "Bauteil", "#2B2E33"),
    _w("Leistungshalbleiter", 40.0, 4000, 600, 0.85, 0, "Bauteil", "#33363C"),
    _w("Keramik (R, C)", 20.0, 3900, 850, 0.90, 0, "Bauteil", "#B9A98C"),
    _w("Spule (Ferrit)", 8.0, 5000, 650, 0.90, 0, "Bauteil", "#4B4E54"),
    _w("Elektrolytkondensator", 2.0, 1500, 1200, 0.85, 0, "Bauteil", "#5B6E86"),
    _w("Steckverbinder", 0.4, 1500, 1300, 0.92, 0, "Bauteil", "#D9D5C8"),
    _w("Anschlussbein (Kupfer)", 200.0, 8800, 390, 0.20, 0, "Bauteil", "#B7B9BC"),
    _w("LED-Gehäuse", 15.0, 2500, 850, 0.92, 0, "Bauteil", "#E6DFA8"),
    _w("Quarz / Metallgehäuse", 40.0, 5000, 600, 0.30, 0, "Bauteil", "#AEB3B9"),
    _w("Relais / Übertrager", 1.5, 2500, 900, 0.92, 0, "Bauteil", "#3F5068"),
    _w("Akku / Batterie", 3.0, 2400, 1000, 0.85, 0, "Bauteil", "#5B7F9E"),
])
FEST = {**METALLE, **KUNSTSTOFFE, **SONSTIGE, **BAUTEILE}
ALLE = {**PLATINEN, **FEST}
# Dauertemperatur, bei der Gehäusekunststoffe noch formstabil sind [°C]
FORMSTABIL = {"PLA": 55, "PETG": 70, "ABS": 85, "ASA": 90, "PA6": 120, "PA6 GF30": 140, "PA12 (SLS/MJF)": 120, "PA-CF": 140, "PC": 115, "PC-ABS": 95, "PP": 90,
              "POM": 100, "PMMA": 80, "TPU": 80, "PEEK": 240, "Resin (SLA)": 60, "Wärmeleitender Kunststoff (5 W/mK)": 120, "Holz": 100, "Schaumstoff": 70,
              "Glas": 300}


def grenze_gehaeuse(stoff: str) -> float:
    return float(FORMSTABIL.get(stoff, 60 if stoff in METALLE else 100))        # Metall: noch berührbar


KUPFER_UM = (18, 35, 70, 105, 140, 210)
LAGEN = (1, 2, 4, 6, 8, 10)

# Übergang zwischen zwei Körpern: Flächenwiderstand [m² K/W]
ANBINDUNG = {
    "Lötfläche (sehr gut)": 0.6e-4,
    "über Anschlüsse (mittel)": 4.0e-4,
    "dünne Beine (schwach)": 15.0e-4,
}
KONTAKT = {
    "Wärmeleitpaste (0,05 mm, 3 W/mK)": 0.05e-3 / 3.0,
    "Wärmeleitpad (0,5 mm, 3 W/mK)": 0.5e-3 / 3.0,
    "Wärmeleitpad (1,0 mm, 1,5 W/mK)": 1.0e-3 / 1.5,
    "Wärmeleitkleber (0,2 mm, 1,2 W/mK)": 0.2e-3 / 1.2,
    "Glimmerscheibe mit Paste": 0.6e-4,
    "verlötet / aus einem Stück": 1.0e-6,
    "trocken verschraubt": 1.5e-4,
    "lose aufliegend": 1.0e-3,
}
STANDARD_KONTAKT = {"kuehlkoerper": "Wärmeleitpaste (0,05 mm, 3 W/mK)", "gehaeuse": "lose aufliegend"}


def bauteil_vorschlag(name: str, typ: str, groesse, volumen: float):
    """Ersatzwerkstoff, Anbindung und zulässige Temperatur aus Kennzeichen (U1, R5 …), Typ und Größe [mm]."""
    import re
    t = f"{name} {typ}".lower()
    a = re.match(r"\s*([A-Za-z]{1,4})\d", name or "")
    a = a[1].upper() if a else ""
    lang, hoch = max(groesse[0], groesse[1]), groesse[2]
    gut, mittel, schwach = ANBINDUNG
    if not a and re.search(r"\b(pcb|board|platine|leiterplatte)\b|board_outline", t) and min(groesse) < 4 < sorted(groesse)[1]:       # aufgesteckte Platine
        return "FR4", mittel, 130.0
    if any(w in t for w in ("elko", "electroly", "cp_elec", "cp_radial", "capacitor_tht")) or (a == "C" and hoch > 4.5 and lang < 1.6 * hoch + 4):
        return "Elektrolytkondensator", schwach, 105.0
    if any(w in t for w in ("conn", "header", "terminal", "stecker", "usb", "jst", "molex", "phoenix", "rj45", "socket")) or a in ("J", "X", "CN", "P", "CON", "K") and "crystal" not in t:
        return ("Relais / Übertrager" if a == "K" or "relay" in t else "Steckverbinder"), mittel, 105.0
    if "crystal" in t or "quarz" in t or a == "Y":
        return "Quarz / Metallgehäuse", mittel, 85.0
    if "led" in t or a == "LED":
        return "LED-Gehäuse", gut, 105.0
    if any(w in t for w in ("inductor", "drossel", "choke", "spule")) or a in ("L", "FB"):
        return "Spule (Ferrit)", mittel, 125.0
    if any(w in t for w in ("transformer", "trafo", "uebertrager")) or a in ("T", "TR"):
        return "Relais / Übertrager", schwach, 110.0
    if any(w in t for w in ("to-220", "to-247", "to-252", "to-263", "dpak", "sot-223", "powerpak", "power", "son", "mosfet")) or a == "Q":
        return "Leistungshalbleiter", gut, 150.0
    if a == "D":
        return "IC-Gehäuse (Epoxid)", gut, 150.0
    if a in ("R", "C", "RN", "RS", "RV"):
        return "Keramik (R, C)", gut, 125.0
    if any(w in t for w in ("battery", "akku", "batt")) or a == "BT":
        return "Akku / Batterie", schwach, 60.0
    if any(w in t for w in ("qfn", "dfn", "bga", "lga", "ep_", "-1ep")):
        return "IC-Gehäuse (Epoxid)", gut, 125.0
    return "IC-Gehäuse (Epoxid)", mittel, 125.0


# ------------------------------------------------------------------ Kupferlagen
@dataclass(frozen=True)
class Platinenaufbau:
    traeger: str = "FR4"
    kupfer_um: float = 35.0          # je Außenlage
    kupfer_innen_um: float = 35.0
    lagen: int = 2
    deckung_oben: float = 0.45       # Anteil der Fläche mit Kupfer
    deckung_unten: float = 0.65
    deckung_innen: float = 0.80
    vias_je_cm2: float = 4.0         # Durchkontaktierungen, 0,3 mm Bohrung mit 25 µm Kupfer

    @property
    def via_leitwert(self) -> float:
        """Beitrag der Durchkontaktierungen zur Leitfähigkeit quer zur Platine [W/(m K)]."""
        import math
        flaeche = math.pi * 0.3e-3 * 25e-6
        return K_KUPFER * flaeche * self.vias_je_cm2 * 1e4
