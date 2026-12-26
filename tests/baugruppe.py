"""Schreibt Platinen, in deren STEP-Datei die Kühlkörper schon enthalten sind."""
import importlib.util
import os

_pfad = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools", "beispiele_erzeugen.py")
_s = importlib.util.spec_from_file_location("beispiele_erzeugen", _pfad)
b = importlib.util.module_from_spec(_s)
_s.loader.exec_module(b)
ALU, KUPFER = (0.25, 0.27, 0.30), (0.80, 0.45, 0.20)


def schreiben(ziel, name="Block", platte=False):
    """Platine 80 x 50 mit vier Transistoren unter einem Kühlkörper, einem Modul aus Chip und Rippen und auf Wunsch einer großen Kühlplatte."""
    d = b.Datei("Regler")
    d.teil("Grundteil" if platte else "Leiterplatte", "Zuschnitt" if platte else "Platine", [(b.quader(0, 0, 0, 80, 50, 1.6), b.GRUEN)])
    for i, (x, y) in enumerate(((8, 9), (18, 9), (8, 0), (18, 0)), 1):
        d.teil(f"Q{i}", "PowerPAK_SO-8", [(b.quader(0, 0, 0, 5.2, 6.2, 1.0), b.SCHWARZ)], (x, y, 1.6))
    rippen = b.quader(0, 0, 0, 24, 22, 3)
    for i in range(5):
        rippen = b.BRepAlgoAPI_Fuse(rippen, b.quader(-10 + 5 * i, 0, 2, 2, 22, 10)).Shape()
    d.teil(name, "Rippenprofil", [(rippen, ALU)], (13, 4.5, 2.6))
    # Chip und Kühlkörper als ein einziges Bauteil, jede Rippe ein eigener Körper
    d.teil("U1", "Modul", [(b.quader(0, 0, 0, 14, 14, 1.2), b.SCHWARZ), (b.quader(0, 0, 1.2, 16, 16, 2.0), KUPFER),
                           *((b.quader(-6 + 4 * i, 0, 3.2, 1.2, 16, 8), KUPFER) for i in range(4))], (-22, 5, 1.6))
    d.teil("C1", "C_0805", [(b.quader(0, 0, 0, 2.0, 1.25, 0.9), b.BEIGE)], (-5, -15, 1.6))
    if platte:
        d.teil("Aufnahme", "Blech", [(b.quader(0, 0, -3.0, 120, 90, 3.0), ALU)])
    d.schreiben(str(ziel))


# ---------------------------------------------------------------- Zwei verbundene Platinen in einer Datei
def _chips(d, x, y, z, n, name="U"):
    for i in range(n):
        d.teil(f"{name}{i + 1}", "SOIC", [(b.quader(0, 0, 0, 6, 5, 1.5), b.SCHWARZ)], (x + i * 11, y, z))


def gestapelt(ziel):
    """80 x 60 mit einer Aufsteckplatine 50 x 30 darüber, zwei Stiftleisten dazwischen."""
    d = b.Datei("Stapel")
    d.teil("Basis", "Zuschnitt", [(b.quader(0, 0, 0, 80, 60, 1.6), b.GRUEN)])
    _chips(d, -30, -20, 1.6, 6)
    d.teil("Oben", "Zuschnitt", [(b.quader(0, 0, 0, 50, 30, 1.6), b.BLAU)], (5, 10, 12.6))
    _chips(d, -8, 14, 14.2, 3, "Q")
    for s in (-1, 1):
        d.teil(f"J{(s + 3) // 2}", "PinHeader_1x06_P2.54mm", [(b.quader(0, 0, 0, 2.5, 15.2, 11.0), b.SCHWARZ),
                                                              *((b.quader(0, (i - 2.5) * 2.54, -1.6, 0.64, 0.64, 14.2), b.GOLD) for i in range(6))], (5 + s * 22, 8, 1.6))
    d.schreiben(str(ziel))


def neben(ziel, dz=0.0, tief=50):
    """70 x 50 und daneben 40 x ``tief``, um ``dz`` höher, mit einem Steckverbinder über der Fuge."""
    d = b.Datei("Nebeneinander")
    d.teil("Teil A", "Zuschnitt", [(b.quader(0, 0, 0, 70, 50, 1.6), b.GRUEN)])
    _chips(d, -25, 10, 1.6, 4)
    d.teil("Teil B", "Zuschnitt", [(b.quader(0, 0, 0, 40, tief, 1.6), b.BLAU)], (58, 0, dz))
    _chips(d, 48, -5, 1.6 + dz, 2, "Q")
    d.teil("J1", "Conn_BoardToBoard", [(b.quader(0, 0, 0, 16, 20, 4.0 + dz), b.SCHWARZ), *((b.quader(0, (i - 3) * 2.5, 0, 15, 0.6, 0.4), b.GOLD) for i in range(7))], (36.5, -10, 1.6))
    d.schreiben(str(ziel))


def winklig(ziel):
    """80 x 60 mit einer senkrecht eingesteckten Karte 50 x 35."""
    d = b.Datei("Winkel")
    d.teil("Basis", "Zuschnitt", [(b.quader(0, 0, 0, 80, 60, 1.6), b.GRUEN)])
    _chips(d, -30, -20, 1.6, 5)
    d.teil("Karte", "Zuschnitt", [(b.quader(0, 0, 0, 1.6, 50, 35), b.BLAU)], (20, 0, 3.0))
    d.teil("Q1", "DPAK", [(b.quader(0, 0, 0, 2.3, 6.5, 6), b.SCHWARZ)], (21.95, 5, 18))
    d.teil("J1", "CardEdge", [(b.quader(0, 0, 0, 8, 54, 6), b.SCHWARZ)], (20, 0, 1.6))
    d.schreiben(str(ziel))


def beidseitig(ziel):
    """60 x 40 mit vielen kleinen Teilen oben und zwei warmen Transistoren unten."""
    d = b.Datei("Beidseitig")
    d.teil("Leiterplatte", "Platine", [(b.quader(0, 0, 0, 60, 40, 1.6), b.GRUEN)])
    _chips(d, -22, 8, 1.6, 5)
    for i, x in enumerate((-18, 4), 1):
        d.teil(f"Q{i}", "DPAK", [(b.quader(0, 0, 0, 6.5, 6, 2.0), b.SCHWARZ)], (x, -10, -2.0))
    d.schreiben(str(ziel))
