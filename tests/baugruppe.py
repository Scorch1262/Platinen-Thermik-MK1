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
