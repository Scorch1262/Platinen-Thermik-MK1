"""Erzeugt die Beispieldateien: Platine mit Bauteilen, Kühlkörper und Gehäuse als STEP mit Namen und Farben.

Aufruf: python tools/beispiele_erzeugen.py        (das passende Wärmebild rechnet tools/beispielbild_erzeugen.py)
"""
import os
import sys

WURZEL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, WURZEL)
ZIEL = os.path.join(WURZEL, "beispiele")

from OCP.BRep import BRep_Builder  # noqa: E402
from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse  # noqa: E402
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder  # noqa: E402
from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt, gp_Trsf, gp_Vec  # noqa: E402
from OCP.Quantity import Quantity_Color, Quantity_TypeOfColor  # noqa: E402
from OCP.STEPCAFControl import STEPCAFControl_Writer  # noqa: E402
from OCP.TCollection import TCollection_ExtendedString  # noqa: E402
from OCP.TDataStd import TDataStd_Name  # noqa: E402
from OCP.TDocStd import TDocStd_Document  # noqa: E402
from OCP.TopLoc import TopLoc_Location  # noqa: E402
from OCP.XCAFDoc import XCAFDoc_ColorType, XCAFDoc_DocumentTool  # noqa: E402

SCHWARZ, GRUEN, GRAU, SILBER, BEIGE, BLAU, GOLD = ((0.13, 0.14, 0.16), (0.10, 0.36, 0.22), (0.35, 0.36, 0.38), (0.75, 0.76, 0.78),
                                                   (0.72, 0.62, 0.45), (0.16, 0.27, 0.45), (0.80, 0.62, 0.25))


def quader(x, y, z, b, t, h):
    """Mitte unten (x, y, z), Breite, Tiefe, Höhe."""
    return BRepPrimAPI_MakeBox(gp_Pnt(x - b / 2, y - t / 2, z), b, t, h).Shape()


def zylinder(x, y, z, r, h):
    return BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(x, y, z), gp_Dir(0, 0, 1)), r, h).Shape()


class Datei:
    def __init__(self, name):
        self.dok = TDocStd_Document(TCollection_ExtendedString("XmlXCAF"))
        self.f, self.c = XCAFDoc_DocumentTool.ShapeTool_s(self.dok.Main()), XCAFDoc_DocumentTool.ColorTool_s(self.dok.Main())
        self.wurzel = self.f.NewShape()
        self._name(self.wurzel, name)

    @staticmethod
    def _name(lab, n):
        TDataStd_Name.Set_s(lab, TCollection_ExtendedString(n, True))

    def teil(self, name, typ, koerper, ort=(0, 0, 0)):
        """koerper: Liste (Form, Farbe) in eigenen Koordinaten."""
        t = gp_Trsf()
        t.SetTranslation(gp_Vec(*ort))
        if len(koerper) == 1:
            lab = self.f.AddShape(koerper[0][0], False)
            self._farbe(lab, koerper[0][1])
        else:
            lab = self.f.NewShape()
            for i, (k, fa) in enumerate(koerper):
                u = self.f.AddShape(k, False)
                self._name(u, f"{typ}_{i}")
                self._farbe(u, fa)
                self.f.AddComponent(lab, u, TopLoc_Location())
        self._name(lab, typ)
        self._name(self.f.AddComponent(self.wurzel, lab, TopLoc_Location(t)), name)

    def _farbe(self, lab, f):
        self.c.SetColor(lab, Quantity_Color(*f, Quantity_TypeOfColor.Quantity_TOC_RGB), XCAFDoc_ColorType.XCAFDoc_ColorSurf)

    def schreiben(self, pfad):
        self.f.UpdateAssemblies()
        w = STEPCAFControl_Writer()
        w.SetNameMode(True)
        w.SetColorMode(True)
        w.Transfer(self.dok)
        w.Write(pfad)
        # Zeitstempel und Rechnername entfernen, damit gleiche Eingaben gleiche Dateien ergeben
        import re
        s = open(pfad, encoding="utf-8").read()
        s = re.sub(r"FILE_NAME\(.*?\);", f"FILE_NAME('{os.path.basename(pfad)}','2026-01-01T00:00:00',(''),(''),'','','');", s, count=1, flags=re.S)
        open(pfad, "w", encoding="utf-8", newline="\n").write(s)


def soic(b=4.0, t=4.9, n=4, h=1.5):
    k = [(quader(0, 0, 0.1, b, t, h), SCHWARZ)]
    for s in (-1, 1):
        for i in range(n):
            y = (i - (n - 1) / 2) * 1.27
            k.append((quader(s * (b / 2 + 0.5), y, 0, 1.0, 0.42, 0.25), SILBER))
    return k


def platine():
    d = Datei("Motorregler 80 x 50")
    p = quader(0, 0, 0, 80, 50, 1.6)
    for x in (-36, 36):
        for y in (-21, 21):
            p = BRepAlgoAPI_Cut(p, zylinder(x, y, -1, 1.6, 4)).Shape()
    d.teil("PCB", "Platine", [(p, GRUEN)])
    o = 1.6
    for i, (x, y) in enumerate(((8, 9), (15, 9), (8, 0), (15, 0)), 1):                       # MOSFETs (PowerPAK SO-8)
        d.teil(f"Q{i}", "PowerPAK_SO-8", [(quader(0, 0, 0, 5.2, 6.2, 1.0), SCHWARZ), (quader(0, 3.3, 0, 4.4, 0.6, 0.3), SILBER)], (x, y, o))
    d.teil("U1", "QFN-32-1EP_5x5mm", [(quader(0, 0, 0, 5, 5, 0.9), SCHWARZ)], (-8, 6, o))
    d.teil("U2", "SOIC-8_3.9x4.9mm", soic(), (-22, -8, o))
    d.teil("L1", "Inductor_10x10mm", [(quader(0, 0, 0, 10, 10, 4.5), GRAU)], (-6, -12, o))
    d.teil("D1", "D_SMB", [(quader(0, 0, 0, 4.4, 3.6, 2.3), SCHWARZ), (quader(2.5, 0, 0, 0.8, 2.0, 0.3), SILBER), (quader(-2.5, 0, 0, 0.8, 2.0, 0.3), SILBER)], (4, -14, o))
    d.teil("R1", "R_2512_Shunt", [(quader(0, 0, 0, 6.3, 3.2, 0.6), SCHWARZ)], (24, 5, o))
    for i, (x, y) in enumerate(((-16, 10), (-16, 5), (-2, 13), (1, 5), (22, -4), (22, -8), (-26, 2), (-20, 2)), 1):
        d.teil(f"C{i}", "C_0805_2012Metric", [(quader(0, 0, 0, 2.0, 1.25, 0.9), BEIGE)], (x, y, o))
    for i, (x, y) in enumerate(((15, -15), (26, -15)), 10):
        d.teil(f"C{i}", "CP_Elec_8x10", [(quader(0, 0, 0, 8.3, 8.3, 0.8), SCHWARZ), (zylinder(0, 0, 0.8, 4.0, 9.4), SILBER)], (x, y, o))
    d.teil("J1", "TerminalBlock_1x03_P5.00mm", [(quader(0, 0, 0, 9, 15, 10), (0.15, 0.42, 0.30)), (zylinder(0, -5, -3, 0.6, 3), SILBER),
                                                (zylinder(0, 0, -3, 0.6, 3), SILBER), (zylinder(0, 5, -3, 0.6, 3), SILBER)], (34, 8, o))
    d.teil("J2", "PinHeader_1x06_P2.54mm", [(quader(0, 0, 0, 2.5, 15.2, 2.5), SCHWARZ)] + [(quader(0, (i - 2.5) * 2.54, -3, 0.64, 0.64, 11.5), GOLD) for i in range(6)], (-36, 0, o))
    d.schreiben(os.path.join(ZIEL, "Motorregler-Platine.stp"))


def kuehlkoerper():
    """Rippenkühlkörper 30 x 30 x 15 mm, Kontaktseite unten."""
    k = quader(0, 0, 0, 30, 30, 3)
    for i in range(7):
        k = BRepAlgoAPI_Fuse(k, quader(-14.25 + i * 4.75, 0, 3, 1.5, 30, 12)).Shape()
    from OCP.ShapeUpgrade import ShapeUpgrade_UnifySameDomain
    u = ShapeUpgrade_UnifySameDomain(k)
    u.Build()
    d = Datei("Kuehlkoerper")
    d.teil("Kühlkörper 30x30x15", "Kuehlkoerper", [(u.Shape(), (0.25, 0.27, 0.30))])
    d.schreiben(os.path.join(ZIEL, "Kuehlkoerper-30x30x15.stp"))


def gehaeuse():
    """Zweiteiliges Gehäuse, passend zur Platine (gleiche Koordinaten), mit Kabelöffnung und Abstandsbolzen."""
    b, t, w, unten, naht, oben = 92, 62, 2.0, -7.0, 6.0, 26.0
    d = Datei("Gehaeuse")
    u = BRepAlgoAPI_Cut(quader(0, 0, unten, b, t, naht - unten), quader(0, 0, unten + w, b - 2 * w, t - 2 * w, 40)).Shape()
    for x in (-36, 36):
        for y in (-21, 21):
            u = BRepAlgoAPI_Fuse(u, zylinder(x, y, unten + w / 2, 3.2, -unten - w / 2)).Shape()
    o = BRepAlgoAPI_Cut(quader(0, 0, naht, b, t, oben - naht), quader(0, 0, naht - 1, b - 2 * w, t - 2 * w, oben - naht + 1 - w)).Shape()
    d.teil("Gehäuse Unterteil", "Unterteil", [(u, (0.55, 0.60, 0.66))])
    d.teil("Gehäuse Deckel", "Deckel", [(o, (0.62, 0.67, 0.73))])
    d.schreiben(os.path.join(ZIEL, "Gehaeuse-92x62x33.stp"))


if __name__ == "__main__":
    os.makedirs(ZIEL, exist_ok=True)
    platine()
    kuehlkoerper()
    gehaeuse()
    print("Beispiele geschrieben nach", ZIEL)
