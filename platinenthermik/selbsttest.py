"""Selbsttest der fertigen exe ohne Fenster: STEP lesen, Wärmebild auswerten, rechnen, Video schreiben.

Aufruf: Platinen-Thermik-MK1 --selbsttest [Protokolldatei]
"""
from __future__ import annotations

import os
import sys
import tempfile
import time
import traceback


def laufen(datei=None) -> int:
    zeilen, t0 = [], time.time()

    def sage(t):
        zeilen.append(f"{time.time() - t0:6.1f} s  {t}")
        print(zeilen[-1], flush=True)
        if datei:
            with open(datei, "w", encoding="utf-8") as f:
                f.write("\n".join(zeilen) + "\n")
    try:
        import numpy as np

        from . import APP_NAME, __version__
        from .app import ressource
        from .kern import ausrichten, gitter, modell, projekt, quellen, sicht, waerme, waermebild
        from .kern import werkstoffe as ws
        from .kern.rechnung import Auftrag, rechne
        from .kern.step_lader import lade_im_prozess
        from .kern.umgebung import Umgebung
        sage(f"{APP_NAME} {__version__}, Python {sys.version.split()[0]}, {os.cpu_count()} Kerne")
        b = lambda n: ressource("beispiele", n)                                     # noqa: E731
        p = modell.platine_einfuegen(lade_im_prozess(b("Motorregler-Platine.stp")))
        assert len(p.teile) == 22 and p.teile[0].art == "platine"
        sage(f"STEP-Datei gelesen, {len(p.teile) - 1} Bauteile erkannt")
        # der Weg für große Dateien: mehrere Prozesse, danach dasselbe Ergebnis wie am Stück
        g = lade_im_prozess(b("Motorregler-Platine.stp"), wege=("pakete",))
        assert [t.name for t in g.teile] == [t.name for t in p.roh.teile] and g.ersetzt == 0
        assert np.allclose(g.volumen, p.roh.volumen, rtol=0.03, atol=1e-3)
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as o:
            q = os.path.join(o, "Fläche ohne Namen.stp")
            _ohne_namen(q)
            for weg in ("ganz", "pakete"):
                assert abs(lade_im_prozess(q, wege=(weg,)).volumen[0] - 1920) < 0.1, weg
        sage("Paketweises Einlesen und Teile ohne Namen geprüft")
        u = next(t for t in p.teile if t.name == "U2")
        k = modell.herausloesen(p, [modell.koerper_an(u, (*u.mitte[:2], u.kasten[1][2]))], "kuehlkoerper")
        r = modell.neu_ordnen(p, k.teile[0].nummern)
        assert len(r.teile) == len(p.teile) and len(k.teile[0].nummern) == 1 and k.teile[0].volumen[0] > 20
        assert sum(len(t.nummern) for t in r.teile) == sum(len(t.nummern) for t in p.teile) - 1
        sage("Körper der Platinen-Datei als Kühlkörper markiert")
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as o:
            q = os.path.join(o, "Paar.stp")
            _paar(q)
            w = modell.platine_einfuegen(lade_im_prozess(q))
            assert len(w.bretter) == 2 and abs(w.bretter[1].kasten[1][2] - 12.6) < 0.01, [t.kasten for t in w.bretter]
            m = waerme.Waermenetz(gitter.baue_gitter(w.teile, 20_000), w.teile, ws.Platinenaufbau(), Umgebung())
            last = [1.0 if t.name == "U1" else 0.0 for t in w.teile]
            v = m.bilanz(m.stationaer(last, 25.0), last)
            assert sum(last) == 1 and len(m.stege) == 1 and abs(v.konvektion + v.strahlung - 1.0) < 0.02
            assert len(sicht.umrisslinien(w.bretter[1])) >= 4
            mitte = np.array([[*w.bretter[1].mitte[:2], 0.0]])
            assert sicht.verdeckt(mitte, [0], w.teile, 1)[0] and not sicht.verdeckt(mitte, [0], w.teile, -1)[0]
        sage("Zwei verbundene Platinen in einer Datei erkannt und gerechnet")
        bild = waermebild.lade(b("Motorregler-Waermebild.jpg"))
        assert len(bild.marken) == 8 and bild.radiometrisch
        assert ausrichten.seite_vorschlag(bild, p.bretter, p.teile)[0] == 1
        ecken, wie = ausrichten.vorschlag(bild, p.bretter, p.teile)
        marken, bild.marken = bild.marken, []
        frei, _ = ausrichten.vorschlag(bild, p.bretter, p.teile)
        bild.marken = marken
        assert np.abs(frei - ecken).max() < 8, (frei, ecken)
        sage(f"Wärmebild {bild.groesse[0]} x {bild.groesse[1]}, {len(bild.marken)} Messpunkte, {wie}")
        n = waerme.Waermenetz(gitter.baue_gitter(p.teile, 30_000), p.teile, ws.Platinenaufbau(), Umgebung())
        a = quellen.ermitteln(n, bild, ausrichten.Ausrichtung(ecken, p.teile[0]), 23.0)
        assert abs(a.summe - 3.37) < 0.25, a.summe
        sage(f"Verlustleistung aus dem Bild: {a.summe:.2f} W (eingebaut waren 3,37 W)")
        for t in p.teile:
            t.leistung = a.leistungen.get(t.nr, 0.0)
        k, _ = modell.teil_einfuegen(lade_im_prozess(b("Kuehlkoerper-30x30x15.stp")), "kuehlkoerper", p)
        modell.aufsetzen(k, (11.5, 4.5, 1.0), (0, 0, 1))
        h, passt = modell.teil_einfuegen(lade_im_prozess(b("Gehaeuse-92x62x33.stp")), "gehaeuse", p)
        assert passt
        e = rechne(Auftrag(p.teile + k.teile + h.teile, genauigkeit="schnell", bilder=20))
        q = e.bilanz_ende
        ab = q.konvektion + q.strahlung + q.auflage + q.lueftung
        assert abs(ab / a.summe - 1) < 0.01, ab
        assert 60 < np.nanmax(e.hoechst_ende) < 110 and e.luft_ende.vmax > 0.05
        sage(f"Simulation mit Kühlkörper und Gehäuse: höchstens {np.nanmax(e.hoechst_ende):.1f} °C, Bilanz {ab:.2f} W, {e.dauer:.1f} s")
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as o:
            z = os.path.join(o, "probe.thermik")
            projekt.sichern(projekt.Projekt(platine=p, anbau=[k, h], bild=bild, ecken=ecken), z)
            assert len(projekt.laden(z).teile) == len(p.teile) + 3
            sage("Projektdatei geschrieben und gelesen")
            from .ui.video import Schreiber
            v = os.path.join(o, "probe.mp4")
            s = Schreiber(v, 320, 240)
            for i in range(10):
                s.bild(np.full((240, 320, 4), 20 * i, np.uint8))
            s.fertig()
            assert os.path.getsize(v) > 500
            sage("Video geschrieben")
        # Das Fenster läuft in einem eigenen Prozess: Stürzt dort der Grafiktreiber eines Rechners ohne Bildschirm ab, bleibt das eine Warnung
        import subprocess

        from .kern.step_lader import _aufruf
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as o:
            z = os.path.join(o, "fenster.txt")
            r = subprocess.run(_aufruf("--fensterprobe", z), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=400,
                               creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
                               env={**os.environ, "QT_QPA_PLATFORM": "offscreen", "PYINSTALLER_SUPPRESS_SPLASH_SCREEN": "1"})
            text = open(z, encoding="utf-8").read().strip() if os.path.isfile(z) else ""
            if r.returncode == 0 or r.returncode == 1 and text:
                assert r.returncode == 0, "Das Fenster lässt sich nicht aufbauen:\n" + text
                sage(text)
            else:
                sage(f"WARNUNG: Fensterprobe auf diesem Rechner nicht möglich (Code {r.returncode})")
        sage("SELBSTTEST BESTANDEN")
        return 0
    except BaseException:  # noqa: BLE001
        sage("SELBSTTEST FEHLGESCHLAGEN\n" + traceback.format_exc())
        return 1


def _ohne_namen(ziel):
    """Quader mit eingefärbten Flächen ohne Namen, wie ihn fast jedes Platinenprogramm schreibt. Daran ist v1.0.0 abgestürzt."""
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
    from OCP.Quantity import Quantity_Color, Quantity_TypeOfColor
    from OCP.STEPCAFControl import STEPCAFControl_Writer
    from OCP.STEPControl import STEPControl_StepModelType
    from OCP.TCollection import TCollection_ExtendedString
    from OCP.TDocStd import TDocStd_Document
    from OCP.XCAFDoc import XCAFDoc_ColorType, XCAFDoc_DocumentTool

    from .kern.step_lader import _flaechen
    dok = TDocStd_Document(TCollection_ExtendedString("x"))
    kasten = BRepPrimAPI_MakeBox(40.0, 30.0, 1.6).Shape()
    XCAFDoc_DocumentTool.ShapeTool_s(dok.Main()).AddShape(kasten, False)
    for f in _flaechen(kasten):
        XCAFDoc_DocumentTool.ColorTool_s(dok.Main()).SetColor(f, Quantity_Color(0.0, 0.4, 0.1, Quantity_TypeOfColor.Quantity_TOC_sRGB),
                                                              XCAFDoc_ColorType.XCAFDoc_ColorSurf)
    w = STEPCAFControl_Writer()
    w.Transfer(dok, STEPControl_StepModelType.STEPControl_AsIs)
    w.Write(ziel)


def _paar(ziel):
    """Zwei übereinander gesteckte Platinen mit einem Steckverbinder dazwischen."""
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
    from OCP.gp import gp_Pnt
    from OCP.STEPCAFControl import STEPCAFControl_Writer
    from OCP.STEPControl import STEPControl_StepModelType
    from OCP.TCollection import TCollection_ExtendedString
    from OCP.TDataStd import TDataStd_Name
    from OCP.TDocStd import TDocStd_Document
    from OCP.XCAFDoc import XCAFDoc_DocumentTool
    dok = TDocStd_Document(TCollection_ExtendedString("x"))
    formen = XCAFDoc_DocumentTool.ShapeTool_s(dok.Main())
    for name, x, y, z, b, t, h in (("Basis", 0, 0, 0, 80, 60, 1.6), ("Aufsatz", 20, 20, 12.6, 50, 30, 1.6), ("J1", 22, 25, 1.6, 2.5, 20, 11), ("U1", 5, 5, 1.6, 6, 5, 1.5),
                                   ("U2", 60, 5, 1.6, 6, 5, 1.5), ("Q1", 40, 30, 14.2, 6, 5, 1.5)):
        m = formen.AddShape(BRepPrimAPI_MakeBox(gp_Pnt(x, y, z), float(b), float(t), float(h)).Shape(), False)
        TDataStd_Name.Set_s(m, TCollection_ExtendedString(name))
    w = STEPCAFControl_Writer()
    w.SetNameMode(True)
    w.Transfer(dok, STEPControl_StepModelType.STEPControl_AsIs)
    w.Write(ziel)


def fensterprobe(datei) -> int:
    """Baut das Fenster ohne Bildschirm und ohne Grafikkarte auf und füllt es mit einem Ergebnis; gezeichnet wird nichts."""
    try:
        from PySide6.QtCore import QLocale
        from PySide6.QtWidgets import QApplication
        from vtkmodules.vtkCommonCore import vtkObject

        from .app import ressource
        from .kern import ausrichten, modell, projekt, waermebild
        from .kern.rechnung import rechne
        from .kern.step_lader import lade_step
        vtkObject.GlobalWarningDisplayOff()
        QLocale.setDefault(QLocale(QLocale.Language.German, QLocale.Country.Germany))
        app = QApplication.instance() or QApplication([])
        from .ui import bericht
        from .ui.fenster import Hauptfenster
        from .ui.theme import stylesheet
        app.setStyleSheet(stylesheet(ressource("assets", "pfeil.png")))
        b = lambda n: ressource("beispiele", n)                                     # noqa: E731
        p = modell.platine_einfuegen(lade_step(b("Motorregler-Platine.stp")))
        h, _ = modell.teil_einfuegen(lade_step(b("Gehaeuse-92x62x33.stp")), "gehaeuse", p)
        next(t for t in p.teile if t.name == "Q1").leistung = 1.5
        bild = waermebild.lade(b("Motorregler-Waermebild.jpg"))
        f = Hauptfenster(ressource("assets", "icon.png"), ressource("beispiele"))
        f.p = projekt.Projekt(platine=p, anbau=[h], bild=bild, ecken=ausrichten.vorschlag(bild, p.teile[0], p.teile)[0], genauigkeit="schnell", dauer=600.0)
        f._modell_neu(True)
        f._alles_zeigen()
        f._simuliert(rechne(f.auftrag()))
        for w in ("luft", "fluss", "schnitt"):
            f.ansicht.schalten(w, True, False)
        for t in (0.0, 200.0, -1.0):
            f.ansicht.zeit_setzen(t)
            f.ansicht.weiter(0.03)
        for i in range(f.dg_wahl.count()):
            f.dg_wahl.setCurrentIndex(i)
            f._diagramm()
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as o:
            bericht.csv_schreiben(f, os.path.join(o, "werte.csv"))
        assert f.tabelle.t.rowCount() == len(p.teile) + 2 and f.punkte.rowCount() == 8 and "°C" in f.kacheln["max"].wert.text()
        text, code = f"Fenster aufgebaut: {f.urteil.text()}, höchstens {f.kacheln['max'].wert.text()}", 0
    except Exception:  # noqa: BLE001
        text, code = traceback.format_exc(), 1
    with open(datei, "w", encoding="utf-8") as q:
        q.write(text)
    sys.stdout.flush()
    os._exit(code)                                       # ohne Aufräumen beenden, das Ergebnis steht schon in der Datei
