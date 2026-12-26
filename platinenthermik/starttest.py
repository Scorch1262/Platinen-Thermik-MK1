"""Probelauf mit Fenster für den Build: lädt das Beispiel, rechnet grob, zeichnet, nimmt ein kurzes Video auf.

Aufruf: Platinen-Thermik-MK1 --starttest <Ordner>. Dort liegen danach fenster.png, probe.mp4 und starttest.txt.
Bleibt das Programm hängen, beendet es sich nach vier Minuten und schreibt vorher auf, wo es steht.
"""
from __future__ import annotations

import faulthandler
import os
import sys
import time

GRENZE = 240      # s


def laufen(app, f, ordner) -> int:
    os.makedirs(ordner, exist_ok=True)
    t0 = time.time()
    protokoll = open(os.path.join(ordner, "starttest.txt"), "w", encoding="utf-8")
    faulthandler.dump_traceback_later(GRENZE, exit=True, file=protokoll)

    def sage(t):
        for z in (protokoll, sys.stdout):
            print(f"{time.time() - t0:6.1f} s  {t}", file=z, flush=True)
    meldungen = []

    def warte(fertig, sekunden):
        ende = time.time() + sekunden
        ruhig = 0
        while time.time() < ende and ruhig < 15:             # erst weiter, wenn auch keine Folgeaufgabe mehr ansteht
            app.processEvents()
            time.sleep(0.005)
            ruhig = ruhig + 1 if fertig() else 0
            if meldungen:
                raise RuntimeError("Das Programm meldet: " + meldungen[0])
        if not fertig():
            raise RuntimeError(f"nach {sekunden} s nicht fertig")
    try:
        import numpy as np
        from PySide6.QtGui import QImage

        from .ui import bildflaeche, fenster

        class Meldung(fenster.QMessageBox):                  # niemand kann hier ein Meldungsfenster schließen
            warning = staticmethod(lambda _f, _titel, text: meldungen.append(text))
        fenster.QMessageBox = Meldung
        rw = f.ansicht.rw
        sage(f"Fenster offen, {'Bild im Hintergrund' if bildflaeche.ALS_BILD else 'direkt im Fenster'}, "
             f"Bildschirm {f.devicePixelRatioF():.1f}-fach, {rw.GetClassName()}")
        if not rw.SupportsOpenGL():
            raise RuntimeError("OpenGL 3.2 ist auf diesem Rechner nicht verfügbar")
        f.geaendert = False
        f.beispiel(True)
        warte(lambda: f.arbeit is None and len(f.p.anbau) == 2, 90)
        sage(f"Beispiel geladen, {f.status.text()}, {f.abgleich and round(f.abgleich.summe, 2)} W aus dem Bild")
        f.reiter.setCurrentIndex(0)
        iren = f.ansicht.iren
        b, h = rw.GetSize()
        n = len(f.p.fuehler)
        f.k_setzen.setChecked(True)
        for y in (0.45, 0.5, 0.4, 0.55):
            if f.k_setzen.isChecked():
                iren.SetEventInformation(b // 2, int(h * y))
                iren.LeftButtonPressEvent()
                iren.LeftButtonReleaseEvent()
        assert len(f.p.fuehler) == n + 1, "Der Klick auf das Modell kommt nicht an"
        sage(f"Messpunkt {f.p.fuehler[-1].name} per Klick gesetzt")
        f.s_genau.waehle("schnell")
        f._ablauf_geaendert()
        f.simulieren()
        warte(lambda: f.arbeit is None, 150)
        assert f.erg is not None, "Kein Ergebnis"
        sage(f"Simulation: {f.urteil.text()}, höchstens {f.kacheln['max'].wert.text()}, {f.erg.dauer:.0f} s")
        f.b_spiel.setChecked(True)
        ab, t = f.ansicht.takt, time.time()
        while time.time() - t < 3:
            app.processEvents()
        n = f.ansicht.takt - ab
        f.b_spiel.setChecked(False)
        sage(f"Animation läuft mit {n / 3:.0f} Bildern je Sekunde")
        f._endzustand()
        q = os.path.join(ordner, "ansicht.png")
        f.ansicht.bild_speichern(q)
        im = QImage(q).convertToFormat(QImage.Format.Format_RGB888)
        a = np.frombuffer(im.constBits(), np.uint8)
        sage(f"3D-Bild {im.width()} x {im.height()}, Streuung der Helligkeit {a.std():.0f}")
        f.grab().save(os.path.join(ordner, "fenster.png"))
        assert n > 3 and a.std() > 8, "Die 3D-Ansicht bleibt leer oder steht"
        p = os.path.join(ordner, "probe.mp4")
        assert f.video_schreiben(p, groesse=(640, 360), sekunden=2, verlauf=True, drehen=True, beschriftung=True) and os.path.getsize(p) > 5000, "Das Video fehlt"
        sage(f"Video geschrieben, {os.path.getsize(p) / 1000:.0f} kB")
        from .ui import bericht
        p = os.path.join(ordner, "bericht.pdf")
        bericht.pdf_schreiben(f, p)
        bericht.csv_schreiben(f, os.path.join(ordner, "werte.csv"))
        assert os.path.getsize(p) > 20000
        sage("Bericht und Tabelle geschrieben")
        sage("STARTTEST BESTANDEN")
        code = 0
    except Exception as e:  # noqa: BLE001
        import traceback
        sage("STARTTEST FEHLGESCHLAGEN: " + "".join(traceback.format_exception(e)))
        code = 1
    f.geaendert = False
    faulthandler.cancel_dump_traceback_later()
    protokoll.close()
    return code
