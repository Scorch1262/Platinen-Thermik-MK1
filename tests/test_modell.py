"""STEP-Dateien, Erkennung der Platine, Platzierung, Wärmebild, Ausrichtung und Rückrechnung."""
import json
import os

import numpy as np
import pytest

from platinenthermik.kern import ausrichten, gitter, modell, quellen, stroemung, waerme, waermebild
from platinenthermik.kern import werkstoffe as ws
from platinenthermik.kern.kurve import Kurve, KurvenFehler, aus_text
from platinenthermik.kern.step_lader import LadeFehler, lade_im_prozess, lade_step
from platinenthermik.kern.umgebung import Umgebung

WURZEL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
B = os.path.join(WURZEL, "beispiele")


@pytest.fixture(scope="module")
def roh():
    return lade_im_prozess(os.path.join(B, "Motorregler-Platine.stp"))


def test_platine_erkannt(roh):
    p = modell.platine_einfuegen(roh)
    a, b = p.teile[0].kasten
    assert p.teile[0].art == "platine" and np.allclose(b - a, [80, 50, 1.6], atol=1e-3) and abs(b[2]) < 1e-6
    n = {t.name: t for t in p.teile}
    assert {"Q1", "U1", "L1", "D1", "R1", "C10", "J1"} <= set(n)
    assert n["Q1"].werkstoff.startswith("Leistungshalbleiter") and n["J1"].werkstoff.startswith("Steckverbinder")
    assert len(n["U2"].volumen) == 9 and sum(bool(s) for s in n["U2"].stoffe) == 8           # acht Beinchen aus Metall


@pytest.mark.parametrize("dreh", [(90, 0, 0), (0, 90, 0), (180, 0, 0), (0, 0, 37), (30, 20, 10)])
def test_platine_in_jeder_lage(roh, dreh):
    from dataclasses import replace
    r = modell.drehmatrix(dreh)
    q = replace(roh, dreiecke=roh.dreiecke @ r.T + [12, -340, 77])
    p = modell.platine_einfuegen(q)
    a, b = p.teile[0].kasten
    assert b[2] - a[2] == pytest.approx(1.6, abs=0.01) and abs(b[2]) < 0.01
    hoch = [t for t in p.teile if t.name == "C10"][0].kasten
    assert hoch[1][2] == pytest.approx(10.2, abs=0.05)                                       # Bestückung zeigt nach oben


def test_kuehlkoerper_und_gehaeuse(roh):
    p = modell.platine_einfuegen(roh)
    k, passt = modell.teil_einfuegen(lade_step(os.path.join(B, "Kuehlkoerper-30x30x15.stp")), "kuehlkoerper", p)
    assert not passt and np.allclose(modell.kontaktseite(k), [0, 0, -1])
    modell.aufsetzen(k, (11.5, 4.5, 1.0), (0, 0, 1))
    assert k.kasten[0][2] == pytest.approx(1.0) and np.allclose(((k.kasten[0] + k.kasten[1]) / 2)[:2], [11.5, 4.5])
    modell.aufsetzen(k, (5, 5, -1.6), (0, 0, -1))                                            # von unten an die Platine
    assert k.kasten[1][2] == pytest.approx(-1.6) and k.kasten[0][2] == pytest.approx(-16.6)
    h, passt = modell.teil_einfuegen(lade_step(os.path.join(B, "Gehaeuse-92x62x33.stp")), "gehaeuse", p)
    assert passt and len(h.teile) == 2


def test_winkel_umkehrbar():
    for w in ((10, 20, 30), (90, 0, 45), (-90, 0, 0), (0, 90, 0), (180, 0, 90)):
        m = modell.drehmatrix(w)
        assert np.allclose(modell.drehmatrix(modell.winkel(m)), m, atol=1e-9)


def test_keine_step_datei(tmp_path):
    q = tmp_path / "kaputt.stp"
    q.write_text("das ist nichts")
    with pytest.raises(LadeFehler):
        lade_im_prozess(str(q))


def test_gehaeuse_ist_dicht(roh):
    """Im geschlossenen Gehäuse entsteht ein Luftraum, und durch die 2 mm dünne Wand strömt nichts."""
    p = modell.platine_einfuegen(roh)
    h, _ = modell.teil_einfuegen(lade_step(os.path.join(B, "Gehaeuse-92x62x33.stp")), "gehaeuse", p)
    teile = p.teile + h.teile
    g = gitter.baue_gitter(teile, 30_000)
    assert set(np.unique(g.bereich)) == {0, 1, 2}
    n = waerme.Waermenetz(g, teile, ws.Platinenaufbau(), Umgebung())
    s = stroemung.Stroemung(g, n.idx, Umgebung(), 40_000)
    t = np.full(n.n, 40.0)
    t[(n.teil >= 0) & (n.teil < len(p.teile))] = 70.0
    f = s.rechne(t, 25.0, 0.8)
    assert f.lueftung[2] == 0.0 and f.nusselt[2] >= 1.0
    innen = f.t[f.luft == 2]
    assert 40 < innen.mean() < 71 and f.t[f.luft == 1].max() < 41


def test_wind_kommt_durch(roh):
    p = modell.platine_einfuegen(roh)
    u = Umgebung(ort="luftstrom", tempo=2.0, richtung="+x")
    n = waerme.Waermenetz(gitter.baue_gitter(p.teile, 25_000), p.teile, ws.Platinenaufbau(), u)
    f = stroemung.Stroemung(n.g, n.idx, u, 40_000).rechne(np.full(n.n, 60.0), 25.0, 0.4)
    nx = f.v.shape[1]
    zu, ab = f.v[0, 1].mean(), f.v[0, nx - 2].mean()
    assert zu == pytest.approx(2.0, rel=0.05) and ab == pytest.approx(2.0, rel=0.25)


# ------------------------------------------------------------------ Wärmebild
@pytest.fixture(scope="module")
def bild():
    return waermebild.lade(os.path.join(B, "Motorregler-Waermebild.jpg"))


def test_messpunkte_aus_begleitdatei(bild):
    assert bild.radiometrisch and bild.herkunft == "Wärmebild-Studio"
    assert [m.name for m in bild.marken][:5] == ["Q1", "Q2", "Q3", "Q4", "U1"]
    assert 70 < bild.wert(bild.marken[0]) < 82


def test_gewoehnliches_bild(bild, tmp_path):
    """Dasselbe Bild ohne Rohdaten: Palette erkennen und aus den Farben auf wenige Grad genau zurückrechnen."""
    from PIL import Image
    a, b = bild.spanne()
    q = tmp_path / "nur_farben.jpg"
    Image.fromarray(bild.bild("Eisen", a, b)).save(q, quality=92)
    w = waermebild.lade(str(q))
    assert not w.radiometrisch and w.palette == "Eisen" and not w.marken
    w.grenzen = (a, b)
    w.neu_rechnen()
    assert np.abs(w.temps - bild.temps).mean() < 1.0


def test_farbbalken():
    from platinenthermik.kern import paletten
    lut = paletten.lut("Regenbogen")
    streifen = np.zeros((256, 40, 3), np.uint8)
    streifen[:, 10:30] = lut[::-1, None]
    t = waermebild.skala_aus_streifen(streifen, 12, 0, 27, 255)
    assert np.abs(t - lut).max() < 2


@pytest.mark.parametrize("mit_namen", [True, False])
def test_ausrichtung(roh, bild, mit_namen):
    from copy import copy
    p = modell.platine_einfuegen(roh)
    b = copy(bild)
    if not mit_namen:
        b.marken = [waermebild.Marke(f"P{i}", m.x1, m.y1) for i, m in enumerate(bild.marken)]
    e, _ = ausrichten.vorschlag(b, p.teile[0], p.teile)
    assert np.abs(e - [[33.0, 203.0], [283.0, 211.0], [292.0, 52.0], [40.0, 41.0]]).max() < 3


def test_leistungen_aus_dem_bild(roh, bild):
    """Die im Beispielbild steckenden Verlustleistungen werden wiedergefunden."""
    from beispielbild_erzeugen import LEISTUNG, TU
    p = modell.platine_einfuegen(roh)
    e, _ = ausrichten.vorschlag(bild, p.teile[0], p.teile)
    n = waerme.Waermenetz(gitter.baue_gitter(p.teile, 45_000), p.teile, ws.Platinenaufbau(), Umgebung())
    a = quellen.ermitteln(n, bild, ausrichten.Ausrichtung(e, p.teile[0]), TU)
    assert a.summe == pytest.approx(sum(LEISTUNG.values()), rel=0.05) and a.streuung < 1.0
    for t in p.teile:
        if t.name in LEISTUNG and LEISTUNG[t.name] > 0.15:
            assert a.leistungen[t.nr] == pytest.approx(LEISTUNG[t.name], rel=0.2), t.name
    for q in a.punkte:
        assert abs(q.gemessen - q.gerechnet) < 1.5


def test_unbekanntes_bauteil_bekommt_ersatzquelle(roh, bild):
    """Fehlt ein warmes Bauteil in der STEP-Datei, entsteht am Messpunkt eine Ersatzquelle mit ähnlicher Leistung."""
    from beispielbild_erzeugen import LEISTUNG, TU
    p = modell.platine_einfuegen(roh)
    teile = [t for t in p.teile if t.name != "R1"]
    e, _ = ausrichten.vorschlag(bild, p.teile[0], p.teile)
    lage = ausrichten.Ausrichtung(e, p.teile[0])
    neu = quellen.fehlende_quellen(bild, lage, teile, TU)
    assert [t.name for t in neu] == ["R1"]
    teile += neu
    n = waerme.Waermenetz(gitter.baue_gitter(teile, 45_000), teile, ws.Platinenaufbau(), Umgebung())
    a = quellen.ermitteln(n, bild, lage, TU)
    assert a.leistungen[neu[0].nr] == pytest.approx(LEISTUNG["R1"], rel=0.35)


def test_kaputte_begleitdatei():
    with pytest.raises(waermebild.BildFehler):
        waermebild.lade(os.path.join(B, "Motorregler-Waermebild.jpg"), json.dumps({"falsch": 1}))


# ------------------------------------------------------------------ Kurven
def test_kurve_lesen():
    k = aus_text("Zeit [min];Temperatur\n0;20,5\n10;60\n20;60\n")
    assert k.zeit == [0, 600, 1200] and k(300) == pytest.approx(40.25)
    assert aus_text("0 20\n60 40").wert == [20, 40]
    assert aus_text("0,20\n60,40").zeit == [0, 60]
    with pytest.raises(KurvenFehler):
        aus_text("Hallo")


def test_kurve_periode_und_stufen():
    k = Kurve([0, 10], [100, 0], stufen=True, periode=20)
    assert [k(t) for t in (0, 5, 12, 25, 33)] == [100, 100, 0, 100, 0]
    assert Kurve.aus_dict(k.als_dict()) == k


def test_projekt_hin_und_zurueck(roh, bild, tmp_path):
    from platinenthermik.kern import projekt
    p = projekt.Projekt(platine=modell.platine_einfuegen(roh), bild=bild)
    k, _ = modell.teil_einfuegen(lade_step(os.path.join(B, "Kuehlkoerper-30x30x15.stp")), "kuehlkoerper", p.platine)
    modell.aufsetzen(k, (5, 5, -1.6), (0, 0, -1))
    k.kontakt = "Wärmeleitpad (0,5 mm, 3 W/mK)"
    p.anbau.append(k)
    p.ecken = np.array([[1.0, 2], [3, 4], [5, 6], [7, 8]])
    p.platine.teile[1].leistung = 1.25
    p.eigene["Eigenes"] = ws.Werkstoff("Eigenes", 3.0, 1000, 1000, 0.5)
    p.umgebung = Umgebung(ort="luftstrom", tempo=2.5, temperatur=Kurve([0, 60], [10, 40]))
    p.zusatz.append(quellen.ersatzquelle("X1", 3, 4, 1, p.platine.teile[0]))
    p.fuehler.append(projekt.Fuehler("T1", (1, 2, 3), p.platine.teile[1].nr))
    ziel = str(tmp_path / "probe.thermik")
    projekt.sichern(p, ziel)
    q = projekt.laden(ziel)
    assert np.allclose(q.anbau[0].kasten, k.kasten, atol=1e-3) and q.anbau[0].kontakt == k.kontakt
    assert q.platine.teile[1].leistung == 1.25 and q.umgebung == p.umgebung and q.eigene == p.eigene
    assert [m.name for m in q.bild.marken] == [m.name for m in bild.marken] and np.allclose(q.bild.temps, bild.temps)
    assert q.fuehler[0].teil == q.platine.teile[1].nr and q.zusatz[0].name == "X1"
    with open(ziel, "wb") as f:
        f.write(b"nix")
    with pytest.raises(projekt.ProjektFehler):
        projekt.laden(ziel)
