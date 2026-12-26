"""Wärmerechnung gegen Lösungen, die sich von Hand ausrechnen lassen."""
import math

import numpy as np
import pytest

from platinenthermik.kern import gitter, waerme
from platinenthermik.kern import werkstoffe as ws
from platinenthermik.kern.kurve import Kurve
from platinenthermik.kern.modell import Teil
from platinenthermik.kern.rechnung import Auftrag, rechne
from platinenthermik.kern.umgebung import SIGMA, Umgebung, h_frei, h_platte


def quader(lo, hi):
    (a, b, c), (d, e, f) = lo, hi
    p = np.array([[a, b, c], [d, b, c], [d, e, c], [a, e, c], [a, b, f], [d, b, f], [d, e, f], [a, e, f]], float)
    n = [(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7), (0, 1, 5), (0, 5, 4), (1, 2, 6), (1, 6, 5), (2, 3, 7), (2, 7, 6), (3, 0, 4), (3, 4, 7)]
    return p[np.array(n)]


def teil(name, art, lo, hi, stoff, leistung=0.0, anbindung="Lötfläche (sehr gut)"):
    t = Teil(name, "", art, quader(lo, hi), np.zeros(12, int), np.array([np.prod(np.subtract(hi, lo))]), np.full((1, 3), -1.0), werkstoff=stoff)
    t.leistung, t.anbindung = leistung, anbindung
    return t


def netz(teile, umgebung, aufbau=None, zellen=30_000):
    return waerme.Waermenetz(gitter.baue_gitter(teile, zellen), teile, aufbau or ws.Platinenaufbau(), umgebung)


DAEMMUNG = Umgebung(ort="isoliert", daemm_dicke=10.0, daemm_k=0.10)            # überall derselbe Wärmeübergang (netz.u_daemm)


def test_waermeuebergang_im_mittel():
    """Alu-Platine mit gleichmäßiger Heizung: Übertemperatur = Leistung / (Übergang x Oberfläche)."""
    t = [teil("Platine", "platine", (-50, -30, -1.6), (50, 30, 0), "Alu-Kern (IMS)", 6.0)]
    a = ws.Platinenaufbau("Alu-Kern (IMS)", 35, lagen=1)
    n = netz(t, DAEMMUNG, a)
    z = n.stationaer([6.0], 20.0)
    f = 2 * 0.1 * 0.06 + 2 * (0.1 + 0.06) * 1.6e-3
    m = np.average(n.wandtemperatur(z.t, 20.0), weights=n.r_flaeche)
    assert m - 20 == pytest.approx(6.0 / (n.u_daemm * f), rel=0.01)
    b = n.bilanz(z, [6.0])
    assert b.konvektion + b.strahlung == pytest.approx(6.0, rel=1e-3)


def test_rippe():
    """Kupferstreifen, am linken Ende geheizt: Temperatur fällt wie cosh(m (L - x)) / cosh(m L)."""
    laenge, breite, d = 0.12, 0.02, 1.6e-3
    t = [teil("Platine", "platine", (0, -10, -1.6), (120, 10, 0), "FR4"), teil("Q1", "bauteil", (0, -10, 0), (3, 10, 1), "Kupfer blank", 1.0)]
    a = ws.Platinenaufbau("FR4", 70, lagen=2, deckung_oben=1.0, deckung_unten=1.0)
    n = netz(t, DAEMMUNG, a, 40_000)
    z = n.stationaer([0, 1.0], 20.0)
    kd = 2 * 70e-6 * ws.K_KUPFER + (d - 2 * 70e-6) * 0.36
    m = math.sqrt(2 * n.u_daemm * (1 + d / breite) / kd)          # Schmalkanten geben auch Wärme ab
    laenge += d / 2                                        # ebenso die Stirnseite (korrigierte Länge)
    x = np.array([0.03, 0.05, 0.07, 0.09, 0.11])
    i = n.zelle[:, 0]
    xm = n.g.mitten()[0]
    ist = np.array([z.t[n.platine_oben & (np.abs(xm[i] - q) < n.g.h)].mean() for q in x]) - 20
    soll = np.cosh(m * (laenge - x)) / math.cosh(m * (laenge - x[0])) * ist[0]
    assert ist == pytest.approx(soll, rel=0.03)
    # Fußpunkt: Leistung = k A m tanh(m L) x Übertemperatur, abzüglich dessen, was der Heizer selbst abgibt
    assert ist[0] == pytest.approx(1.0 / (kd * breite * m * math.tanh(m * laenge)) * math.cosh(m * (laenge - x[0])) / math.cosh(m * laenge), rel=0.12)


def test_erwaermung_ueber_die_zeit():
    """Fast gleichmäßig warme Platte: 1 - exp(-t / tau) mit tau = Wärmekapazität / Leitwert."""
    t = [teil("Platine", "platine", (-40, -30, -3), (40, 30, 0), "Kupfer-Kern (IMS)", 5.0)]
    a = ws.Platinenaufbau("Kupfer-Kern (IMS)", 35, lagen=1)
    n = netz(t, DAEMMUNG, a, 12_000)
    ende = n.stationaer([5.0], 20.0).t
    tau = n.cap.sum() / n.rand_leitwerte(np.full(len(n.r_zelle), 30.0), 20.0).sum()
    lauf = list(n.verlauf(lambda _: [5.0], lambda _: 20.0, 3 * tau, 30))
    for q in lauf[3::6]:
        assert (q.t.mean() - 20) / (ende.mean() - 20) == pytest.approx(1 - math.exp(-q.zeit / tau), abs=0.012)


def test_umgebungskurve():
    """Ohne Verlustleistung folgt die Platine einer Temperaturrampe mit der Verzögerung tau."""
    t = [teil("Platine", "platine", (-40, -30, -1.6), (40, 30, 0), "FR4")]
    n = netz(t, DAEMMUNG, None, 12_000)
    tau = n.cap.sum() / n.rand_leitwerte(np.full(len(n.r_zelle), 30.0), 20.0).sum()
    k = Kurve([0, 20 * tau], [20.0, 80.0])
    q = list(n.verlauf(lambda _: [0.0], k, 20 * tau, 40))[-1]
    assert q.t.mean() == pytest.approx(80 - 60 / 20, abs=0.25)


def test_strahlung_im_vakuum():
    """Einzelne warme Platte im Vakuum: Leistung = Emissionsgrad x Sigma x Fläche x (T⁴ - Tu⁴)."""
    t = [teil("Platine", "platine", (-50, -50, -1.6), (50, 50, 0), "Alu-Kern (IMS)", 8.0)]
    n = netz(t, Umgebung(ort="vakuum"), ws.Platinenaufbau("Alu-Kern (IMS)", 35, lagen=1), 12_000)
    z = n.stationaer([8.0], 25.0)
    f = 2 * 0.1 * 0.1 + 4 * 0.1 * 1.6e-3
    soll = (8.0 / (0.9 * SIGMA * f) + 298.15**4) ** 0.25 - 273.15
    assert float(z.t.mean()) == pytest.approx(soll, abs=0.5)


def test_uebergangszahlen():
    """Bekannte Größenordnungen: senkrechte Platte 10 cm bei 40 K rund 6, Luftstrom 1 m/s auf 10 cm rund 12 W/(m² K)."""
    assert h_frei(65.0, 25.0, 0.10, 0, 0) == pytest.approx(6.0, abs=0.8)
    assert h_frei(65.0, 25.0, 0.02, 1, 0) > 1.8 * h_frei(65.0, 25.0, 0.02, -1, 0)
    assert h_platte(1.0, 0.10, 40.0) == pytest.approx(12.3, abs=1.0)


def test_uebergangswiderstand():
    """Kühlkörper auf Bauteil: Temperatursprung = Wärmestrom x Widerstand / Fläche."""
    t = [teil("Platine", "platine", (-20, -20, -1.6), (20, 20, 0), "FR4"), teil("Q1", "bauteil", (-5, -5, 0), (5, 5, 2), "Kupfer blank", 3.0),
         teil("KK", "kuehlkoerper", (-20, -20, 2), (20, 20, 12), "Kupfer blank")]
    r = 2e-3
    n = waerme.Waermenetz(gitter.baue_gitter(t, 40_000), t, ws.Platinenaufbau(), DAEMMUNG, {t[2].nr: r})
    z = n.stationaer([0, 3.0, 0], 20.0)
    q = n.bilanz(z, [0, 3, 0]).je_teil[2]
    sprung = z.t[n.teil == 1].mean() - z.t[(n.teil == 2)].mean()
    assert sprung == pytest.approx(q * r / 1e-4, rel=0.05)


def test_ganze_rechnung_bilanz_und_gitter():
    t = [teil("Platine", "platine", (-40, -25, -1.6), (40, 25, 0), "FR4"), teil("U1", "bauteil", (-5, -5, 0), (5, 5, 1.2), "IC-Gehäuse (Epoxid)", 1.5)]
    e = rechne(Auftrag(t, genauigkeit="schnell", bilder=20))
    b = e.bilanz_ende
    assert b.konvektion + b.strahlung == pytest.approx(1.5, rel=2e-3)
    assert np.nanmax(e.hoechst[:, -1]) == pytest.approx(np.nanmax(e.hoechst_ende), abs=1.0)
    assert np.all(np.diff(e.hoechst[1]) > -0.05)
    fein = netz(t, Umgebung(), None, 150_000)
    assert float(fein.stationaer([0, 1.5], 25.0).t.max()) == pytest.approx(np.nanmax(e.hoechst_ende), abs=1.0)
    # Messen: im Bauteil heiß, darüber warme Luft, weit weg Umgebung
    assert e.messen((0, 0, 0.6e-3), -1) == pytest.approx(e.hoechst_ende[1], abs=1.5)
    assert e.messen((0, 0, 0.6e-3), -1) > e.messen((0, 0, 0.03), -1) > e.messen((0.3, 0, 0), -1) == 25.0
    assert abs(e.luft_ende.konvektion / b.konvektion - 1) < 0.6


def test_daemmung_um_kleinen_koerper():
    """Formfaktor eines gedämmten Würfels: dünne Schicht wie eine ebene Wand, dicke Schicht deutlich mehr."""
    t = [teil("Platine", "platine", (-50, -50, -4), (50, 50, 0), "Alu-Kern (IMS)", 1.0)]
    duenn = netz(t, Umgebung(ort="isoliert", daemm_dicke=1.0, daemm_k=0.035), ws.Platinenaufbau("Alu-Kern (IMS)", 35, lagen=1), 6000).u_daemm
    dick = netz(t, Umgebung(ort="isoliert", daemm_dicke=50.0, daemm_k=0.035), ws.Platinenaufbau("Alu-Kern (IMS)", 35, lagen=1), 6000).u_daemm
    assert duenn == pytest.approx(1 / (0.001 / 0.035 + 1 / 8), rel=0.08)
    assert 1.6 < dick / 0.7 < 3.0


def test_gerechnete_dauer_reicht():
    """Die automatisch gewählte Dauer erreicht den Endzustand, auch bei gut leitender Auflage."""
    t = [teil("Platine", "platine", (-40, -25, -1.6), (40, 25, 0), "FR4"), teil("U1", "bauteil", (-5, -5, 0), (5, 5, 1.2), "IC-Gehäuse (Epoxid)", 1.5)]
    for auflage in ("frei", "metall"):
        e = rechne(Auftrag(t, umgebung=Umgebung(auflage=auflage), genauigkeit="schnell", bilder=20, stroemung=False))
        assert np.nanmax(e.hoechst[:, -1]) == pytest.approx(np.nanmax(e.hoechst_ende), abs=0.8)
