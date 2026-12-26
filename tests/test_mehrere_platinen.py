"""Mehrere verbundene Platinen in einer STEP-Datei und die richtige Seite des Wärmebilds."""
import os

import numpy as np
import pytest

import baugruppe
from bilder import aufnahme
from platinenthermik.kern import ausrichten, gitter, modell, projekt, quellen, sicht, step_lader, waerme, waermebild
from platinenthermik.kern import werkstoffe as ws
from platinenthermik.kern.umgebung import Umgebung

FAELLE = {"gestapelt": baugruppe.gestapelt, "neben": baugruppe.neben, "versatz": lambda z: baugruppe.neben(z, 6.0), "klein": lambda z: baugruppe.neben(z, 0.0, 30),
          "winklig": baugruppe.winklig, "beidseitig": baugruppe.beidseitig}
LEISTUNG = {"gestapelt": {"U1": 0.4, "U5": 0.3, "Q1": 0.5}, "winklig": {"U1": 0.4, "U3": 0.3}, "beidseitig": {"U2": 0.05, "Q1": 0.4, "Q2": 0.3}}
NEBEN = {"U1": 0.4, "U3": 0.2, "Q2": 0.5}


@pytest.fixture(scope="module")
def modelle(tmp_path_factory):
    o, aus = tmp_path_factory.mktemp("paar"), {}

    def hole(name):
        if name not in aus:
            FAELLE[name](o / f"{name}.stp")
            aus[name] = modell.platine_einfuegen(step_lader.lade_step(str(o / f"{name}.stp")))
        return aus[name]
    return hole


def teil(e, name):
    return next(t for t in e.teile if t.name == name)


@pytest.mark.parametrize("name, erste, zweite, hoehe", [("gestapelt", (80, 60), (50, 30), 12.6), ("neben", (70, 50), (40, 50), 0.0), ("versatz", (70, 50), (40, 50), 6.0),
                                                        ("klein", (70, 50), (40, 30), 0.0)])
def test_zwei_platinen(modelle, name, erste, zweite, hoehe):
    e = modelle(name)
    a, b = e.bretter
    assert (a.name, b.name) == ("Platine 1", "Platine 2")
    np.testing.assert_allclose((a.kasten[1] - a.kasten[0])[:2], erste, atol=0.01)
    np.testing.assert_allclose((b.kasten[1] - b.kasten[0])[:2], zweite, atol=0.01)
    assert a.kasten[1][2] == pytest.approx(0, abs=1e-6) and b.kasten[1][2] == pytest.approx(hoehe, abs=0.01)
    for t in e.teile:                                      # nichts steht kopf, und jedes Bauteil gehört zu seiner Platine
        if t.name[0] in "UQ":
            brett = e.bretter[t.brett]
            assert t.kasten[0][2] == pytest.approx(brett.kasten[1][2], abs=0.01)
            assert t.brett == (1 if t.name[0] == "Q" else 0)


def test_senkrechte_platine(modelle):
    e = modelle("winklig")
    a, b = e.bretter
    assert abs(a.normale[2]) > 0.99 and abs(b.normale[2]) < 0.01
    assert teil(e, "Q1").brett == 1 and teil(e, "U1").brett == 0


def test_leitwert_der_stifte(modelle):
    """Zwei Leisten mit je sechs Stiften 0,64 x 0,64 mm von Lötstelle zu Lötstelle, von Hand nachgerechnet."""
    e = modelle("gestapelt")
    netz = waerme.Waermenetz(gitter.baue_gitter(e.teile, 30_000), e.teile, ws.Platinenaufbau(), Umgebung())
    assert netz.stege[0][2] == pytest.approx(waerme.K_STIFT * 12 * 0.64e-3**2 / ((11.0 + 14.2) / 2 * 1e-3), rel=0.02)


def test_spalt_zwischen_zwei_platinen():
    """Zwei gleich große Platinen ohne Stecker, 10 mm auseinander. Der Leitwert des Spalts ist von Hand nachgerechnet."""
    def platte(z, n):
        e = np.array([[x, y, q] for q in (z - 1.6, z) for x, y in ((-40, -30), (40, -30), (40, 30), (-40, 30))], float)
        f = [(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7), (0, 1, 5), (0, 5, 4), (1, 2, 6), (1, 6, 5), (2, 3, 7), (2, 7, 6), (3, 0, 4), (3, 4, 7)]
        return modell.Teil(f"Platine {n + 1}", "", "platine", e[np.array(f)], np.zeros(12, int), np.array([7680.0]), np.array([[0.1, 0.4, 0.2]]), werkstoff="FR4", brett=n)
    teile = [platte(0.0, 0), platte(11.6, 1)]
    g = gitter.baue_gitter(teile, 20_000)
    werte = {}
    for ort in ("ruhend", "vakuum", "wasser"):
        n = waerme.Waermenetz(g, teile, ws.Platinenaufbau(), Umgebung(ort=ort))
        werte[ort] = float(n.kg[n._nachbarn:].sum())
        assert not n.stege
    eps = n.eps[n.teil == 0][0]
    strahlung = 4 * 5.67e-8 * 330**3 / (2 / eps - 1) / (1 + 2 * 0.01 / 0.0048**0.5)
    assert werte["wasser"] == 0
    assert werte["vakuum"] == pytest.approx(0.0048 * strahlung, rel=0.01)
    assert werte["ruhend"] == pytest.approx(0.0048 * (strahlung + 0.027 / 0.010), rel=0.01)


@pytest.mark.parametrize("name", ["gestapelt", "neben", "winklig"])
def test_waerme_geht_ueber_den_stecker(modelle, name):
    """Nur die erste Platine wird geheizt. Die Bilanz stimmt, und die zweite erwärmt sich über die Stifte."""
    e = modelle(name)
    netz = waerme.Waermenetz(gitter.baue_gitter(e.teile, 40_000), e.teile, ws.Platinenaufbau(), Umgebung())
    assert len(netz.bretter) == 2 and len(netz.stege) == 1 and 0.01 < netz.stege[0][2] < 0.2
    z = netz.stationaer([1.0 if t.name == "U3" else 0.0 for t in e.teile], 25.0)
    b = netz.bilanz(z, [1.0 if t.name == "U3" else 0.0 for t in e.teile])
    assert b.konvektion + b.strahlung == pytest.approx(1.0, rel=0.01)
    erste, zweite = (float(z.t[netz.teil == n].mean()) for n in netz.bretter)
    assert erste > zweite > 25.5


def test_eigener_aufbau_je_platine(modelle):
    e = modelle("neben")
    alt = e.bretter[1].aufbau
    try:
        mittel = []
        for aufbau in (None, ws.Platinenaufbau("Alu-Kern (IMS)", lagen=1)):
            e.bretter[1].aufbau = aufbau
            netz = waerme.Waermenetz(gitter.baue_gitter(e.teile, 40_000), e.teile, ws.Platinenaufbau(), Umgebung())
            z = netz.stationaer([1.0 if t.name == "Q1" else 0.0 for t in e.teile], 25.0)
            b = z.t[netz.teil == netz.bretter[1]]
            mittel.append(float(b.max() - b.min()))
        assert mittel[1] < 0.35 * mittel[0]                # der Alukern verteilt die Wärme
    finally:
        e.bretter[1].aufbau = alt


@pytest.mark.parametrize("seite", [1, -1])
@pytest.mark.parametrize("name", list(FAELLE))
def test_bild_liegt_auf_der_richtigen_seite(modelle, name, seite):
    """Mit benannten Messpunkten: Seite, Rahmen um alle Platinen und Verlustleistungen stimmen."""
    e = modelle(name)
    p = LEISTUNG.get(name, NEBEN)
    bild, ecken, _, _ = aufnahme(e.teile, p, seite, list(p)[:3])
    gefunden, grund = ausrichten.seite_vorschlag(bild, e.bretter, e.teile)
    assert gefunden == seite and "erkannt" in grund
    v, _ = ausrichten.vorschlag(bild, e.bretter, e.teile, seite)
    assert np.linalg.norm(v - ecken, axis=1).max() < 5 and ausrichten.seite_aus_ecken(v) == seite
    lage = ausrichten.Ausrichtung(v, e.bretter, seite)
    teile = [*e.teile, *quellen.fehlende_quellen(bild, lage, e.teile, 23.0)]
    assert len(teile) == len(e.teile)                      # die Wärme kommt aus bekannten Bauteilen, auch wenn sie auf der anderen Seite sitzen
    netz = waerme.Waermenetz(gitter.baue_gitter(teile, 60_000), teile, ws.Platinenaufbau(), Umgebung())
    a = quellen.ermitteln(netz, bild, lage, 23.0)
    assert a.summe == pytest.approx(sum(p.values()), rel=0.08)
    for n, w in p.items():
        assert a.leistungen.get(teil(e, n).nr, 0.0) == pytest.approx(w, abs=0.05)


@pytest.mark.parametrize("name", ["gestapelt", "neben", "versatz", "klein", "winklig"])
def test_rahmen_ohne_namen(modelle, name):
    """Ohne Messpunkte: Der Rahmen umfasst beide Platinen, auch wenn sie im Bild zwei getrennte Flecken sind."""
    e = modelle(name)
    bild, ecken, _, _ = aufnahme(e.teile, LEISTUNG.get(name, NEBEN))
    v, _ = ausrichten.vorschlag(bild, e.bretter, e.teile, 1)
    assert np.linalg.norm(v - ecken, axis=1).max() < 5
    assert ausrichten.seite_vorschlag(bild, e.bretter, e.teile)[0] == 1


def test_rahmen_um_die_ganze_platine_bei_oertlicher_waerme():
    """Eine große Platine ist nur in einer Ecke warm. Früher lag der Rahmen dann bloß um diese Ecke."""
    q = np.array([[0, 0, 0], [80, 0, 0], [80, 60, 0], [0, 0, 0], [80, 60, 0], [0, 60, 0]], float).reshape(2, 3, 3)
    unten = q[:, ::-1] - [0, 0, 1.6]
    t = modell.Teil("Platine", "", "platine", np.concatenate([q, unten]), np.zeros(4, int), np.array([7680.0]), np.array([[0.1, 0.4, 0.2]]))
    y, x = np.mgrid[0:240, 0:320] + 0.5
    innen = (x > 40) & (x < 280) & (y > 30) & (y < 210)
    temps = 23 + innen * (1.2 + 40 * np.exp(-np.hypot(x - 70, y - 180) / 25)) + np.random.default_rng(3).normal(0, 0.05, x.shape)
    v, _ = ausrichten.vorschlag(waermebild.Waermebild("x.jpg", b"", temps.astype(np.float32)), [t], [t], 1)
    np.testing.assert_allclose([v.min(0), v.max(0)], [[40, 30], [280, 210]], atol=4)


def test_andere_seite_laesst_den_rahmen_stehen(modelle):
    e = modelle("klein")
    bild, ecken, _, _ = aufnahme(e.teile, NEBEN)
    for s in (1, -1):
        q = ausrichten.andere_seite(ecken, bild, e.bretter, e.teile, s)
        assert ausrichten.seite_aus_ecken(q) == s
        assert {tuple(p) for p in q} == {tuple(p) for p in ecken}
    np.testing.assert_allclose(ausrichten.andere_seite(ecken, bild, e.bretter, e.teile, 1), ecken)


def test_verdeckte_stellen(modelle):
    """Unter der oberen Platine sieht die Kamera nichts, dicht aufliegende Bauteile werfen keinen Rand."""
    e = modelle("gestapelt")
    a, b = e.bretter
    x, y = np.meshgrid(np.linspace(-39, 39, 79), np.linspace(-29, 29, 59))
    p = np.stack([x.ravel(), y.ravel(), np.zeros(x.size)], 1)
    unter = ((p[:, :2] > b.kasten[0][:2] + 0.3) & (p[:, :2] < b.kasten[1][:2] - 0.3)).all(1)
    frei = ((p[:, :2] < b.kasten[0][:2] - 0.3) | (p[:, :2] > b.kasten[1][:2] + 0.3)).any(1)
    v = sicht.verdeckt(p, np.zeros(len(p), int), e.teile, 1)
    assert v[unter].all() and not v[frei].any()
    assert not sicht.verdeckt(p - [0, 0, 1.6], np.zeros(len(p), int), e.teile, -1).any()
    q = np.array([[*b.mitte[:2], b.kasten[0][2]]])         # Unterseite der oberen Platine, von unten gesehen
    assert sicht.verdeckt(q, [e.teile.index(b)], e.teile, -1).all()
    assert len(sicht.umrisslinien(a)) >= 4 and np.abs(np.ptp(sicht.umrisslinien(b).reshape(-1, 2), 0) - [50, 30]).max() < 0.01


def test_kamera_sieht_nicht_durch_die_platine(modelle):
    e = modelle("gestapelt")
    b, u = e.bretter[1], teil(e, "U1")
    assert modell.teil_unter(e.teile, *u.mitte[:2], 1) is u
    assert modell.teil_unter(e.teile, *u.mitte[:2], -1) is None and modell.teil_dahinter(e.teile, *u.mitte[:2], -1) is u
    assert modell.brett_unter(e.bretter, *b.mitte[:2], 1) is b and modell.brett_unter(e.bretter, *b.mitte[:2], -1) is e.bretter[0]


def test_von_hand_zuordnen_und_speichern(modelle, tmp_path):
    e = modelle("gestapelt")
    eins = modell.neu_ordnen(e, (), (), [e.bretter[0].nummern])
    assert len(eins.bretter) == 1 and eins.bretter[0].name == "Platine" and len(eins.teile) == len(e.teile)
    zwei = modell.neu_ordnen(eins, (), (), [t.nummern for t in e.bretter])
    assert [t.name for t in zwei.teile] == [t.name for t in e.teile]
    zwei.bretter[1].aufbau = ws.Platinenaufbau("Alu-Kern (IMS)", lagen=1)
    z = os.path.join(tmp_path, "paar.thermik")
    projekt.sichern(projekt.Projekt(platine=zwei, rahmen=1, seite=-1), z)
    p = projekt.laden(z)
    assert [(t.name, t.brett) for t in p.platine.teile] == [(t.name, t.brett) for t in zwei.teile]
    assert p.platine.bretter[1].aufbau.traeger == "Alu-Kern (IMS)" and p.platine.bretter[0].aufbau is None
    assert p.rahmen == 1 and p.seite == -1
