"""Kühlkörper und Gehäuse, die schon in der STEP-Datei der Platine stecken, als solche markieren."""
import json
import zipfile

import baugruppe
import numpy as np
import pytest

from platinenthermik.kern import ausrichten, gitter, modell, projekt, quellen, waerme, waermebild
from platinenthermik.kern import werkstoffe as ws
from platinenthermik.kern.rechnung import Auftrag, rechne
from platinenthermik.kern.step_lader import lade_step
from platinenthermik.kern.umgebung import Umgebung


@pytest.fixture(scope="module")
def roh(tmp_path_factory):
    d = tmp_path_factory.mktemp("bg") / "regler.stp"
    baugruppe.schreiben(d)
    return lade_step(str(d))


@pytest.fixture(scope="module")
def roh_platte(tmp_path_factory):
    d = tmp_path_factory.mktemp("bg") / "regler.stp"
    baugruppe.schreiben(d, platte=True)
    return lade_step(str(d))


def teil(e, name):
    return next(t for t in e.teile if t.name == name)


def markiere(p, nummern, art="kuehlkoerper", vorher=()):
    ohne = np.concatenate([nummern, *(t.nummern for q in vorher for t in q.teile)])
    return modell.neu_ordnen(p, ohne), modell.herausloesen(p, nummern, art)


def test_ganzes_teil(roh):
    p = modell.platine_einfuegen(roh)
    teil(p, "Q2").leistung, teil(p, "Q2").werkstoff = 1.5, "Titan"
    block = teil(p, "Block")
    n, k = markiere(p, block.nummern)
    assert [t.name for t in n.teile] == [t.name for t in p.teile if t.name != "Block"]
    assert teil(n, "Q2").leistung == 1.5 and teil(n, "Q2").werkstoff == "Titan" and teil(n, "Q2").nr == teil(p, "Q2").nr
    assert k.art == k.teile[0].art == "kuehlkoerper" and k.teile[0].nr == block.nr and k.teile[0].werkstoff.startswith("Aluminium")
    np.testing.assert_allclose(k.kasten, block.kasten, atol=1e-9)                            # bleibt genau dort, wo er im CAD sitzt
    np.testing.assert_allclose(n.basis, p.basis)


def test_koerper_aus_einem_bauteil(roh):
    """Chip und Kühlkörper stecken im selben Bauteil: nur die angeklickten Körper herauslösen."""
    p = modell.platine_einfuegen(roh)
    u = teil(p, "U1")
    u.leistung, u.quelle = 3.0, "hand"
    a, b = u.kasten
    oben = modell.koerper_an(u, ((a[0] + b[0]) / 2 - 6, u.mitte[1], b[2]))                   # auf eine Rippe geklickt
    chip = modell.koerper_an(u, (u.mitte[0] - 7, u.mitte[1], 0.5))                           # auf die Seite des Chips
    assert oben != chip and len(u.nummern) == 6
    kk = modell.gleichfarbig(u, oben)                                                        # Grundplatte und vier Rippen in Kupferfarbe
    assert sorted(kk) == sorted(np.setdiff1d(u.nummern, [chip]))
    n, k = markiere(p, kk)
    v = teil(n, "U1")
    assert v.nummern.tolist() == [chip] and v.leistung == 3.0 and v.nr == u.nr
    assert v.kasten[1][2] == pytest.approx(1.2) and k.kasten[0][2] == pytest.approx(1.2)
    assert k.teile[0].name == "Kühlkörper U1"
    assert len(k.teile[0].volumen) == 5 and k.teile[0].werkstoff == "Kupfer blank"           # an der Farbe erkannt
    # Markierung aufheben: alles wie vorher
    z = modell.neu_ordnen(n, [], k.vorher)
    w = teil(z, "U1")
    assert sorted(w.nummern) == sorted(u.nummern) and w.leistung == 3.0 and w.nr == u.nr and w.werkstoff == u.werkstoff
    assert [t.name for t in z.teile] == [t.name for t in p.teile]


def test_kuehlplatte_statt_platine(roh_platte):
    """Eine Kühlplatte, größer als die Platine, trägt keine Bauteile. Wird sie doch einmal für die Platine gehalten, hilft das Markieren."""
    a, b = modell.platine_einfuegen(roh_platte).teile[0].kasten
    np.testing.assert_allclose(b - a, (80, 50, 1.6), atol=1e-3)
    platte = int(np.argmax(roh_platte.volumen))
    p = modell.platine_einfuegen(roh_platte, bretter=[[platte]])
    a, b = p.teile[0].kasten
    assert (b - a)[0] == pytest.approx(120)
    n, k = markiere(p, np.array([platte]))
    a, b = n.teile[0].kasten
    np.testing.assert_allclose(b - a, (80, 50, 1.6), atol=1e-3)
    assert abs(b[2]) < 1e-6 and {"Q1", "U1", "C1", "Block"} <= {t.name for t in n.teile}
    if not np.allclose(n.basis, p.basis):
        modell.mitziehen(k, p.basis, n.basis)
    assert k.kasten[1][2] == pytest.approx(a[2], abs=1e-6)                                    # liegt weiter unten an der Platine an
    np.testing.assert_allclose(k.kasten[1] - k.kasten[0], (120, 90, 3), atol=1e-3)


@pytest.mark.parametrize("dreh, schub", [((0, 0, 0), (3, -2, 1)), ((180, 0, 0), (0, 0, 5)), ((0, 0, 37), (10, 4, 0))])
def test_mitziehen(roh, dreh, schub):
    """Ändert sich die Lage der Platine, bleibt ein von Hand verschobener und gedrehter Kühlkörper an ihr hängen."""
    p = modell.platine_einfuegen(roh)
    k = modell.herausloesen(p, teil(p, "Block").nummern, "kuehlkoerper")
    k.versatz, k.drehung = np.array([4.0, -3.0, 2.0]), np.array([0.0, 0.0, 30.0])
    k.stellen()
    vorher = k.teile[0].dreiecke.copy()
    r = modell.drehmatrix(dreh)
    neu = np.hstack([r @ p.basis[:, :3], (r @ p.basis[:, 3] + schub)[:, None]])
    modell.mitziehen(k, p.basis, neu)
    np.testing.assert_allclose(k.teile[0].dreiecke, vorher @ r.T + schub, atol=1e-6)
    k.stellen()
    np.testing.assert_allclose(k.teile[0].dreiecke, vorher @ r.T + schub, atol=1e-6)


@pytest.mark.parametrize("name, erkannt", [("Heatsink 24x22", True), ("Kühlkörper", True), ("HS1", True), ("Block", False)])
def test_am_namen_erkannt(tmp_path, name, erkannt):
    baugruppe.schreiben(tmp_path / "a.stp", name)
    p, kk = modell.platine_mit_kuehlkoerpern(lade_step(str(tmp_path / "a.stp")))
    assert len(kk) == erkannt and ("Q1" in {t.name for t in p.teile})
    if erkannt:
        assert kk[0].teile[0].name == name and name not in {t.name for t in p.teile}


def test_halbleiter_mit_heatsink_im_namen(roh):
    from dataclasses import replace
    q = replace(roh, teile=[replace(t, typ="SOIC-8_HeatSink") if t.name == "Q1" else t for t in roh.teile])
    assert modell.kuehlkoerper_vorschlag(q) == []


def test_markierter_kuehlkoerper_kuehlt(roh):
    """Als Kühlkörper mit Wärmeleitpaste wirkt derselbe Körper besser als ausgeschaltet."""
    p = modell.platine_einfuegen(roh)
    n, k = markiere(p, teil(p, "Block").nummern)
    for q in ("Q1", "Q2", "Q3", "Q4"):
        teil(n, q).leistung = 0.8
    pr = projekt.Projekt(platine=n, anbau=[k])
    t = []
    for an in (True, False):
        k.teile[0].aktiv = an
        e = rechne(Auftrag(list(pr.teile), kontakte=pr.kontakte(), genauigkeit="schnell", bilder=4, stroemung=False))
        q = e.bilanz_ende
        assert q.konvektion + q.strahlung + q.auflage + q.lueftung == pytest.approx(3.2, rel=0.01)
        t.append(e.hoechst_ende[[x.name for x in pr.teile].index("Q1")])
        assert np.isfinite(e.hoechst_ende[len(n.teile)]) == an
    assert t[0] < t[1] - 10


def test_projekt_mit_markierung(roh, tmp_path):
    p = modell.platine_einfuegen(roh)
    n, k = markiere(p, teil(p, "Block").nummern)
    n2, k2 = markiere(n, teil(n, "U1").nummern[1:], vorher=[k])
    k.teile[0].werkstoff, k.kontakt, k.teile[0].aktiv = "Kupfer blank", "trocken verschraubt", False
    k.versatz = np.array([1.0, 2.0, 3.0])
    k.stellen()
    teil(n2, "Q3").leistung = 0.7
    pr = projekt.Projekt(platine=n2, anbau=[k, k2], fuehler=[projekt.Fuehler("T1", (0, 0, 0), k2.teile[0].nr)])
    projekt.sichern(pr, str(tmp_path / "a.thermik"))
    with zipfile.ZipFile(tmp_path / "a.thermik") as z:
        assert json.loads(z.read("projekt.json"))["format"] == 2 and sum(x.startswith("netze/") for x in z.namelist()) == 1
    q = projekt.laden(str(tmp_path / "a.thermik"))
    assert [t.name for t in q.teile] == [t.name for t in pr.teile] and [t.art for t in q.teile] == [t.art for t in pr.teile]
    for a, b in zip(q.teile, pr.teile):
        np.testing.assert_allclose(a.kasten, b.kasten, atol=1e-4)
        assert (a.werkstoff, a.leistung, a.aktiv) == (b.werkstoff, b.leistung, b.aktiv)
    assert q.anbau[0].aus_platine and q.anbau[0].kontakt == "trocken verschraubt" and q.fuehler[0].teil == q.anbau[1].teile[0].nr
    z = modell.neu_ordnen(q.platine, q.anbau[0].teile[0].nummern)                             # nach dem Öffnen lässt sich die Markierung aufheben
    assert len(teil(z, "U1").nummern) == 6


def test_projekt_ohne_markierung_bleibt_lesbar(roh, tmp_path):
    projekt.sichern(projekt.Projekt(platine=modell.platine_einfuegen(roh)), str(tmp_path / "a.thermik"))
    with zipfile.ZipFile(tmp_path / "a.thermik") as z:
        assert json.loads(z.read("projekt.json"))["format"] == 1


def test_waermebild_mit_verdeckter_quelle(roh):
    """Auf dem Foto verdeckt der Kühlkörper die Transistoren. Die Leistung muss trotzdem ihnen zugeordnet werden."""
    p = modell.platine_einfuegen(roh)
    n, k = markiere(p, teil(p, "Block").nummern)
    n, k2 = modell.neu_ordnen(n, np.concatenate([k.teile[0].nummern, teil(n, "U1").nummern[1:]])), k
    teile = [*n.teile, *k.teile]
    for q in ("Q1", "Q2", "Q3", "Q4"):
        teil(n, q).leistung = 0.75
    u = Umgebung()
    netz = waerme.Waermenetz(gitter.baue_gitter(teile, 40_000), teile, ws.Platinenaufbau(), u, {k.teile[0].nr: 1.7e-5})
    e = rechne(Auftrag(teile, kontakte={k.teile[0].nr: 1.7e-5}, genauigkeit="schnell", bilder=3, stroemung=False))
    netz = e.netz
    # Blick von oben, 4 Bildpunkte je Millimeter
    x, y = (np.arange(400) + 0.5) / 4 - 50, 35 - (np.arange(280) + 0.5) / 4
    gx, gy = np.meshgrid(x, y)
    z = quellen._oberste_zelle(netz, gx.ravel() * 1e-3, gy.ravel() * 1e-3, 1)
    temps = np.where(z >= 0, e.ende[np.maximum(z, 0)], 25.0).reshape(gx.shape)
    temps[(np.abs(gx) > 40) | (np.abs(gy) > 25)] = 25.0
    bild = waermebild.Waermebild("x.jpg", b"", temps.astype(np.float32))
    ecken = np.array([[(q[0] + 50) * 4, (35 - q[1]) * 4] for q in ausrichten.platinenecken(n.teile[0])])
    for t in teile:
        t.leistung = 0.0
    netz = waerme.Waermenetz(gitter.baue_gitter(teile, 60_000), teile, ws.Platinenaufbau(), u, {k.teile[0].nr: 1.7e-5})
    a = quellen.ermitteln(netz, bild, ausrichten.Ausrichtung(ecken, n.teile[0]), 25.0)
    unter = sum(a.leistungen.get(teil(n, q).nr, 0) for q in ("Q1", "Q2", "Q3", "Q4"))
    assert a.summe == pytest.approx(3.0, rel=0.12) and unter > 0.85 * a.summe
    assert k.teile[0].nr not in a.leistungen


def test_kontakte_wie_vorher(roh):
    """Die Übergänge zwischen den Teilen, Paar für Paar nachgerechnet."""
    p = modell.platine_einfuegen(roh)
    n, k = markiere(p, teil(p, "Block").nummern)
    n2, g = markiere(n, teil(n, "C1").nummern, "gehaeuse", [k])
    teile = [*n2.teile, *k.teile, *g.teile]
    netz = object.__new__(waerme.Waermenetz)
    netz.teile = teile
    netz._kontakte({k.teile[0].nr: 5e-5, g.teile[0].nr: 7e-4})
    i, j = len(n2.teile), len(n2.teile) + 1
    assert netz.kontakt[i, 0] == 5e-5 and netz.kontakt[0, i] == 5e-5 and netz.kontakt[i, j] == 5e-5 and netz.kontakt[j, 0] == 7e-4
    assert netz.kontakt[1, 0] == ws.ANBINDUNG[n2.teile[1].anbindung] and netz.kontakt[1, 2] == 1e-3 and netz.kontakt[1, 1] == 0
    np.testing.assert_allclose(netz.kontakt, netz.kontakt.T)


def test_ansicht_uebernimmt_unveraenderte_teile(roh):
    """Nach dem Markieren entsteht dieselbe 3D-Ansicht wie bei einem Neuaufbau, nur schneller."""
    from platinenthermik.ui.ansicht3d import vorbereiten
    p, vorrat = modell.platine_einfuegen(roh), {}
    vorbereiten(p.teile, vorrat)
    n, k = markiere(p, teil(p, "U1").nummern[1:])
    assert teil(n, "Q1").dreiecke is teil(p, "Q1").dreiecke and teil(n, "U1").dreiecke is not teil(p, "U1").dreiecke
    teile = [*n.teile, *k.teile]
    for a, b in zip(vorbereiten(teile, vorrat), vorbereiten(teile, {}), strict=True):
        assert a.art == b.art
        for feld in ("punkte", "normalen", "zellen", "kanten", "vt", "ct", "kt"):
            np.testing.assert_array_equal(getattr(a, feld), getattr(b, feld))
    z = modell.neu_ordnen(n, [], k.vorher)                                                   # und wieder zurück
    for a, b in zip(vorbereiten(z.teile, vorrat), vorbereiten(z.teile, {}), strict=True):
        np.testing.assert_array_equal(a.zellen, b.zellen)
        np.testing.assert_array_equal(a.punkte, b.punkte)
