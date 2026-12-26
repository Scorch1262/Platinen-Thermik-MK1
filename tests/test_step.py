"""Einlesen von STEP-Dateien: echte Eigenheiten der CAD-Programme, große Dateien, Abstürze des CAD-Kerns."""
import math
import os
import re
import subprocess
import sys
import textwrap
import time

import numpy as np
import pytest
from lochplatte import schreiben

from platinenthermik.kern import modell, step_gross, step_lader, step_merken
from platinenthermik.kern.step_eben import NichtEben, zerlegen
from platinenthermik.kern.step_lader import LadeFehler, lade_im_prozess, lade_step
from platinenthermik.kern.step_text import StepText, entschluesseln
from platinenthermik.selbsttest import _ohne_namen

WURZEL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
B = os.path.join(WURZEL, "beispiele", "Motorregler-Platine.stp")


def pakete(pfad, ordner, befehl=step_lader._aufruf, zahl=2):
    os.makedirs(ordner, exist_ok=True)
    return step_gross.lade(str(pfad), str(ordner), befehl, None, zahl)


def notizen(ordner):
    p = os.path.join(ordner, "protokoll.txt")
    return open(p, encoding="utf-8").read() if os.path.exists(p) else ""


@pytest.fixture(scope="module")
def ganz():
    return lade_step(B)


@pytest.fixture(scope="module")
def text():
    with open(B, encoding="latin-1") as f:
        return f.read()


def gleich(a, b, genau=0.02):
    assert [t.name for t in a.teile] == [t.name for t in b.teile]
    assert [len(t.koerper) for t in a.teile] == [len(t.koerper) for t in b.teile]
    np.testing.assert_allclose(a.volumen, b.volumen, rtol=genau, atol=1e-3)
    for p, q in zip(a.kaesten(), b.kaesten()):
        np.testing.assert_allclose(p, q, atol=0.03)
    np.testing.assert_allclose(a.farben, b.farben, atol=0.02)


def test_teile_ohne_namen(tmp_path):
    """Daran ist v1.0.0 bei jeder echten Platine abgestürzt."""
    _ohne_namen(str(tmp_path / "a.stp"))
    m = lade_im_prozess(str(tmp_path / "a.stp"), wege=("ganz",))
    assert len(m.volumen) == 1 and m.volumen[0] == pytest.approx(40 * 30 * 1.6, rel=1e-6)
    assert m.farben[0, 1] == pytest.approx(0.4, abs=0.01)                 # so hell wie im CAD, nicht linear umgerechnet
    n = pakete(tmp_path / "a.stp", tmp_path / "o")
    assert n.volumen[0] == pytest.approx(40 * 30 * 1.6, rel=1e-6)


def test_ohne_namen_am_stueck(tmp_path, text, ganz):
    t = re.sub(r"(MANIFOLD_SOLID_BREP\(')[^']*'", r"\1'", text)
    t = re.sub(r"(ADVANCED_FACE\(')[^']*'", r"\1'", t)
    (tmp_path / "a.stp").write_text(t, encoding="latin-1")
    m = lade_im_prozess(str(tmp_path / "a.stp"), wege=("ganz",))
    assert len(m.teile) == len(ganz.teile)


def test_pakete_wie_am_stueck(tmp_path, ganz):
    m = pakete(B, tmp_path / "o")
    gleich(m, ganz)
    assert m.ersetzt == 0 and notizen(tmp_path / "o") == ""


def test_schreibweise_solidworks(tmp_path, text, ganz):
    """SolidWorks lässt überall Leerzeichen: CARTESIAN_POINT ( 'NONE',  ( 1.0, 2.0, 3.0 ) )"""
    kopf, daten = text.split("DATA;", 1)
    daten = re.sub(r"(=\s*[A-Z_0-9]+)\(", r"\1 ( ", daten).replace(",(", ",  ( ")
    (tmp_path / "a.stp").write_text(kopf + "DATA;" + daten, encoding="latin-1")
    s = StepText.lesen(str(tmp_path / "a.stp"))
    teile = s.vom_typ("MANIFOLD_SOLID_BREP", "BREP_WITH_VOIDS")
    _, kasten = s.messen(teile)
    assert np.isfinite(kasten).all() and np.ptp(kasten, axis=1).max() > 10
    gleich(pakete(tmp_path / "a.stp", tmp_path / "o"), ganz)


def test_viele_bohrungen(tmp_path):
    """1500 Bohrungen kosteten den CAD-Kern 2,5 GB, 6000 mehr als 8 GB."""
    n = schreiben(tmp_path / "a.stp", 120, 80, 2500)
    t = time.time()
    m = lade_im_prozess(str(tmp_path / "a.stp"))
    assert time.time() - t < 90
    assert m.volumen[0] == pytest.approx((120 * 80 - n * math.pi * 0.09) * 1.6, rel=0.01)
    lo, hi = m.kaesten()
    np.testing.assert_allclose(hi[0] - lo[0], (120, 80, 1.6), atol=1e-3)
    p = modell.platine_einfuegen(m)
    a, b = p.teile[0].kasten
    np.testing.assert_allclose(b - a, (120, 80, 1.6), atol=1e-3)


def boeser_befehl(tmp_path, was):
    """Arbeiter, bei dem der CAD-Kern an einem Körper namens BOESE scheitert."""
    skript = tmp_path / "boese.py"
    skript.write_text(textwrap.dedent(f"""
        import os, sys, time
        sys.path.insert(0, {WURZEL!r})
        from platinenthermik.kern import step_gross as g
        lesen = g._form_lesen
        def neu(datei):
            with open(datei, "rb") as f:
                if b"BOESE" in f.read():
                    {was}
            return lesen(datei)
        g._form_lesen = neu
        a = sys.argv[sys.argv.index("--step-pakete") + 1:]
        sys.exit(g.arbeiter(a[0], int(a[1]), a[2]))
        """), encoding="utf-8")
    return lambda *a: [sys.executable, str(skript), *a]


def boese(tmp_path, text):
    """Ein Körper der Beispielplatine bekommt den Namen BOESE."""
    n = [m.start() for m in re.finditer(r"MANIFOLD_SOLID_BREP\('", text)][5]
    t = text[:n] + re.sub(r"\('[^']*'", "('BOESE'", text[n:], count=1)
    (tmp_path / "a.stp").write_text(t, encoding="latin-1")
    return tmp_path / "a.stp"


@pytest.mark.parametrize("was", ["os._exit(77)", "raise RuntimeError('kaputt')", "time.sleep(600)"])
def test_cad_kern_scheitert_an_einem_koerper(tmp_path, text, ganz, monkeypatch, was):
    monkeypatch.setattr(step_gross, "FRIST", (4.0, 0.0))
    m = pakete(boese(tmp_path, text), tmp_path / "o", boeser_befehl(tmp_path, was))
    assert m.ersetzt == 1 and "BOESE" in notizen(tmp_path / "o")
    assert [t.name for t in m.teile] == [t.name for t in ganz.teile]
    for p, q in zip(m.kaesten(), ganz.kaesten()):                         # der Quader sitzt an der richtigen Stelle
        np.testing.assert_allclose(p, q, atol=0.05)
    k = m.namen.index("BOESE")
    andere = np.arange(len(ganz.volumen)) != k
    np.testing.assert_allclose(m.volumen[andere], ganz.volumen[andere], rtol=0.02, atol=1e-3)


def test_abbrechen_beendet_alle_prozesse(tmp_path):
    schreiben(tmp_path / "a.stp", 200, 150, 9000)
    t = time.time()
    with pytest.raises(LadeFehler, match="Abgebrochen"):
        lade_im_prozess(str(tmp_path / "a.stp"), lambda: time.time() - t > 2)
    assert time.time() - t < 8
    if sys.platform.startswith("linux"):
        time.sleep(0.5)
        assert "--step-" not in subprocess.run(["ps", "-eo", "args"], capture_output=True, text=True).stdout


def test_absturz_wird_erklaert(tmp_path, monkeypatch):
    monkeypatch.setattr(step_lader, "protokolldatei", str(tmp_path / "x" / "protokoll.txt"))
    monkeypatch.setattr(step_lader, "_aufruf", lambda *a: [sys.executable, "-c", "import os; os._exit(9)"])
    with pytest.raises(LadeFehler, match="abgestürzt"):
        lade_im_prozess(B)
    assert "Motorregler-Platine.stp" in (tmp_path / "x" / "protokoll.txt").read_text(encoding="utf-8")


def test_abgeschnittene_datei(tmp_path, text):
    (tmp_path / "a.stp").write_text(text[:len(text) // 2], encoding="latin-1")
    with pytest.raises(LadeFehler, match="Ihr Ende fehlt"):
        lade_im_prozess(str(tmp_path / "a.stp"))


def test_merken(tmp_path, monkeypatch, ganz):
    monkeypatch.setattr(step_merken, "ordner", str(tmp_path / "merk"))
    step_lader.speichern(ganz, str(tmp_path / "netz.npz"))
    k = step_merken.schluessel(B)
    assert step_merken.holen(k, "a.stp") is None
    step_merken.ablegen(k, str(tmp_path / "netz.npz"))
    gleich(step_merken.holen(k, "a.stp"), ganz)
    (tmp_path / "merk" / (k + ".npz")).write_bytes(b"kaputt")
    assert step_merken.holen(k, "a.stp") is None


def test_zerlegen():
    w = np.linspace(0, 2 * np.pi, 12, endpoint=False)
    loch = lambda x, y, r: np.column_stack([x + r * np.cos(w), y + r * np.sin(w)])          # noqa: E731
    ecke = np.array([(0, 0), (10, 0), (10, 4), (4, 4), (4, 10), (0, 10)], float)            # L-Form
    ringe = [ecke, loch(2, 2, 1), loch(8, 2, 0.5), loch(2, 9.4, 0.5)]
    p, t = zerlegen(ringe)
    u, v = p[t][:, 1] - p[t][:, 0], p[t][:, 2] - p[t][:, 0]
    inhalt = np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]).sum() / 2
    vieleck = 0.5 * 12 * math.sin(2 * math.pi / 12)
    assert inhalt == pytest.approx(64 - vieleck * (1 + 0.25 + 0.25), rel=1e-6)
    with pytest.raises(NichtEben):
        zerlegen([np.array([(0, 0), (1, 0), (2, 0)], float)])


def test_texte():
    assert entschluesseln(b"L\\X2\\00F6\\X0\\tstop") == "Lötstop"
    assert entschluesseln(b"L\\X\\F6tstop") == "Lötstop"
    assert entschluesseln("Kühlkörper".encode()) == "Kühlkörper"
    assert entschluesseln("Kühlkörper".encode("latin-1")) == "Kühlkörper"
    assert entschluesseln(b"5'' Rohr") == "5' Rohr"


@pytest.mark.parametrize("name, typ, soll", [("0805-NO:C1", "", "C1"), ("U3", "QFN", "U3"), ("BOARD", "", ""), ("4P-254", "J73", "J73"), ("MSOP10:U1", "MSOP10", "U1")])
def test_kennzeichen(name, typ, soll):
    assert step_lader.kennzeichen(name, typ) == soll
