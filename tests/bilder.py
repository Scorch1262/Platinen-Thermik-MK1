"""Rechnet Wärmebilder zu Platinen, wie eine Kamera sie von oben oder unten sieht."""
import numpy as np
from scipy.ndimage import gaussian_filter

from platinenthermik.kern import ausrichten, gitter, waerme, waermebild, werkstoffe
from platinenthermik.kern.quellen import _oberste_zelle
from platinenthermik.kern.umgebung import Umgebung


def aufnahme(teile, leistung, seite=1, marken=(), tu=23.0, zellen=60_000, breit=320, hoch=240):
    """Liefert (Wärmebild, wahre Ecken des Rahmens um alle Platinen, Wärmenetz, Lösung)."""
    g = gitter.baue_gitter(teile, zellen)
    n = waerme.Waermenetz(g, teile, werkstoffe.Platinenaufbau(), Umgebung())
    z = n.stationaer([leistung.get(t.name, 0) for t in teile], tu)
    bretter = [t for t in teile if t.art == "platine"]
    welt = ausrichten.platinenecken(bretter)
    m = 0.8 * min(breit / np.ptp(welt[:, 0]), hoch / np.ptp(welt[:, 1]))
    ecken = (welt - welt.mean(0)) * [m * seite, -m] + [breit / 2 + 4, hoch / 2 - 3]
    ecken = ecken + np.array([[-5, 3], [2, 5], [6, -2], [-2, -4.0]])                  # leichte Schräglage
    h = ausrichten.homographie(welt, ecken)
    yy, xx = np.mgrid[0:hoch, 0:breit] + 0.5
    p = ausrichten.abbilden(np.linalg.inv(h), np.stack([xx.ravel(), yy.ravel()], 1))
    c = _oberste_zelle(n, p[:, 0] * 1e-3, p[:, 1] * 1e-3, seite)
    drin = np.zeros(len(p), bool)
    for t in bretter:
        a, b = t.kasten
        drin |= (p >= a[:2]).all(1) & (p <= b[:2]).all(1)
    t = np.where(drin & (c >= 0), z.t[np.maximum(c, 0)], tu + 0.4).reshape(hoch, breit)
    t = gaussian_filter(t, 0.8) + np.random.default_rng(1).normal(0, 0.05, t.shape)
    bild = waermebild.Waermebild("x.jpg", b"", t.astype(np.float32))
    for name in marken:
        q = next(k for k in teile if k.name == name)
        x, y = ausrichten.abbilden(h, [q.mitte[:2]])[0]
        bild.marken.append(waermebild.Marke(name, float(x), float(y)))
    return bild, ecken, n, z
