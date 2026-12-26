"""Rechnet das Wärmebild zur Beispielplatine und speichert es als radiometrisches FLIR-JPEG samt Messpunkten (.wbs.json).

Die Verlustleistungen sind bekannt (LEISTUNG), damit lässt sich prüfen, ob das Programm sie aus dem Bild wiederfindet.
Aufruf: python tools/beispielbild_erzeugen.py
"""
import io
import json
import os
import struct
import sys

import numpy as np
from PIL import Image

WURZEL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, WURZEL)

from platinenthermik.kern import gitter, modell, paletten, waerme, werkstoffe  # noqa: E402
from platinenthermik.kern.ausrichten import abbilden, homographie  # noqa: E402
from platinenthermik.kern.flir import FlirImage, ObjectParams  # noqa: E402
from platinenthermik.kern.step_lader import lade_step  # noqa: E402
from platinenthermik.kern.umgebung import Umgebung  # noqa: E402

LEISTUNG = {"Q1": 0.62, "Q2": 0.62, "Q3": 0.40, "Q4": 0.40, "U1": 0.30, "U2": 0.09, "L1": 0.42, "D1": 0.22, "R1": 0.30}
TU = 23.0
R1, R2, B, F, O = 21106.77, 0.012545258, 1501.0, 1.0, -7340.0
BREIT, HOCH = 320, 240


def camera_info(p, model=b"Beispielkamera"):
    rec = bytearray(0x470)
    struct.pack_into("<H", rec, 0, 2)
    for off, v in ((0x20, p.emissivity), (0x24, p.distance), (0x28, p.refl_temp + 273.15), (0x2C, p.atm_temp + 273.15), (0x30, p.ext_optics_temp + 273.15),
                   (0x34, p.ext_optics_trans), (0x3C, p.humidity), (0x58, R1), (0x5C, B), (0x60, F), (0x70, 0.006569), (0x74, 0.01262), (0x78, -0.002276),
                   (0x7C, -0.00667), (0x80, 1.9), (0x90, 423.15), (0x94, 253.15), (0x1B4, 24.0), (0x30C, R2)):
        struct.pack_into("<f", rec, off, v)
    rec[0xD4:0xD4 + len(model)] = model
    struct.pack_into("<i", rec, 0x308, int(O))
    struct.pack_into("<IIh", rec, 0x384, 1767260400, 0, -60)
    return bytes(rec)


def rohwerte(t, p):
    """Temperatur -> Rohwert über die Umkehrung der Kennlinie."""
    r = np.arange(1, 65535, 7, dtype=np.float64)[None]
    k = FlirImage("", np.zeros((1, 1), np.uint16), R1, R2, B, F, O, params=p)
    tk = k.temperatures(p, r)[0]
    ok = np.isfinite(tk) & (tk > -60) & (tk < 400)
    o = np.argsort(tk[ok])
    return np.clip(np.interp(t, tk[ok][o], r[0][ok][o]), 0, 65535).round().astype(np.uint16)


def flir_jpeg(pfad, t, p, palette="Eisen"):
    raw = rohwerte(t, p)
    kopf = bytearray(0x20)
    struct.pack_into("<HHH", kopf, 0, 2, t.shape[1], t.shape[0])
    b = io.BytesIO()
    Image.fromarray(raw.byteswap()).save(b, "PNG")
    saetze = [(0x01, bytes(kopf) + b.getvalue()), (0x20, camera_info(p))]
    h = bytearray(0x40)
    h[0:4] = b"FFF\x00"
    struct.pack_into(">III", h, 0x14, 100, 0x40, len(saetze))
    ab, verz, daten = 0x40 + len(saetze) * 0x20, bytearray(), bytearray()
    for art, d in saetze:
        e = bytearray(0x20)
        struct.pack_into(">HHIIII", e, 0, art, 1, 100, 1, ab + len(daten), len(d))
        verz += e
        daten += d
    fff = bytes(h) + bytes(verz) + bytes(daten)
    b = io.BytesIO()
    Image.fromarray(paletten.colorize(t.astype(np.float32), float(t.min()), float(t.max()), palette)).save(b, "JPEG", quality=92)
    jpg = b.getvalue()
    teile = [fff[i:i + 65000] for i in range(0, len(fff), 65000)]
    seg = b""
    for i, c in enumerate(teile):
        q = b"FLIR\x00\x01" + bytes([i, len(teile) - 1]) + c
        seg += b"\xff\xe1" + struct.pack(">H", len(q) + 2) + q
    with open(pfad, "wb") as f:
        f.write(jpg[:2] + seg + jpg[2:])


def szene(platine, leistung, tu, zellen=160_000, umgebung=None, aufbau=None, ecken=None, rauschen=0.06, saat=1):
    """Temperaturbild der Platine von oben, wie es eine Kamera in leichter Schräglage sieht. Liefert (Bild, Abbildung Platine -> Bild)."""
    from scipy.ndimage import gaussian_filter
    from platinenthermik.kern.quellen import _oberste_zelle
    u = umgebung or Umgebung()
    g = gitter.baue_gitter(platine.teile, zellen)
    n = waerme.Waermenetz(g, platine.teile, aufbau or werkstoffe.Platinenaufbau(), u)
    z = n.stationaer([leistung.get(t.name, 0) for t in platine.teile], tu)
    a, b = platine.teile[0].kasten
    welt = np.array([[a[0], a[1]], [b[0], a[1]], [b[0], b[1]], [a[0], b[1]]])
    if ecken is None:
        ecken = np.array([[33.0, 203.0], [283.0, 211.0], [292.0, 52.0], [40.0, 41.0]])
    h = homographie(welt, ecken)
    f = 3
    yy, xx = (np.mgrid[0:HOCH * f, 0:BREIT * f] + 0.5) / f
    p = abbilden(np.linalg.inv(h), np.stack([xx.ravel(), yy.ravel()], 1))
    c = _oberste_zelle(n, p[:, 0] * 1e-3, p[:, 1] * 1e-3, 1)
    drin = (p > a[:2]).all(1) & (p < b[:2]).all(1) & (c >= 0)
    t = np.where(drin, z.t[np.maximum(c, 0)], tu + 0.4).reshape(HOCH * f, BREIT * f)
    t = gaussian_filter(t, 0.8 * f).reshape(HOCH, f, BREIT, f).mean((1, 3))
    return t + np.random.default_rng(saat).normal(0, rauschen, t.shape), h


def main():
    platine = modell.platine_einfuegen(lade_step(os.path.join(WURZEL, "beispiele", "Motorregler-Platine.stp")))
    t, h = szene(platine, LEISTUNG, TU, 300_000)
    p = ObjectParams(emissivity=0.95, distance=0.4, refl_temp=TU, atm_temp=TU, humidity=0.45)
    ziel = os.path.join(WURZEL, "beispiele", "Motorregler-Waermebild.jpg")
    flir_jpeg(ziel, t, p)
    farben = ["#ffffff", "#2dd4bf", "#fbbf24", "#60a5fa", "#f472b6", "#a3e635"]
    messungen = []
    nach = {q.name: q for q in platine.teile}
    sr = np.random.default_rng(4)
    for i, name in enumerate(("Q1", "Q2", "Q3", "Q4", "U1", "L1", "R1", "D1")):
        x, y = abbilden(h, [nach[name].mitte[:2]])[0] + sr.normal(0, 0.8, 2)
        messungen.append(dict(kind="spot", name=name, x1=round(float(x), 1), y1=round(float(y), 1), x2=0.0, y2=0.0, color=farben[i % 6], local_emissivity=None,
                              show=["max"], markers=True, uid=f"{i:010d}"))
    d = dict(format="Waermebild-Studio-MK1", version=1, bild=os.path.basename(ziel), params=p.to_dict(), messungen=messungen, differenzen=[], palette="Eisen",
             auto_bereich=True, bereich_min=0.0, bereich_max=0.0, isotherme={"mode": "aus", "low": 30.0, "high": 40.0, "color": "#2dd4bf"}, notiz="")
    with open(ziel + ".wbs.json", "w", encoding="utf-8") as f:
        json.dump(d, f, ensure_ascii=False, indent=2)
    print("geschrieben:", ziel, f"{t.min():.1f} bis {t.max():.1f} °C")


if __name__ == "__main__":
    main()
