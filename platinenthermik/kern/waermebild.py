"""Wärmebild mit benannten Messpunkten.

Radiometrische FLIR-Bilder liefern die Temperaturen aus den Rohdaten. Messpunkte kommen aus der Begleitdatei von Wärmebild-Studio MK1
(``Bild.jpg.wbs.json``) oder aus dem Bild selbst (von der Kamera gespeichert). Gewöhnliche JPEG- und PNG-Bilder werden über ihre
Farbskala und die abgelesenen Grenztemperaturen umgerechnet.
"""
from __future__ import annotations

import io
import json
import os
from dataclasses import dataclass, field

import numpy as np
from PIL import Image

from . import paletten
from .flir import FlirError, FlirImage, ObjectParams, load_flir

ENDUNGEN = (".jpg", ".jpeg", ".png", ".fff", ".bmp", ".tif", ".tiff")
BEGLEIT = ".wbs.json"
FARBEN = ["#ffffff", "#35D0BA", "#FFB84D", "#5DA9FF", "#FF7AB6", "#5BD67A", "#C792EA", "#F6E05E"]


class BildFehler(Exception):
    pass


@dataclass
class Marke:
    name: str
    x1: float
    y1: float
    x2: float = 0.0
    y2: float = 0.0
    art: str = "spot"                        # spot, box, ellipse, line
    farbe: str = "#ffffff"
    eps: float | None = None                 # eigener Emissionsgrad
    zeige: tuple = ("max",)
    bezug: str = ""                          # Name des Bauteils, auf dem der Punkt liegt ("" = automatisch)

    def als_dict(self):
        return dict(name=self.name, x1=self.x1, y1=self.y1, x2=self.x2, y2=self.y2, art=self.art, farbe=self.farbe, eps=self.eps, zeige=list(self.zeige),
                    bezug=self.bezug)

    @classmethod
    def aus_dict(cls, d):
        return cls(**{**d, "zeige": tuple(d.get("zeige", ("max",)))})


@dataclass
class Waermebild:
    pfad: str
    inhalt: bytes
    temps: np.ndarray                        # (h, b) °C
    foto: np.ndarray | None = None           # (h, b, 3) Digitalfoto aus dem FLIR-Bild
    marken: list = field(default_factory=list)
    flir: FlirImage | None = None
    werte: ObjectParams | None = None
    farbbild: np.ndarray | None = None       # nur ohne Rohdaten: das Bild selbst
    palette: str = "Eisen"
    tabelle: np.ndarray | None = None        # eigene Farbskala aus dem Bild (n, 3), kalt nach warm
    grenzen: tuple = (20.0, 80.0)
    herkunft: str = ""

    @property
    def name(self):
        return os.path.basename(self.pfad)

    @property
    def radiometrisch(self) -> bool:
        return self.flir is not None

    @property
    def groesse(self):
        return self.temps.shape[1], self.temps.shape[0]

    # ------------------------------------------------------------ Werte
    def neu_rechnen(self):
        if self.flir is not None:
            self.temps = self.flir.temperatures(self.werte)
        else:
            tab = self.tabelle if self.tabelle is not None else paletten.lut(self.palette)
            self.temps = temperaturen_aus_farben(self.farbbild, tab, *self.grenzen)

    def _feld(self, m: Marke):
        if m.eps is None or self.flir is None:
            return self.temps
        p = self.werte.copy()
        p.emissivity = m.eps
        return self.flir.temperatures(p)

    def _maske(self, m: Marke):
        h, b = self.temps.shape
        x0, x1 = sorted((m.x1, m.x2))
        y0, y1 = sorted((m.y1, m.y2))
        yy, xx = np.mgrid[0:h, 0:b] + 0.5
        if m.art == "ellipse":
            return ((xx - (x0 + x1) / 2) / max((x1 - x0) / 2, 0.5)) ** 2 + ((yy - (y0 + y1) / 2) / max((y1 - y0) / 2, 0.5)) ** 2 <= 1
        if m.art == "line":
            n = int(max(abs(m.x2 - m.x1), abs(m.y2 - m.y1), 1)) * 2
            q = np.zeros((h, b), bool)
            q[np.clip(np.linspace(m.y1, m.y2, n).astype(int), 0, h - 1), np.clip(np.linspace(m.x1, m.x2, n).astype(int), 0, b - 1)] = True
            return q
        return (xx >= x0) & (xx <= x1) & (yy >= y0) & (yy <= y1)

    def wert(self, m: Marke) -> float:
        """Temperatur des Messpunkts, bei Flächen der angezeigte Kennwert (Vorgabe: Höchstwert)."""
        h, b = self.temps.shape
        if m.art == "spot":
            return float(self._feld(m)[min(max(int(m.y1), 0), h - 1), min(max(int(m.x1), 0), b - 1)])
        t = self._feld(m)[self._maske(m)]
        if not len(t):
            return float("nan")
        return float({"min": np.min, "avg": np.mean}.get(m.zeige[0] if m.zeige else "max", np.max)(t))

    def ort(self, m: Marke):
        """Bildpunkt, für den der Wert gilt: bei Flächen die heißeste oder kälteste Stelle, beim Mittelwert die Mitte."""
        if m.art == "spot":
            return m.x1, m.y1
        q = self._maske(m)
        art = m.zeige[0] if m.zeige else "max"
        if art == "avg" or not q.any():
            return (m.x1 + m.x2) / 2, (m.y1 + m.y2) / 2
        t = np.where(q, self._feld(m), np.inf if art == "min" else -np.inf)
        i = int(np.argmin(t) if art == "min" else np.argmax(t))
        return i % t.shape[1] + 0.5, i // t.shape[1] + 0.5

    def spanne(self):
        return float(np.percentile(self.temps, 0.5)), float(self.temps.max())

    def bild(self, palette="Eisen", tmin=None, tmax=None) -> np.ndarray:
        a, b = self.spanne()
        return paletten.colorize(self.temps, a if tmin is None else tmin, b if tmax is None else tmax, palette)

    def neuer_name(self) -> str:
        n = 1
        while f"P{n}" in {m.name for m in self.marken}:
            n += 1
        return f"P{n}"


# ------------------------------------------------------------------ Laden
def _begleitdatei(b: Waermebild, text: str):
    d = json.loads(text)
    if "messungen" not in d:
        raise BildFehler("Die Begleitdatei enthält keine Messpunkte (erwartet wird eine .wbs.json aus Wärmebild-Studio MK1).")
    if b.flir is not None and d.get("params"):
        b.werte = ObjectParams.from_dict(d["params"])
        b.neu_rechnen()
    b.marken = [Marke(str(m.get("name", "")) or f"P{n}", float(m["x1"]), float(m["y1"]), float(m.get("x2", 0)), float(m.get("y2", 0)), m.get("kind", "spot"),
                      m.get("color", "#ffffff"), m.get("local_emissivity"), tuple(m.get("show") or ("max",))) for n, m in enumerate(d["messungen"], 1)]
    b.herkunft = "Wärmebild-Studio"


def _kamerapunkte(b: Waermebild):
    f = b.flir
    faktor = 1.0
    zahlen = [v for q in f.camera_measurements for v in q.params]
    if zahlen and f.display is not None and max(zahlen) >= max(f.width, f.height) and f.display.size[0] > f.width:
        faktor = f.width / f.display.size[0]
    for n, q in enumerate(f.camera_measurements, 1):
        p = [v * faktor for v in q.params]
        name = q.label or f"P{n}"
        fa = FARBEN[(n - 1) % len(FARBEN)]
        if q.kind == "spot" and len(p) >= 2:
            b.marken.append(Marke(name, p[0] + 0.5, p[1] + 0.5, farbe=fa))
        elif q.kind == "box" and len(p) >= 4:
            b.marken.append(Marke(name, p[0], p[1], p[0] + p[2], p[1] + p[3], "box", fa))
        elif q.kind == "ellipse" and len(p) >= 6:
            rx, ry = abs(p[2] - p[0]) or abs(p[4] - p[0]), abs(p[5] - p[1]) or abs(p[3] - p[1])
            b.marken.append(Marke(name, p[0] - rx, p[1] - ry, p[0] + rx, p[1] + ry, "ellipse", fa))
        elif q.kind == "line" and len(p) >= 4:
            b.marken.append(Marke(name, *p[:4], "line", fa))
    if b.marken:
        b.herkunft = "Kamera"


def lade(pfad: str, begleit: str | None = None) -> Waermebild:
    """Öffnet ein Wärmebild samt Messpunkten. begleit: Inhalt der .wbs.json, sonst wird neben dem Bild gesucht."""
    try:
        with open(pfad, "rb") as f:
            inhalt = f.read()
    except OSError as e:
        raise BildFehler(f"Das Bild lässt sich nicht öffnen: {e.strerror or e}") from None
    if begleit is None:
        for q in (pfad + BEGLEIT, os.path.splitext(pfad)[0] + BEGLEIT):
            if os.path.isfile(q):
                with open(q, encoding="utf-8") as f:
                    begleit = f.read()
                break
    try:
        roh = load_flir(pfad)
        b = Waermebild(pfad, inhalt, roh.temperatures(), flir=roh, werte=roh.params.copy())
        if roh.visual is not None:
            b.foto = np.asarray(roh.visual)
    except FlirError:
        try:
            im = Image.open(io.BytesIO(inhalt))
            im.load()
            a = np.asarray(im.convert("RGB"))
        except Exception:  # noqa: BLE001
            raise BildFehler("Die Datei ist kein lesbares Bild.") from None
        b = Waermebild(pfad, inhalt, np.zeros(a.shape[:2], np.float32), farbbild=a, palette=palette_erkennen(a))
        b.neu_rechnen()
    if begleit:
        try:
            _begleitdatei(b, begleit)
        except (ValueError, KeyError, TypeError):
            raise BildFehler("Die Begleitdatei (.wbs.json) ist beschädigt.") from None
    elif b.flir is not None:
        _kamerapunkte(b)
    return b


# ------------------------------------------------------------------ Bilder ohne Rohdaten
def _naechste(rgb, tab):
    """Stelle 0..1 auf der Farbskala und Farbabstand je Bildpunkt, über eine grobe Farbtafel."""
    from scipy.spatial import cKDTree
    st = 32
    w = (np.arange(st) + 0.5) * 256 / st
    g = np.stack(np.meshgrid(w, w, w, indexing="ij"), -1).reshape(-1, 3)
    d, i = cKDTree(tab.astype(float)).query(g)
    q = rgb.astype(np.int32) * st // 256
    q = (q[..., 0] * st + q[..., 1]) * st + q[..., 2]
    return (i / max(len(tab) - 1, 1))[q], d[q]


def temperaturen_aus_farben(rgb, tab, tmin, tmax) -> np.ndarray:
    s, d = _naechste(rgb, tab)
    t = tmin + s * (tmax - tmin)
    fremd = d > 70                           # Schrift, Fadenkreuz, Rahmen: aus der Umgebung ergänzen
    if fremd.any() and not fremd.all():
        from scipy.ndimage import distance_transform_edt
        i = distance_transform_edt(fremd, return_distances=False, return_indices=True)
        t = t[tuple(i)]
    from scipy.ndimage import median_filter
    return median_filter(t, 3).astype(np.float32)


def palette_erkennen(rgb) -> str:
    klein = rgb[::max(rgb.shape[0] // 120, 1), ::max(rgb.shape[1] // 120, 1)]
    fehler = {}
    for n in paletten.PALETTE_NAMES:
        fehler[n] = float(np.minimum(_naechste(klein, paletten.lut(n))[1], 90).mean())
    return min(fehler, key=fehler.get)


def skala_aus_streifen(rgb, x0, y0, x1, y1) -> np.ndarray:
    """Farbskala aus dem markierten Farbbalken lesen. Senkrecht: oben warm, waagrecht: rechts warm."""
    x0, x1 = sorted((int(x0), int(x1)))
    y0, y1 = sorted((int(y0), int(y1)))
    q = rgb[max(y0, 0):y1 + 1, max(x0, 0):x1 + 1].astype(float)
    if min(q.shape[:2]) < 1 or max(q.shape[:2]) < 12:
        raise BildFehler("Der markierte Farbbalken ist zu klein.")
    if q.shape[0] >= q.shape[1]:
        r = max(q.shape[1] // 4, 0)
        return np.median(q[:, r:q.shape[1] - r], 1)[::-1]
    r = max(q.shape[0] // 4, 0)
    return np.median(q[r:q.shape[0] - r], 0)
