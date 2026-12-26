"""Farbpaletten (an FLIR angelehnt) und Einfärben von Temperaturbildern."""
from __future__ import annotations

import numpy as np

_STOPS = {
    "Eisen": [
        (0.00, (0, 0, 0)), (0.10, (20, 0, 90)), (0.25, (95, 0, 155)), (0.40, (175, 15, 140)),
        (0.55, (225, 60, 60)), (0.70, (250, 125, 10)), (0.85, (255, 200, 20)),
        (0.95, (255, 240, 130)), (1.00, (255, 255, 255)),
    ],
    "Regenbogen": [
        (0.00, (0, 0, 0)), (0.12, (30, 0, 120)), (0.25, (0, 40, 220)), (0.40, (0, 170, 230)),
        (0.52, (0, 200, 90)), (0.65, (170, 220, 0)), (0.78, (255, 200, 0)),
        (0.90, (255, 70, 0)), (1.00, (255, 255, 255)),
    ],
    "Regenbogen HC": [
        (0.00, (0, 0, 0)), (0.08, (80, 0, 120)), (0.16, (0, 0, 255)), (0.25, (0, 160, 255)),
        (0.33, (0, 255, 200)), (0.42, (0, 200, 0)), (0.50, (150, 255, 0)), (0.58, (255, 255, 0)),
        (0.67, (255, 160, 0)), (0.75, (255, 0, 0)), (0.83, (255, 0, 160)), (0.92, (255, 150, 255)),
        (1.00, (255, 255, 255)),
    ],
    "Lava": [
        (0.00, (0, 0, 0)), (0.18, (0, 30, 80)), (0.35, (40, 90, 120)), (0.50, (150, 40, 60)),
        (0.68, (230, 60, 20)), (0.85, (255, 170, 30)), (1.00, (255, 255, 210)),
    ],
    "Arktis": [
        (0.00, (0, 0, 30)), (0.25, (0, 40, 130)), (0.45, (40, 120, 220)), (0.60, (130, 200, 255)),
        (0.70, (235, 200, 80)), (0.85, (255, 150, 0)), (1.00, (255, 250, 220)),
    ],
    "Grau (Weiß heiß)": [(0.0, (0, 0, 0)), (1.0, (255, 255, 255))],
    "Grau (Schwarz heiß)": [(0.0, (255, 255, 255)), (1.0, (0, 0, 0))],
}

PALETTE_NAMES = list(_STOPS.keys())
_CACHE: dict[str, np.ndarray] = {}


def lut(name: str) -> np.ndarray:
    """256x3 uint8 Farbtabelle."""
    if name not in _STOPS:
        name = "Eisen"
    if name in _CACHE:
        return _CACHE[name]
    stops = _STOPS[name]
    xs = np.array([s[0] for s in stops])
    cols = np.array([s[1] for s in stops], dtype=np.float64)
    t = np.linspace(0, 1, 256)
    out = np.stack([np.interp(t, xs, cols[:, i]) for i in range(3)], axis=1)
    _CACHE[name] = np.clip(out + 0.5, 0, 255).astype(np.uint8)
    return _CACHE[name]


def hex_to_rgb(h: str) -> tuple:
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def colorize(temps: np.ndarray, tmin: float, tmax: float, palette: str,
             isotherm: dict | None = None) -> np.ndarray:
    """Temperaturen -> RGB-Bild (H x W x 3, uint8)."""
    span = max(tmax - tmin, 1e-6)
    idx = np.clip((temps - tmin) / span * 255.0, 0, 255).astype(np.uint8)
    rgb = lut(palette)[idx]
    if isotherm and isotherm.get("mode", "aus") != "aus":
        mode = isotherm["mode"]
        lo = float(isotherm.get("low", 0))
        hi = float(isotherm.get("high", 0))
        if mode == "über":
            mask = temps >= lo
        elif mode == "unter":
            mask = temps <= lo
        else:  # Intervall
            mask = (temps >= min(lo, hi)) & (temps <= max(lo, hi))
        col = np.array(hex_to_rgb(isotherm.get("color", "#2dd4bf")), dtype=np.uint8)
        if mask.any():
            rgb = rgb.copy()
            # Helligkeit des Originals leicht mitnehmen, damit Strukturen sichtbar bleiben
            lum = (rgb[mask].astype(np.float32).mean(axis=1, keepdims=True) / 255.0) * 0.35 + 0.65
            rgb[mask] = np.clip(col[None, :].astype(np.float32) * lum, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(rgb)
