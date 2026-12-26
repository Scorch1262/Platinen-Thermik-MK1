"""Zahlen in deutscher Schreibweise."""
from __future__ import annotations

import math


def z(x, n=1) -> str:
    """Zahl mit Dezimalkomma."""
    if x is None or not math.isfinite(x):
        return "–"
    s = f"{x:,.{n}f}".replace(",", " ").replace(".", ",")
    if s.strip("-0,") == "":
        s = s.replace("-", "")
    return s.replace("-", "−")


def grad(x, n=1) -> str:
    return f"{z(x, n)} °C"


def watt(x) -> str:
    if x is None or not math.isfinite(x):
        return "–"
    if x == 0:
        return "0 W"
    if abs(x) < 0.0995:
        return f"{z(x * 1000, 0 if abs(x) >= 0.0095 else 1)} mW"
    return f"{z(x, 2 if abs(x) < 9.995 else 1)} W"


def dauer(s) -> str:
    """Zeitspanne lesbar: 45 s, 12,5 min, 3 h 20 min."""
    if s < 0.0:
        return "−" + dauer(-s)
    if s < 120:
        return f"{z(s, 0 if s >= 10 or s == int(s) else 1)} s"
    if s < 7200:
        m = s / 60
        return f"{z(m, 0 if m >= 100 or abs(m - round(m)) < 0.05 else 1)} min"
    h, m = divmod(int(round(s / 60)), 60)
    return f"{h} h {m:02d} min" if m else f"{h} h"
