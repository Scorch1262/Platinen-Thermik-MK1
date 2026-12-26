"""STEP-Text zerlegen: Einträge, Verweise, Namen, Farben und einfache Facetten, ohne den CAD-Kern.

Eine STEP-Datei ist eine Liste von Einträgen ``#12=ADVANCED_FACE('',(#13),#20,.T.);``. Hier wird daraus ein Verweisgraph,
mit dem sich jeder Körper samt allem, was er braucht, einzeln herausschreiben lässt.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
from numba import njit

_FNV, _PRIM, _MASKE = 14695981039346656037, 1099511628211, (1 << 64) - 1


def kennung(name: str) -> np.uint64:
    """Kennzahl eines Eintragstyps, gleich gerechnet wie in ``_eintraege``."""
    h = _FNV
    for c in name.encode():
        h = ((h ^ c) * _PRIM) & _MASKE
    return np.uint64(h)


@njit(cache=True, nogil=True)
def _zeichenkette(b, i, n):
    """i steht auf einem Anführungszeichen; liefert die Stelle dahinter. Verdoppelte Zeichen ergeben sich von selbst."""
    i += 1
    while i < n and b[i] != 39:
        i += 1
    return i + 1


@njit(cache=True, nogil=True)
def _kommentar(b, i, n):
    i += 2
    while i + 1 < n and not (b[i] == 42 and b[i + 1] == 47):
        i += 1
    return i + 2


@njit(cache=True, nogil=True)
def _eintraege(b, nr, von, arg, bis, typ, komplex, zeiger, verweis):
    """Liefert (Zahl der Einträge, Zahl der Verweise, Beginn der Daten, Zahl der DATA-Abschnitte); -1 = nicht lesbar."""
    n = len(b)
    i = k = r = anfang = abschnitte = 0
    while i < n:
        c = b[i]
        if c <= 32:
            i += 1
            continue
        if c == 47 and i + 1 < n and b[i + 1] == 42:
            i = _kommentar(b, i, n)
            continue
        if c == 35:
            von[k] = i
            i += 1
            v = 0
            while i < n and 48 <= b[i] <= 57:
                v = v * 10 + (b[i] - 48)
                i += 1
            while i < n and b[i] <= 32:
                i += 1
            if i >= n or b[i] != 61:
                return -1, 0, 0, 0
            i += 1
            while i < n and b[i] <= 32:
                i += 1
            komplex[k] = i < n and b[i] == 40
            if komplex[k]:
                i += 1
                while i < n and b[i] <= 32:
                    i += 1
            h = np.uint64(14695981039346656037)
            while i < n and (65 <= b[i] <= 90 or b[i] == 95 or 48 <= b[i] <= 57 or 97 <= b[i] <= 122):
                h = (h ^ np.uint64(b[i])) * np.uint64(1099511628211)
                i += 1
            nr[k], typ[k], arg[k], zeiger[k] = v, h, i, r
            while i < n and b[i] != 59:
                c = b[i]
                if c == 39:
                    i = _zeichenkette(b, i, n)
                elif c == 35:
                    i += 1
                    v = 0
                    while i < n and 48 <= b[i] <= 57:
                        v = v * 10 + (b[i] - 48)
                        i += 1
                    verweis[r] = v
                    r += 1
                elif c == 47 and i + 1 < n and b[i + 1] == 42:
                    i = _kommentar(b, i, n)
                else:
                    i += 1
            i += 1
            if i > n:
                return -1, 0, 0, 0
            bis[k] = i
            k += 1
        else:                                   # Kopfzeilen, DATA, ENDSEC
            daten = i + 3 < n and c == 68 and b[i + 1] == 65 and b[i + 2] == 84 and b[i + 3] == 65
            while i < n and b[i] != 59:
                i = _zeichenkette(b, i, n) if b[i] == 39 else i + 1
            i += 1
            if daten:
                abschnitte += 1
                anfang = i
    zeiger[k] = r
    return k, r, anfang, abschnitte


@njit(cache=True, nogil=True)
def _zahl(b, i):
    """Kommazahl ab Stelle i. Liefert (Wert, Stelle dahinter)."""
    while b[i] <= 32 or b[i] == 44 or b[i] == 40:
        i += 1
    neg = b[i] == 45
    if b[i] == 45 or b[i] == 43:
        i += 1
    m, stellen, e, punkt = 0, 0, 0, False
    while True:
        c = b[i]
        if 48 <= c <= 57:
            if stellen < 18:
                m = m * 10 + (c - 48)
                stellen += m > 0
                e -= punkt
            else:
                e += not punkt
        elif c == 46 and not punkt:
            punkt = True
        else:
            break
        i += 1
    if b[i] == 69 or b[i] == 101:
        i += 1
        en = b[i] == 45
        if b[i] == 45 or b[i] == 43:
            i += 1
        x = 0
        while 48 <= b[i] <= 57:
            x = x * 10 + (b[i] - 48)
            i += 1
        e += -x if en else x
    w = float(m)
    if e < -22 or e > 22:
        w *= 10.0 ** e
    elif e < 0:
        w /= 10.0 ** -e
    elif e > 0:
        w *= 10.0 ** e
    return (-w if neg else w), i


@njit(cache=True, nogil=True)
def _punkt(b, i, aus):
    """CARTESIAN_POINT ab dem Ende des Typnamens lesen. Liefert die Zahl der Koordinaten (3 bei Raumpunkten)."""
    while b[i] != 40:                          # manche Programme (SolidWorks) lassen vor der Klammer Platz
        i += 1
    i += 1
    while b[i] != 40:                          # Name überspringen
        i = _zeichenkette(b, i, len(b)) if b[i] == 39 else i + 1
    for a in range(3):
        aus[a], i = _zahl(b, i)
        while b[i] <= 32:
            i += 1
        if b[i] == 41:
            return a + 1
    return 3


@njit(cache=True, nogil=True)
def _huelle(start, zeiger, verweis, laenge, halt, marke, m, aus):
    """Alles, was von den Einträgen ``start`` aus erreichbar ist. An ``halt`` geht es nicht weiter. Liefert (Zahl, Zeichen)."""
    k = z = 0
    for s in start:
        if s >= 0 and marke[s] != m:
            marke[s] = m
            aus[k] = s
            k += 1
    p = 0
    while p < k:
        e = aus[p]
        p += 1
        z += laenge[e]
        if halt[e]:
            continue
        for j in range(zeiger[e], zeiger[e + 1]):
            v = verweis[j]
            if v >= 0 and marke[v] != m:
                marke[v] = m
                aus[k] = v
                k += 1
    return k, z


@njit(cache=True, nogil=True)
def _teile_messen(teile, b, arg, typ, zeiger, verweis, laenge, halt, marke, m0, aus, t_ecke, t_punkt, groesse, kasten):
    """Textlänge und Umfang (aus den Eckpunkten, sonst aus allen Punkten) je Körper."""
    p = np.zeros(3)
    for i in range(len(teile)):
        halt[teile[i]] = False
        k, groesse[i] = _huelle(teile[i:i + 1], zeiger, verweis, laenge, halt, marke, m0 + i, aus)
        halt[teile[i]] = True
        for lauf in range(2):
            for q in range(k):
                e = aus[q]
                if lauf == 0:
                    if typ[e] != t_ecke:
                        continue
                    e = verweis[zeiger[e]] if zeiger[e + 1] > zeiger[e] else -1
                if e < 0 or typ[e] != t_punkt or _punkt(b, arg[e], p) < 3:
                    continue
                for a in range(3):
                    kasten[i, 0, a] = min(kasten[i, 0, a], p[a])
                    kasten[i, 1, a] = max(kasten[i, 1, a], p[a])
            if kasten[i, 0, 0] <= kasten[i, 1, 0]:
                break


@njit(cache=True, nogil=True)
def _paeckchen(flaechen, zeiger, verweis, laenge, halt, marke, m0, aus, grenze, nummer):
    """Flächen eines großen Körpers der Reihe nach auf Pakete von etwa ``grenze`` Zeichen verteilen."""
    p = summe = 0
    for i in range(len(flaechen)):
        _, z = _huelle(flaechen[i:i + 1], zeiger, verweis, laenge, halt, marke, m0 + p, aus)
        if summe and summe + z > grenze:
            p += 1
            summe = 0
            _, z = _huelle(flaechen[i:i + 1], zeiger, verweis, laenge, halt, marke, m0 + p, aus)
        summe += z
        nummer[i] = p
    return p + 1


@njit(cache=True, nogil=True)
def _kopieren(b, von, bis, liste, aus):
    k = 0
    for e in liste:
        for i in range(von[e], bis[e]):
            aus[k] = b[i]
            k += 1
        aus[k] = 10
        k += 1
    return k


@njit(cache=True, nogil=True)
def _richtig(b, ende):
    """Letzter Wahrheitswert eines Eintrags: .T. oder .F."""
    i = ende - 1
    while b[i] != 84 and b[i] != 70:
        i -= 1
    return b[i] == 84


@njit(cache=True, nogil=True)
def _facetten(flaechen, b, arg, bis, typ, zeiger, verweis, t, rest, aus):
    """Ebene, gerade begrenzte, konvexe Flächen ohne Löcher direkt in Dreiecke umwandeln.

    ``rest`` wird für alle Flächen gesetzt, die der CAD-Kern übernehmen muss. t: Typkennungen, Reihenfolge wie in ``FACETTENTYPEN``.
    """
    k = 0
    p = np.zeros((66, 3))
    for i in range(len(flaechen)):
        f = flaechen[i]
        rest[i] = True
        if f < 0:
            continue
        a, e = zeiger[f], zeiger[f + 1]
        if typ[f] == t[0] or typ[f] == t[1]:                                   # ADVANCED_FACE, FACE_SURFACE
            if e - a != 2 or verweis[a + 1] < 0 or typ[verweis[a + 1]] != t[2]:
                continue
        elif typ[f] != t[3] or e - a != 1:                                     # FACE
            continue
        rand = verweis[a]
        if rand < 0 or zeiger[rand + 1] - zeiger[rand] != 1 or (typ[rand] != t[4] and typ[rand] != t[5]):
            continue
        ring = verweis[zeiger[rand]]
        if ring < 0:
            continue
        a, e = zeiger[ring], zeiger[ring + 1]
        n = e - a
        if n < 3 or n > 64:
            continue
        gut = True
        for j in range(n):
            q = verweis[a + j]
            if q < 0:
                gut = False
                break
            if typ[ring] == t[6]:                                              # EDGE_LOOP
                if typ[q] != t[7] or zeiger[q + 1] - zeiger[q] != 1:
                    gut = False
                    break
                ka = verweis[zeiger[q]]
                if ka < 0 or typ[ka] != t[8] or zeiger[ka + 1] - zeiger[ka] != 3:
                    gut = False
                    break
                z = zeiger[ka]
                kurve = verweis[z + 2]
                if kurve >= 0 and (typ[kurve] == t[9] or typ[kurve] == t[10] or typ[kurve] == t[11]) and zeiger[kurve + 1] > zeiger[kurve]:
                    kurve = verweis[zeiger[kurve]]                             # Kurve mit Bildern in den Nachbarflächen
                ecke = verweis[z] if _richtig(b, bis[q]) else verweis[z + 1]
                if kurve < 0 or typ[kurve] != t[12] or ecke < 0 or zeiger[ecke + 1] == zeiger[ecke]:
                    gut = False
                    break
                q = verweis[zeiger[ecke]]
            elif typ[ring] != t[13]:                                           # POLY_LOOP
                gut = False
                break
            if q < 0 or typ[q] != t[14] or _punkt(b, arg[q], p[j]) < 3:
                gut = False
                break
        if not gut:
            continue
        if n > 3:                                                              # konvex?
            nx = ny = nz = 0.0
            for j in range(n):
                u, v = p[j], p[(j + 1) % n]
                nx += (u[1] - v[1]) * (u[2] + v[2])
                ny += (u[2] - v[2]) * (u[0] + v[0])
                nz += (u[0] - v[0]) * (u[1] + v[1])
            nn = np.sqrt(nx * nx + ny * ny + nz * nz)
            for j in range(n):
                u, v, w = p[j], p[(j + 1) % n], p[(j + 2) % n]
                ax, ay, az, bx, by, bz = v[0] - u[0], v[1] - u[1], v[2] - u[2], w[0] - v[0], w[1] - v[1], w[2] - v[2]
                if (ay * bz - az * by) * nx + (az * bx - ax * bz) * ny + (ax * by - ay * bx) * nz < -1e-6 * nn * nn:
                    gut = False
                    break
            if not gut:
                continue
        vor = _richtig(b, bis[rand])
        for j in range(1, n - 1):
            aus[k, 0] = p[0]
            aus[k, 1] = p[j] if vor else p[j + 1]
            aus[k, 2] = p[j + 1] if vor else p[j]
            k += 1
        rest[i] = False
    return k


@njit(cache=True, nogil=True)
def _farbeintrag(start, zeiger, verweis, typ, t_farbe, t_linie, marke, m, stapel):
    """Erster Farbeintrag, den ein Stil erreicht. Linienfarben zählen nicht. -1 = keiner."""
    n = 1
    stapel[0] = start
    while n:
        n -= 1
        e = stapel[n]
        if e < 0 or marke[e] == m:
            continue
        marke[e] = m
        for q in t_farbe:
            if typ[e] == q:
                return e
        linie = False
        for q in t_linie:
            linie |= typ[e] == q
        if linie:
            continue
        for j in range(zeiger[e + 1] - 1, zeiger[e] - 1, -1):
            if n < len(stapel):
                stapel[n] = verweis[j]
                n += 1
    return -1


@njit(cache=True, nogil=True)
def _stile(stile, zeiger, verweis, typ, t_ueber, t_farbe, t_linie, marke, m0, ziel, farbe):
    """Je Stileintrag das eingefärbte Element und der Farbeintrag."""
    stapel = np.empty(4096, np.int64)
    m = m0
    for i in range(len(stile)):
        e = stile[i]
        a, b = zeiger[e], zeiger[e + 1]
        if typ[e] != t_ueber[0]:                                               # überschreibende Stile nennen zuletzt den alten Stil
            b -= 1
        if b - a < 2:
            continue
        ziel[i] = verweis[b - 1]
        for j in range(a, b - 1):
            farbe[i] = _farbeintrag(verweis[j], zeiger, verweis, typ, t_farbe, t_linie, marke, m, stapel)
            m += 1
            if farbe[i] >= 0:
                break
    return m


@njit(cache=True, nogil=True)
def _farbwerte(b, arg, eintraege, aus):
    """COLOUR_RGB('',r,g,b)"""
    for i in range(len(eintraege)):
        p = arg[eintraege[i]]
        while b[p] != 40:
            p += 1
        p += 1
        while b[p] <= 32:
            p += 1
        if b[p] == 39:
            p = _zeichenkette(b, p, len(b))
        else:
            while b[p] != 44:                                                  # $ statt eines Namens
                p += 1
        for a in range(3):
            aus[i, a], p = _zahl(b, p)


@njit(cache=True, nogil=True)
def _koerperfarben(teile, zeiger, verweis, typ, t_schale, farbe, aus):
    """Farbe je Körper: die eigene, solange man sie irgendwo sieht, sonst die häufigste seiner Flächen, sonst die seiner Hülle."""
    werte, zahl = np.empty(64, np.int64), np.empty(64, np.int64)
    for i in range(len(teile)):
        e = teile[i]
        n, huelle, blank = 0, -1, farbe[e] < 0
        for j in range(zeiger[e], zeiger[e + 1]):
            s = verweis[j]
            if s < 0 or (typ[s] != t_schale[0] and typ[s] != t_schale[1]):
                blank = True
                continue
            if farbe[s] >= 0:
                huelle = farbe[s]
            for q in range(zeiger[s], zeiger[s + 1]):
                f = verweis[q]
                if f < 0 or farbe[f] < 0:
                    blank = True
                    continue
                for w in range(n):
                    if werte[w] == farbe[f]:
                        zahl[w] += 1
                        break
                else:
                    if n < 64:
                        werte[n], zahl[n] = farbe[f], 1
                        n += 1
        if farbe[e] >= 0 and (blank or n == 0):
            aus[i] = farbe[e]
        elif huelle >= 0:
            aus[i] = huelle
        elif n:
            aus[i] = werte[np.argmax(zahl[:n])]


FARBNAMEN = {"red": (1, 0, 0), "green": (0, 1, 0), "blue": (0, 0, 1), "yellow": (1, 1, 0), "magenta": (1, 0, 1), "cyan": (0, 1, 1),
             "black": (0, 0, 0), "white": (1, 1, 1)}


def entschluesseln(roh: bytes) -> str:
    """Text eines STEP-Eintrags: doppelte Hochkommas, \\X\\E4, \\X2\\00E4\\X0\\ und die Zeichen, die Programme einfach so hineinschreiben."""
    try:
        t = roh.decode("utf-8")
    except UnicodeDecodeError:
        t = roh.decode("latin-1")
        lauf = re.findall(rb"[\x80-\xff]+", roh)
        if sum(map(len, lauf)) >= 4 and all(len(x) % 2 == 0 for x in lauf):                    # chinesische Programme schreiben oft GBK
            try:
                t = roh.decode("gb2312")
            except UnicodeDecodeError:
                pass
    t = t.replace("''", "'")
    if "\\" in t:
        def lang(m, breite):
            h = re.sub(r"\s", "", m[1])
            try:
                return bytes.fromhex(h).decode("utf-16-be" if breite == 4 else "utf-32-be")
            except ValueError:
                return ""
        t = re.sub(r"\\X2\\([0-9A-Fa-f\s]*)\\X0\\", lambda m: lang(m, 4), t)
        t = re.sub(r"\\X4\\([0-9A-Fa-f\s]*)\\X0\\", lambda m: lang(m, 8), t)
        t = re.sub(r"\\X\\([0-9A-Fa-f]{2})", lambda m: chr(int(m[1], 16)), t)
        t = re.sub(r"\\S\\(.)", lambda m: chr(min(ord(m[1]) + 128, 255)), t)
        t = t.replace("\\\\", "\\")
    return " ".join(t.split())


FACETTENTYPEN = np.array([kennung(x) for x in (
    "ADVANCED_FACE", "FACE_SURFACE", "PLANE", "FACE", "FACE_OUTER_BOUND", "FACE_BOUND", "EDGE_LOOP", "ORIENTED_EDGE", "EDGE_CURVE",
    "SURFACE_CURVE", "SEAM_CURVE", "INTERSECTION_CURVE", "LINE", "POLY_LOOP", "CARTESIAN_POINT")], np.uint64)


DARSTELLUNGEN = ("ADVANCED_BREP_SHAPE_REPRESENTATION", "FACETED_BREP_SHAPE_REPRESENTATION", "MANIFOLD_SURFACE_SHAPE_REPRESENTATION", "SHAPE_REPRESENTATION",
                 "TESSELLATED_SHAPE_REPRESENTATION", "REPRESENTATION")


@dataclass
class StepText:
    b: np.ndarray
    kopf: bytes
    nr: np.ndarray
    von: np.ndarray
    arg: np.ndarray
    bis: np.ndarray
    typ: np.ndarray
    komplex: np.ndarray
    zeiger: np.ndarray
    verweis: np.ndarray          # Platznummern der Einträge, -1 = fehlt
    laenge: np.ndarray

    def __post_init__(self):
        n = len(self.nr)
        self.halt = np.zeros(n, np.bool_)
        self.marke = np.full(n, -1, np.int64)
        self.platz = np.empty(n, np.int32)
        self._m = 0
        self.neu = int(self.nr.max()) + 1        # erste freie Nummer

    @classmethod
    def lesen(cls, pfad: str) -> "StepText | None":
        """None, wenn der Aufbau ungewöhnlich ist; dann liest der CAD-Kern die Datei im Ganzen."""
        b = np.fromfile(pfad, np.uint8)
        n, r = int(np.count_nonzero(b == 59)) + 1, int(np.count_nonzero(b == 35)) + 1
        nr, von, arg, bis = (np.empty(n, np.int64) for _ in range(4))
        typ, komplex, zeiger, verweis = np.empty(n, np.uint64), np.empty(n, np.bool_), np.empty(n + 1, np.int64), np.empty(r, np.int64)
        k, r, anfang, abschnitte = _eintraege(b, nr, von, arg, bis, typ, komplex, zeiger, verweis)
        if k < 1 or abschnitte != 1:
            return None
        nr, verweis = nr[:k], verweis[:r]
        if nr.max() > 8 * k + 50_000_000:
            return None
        tafel = np.full(int(nr.max()) + 2, -1, np.int32)
        tafel[nr] = np.arange(k, dtype=np.int32)
        verweis = tafel[np.minimum(verweis, len(tafel) - 1)]
        return cls(b, b[:anfang].tobytes() + b"\n", nr, von[:k], arg[:k], bis[:k], typ[:k], komplex[:k], zeiger[:k + 1], verweis,
                   (bis[:k] - von[:k] + 1).astype(np.int32))

    def vom_typ(self, *namen, komplex=False) -> np.ndarray:
        return np.nonzero(np.isin(self.typ, np.array([kennung(x) for x in namen], np.uint64)) & (self.komplex == komplex))[0]

    def verweise(self, e) -> np.ndarray:
        return self.verweis[self.zeiger[e]:self.zeiger[e + 1]]

    def text(self, e) -> bytes:
        return self.b[self.von[e]:self.bis[e]].tobytes()

    def bezeichnung(self, e) -> str:
        """Der Name, mit dem ein Eintrag beginnt."""
        t = self.b[self.arg[e]:self.bis[e]][:4000].tobytes()
        m = re.match(rb"\s*\(\s*'((?:[^']|'')*)'", t)
        return entschluesseln(m[1]) if m else ""

    def farben(self, teile) -> np.ndarray:
        """Farbe je Körper (k, 3) mit den Werten der Datei, -1 = keine Angabe."""
        aus = np.full((len(teile), 3), -1.0)
        stile = self.vom_typ("STYLED_ITEM", "OVER_RIDING_STYLED_ITEM", "CONTEXT_DEPENDENT_OVER_RIDING_STYLED_ITEM")
        if not len(stile) or not len(teile):
            return aus
        k = lambda *n: np.array([kennung(x) for x in n], np.uint64)                    # noqa: E731
        ziel, eintrag = np.full(len(stile), -1, np.int64), np.full(len(stile), -1, np.int64)
        self._m = int(_stile(stile, self.zeiger, self.verweis, self.typ, k("STYLED_ITEM"), k("COLOUR_RGB", "DRAUGHTING_PRE_DEFINED_COLOUR", "PRE_DEFINED_COLOUR"),
                             k("CURVE_STYLE", "POINT_STYLE", "TEXT_STYLE"), self.marke, self._m, ziel, eintrag))
        gut = (ziel >= 0) & (eintrag >= 0)
        ziel, eintrag = ziel[gut], eintrag[gut]
        if not len(ziel):
            return aus
        u, inv = np.unique(eintrag, return_inverse=True)
        werte = np.full((len(u), 3), -1.0)
        rgb = self.typ[u] == kennung("COLOUR_RGB")
        w = np.empty((int(rgb.sum()), 3))
        _farbwerte(self.b, self.arg, u[rgb], w)
        werte[rgb] = np.clip(w, 0, 1)
        for i in np.nonzero(~rgb)[0]:
            werte[i] = FARBNAMEN.get(self.bezeichnung(u[i]).lower(), (-1, -1, -1))
        nummer = np.full(len(self.nr), -1, np.int32)
        ok = werte[inv.ravel(), 0] >= 0
        nummer[ziel[ok]] = inv.ravel()[ok]
        darstellung = np.isin(self.typ[ziel], k(*DARSTELLUNGEN)) & ok                  # eine ganze Darstellung ist eingefärbt
        for e, n in zip(ziel[darstellung], inv.ravel()[darstellung]):
            for q in self.verweise(e)[:-1]:
                if q >= 0 and nummer[q] < 0:
                    nummer[q] = n
        je = np.full(len(teile), -1, np.int64)
        _koerperfarben(np.asarray(teile, np.int64), self.zeiger, self.verweis, self.typ, k("CLOSED_SHELL", "OPEN_SHELL"), nummer, je)
        aus[je >= 0] = werte[je[je >= 0]]
        return aus

    def _marken(self, n=1) -> int:
        self._m += n
        return self._m - n

    def huelle(self, start) -> np.ndarray:
        k, _ = _huelle(np.asarray(start, np.int64), self.zeiger, self.verweis, self.laenge, self.halt, self.marke, self._marken(), self.platz)
        return self.platz[:k].copy()

    def auszug(self, liste) -> bytes:
        aus = np.empty(int(self.laenge[liste].sum()), np.uint8)
        k = _kopieren(self.b, self.von, self.bis, liste, aus)
        return aus[:k].tobytes()

    def messen(self, teile):
        """(Textlänge, Umfang (k, 2, 3)) der Körper in Dateieinheiten."""
        z = np.zeros(len(teile), np.int64)
        k = np.empty((len(teile), 2, 3))
        k[:, 0], k[:, 1] = np.inf, -np.inf
        _teile_messen(teile, self.b, self.arg, self.typ, self.zeiger, self.verweis, self.laenge, self.halt, self.marke, self._marken(len(teile)),
                      self.platz, kennung("VERTEX_POINT"), kennung("CARTESIAN_POINT"), z, k)
        return z, k

    def paeckchen(self, flaechen, grenze) -> list[np.ndarray]:
        nummer = np.zeros(len(flaechen), np.int64)
        n = _paeckchen(flaechen, self.zeiger, self.verweis, self.laenge, self.halt, self.marke, self._marken(len(flaechen) + 1), self.platz,
                       grenze, nummer)
        return [flaechen[nummer == i] for i in range(n)]

    def facetten(self, flaechen):
        """(Dreiecke in Dateieinheiten, übrige Flächen)"""
        rest = np.zeros(len(flaechen), np.bool_)
        aus = np.empty((self._ecken(flaechen), 3, 3))
        k = _facetten(flaechen, self.b, self.arg, self.bis, self.typ, self.zeiger, self.verweis, FACETTENTYPEN, rest, aus)
        return aus[:k].copy(), flaechen[rest]

    def _ecken(self, flaechen) -> int:
        """Obergrenze für die Zahl der Dreiecke: Ecken der ersten Ringe."""
        z, v = self.zeiger, self.verweis
        f = flaechen[flaechen >= 0]
        f = f[z[f + 1] > z[f]]
        rand = v[z[f]]
        rand = rand[rand >= 0]
        rand = rand[z[rand + 1] > z[rand]]
        ring = v[z[rand]]
        ring = ring[ring >= 0]
        return int((z[ring + 1] - z[ring]).sum()) + 1
