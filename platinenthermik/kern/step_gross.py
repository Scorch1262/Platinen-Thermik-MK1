"""Große STEP-Dateien paketweise auf mehreren Prozessorkernen einlesen.

Der CAD-Kern liest eine Datei nur auf einem Kern und hält dabei alles im Speicher. Deshalb wird der Text hier zerlegt:

1. Im Aufbau der Baugruppe wird jeder Körper durch eine Marke aus vier Punkten ersetzt. Der CAD-Kern liest diesen kleinen Rest und
   liefert so Lage, Einheit und Bauteilnamen jedes Einbaus. Körpernamen und Farben kommen direkt aus dem Text.
2. Die Körper wandern in Pakete, die mehrere Prozesse nebeneinander lesen und vernetzen. Sehr große Körper werden flächenweise geteilt.
3. Körper aus ebenen Facetten und Platinenseiten mit sehr vielen Bohrungen brauchen den CAD-Kern nicht, sie werden direkt übernommen.
4. Mehrfach verbaute Teile werden nur einmal gelesen und dann an jede Stelle gesetzt.
5. Stürzt der CAD-Kern an einem Körper ab, bleibt er hängen oder braucht er zu viel Speicher, wird nur dieser Körper durch einen Quader ersetzt.

Passt der Aufbau einer Datei nicht dazu, liefert ``lade`` None, und die Datei wird am Stück gelesen.
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

AB_GROESSE = 1_500_000                 # Zeichen; darunter lohnt sich das Aufteilen nicht
PAKET = 2_500_000
TEILEN_AB = 100_000                    # ab dieser Textlänge wird bei einem Körper geprüft, ob er sich zerlegen lässt
DREIECKE = 1_800_000                   # so viele soll das ganze Modell höchstens etwa haben; das Rechengitter ist ohnehin gröber
KOERPER = ("MANIFOLD_SOLID_BREP", "BREP_WITH_VOIDS", "FACETED_BREP")
TEILE = (*KOERPER, "SHELL_BASED_SURFACE_MODEL")
TEILBAR = ("MANIFOLD_SOLID_BREP", "FACETED_BREP", "SHELL_BASED_SURFACE_MODEL")
WURZELN = ("SHAPE_DEFINITION_REPRESENTATION", "CONTEXT_DEPENDENT_SHAPE_REPRESENTATION", "SHAPE_REPRESENTATION_RELATIONSHIP",
           "NEXT_ASSEMBLY_USAGE_OCCURRENCE")
FRIST = 100.0, 60.0                    # Sekunden je Paket: fest und je Million Zeichen
_L = 1000.0                            # Kantenlänge der Marken in Dateieinheiten


# ============================================================================= Marken
def _marke(nr: int, k: int) -> tuple[str, str]:
    """Vier Punkte, aus denen sich Nummer, Lage und Maßstab ablesen lassen. nr: erste freie Eintragsnummer (vier Stück)."""
    p = ((0, 0, 0), (_L, 0, 0), (0, k + 2, 0), (0, 0, _L))
    punkte = "".join(f"#{nr + i}=CARTESIAN_POINT('',({q[0]:.1f},{q[1]:.1f},{q[2]:.1f}));\n" for i, q in enumerate(p))
    return punkte, f"GEOMETRIC_SET('',(#{nr},#{nr + 1},#{nr + 2},#{nr + 3}))"


def _marke_lesen(form):
    """(Nummer, Matrix 3x3, Ursprung), wenn die Form eine Marke ist, sonst None. Welt = Matrix @ Datei + Ursprung"""
    from OCP.BRep import BRep_Tool
    from OCP.TopAbs import TopAbs_COMPOUND, TopAbs_VERTEX
    from OCP.TopoDS import TopoDS, TopoDS_Iterator
    if form.ShapeType() != TopAbs_COMPOUND or form.NbChildren() != 4:
        return None
    p, it = [], TopoDS_Iterator(form)
    while it.More():
        q = it.Value()
        if q.ShapeType() != TopAbs_VERTEX:
            return None
        q = BRep_Tool.Pnt_s(TopoDS.Vertex(q))
        p.append((q.X(), q.Y(), q.Z()))
        it.Next()
    p = np.array(p)
    d = p[1:] - p[0]
    if not np.linalg.norm(d[0]) > 0:
        return None
    k = round(float(np.linalg.norm(d[1]) / np.linalg.norm(d[0])) * _L)
    return k - 2, np.column_stack([d[0] / _L, d[1] / k, d[2] / _L]), p[0]


def _durchgehen(form, marke, sonst):
    """Baum der Baugruppe in Reihenfolge ablaufen."""
    from OCP.TopAbs import TopAbs_COMPOUND
    from OCP.TopoDS import TopoDS_Iterator
    stapel = [form]
    while stapel:
        f = stapel.pop()
        if (m := _marke_lesen(f)) is not None:
            marke(*m)
        elif f.ShapeType() != TopAbs_COMPOUND:
            sonst(f)
        else:
            it, kinder = TopoDS_Iterator(f), []
            while it.More():
                kinder.append(it.Value())
                it.Next()
            stapel += kinder[::-1]


# ============================================================================= Arbeiter (eigener Prozess)
def _lebt(pid: int) -> bool:
    import psutil
    try:
        return psutil.pid_exists(pid)
    except Exception:  # noqa: BLE001  (im Zweifel weiterarbeiten)
        return True


def _umbenennen(alt, neu):
    """Erst die fertige Datei bekommt ihren Namen. Virenscanner halten neue Dateien unter Windows kurz fest, deshalb mehrere Versuche."""
    for versuch in range(100):
        try:
            return os.replace(alt, neu)
        except PermissionError:
            if versuch == 99:
                raise
            time.sleep(0.02)


def _loeschen(datei):
    try:
        os.remove(datei)
    except OSError:                             # der Ordner wird am Ende ohnehin gelöscht
        pass


def _nehmen(paket: str, nummer: str) -> bool:
    """Sichert einem Arbeiter das Paket. Von mehreren gleichzeitigen Versuchen gelingt auf jedem System genau einer.

    Umbenennen taugt dafür nicht: Haben zwei Prozesse die Datei unter Windows schon geöffnet, gelingt es beiden, und dem ersten fehlt
    danach sein Paket. Der Vermerk bleibt liegen, bis der Ordner gelöscht wird, und nennt den Besitzer, falls der abstürzt.
    """
    try:
        h = os.open(paket + ".wer", os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except OSError:
        return False
    try:
        os.write(h, nummer.encode())
    finally:
        os.close(h)
    return True


def _speichern(ziel, **felder):
    with open(ziel + ".tmp", "wb") as f:
        np.savez(f, **felder)
    _umbenennen(ziel + ".tmp", ziel)


def _form_lesen(datei):
    from OCP.IFSelect import IFSelect_ReturnStatus
    from OCP.STEPControl import STEPControl_Reader
    leser = STEPControl_Reader()
    if leser.ReadFile(datei) != IFSelect_ReturnStatus.IFSelect_RetDone:
        raise ValueError("nicht lesbar")
    leser.TransferRoots()
    form = leser.OneShape()
    if form is None or form.IsNull():
        raise ValueError("keine Geometrie")
    return form


def _marken_und_rest(form):
    marken, rest = [], []
    _durchgehen(form, lambda k, m, o: marken.append((k, np.column_stack([m, o]))), rest.append)
    return marken, rest


def _aufbau(datei, ziel, schlicht):
    """Schritt 1: Lage aller Marken mit dem Baum der Baugruppe, dazu alles, was ohne Marke in der Datei steht.

    schlicht: ohne Namen, falls der CAD-Kern an der Baumstruktur scheitert.
    """
    from . import step_lader as sl
    if schlicht:
        e = sl.Einbau()
        marken, rest = _marken_und_rest(_form_lesen(datei))
        for f in rest:
            sl.vernetzen(f, sl.umfang(f))
            e.netze.append(sl.dreiecke_von(f))
        for q, m in [(-1 - k, m) for k, m in marken] + [(i, np.eye(4)[:3]) for i in range(len(e.netze))]:
            e.quelle.append(q)
            e.lage.append(m)
            e.farbe.append((-1.0, -1.0, -1.0))
            e.name.append("")
        e.baum = [dict(name="", typ="", nr=list(range(len(e.quelle))), kinder=[])]
    else:
        e = sl.einlesen(datei, _marken_und_rest)
    _speichern(ziel, quelle=np.array(e.quelle, np.int64), lage=np.array(e.lage).reshape(-1, 3, 4), farbe=np.array(e.farbe, float).reshape(-1, 3),
               knamen=np.array(e.name, dtype=str), baum=np.array(json.dumps(e.baum)), je=np.array([len(t) for t in e.netze], np.int64),
               netze=np.concatenate(e.netze) if e.netze else np.zeros((0, 3, 3), np.float32))


def _paket(datei, ziel, diag, stufe, rate):
    """Schritt 2: Körper eines Pakets vernetzen. Koordinaten in Millimetern, ohne die Lage in der Baugruppe.

    rate: Dreiecke je Textzeichen, die das Paket haben darf. Werden es mehr, wird gröber vernetzt.
    """
    from OCP.BRepTools import BRepTools

    from .step_lader import STUFEN, dreiecke_von, vernetzen, zahl_dreiecke
    nr, formen = [], []

    def marke(k, m, _):
        nr.append(k)
        formen.append([])
    _durchgehen(_form_lesen(datei), marke, lambda f: formen[-1].append(f))
    erlaubt = max(rate * os.path.getsize(datei), 3000)
    for st in range(stufe, STUFEN):
        summe = 0
        for ff in formen:
            for f in ff:
                vernetzen(f, diag, st, False)
                summe += zahl_dreiecke(f)
        if summe <= erlaubt or st == STUFEN - 1:
            break
        for ff in formen:
            for f in ff:
                BRepTools.Clean_s(f)
    t, je = [], np.zeros(len(nr), np.int64)
    for i, ff in enumerate(formen):
        for f in ff:
            q = dreiecke_von(f)
            t.append(q)
            je[i] += len(q)
    _speichern(ziel, nr=np.array(nr, np.int64), je=je, dreiecke=np.concatenate(t) if t else np.zeros((0, 3, 3), np.float32))


def arbeiter(ordner: str, eltern: int, nummer: str) -> int:
    """Unterprozess: holt sich Pakete aus dem Ordner, bis keine mehr kommen."""
    from .step_lader import pid_merken
    os.chdir(ordner)                            # kurze Namen ohne Umlaute für den CAD-Kern
    pid_merken(".", nummer)
    import OCP.STEPControl  # noqa: F401  (schon laden, während die Datei noch zerlegt wird)
    mass, geprueft = None, 0.0
    while True:
        voll = os.path.exists("ende")
        da = set(os.listdir("."))
        for paket in sorted(x[:-4] for x in da if x.endswith(".stp") and x[0] in "ap" and x[:-4] + ".wer" not in da):
            if not _nehmen(paket, nummer):
                continue
            datei, aus = paket + ".stp", f"x{paket}_{nummer}"
            try:
                if paket[0] == "a":
                    _aufbau(datei, aus + ".npz", paket != "a0")
                else:
                    if mass is None:
                        with open("mass.json") as f:
                            mass = json.load(f)
                    _paket(datei, aus + ".npz", **mass)
            except Exception as e:  # noqa: BLE001
                with open(aus + ".tmp", "w", encoding="utf-8") as f:
                    f.write(f"{type(e).__name__}: {e}")
                _umbenennen(aus + ".tmp", aus + ".fehler")
            _loeschen(datei)
            break
        else:
            if voll:
                return 0
            time.sleep(0.03)
        if time.time() - geprueft > 1:
            geprueft = time.time()
            if not _lebt(eltern):
                return 1


# ============================================================================= Hauptprogramm
def _arbeiterzahl() -> int:
    import psutil
    n = os.cpu_count() or 2
    n = n if n <= 4 else max(4, round(n * 0.6))
    try:
        s = psutil.virtual_memory()
        n = min(n, max(1, int(min(s.total / 2**30 / 1.8, s.available / 2**30 / 1.0))))
    except Exception:  # noqa: BLE001
        n = min(n, 4)
    return min(n, 10)


class _Mannschaft:
    """Startet und überwacht die Arbeiter."""

    def __init__(self, ordner, befehl, zahl):
        self.ordner, self.befehl = ordner, befehl
        self.gestartet, self.gesehen, self.geprueft, self.fristen, self.abgebrochen = 0, set(), 0.0, {}, {}
        self.leute = [self._einer() for _ in range(zahl)]

    def _einer(self):
        from .step_lader import starten
        self.gestartet += 1
        p = starten(self.befehl("--step-pakete", self.ordner, str(os.getpid()), str(self.gestartet)))
        p.nummer = str(self.gestartet)
        return p

    def pfad(self, name):
        return os.path.join(self.ordner, name)

    def geben(self, name, inhalt: list[bytes]):
        self.fristen[name] = FRIST[0] + FRIST[1] * sum(map(len, inhalt)) / 1e6
        with open(self.pfad(name + ".tmp"), "wb") as f:
            f.writelines(inhalt)
        _umbenennen(self.pfad(name + ".tmp"), self.pfad(name + ".stp"))

    def fertige(self):
        """Neue Ergebnisse: (Paketname, Datei oder None bei einem Fehler)."""
        aus = []

        def neu(name, datei):
            if name not in self.gesehen:
                self.gesehen.add(name)
                aus.append((name, datei))
        da = set(os.listdir(self.ordner))
        for x in da:
            if x.startswith("x") and x.endswith((".npz", ".fehler")):
                neu(x[1:].split("_")[0], self.pfad(x) if x.endswith(".npz") else None)
        for i, p in enumerate(self.leute):          # abgestürzt? Paket melden und Ersatz starten
            if p.poll() is None or not p.returncode:
                continue
            for x, wer in self._belegt():
                if wer in (p.nummer, ""):           # leer: beim Vermerken selbst abgestürzt
                    self.abgebrochen.setdefault(x, f"abgestürzt, Code {p.returncode & 0xFFFFFFFF:#x}")
                    neu(x, None)
            if self.gestartet > 400 + len(self.leute):
                raise RuntimeError("Arbeiter starten nicht")
            self.leute[i] = self._einer()
        self._aufpassen()
        return aus

    def _belegt(self):
        """Pakete, an denen gerade gearbeitet wird: (Name, Nummer des Arbeiters)"""
        da = set(os.listdir(self.ordner))
        fertig = {x[1:].split("_")[0] for x in da if x.startswith("x") and x.endswith((".npz", ".fehler"))} | self.gesehen
        for x in da:
            if x.endswith(".wer") and x[:-4] not in fertig:
                try:
                    with open(self.pfad(x), encoding="ascii") as f:
                        yield x[:-4], f.read()
                except OSError:
                    pass

    def _aufpassen(self):
        """Beendet Arbeiter, die hängen oder den Arbeitsspeicher aufbrauchen. Ihr Paket gilt danach als gescheitert."""
        if time.time() - self.geprueft < 0.5:
            return
        import psutil
        self.geprueft = time.time()
        pid = {}
        for x in os.listdir(self.ordner):
            if x.startswith("pid_"):
                try:
                    with open(self.pfad(x), encoding="ascii") as f:
                        pid[f.read()] = int(x[4:])
                except (OSError, ValueError):
                    pass
        try:
            s = psutil.virtual_memory()
        except Exception:  # noqa: BLE001
            return
        belegt = []
        for paket, wer in self._belegt():
            try:
                p = psutil.Process(pid[wer])
                belegt.append((p.memory_info().rss, paket, wer, p, time.time() - os.path.getmtime(self.pfad(paket + ".wer"))))
            except (psutil.Error, KeyError, OSError):
                continue
        for i, (rss, paket, wer, p, dauer) in enumerate(sorted(belegt, key=lambda q: -q[0])):
            grund = ""
            if dauer > self.fristen.get(paket, 1e9):
                grund = f"nach {dauer:.0f} s abgebrochen"
            elif rss > max(2.5 * 2**30, 0.45 * s.total) or i == 0 and rss > 2**30 and s.available < 0.07 * s.total:
                grund = f"braucht zu viel Arbeitsspeicher ({rss / 2**30:.1f} GB)"
            if grund:
                self.abgebrochen[paket] = grund
                try:
                    p.kill()
                except psutil.Error:
                    pass

    def grund(self, name) -> str:
        """Fehlertext, den der Arbeiter zu einem Paket hinterlassen hat."""
        for x in os.listdir(self.ordner):
            if x.startswith(f"x{name}_") and x.endswith(".fehler"):
                with open(self.pfad(x), encoding="utf-8") as f:
                    return f.read()
        return self.abgebrochen.get(name, "abgestürzt")

    def ende(self):
        import psutil
        for p in self.leute:
            if p.poll() is None:
                p.kill()
        for x in os.listdir(self.ordner):             # die exe startet unter Umständen zwei Prozesse je Arbeiter
            if x.startswith("pid_") and x != f"pid_{os.getpid()}":
                try:
                    psutil.Process(int(x[4:])).kill()
                except (psutil.Error, ValueError):
                    pass
        for p in self.leute:
            p.wait()


def _bezug(s, teile):
    """Zu jedem Körper den Kontext (Einheiten, Genauigkeit) der Darstellung, in der er steht."""
    from .step_text import DARSTELLUNGEN, kennung
    darstellungen = np.nonzero(np.isin(s.typ, np.array([kennung(x) for x in DARSTELLUNGEN], np.uint64)))[0]
    kontext, gut, gesucht = {}, {}, set(teile.tolist())
    for d in darstellungen:
        v = s.verweise(d)
        if len(v) < 2 or v[-1] < 0:
            continue
        if (c := int(v[-1])) not in gut:
            gut[c] = b"GLOBAL_UNIT_ASSIGNED_CONTEXT" in s.text(c)
        if not gut[c]:
            continue
        for e in v[:-1]:
            if int(e) in gesucht:
                kontext.setdefault(int(e), int(v[-1]))
    return kontext


def _rahmen(nr, kontext, inhalt) -> tuple[str, int]:
    """Ein Produkt mit einer Darstellung, die die genannten Einträge enthält."""
    z = ["APPLICATION_CONTEXT('')", f"PRODUCT_CONTEXT('',#{nr},'mechanical')", f"PRODUCT('p{nr}','p{nr}','',(#{nr + 1}))",
         f"PRODUCT_DEFINITION_FORMATION('','',#{nr + 2})", f"PRODUCT_DEFINITION_CONTEXT('part definition',#{nr},'design')",
         f"PRODUCT_DEFINITION('design','',#{nr + 3},#{nr + 4})", f"PRODUCT_DEFINITION_SHAPE('','',#{nr + 5})",
         f"ADVANCED_BREP_SHAPE_REPRESENTATION('',({','.join(f'#{i}' for i in inhalt)}),#{kontext})",
         f"SHAPE_DEFINITION_REPRESENTATION(#{nr + 6},#{nr + 7})"]
    return "".join(f"#{nr + i}={q};\n" for i, q in enumerate(z)), nr + len(z)


_SCHLUSS = b"ENDSEC;\nEND-ISO-10303-21;\n"


def _pakettext(s, auftraege, kontext) -> list[bytes]:
    """auftraege: (laufende Nummer, Platz des Körpers, Flächen oder None = ganzer Körper)"""
    wurzeln, neu, nr, gruppen = [], [], s.neu, {}
    for k, e, flaechen in auftraege:
        punkte, satz = _marke(nr, k)
        neu.append(f"{punkte}#{nr + 4}={satz};\n")
        inhalt = [nr + 4]
        nr += 5
        if flaechen is None:
            wurzeln.append(np.array([e]))
            inhalt.append(int(s.nr[e]))
        else:
            wurzeln.append(flaechen)
            neu.append(f"#{nr}=OPEN_SHELL('',({','.join(f'#{i}' for i in s.nr[flaechen])}));\n#{nr + 1}=SHELL_BASED_SURFACE_MODEL('',(#{nr}));\n")
            inhalt.append(nr + 1)
            nr += 2
        gruppen.setdefault(kontext[e], []).extend(inhalt)
    for c, inhalt in gruppen.items():
        t, nr = _rahmen(nr, int(s.nr[c]), inhalt)
        neu.append(t)
    halt = s.halt[[e for _, e, f in auftraege]]
    s.halt[[e for _, e, f in auftraege]] = False
    liste = s.huelle(np.concatenate([*wurzeln, np.array(list(gruppen))]))
    s.halt[[e for _, e, f in auftraege]] = halt
    return [s.kopf, s.auszug(liste), "".join(neu).encode("latin1"), _SCHLUSS]


def _zerlegen(s, e, z, schalen, ebenen):
    """Teilt einen großen Körper: (Dreiecke, die schon fertig sind, Flächen für den CAD-Kern) oder None, wenn er ganz bleiben soll."""
    from .step_eben import LOECHER, NichtEben
    sch = s.verweise(e)
    if not len(sch) or sch.min() < 0 or not np.isin(s.typ[sch], schalen).all() or s.komplex[sch].any():
        return None
    flaechen = np.concatenate([s.verweise(q) for q in sch]).astype(np.int64)
    if not len(flaechen) or flaechen.min() < 0:
        return None
    fertig = []
    t, uebrig = s.facetten(flaechen)
    if len(uebrig) < 0.5 * len(flaechen):
        fertig.append(t)
        flaechen = uebrig
    viele = s.zeiger[flaechen + 1] - s.zeiger[flaechen] - 1 >= LOECHER
    for f in flaechen[viele]:
        try:
            fertig.append(ebenen.flaeche(int(f)))
        except (NichtEben, ValueError, IndexError, KeyError, TypeError, ZeroDivisionError, FloatingPointError):
            continue
        flaechen = flaechen[flaechen != f]
    if not fertig and z <= 1.5 * PAKET:
        return None
    return np.concatenate(fertig) if fertig else np.zeros((0, 3, 3)), flaechen


_QUADER = np.array([(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7), (0, 1, 5), (0, 5, 4), (1, 2, 6), (1, 6, 5), (2, 3, 7), (2, 7, 6), (3, 0, 4), (3, 4, 7)])


def _quader(kasten):
    (a, b, c), (d, e, f) = kasten
    return np.array([[a, b, c], [d, b, c], [d, e, c], [a, e, c], [a, b, f], [d, b, f], [d, e, f], [a, e, f]], float)[_QUADER]


def lade(pfad: str, ordner: str, befehl, melde=None, zahl=None):
    """Liefert das Rohmodell oder None. ``melde(Anteil, Text)`` berichtet den Fortschritt."""
    from .step_eben import Ebenenleser
    from .step_lader import Einbau, name_saeubern, notieren, zusammensetzen
    from .step_text import StepText, kennung
    melde = melde or (lambda *_: None)
    team = _Mannschaft(ordner, befehl, zahl or _arbeiterzahl())
    try:
        melde(0.02, "Datei wird zerlegt")
        s = StepText.lesen(pfad)
        if s is None:
            return None
        teile = s.vom_typ(*TEILE)
        kontext = _bezug(s, teile)
        teile = np.array([e for e in teile if int(e) in kontext], np.int64)
        wurzeln = np.concatenate([s.vom_typ(*WURZELN), s.vom_typ("REPRESENTATION_RELATIONSHIP", *WURZELN, komplex=True)])
        if not len(teile) or not len(wurzeln):
            return None

        # ---- Aufbau mit Marken statt Körpern
        s.halt[teile] = True
        liste = s.huelle(wurzeln)
        platz = np.full(len(s.nr), -1, np.int64)
        platz[teile] = np.arange(len(teile))
        benutzt = platz[liste]
        neu, nr = [], s.neu
        for k in benutzt[benutzt >= 0]:
            punkte, satz = _marke(nr, int(k))
            neu.append(f"{punkte}#{s.nr[teile[k]]}={satz};\n")
            nr += 4
        if not neu:
            return None
        aufbau = [s.kopf, s.auszug(liste[benutzt < 0]), "".join(neu).encode("latin1"), _SCHLUSS]
        team.geben("a0", aufbau)
        zeichen, kasten = s.messen(teile)
        farben = s.farben(teile)
        teilbar = np.isin(s.typ[teile], np.array([kennung(x) for x in TEILBAR], np.uint64))
        schalen = np.array([kennung(x) for x in ("CLOSED_SHELL", "OPEN_SHELL")], np.uint64)

        # ---- Lage abwarten, daraus die Gesamtgröße und damit die Netzfeinheit bestimmen
        melde(0.05, "Aufbau der Baugruppe wird gelesen")
        a = None
        for name in ("a0", "a1"):
            if name == "a1":
                notieren(ordner, f"Aufbau der Baugruppe: {team.grund('a0')}. Zweiter Versuch ohne Namen.")
                team.geben(name, aufbau)
            while not (f := team.fertige()):
                time.sleep(0.03)
            if f[0][1] is not None:
                with np.load(f[0][1]) as d:
                    a = {k: d[k] for k in d.files}
                _loeschen(f[0][1])
                break
        if a is None or not (a["quelle"] < 0).any():
            notieren(ordner, f"Aufbau der Baugruppe nicht lesbar: {team.grund('a1')}")
            return None
        stellen = np.nonzero(a["quelle"] < 0)[0]
        marke = -1 - a["quelle"][stellen]
        if marke.max() >= len(teile):
            return None
        ecken = kasten[marke][:, [[0, 0, 0], [0, 0, 1], [0, 1, 0], [0, 1, 1], [1, 0, 0], [1, 0, 1], [1, 1, 0], [1, 1, 1]], [0, 1, 2]]
        welt = np.einsum("kab,knb->kna", a["lage"][stellen][:, :, :3], ecken) + a["lage"][stellen][:, None, :, 3]
        welt = welt[np.isfinite(welt).all((1, 2))].reshape(-1, 3)
        if not len(welt):
            return None
        last = float(zeichen[marke].sum())                         # mehrfach verbaute Teile zählen mehrfach
        with open(team.pfad("mass.json"), "w") as f:
            json.dump({"diag": float(np.linalg.norm(np.ptp(welt, axis=0))), "stufe": 0 if last < 6e7 else 1 if last < 2.5e8 else 2,
                       "rate": DREIECKE / max(last, 1.0)}, f)

        # ---- Pakete packen, Facetten und Lochplatten gleich selbst übernehmen
        gebraucht = np.zeros(len(teile), bool)
        gebraucht[marke] = True
        direkt, pakete, voll, summe, gesamt = {}, {}, [], 0, float(zeichen[gebraucht].sum()) or 1.0
        koerper_ges, fertig_z, erledigt_k = int(gebraucht.sum()), 0.0, 0
        offene, gescheitert, netze = {}, {}, {}                    # offene: Pakete, an denen ein Körper noch hängt
        ebenen = Ebenenleser(s, 0.45 if last < 6e7 else 0.65)      # rad je Teilstrich

        def abgeben():
            nonlocal voll, summe
            if voll:
                name = f"p{len(pakete):05d}"
                pakete[name] = summe, voll
                for k, _, _ in voll:
                    offene[k] = offene.get(k, 0) + 1
                team.geben(name, _pakettext(s, voll, kontext))
                voll, summe = [], 0

        def einsammeln():
            nonlocal fertig_z, erledigt_k
            for name, datei in team.fertige():
                z, inhalt = pakete[name]
                if datei is None and len(inhalt) > 1:              # jeder Körper bekommt einen eigenen Versuch
                    notieren(ordner, f"Paket {name} mit {len(inhalt)} Körpern: {team.grund(name)}. Die Körper werden einzeln gelesen.")
                    for i, q in enumerate(inhalt):
                        n = f"{name}e{i:05d}"
                        pakete[n] = z / len(inhalt), [q]
                        team.geben(n, _pakettext(s, [q], kontext))
                    continue
                if datei is None:
                    k = inhalt[0][0]
                    gescheitert[k] = team.grund(name)
                else:
                    with np.load(datei) as d:
                        grenzen, t = np.append(0, np.cumsum(d["je"])), d["dreiecke"]
                        for i, k in enumerate(d["nr"]):
                            netze.setdefault(int(k), []).append(t[grenzen[i]:grenzen[i + 1]])
                    _loeschen(datei)
                fertig_z += z
                for k, _, _ in inhalt:
                    offene[k] -= 1
                    erledigt_k += not offene[k]
                melde(0.08 + 0.86 * min(fertig_z / gesamt, 1), f"Körper {min(erledigt_k, koerper_ges)} von {koerper_ges}" if koerper_ges > 1 else
                      f"Flächen werden gelesen, {100 * min(fertig_z / gesamt, 1):.0f} %")

        # die größten zuerst, damit am Ende nicht alle auf einen warten
        for k in sorted(np.nonzero(gebraucht)[0], key=lambda k: -zeichen[k]):
            k, e, z = int(k), int(teile[k]), int(zeichen[k])
            if teilbar[k] and z > TEILEN_AB and (q := _zerlegen(s, e, z, schalen, ebenen)) is not None:
                direkt[k], flaechen = q
                abgeben()
                gruppen = s.paeckchen(flaechen, PAKET) if len(flaechen) else []
                for f in gruppen:
                    voll, summe = [(k, e, f)], z / len(gruppen)
                    abgeben()
                if not gruppen:
                    fertig_z += z
                    erledigt_k += 1
                einsammeln()
                continue
            voll.append((k, e, None))
            summe += z
            if summe >= PAKET:
                abgeben()
                einsammeln()
        abgeben()
        while any(offene.values()):
            einsammeln()
            time.sleep(0.03)
        open(team.pfad("ende"), "w").close()

        # ---- alles an seinen Platz setzen
        melde(0.95, "Körper werden zusammengesetzt")
        e, wo, ersetzt = Einbau(), {}, 0
        grenzen = np.append(0, np.cumsum(a["je"]))
        e.netze = [a["netze"][grenzen[i]:grenzen[i + 1]] for i in range(len(a["je"]))]
        mass = {int(k): float(np.linalg.norm(m[:, 0])) for k, m in zip(marke[::-1], a["lage"][stellen][::-1])}
        for k, f in mass.items():
            t = netze.pop(k, [])
            if k in direkt:
                t = [(direkt.pop(k) * f).astype(np.float32), *t]
            if k in gescheitert or not sum(map(len, t)):
                if not np.isfinite(kasten[k]).all() or not (np.ptp(kasten[k], axis=0) > 0).sum() > 1:
                    t = []
                else:
                    notieren(ordner, f"Körper {k} „{s.bezeichnung(teile[k])}“ (#{s.nr[teile[k]]}): {gescheitert.get(k, 'ohne Netz')}, durch einen Quader ersetzt")
                    t = [(_quader(kasten[k]) * f).astype(np.float32)]
                    ersetzt += 1
            wo[k] = len(e.netze)
            e.netze.append(np.concatenate(t) if t else np.zeros((0, 3, 3), np.float32))
        for q, m, c, n in zip(a["quelle"].tolist(), a["lage"], a["farbe"].tolist(), a["knamen"].tolist()):
            if q < 0:
                k = -1 - q
                e.quelle.append(wo[k])
                e.lage.append(np.column_stack([m[:, :3] / mass[k], m[:, 3]]))
                e.farbe.append(tuple(farben[k]) if farben[k, 0] >= 0 else tuple(c))
                e.name.append(n or name_saeubern(s.bezeichnung(teile[k])))
            else:
                e.quelle.append(q)
                e.lage.append(m)
                e.farbe.append(tuple(c))
                e.name.append(n)
        e.baum = json.loads(str(a["baum"]))
        del s, a
        return zusammensetzen(e, os.path.basename(pfad), ersetzt)
    finally:
        team.ende()
