"""Projektdatei (.thermik): ein ZIP mit allen STEP-Dateien, dem Wärmebild und den Einstellungen. Damit lässt sie sich einzeln weitergeben."""
from __future__ import annotations

import json
import os
import tempfile
import zipfile
from dataclasses import asdict, dataclass, field

import numpy as np

from . import modell, waermebild
from . import werkstoffe as ws
from .kurve import Kurve
from .step_lader import Rohmodell, oeffnen, speichern
from .umgebung import Umgebung

ENDUNG = ".thermik"
FORMAT = 3                                   # 3: mehrere Platinen, 2: Kühlkörper oder Gehäuse in der Datei der Platine markiert, sonst wird weiter 1 geschrieben


class ProjektFehler(Exception):
    pass


@dataclass
class Fuehler:
    """Virtueller Messpunkt."""
    name: str
    ort: tuple                               # mm in der Szene
    teil: int | None = None                  # Teil.nr, None = freie Stelle (Luft)
    marke: str = ""                          # Name des Messpunkts im Wärmebild

    def als_dict(self):
        return dict(name=self.name, ort=[float(x) for x in self.ort], teil=self.teil, marke=self.marke)


@dataclass
class Projekt:
    platine: modell.Einfuhr | None = None
    anbau: list = field(default_factory=list)        # Einfuhr: Kühlkörper und Gehäuse
    zusatz: list = field(default_factory=list)       # Ersatzquellen aus dem Wärmebild
    aufbau: ws.Platinenaufbau = field(default_factory=ws.Platinenaufbau)
    umgebung: Umgebung = field(default_factory=Umgebung)
    messung: Umgebung = field(default_factory=Umgebung)      # Bedingungen bei der Aufnahme des Wärmebilds
    messung_mit_kk: bool = False
    leistung: Kurve = field(default_factory=lambda: Kurve.konstant(100.0))
    bild: waermebild.Waermebild | None = None
    ecken: np.ndarray | None = None                  # Lage der Platinenecken im Bild
    seite: int = 1                                   # 1: Bild zeigt die Bestückungsseite, -1: die Rückseite
    rahmen: int = -1                                 # Platine, um die der Rahmen im Wärmebild liegt, -1 = um alle
    gesamt: float = 0.0                              # bekannte Verlustleistung [W], 0 = unbekannt
    h_faktor: float = 1.0
    eigene: dict = field(default_factory=dict)       # Name -> Werkstoff
    fuehler: list = field(default_factory=list)
    dauer: float = 0.0
    betriebswarm: bool = False
    genauigkeit: str = "mittel"
    stroemung: bool = True

    @property
    def teile(self) -> list:
        aus = list(self.platine.teile) if self.platine else []
        aus += self.zusatz
        for e in self.anbau:
            aus += e.teile
        return aus

    def kontakte(self) -> dict:
        return {t.nr: ws.KONTAKT.get(e.kontakt, 1e-4) for e in self.anbau for t in e.teile}


def _teil_dict(t: modell.Teil) -> dict:
    return dict(name=t.name, typ=t.typ, art=t.art, werkstoff=t.werkstoff, stoffe=t.stoffe, leistung=t.leistung, quelle=t.quelle, anbindung=t.anbindung,
                grenze=t.grenze, vias=t.vias, aktiv=t.aktiv, nr=t.nr,
                aufbau=None if t.aufbau is None else asdict(t.aufbau))


def sichern(p: Projekt, pfad: str):
    """Schreibt erst neben die Datei und tauscht dann, damit bei einem Fehler das alte Projekt erhalten bleibt."""
    d = dict(format=3 if p.platine and len(p.platine.bretter) > 1 else 2 if any(e.aus_platine for e in p.anbau) else 1, rahmen=p.rahmen, programm="Platinen-Thermik-MK1", aufbau=asdict(p.aufbau), umgebung=p.umgebung.als_dict(), messung=p.messung.als_dict(),
             messung_mit_kk=p.messung_mit_kk, leistung=p.leistung.als_dict(), ecken=None if p.ecken is None else np.asarray(p.ecken).tolist(), seite=p.seite,
             gesamt=p.gesamt, h_faktor=p.h_faktor, eigene={k: v.als_dict() for k, v in p.eigene.items()}, fuehler=[f.als_dict() for f in p.fuehler], dauer=p.dauer,
             betriebswarm=p.betriebswarm, genauigkeit=p.genauigkeit, stroemung=p.stroemung, einfuhren=[], zusatz=[_teil_dict(t) for t in p.zusatz], bild=None)
    neben = pfad + ".teil"
    try:
        with zipfile.ZipFile(neben, "w", zipfile.ZIP_DEFLATED, compresslevel=5) as z, tempfile.TemporaryDirectory(prefix="platinenthermik_") as ordner:
            for n, e in enumerate(([p.platine] if p.platine else []) + p.anbau):
                if not e.aus_platine:                                 # markierte Teile stecken schon im Netz der Platine
                    netz = os.path.join(ordner, f"{n}.npz")
                    speichern(e.roh, netz)
                    z.write(netz, f"netze/{n}.npz", zipfile.ZIP_DEFLATED)
                if e.inhalt:
                    z.writestr(f"step/{n}_{e.roh.datei}", e.inhalt)
                d["einfuhren"].append(dict(datei=e.roh.datei, art=e.art, basis=e.basis.tolist(), versatz=e.versatz.tolist(), drehung=e.drehung.tolist(),
                                           kontakt=e.kontakt, teile=[_teil_dict(t) for t in e.teile],
                                           markiert=[t.nummern.tolist() for t in e.teile] if e.aus_platine else None,
                                           schicht=e.teile[0].nummern.tolist() if e.art == "platine" else None,
                                           bretter=[t.nummern.tolist() for t in e.bretter] if e.art == "platine" else None))
            for n, t in enumerate(p.zusatz):
                np.savez(os.path.join(ordner, "z.npz"), dreiecke=t.dreiecke, volumen=t.volumen, farben=t.farben, koerper=t.koerper)
                z.write(os.path.join(ordner, "z.npz"), f"zusatz/{n}.npz")
            if p.bild is not None:
                b = p.bild
                z.writestr("bild/" + b.name, b.inhalt, zipfile.ZIP_STORED)
                d["bild"] = dict(name=b.name, marken=[m.als_dict() for m in b.marken], werte=None if b.werte is None else b.werte.to_dict(), palette=b.palette,
                                 grenzen=list(b.grenzen), tabelle=None if b.tabelle is None else np.asarray(b.tabelle).tolist(), herkunft=b.herkunft)
            z.writestr("projekt.json", json.dumps(d, ensure_ascii=False, indent=1))
        os.replace(neben, pfad)
    except OSError as e:
        if os.path.exists(neben):
            os.remove(neben)
        raise ProjektFehler(f"Das Projekt lässt sich nicht speichern: {e.strerror or e}") from None


def laden(pfad: str) -> Projekt:
    try:
        return _laden(pfad)
    except (zipfile.BadZipFile, KeyError, ValueError, TypeError) as e:
        raise ProjektFehler(f"Die Projektdatei ist beschädigt oder kein Projekt dieses Programms ({type(e).__name__}).") from None


def _laden(pfad) -> Projekt:
    with zipfile.ZipFile(pfad) as z, tempfile.TemporaryDirectory(prefix="platinenthermik_") as ordner:
        d = json.loads(z.read("projekt.json"))
        if d["format"] > FORMAT:
            raise ProjektFehler("Das Projekt stammt aus einer neueren Programmversion.")
        p = Projekt(aufbau=ws.Platinenaufbau(**d["aufbau"]), umgebung=Umgebung.aus_dict(d["umgebung"]), messung=Umgebung.aus_dict(d["messung"]),
                    messung_mit_kk=d["messung_mit_kk"], leistung=Kurve.aus_dict(d["leistung"]), seite=d["seite"], gesamt=d["gesamt"], h_faktor=d["h_faktor"],
                    eigene={k: ws.Werkstoff(**v) for k, v in d["eigene"].items()}, dauer=d["dauer"], betriebswarm=d["betriebswarm"],
                    genauigkeit=d["genauigkeit"], stroemung=d["stroemung"], rahmen=d.get("rahmen", -1))
        nummern = {}

        def einstellen(t: modell.Teil, q: dict):
            for k in ("name", "typ", "werkstoff", "stoffe", "leistung", "quelle", "anbindung", "grenze", "vias", "aktiv"):
                setattr(t, k, q[k])
            t.aufbau = ws.Platinenaufbau(**q["aufbau"]) if q.get("aufbau") else None
            nummern[q["nr"]] = t.nr

        def npz(name) -> str:
            ziel = os.path.join(ordner, "x.npz")                 # fester Name, Pfade aus dem ZIP werden nie benutzt
            with open(ziel, "wb") as f:
                f.write(z.read(name))
            return ziel
        for n, q in enumerate(d["einfuhren"]):
            if q.get("markiert"):
                e = modell.herausloesen(p.platine, np.concatenate(q["markiert"]), q["art"], q["teile"][0]["name"])
                roh, e.vorher = p.platine.roh, []
            else:
                roh: Rohmodell = oeffnen(npz(f"netze/{n}.npz"), q["datei"])
                if q["art"] == "platine":
                    ohne = [k for u in d["einfuhren"] for m in u.get("markiert") or () for k in m]
                    bretter = q.get("bretter") or ([q["schicht"]] if q.get("schicht") else None)
                    e = modell.platine_einfuegen(roh, ohne, np.array(q["basis"]), bretter, alt=True)
                else:
                    e, _ = modell.teil_einfuegen(roh, q["art"], p.platine)
            if len(e.teile) != len(q["teile"]):
                raise ValueError("Teile")
            if q["art"] != "platine":
                e.basis, e._lokal = np.array(q["basis"]), []
                for t in e.teile:
                    t.dreiecke = roh.auswahl(t.nummern)[0].astype(np.float64)
                e.versatz, e.drehung, e.kontakt = np.array(q["versatz"]), np.array(q["drehung"]), q["kontakt"]
                e.stellen()
            for t, u in zip(e.teile, q["teile"]):
                einstellen(t, u)
            for name in z.namelist():
                if name.startswith(f"step/{n}_"):
                    e.inhalt = z.read(name)
            if q["art"] == "platine":
                p.platine = e
            else:
                p.anbau.append(e)
        for n, q in enumerate(d["zusatz"]):
            with np.load(npz(f"zusatz/{n}.npz")) as f:
                t = modell.Teil(q["name"], q["typ"], q["art"], f["dreiecke"], f["koerper"], f["volumen"], f["farben"])
            einstellen(t, q)
            p.zusatz.append(t)
        if d["bild"]:
            q = d["bild"]
            ziel = os.path.join(ordner, "bild" + os.path.splitext(q["name"])[1].lower()[:6])
            inhalt = z.read("bild/" + q["name"])
            with open(ziel, "wb") as f:
                f.write(inhalt)
            b = waermebild.lade(ziel)
            b.pfad, b.marken = q["name"], [waermebild.Marke.aus_dict(m) for m in q["marken"]]
            if q["werte"] and b.werte is not None:
                b.werte = type(b.werte).from_dict(q["werte"])
            b.palette, b.grenzen, b.herkunft = q["palette"], tuple(q["grenzen"]), q["herkunft"]
            b.tabelle = None if q["tabelle"] is None else np.array(q["tabelle"])
            b.neu_rechnen()
            p.bild = b
        p.ecken = None if d["ecken"] is None else np.array(d["ecken"])
        p.fuehler = [Fuehler(f["name"], tuple(f["ort"]), nummern.get(f["teil"]) if f["teil"] is not None else None, f["marke"]) for f in d["fuehler"]]
        return p
