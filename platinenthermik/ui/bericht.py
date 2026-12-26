"""Bericht als PDF und Werte als CSV."""
from __future__ import annotations

import base64
import csv
import html
import os
import tempfile

import numpy as np
from PySide6.QtCore import QMarginsF, QRectF, QSize
from PySide6.QtGui import QImage, QPageLayout, QPageSize, QPainter, QPdfWriter, QTextDocument

from .. import APP_NAME, __version__
from ..kern import umgebung as um
from ..kern.zahlen import dauer, grad, watt, z
from .diagramm import Zeitdiagramm


def bedingungen(e) -> list:
    """Eingaben als (Bezeichnung, Wert)."""
    u, k = e.auftrag.umgebung, e.auftrag.umgebung.temperatur
    w = []
    for n in e.netz.bretter:
        a, (lo, hi) = e.netz.aufbau_von(n), e.teile[n].kasten
        name = e.teile[n].name if len(e.netz.bretter) > 1 else "Platine"
        lagen = f"{a.lagen} Lage{'n' if a.lagen > 1 else ''}, außen {z(a.kupfer_um, 0)} µm" + (f", innen {z(a.kupfer_innen_um, 0)} µm" if a.lagen > 2 else "")
        if e.netz.kupfer_aus_datei:
            deck = "Leiterbahnen aus der STEP-Datei"
        else:
            deck = f"oben {z(a.deckung_oben * 100, 0)} %" + (f", unten {z(a.deckung_unten * 100, 0)} %" if a.lagen > 1 else "") + (f", innen {z(a.deckung_innen * 100, 0)} %" if a.lagen > 2 else "")
        w += [(name, f"{z(hi[0] - lo[0], 1)} × {z(hi[1] - lo[1], 1)} × {z(hi[2] - lo[2], 2)} mm, {a.traeger}"), ("Kupfer", lagen), ("Kupferflächen", deck)]
    for p, q, g in e.netz.stege:
        w.append((f"{e.teile[p].name} – {e.teile[q].name}", f"über Steckverbinder verbunden, {z(g * 1e3, 0)} mW je Kelvin über die Stifte"))
    ort = um.ORTE[u.ort][0]
    if u.ort == "luftstrom":
        ort += f", {z(u.tempo, 1)} m/s {um.RICHTUNGEN[u.richtung][0]}"
    elif u.ort == "isoliert":
        ort += f", {z(u.daemm_dicke, 0)} mm mit {z(u.daemm_k, 3)} W/(m K)"
    w += [("Umgebungstemperatur", grad(k(0)) if k.fest else f"Verlauf {z(min(k.wert), 0)} bis {z(max(k.wert), 0)} °C über {dauer(k.periode or k.zeit[-1])}"),
         ("Verbauort", ort), ("Einbaulage", um.LAGEN[u.lage][0]), ("Unterseite", um.AUFLAGEN[u.auflage][0])]
    for t in e.teile:
        if t.art in ("kuehlkoerper", "gehaeuse"):
            w.append(("Kühlkörper" if t.art == "kuehlkoerper" else "Gehäuse", f"{t.name}, {t.werkstoff}"))
    lk = e.auftrag.leistung
    w.append(("Verlustleistung", watt(sum(t.leistung for t in e.teile)) + ("" if lk.fest and lk.wert[0] == 100 else ", zeitlicher Verlauf")))
    w.append(("Simulierte Zeit", f"{dauer(e.zeiten[-1])}, Beginn {'betriebswarm' if e.auftrag.betriebswarm else 'kalt'}"))
    return w


def _spitze(e):
    return np.fmax(np.nanmax(np.where(np.isnan(e.hoechst), -np.inf, e.hoechst), 1), np.nan_to_num(e.hoechst_ende, nan=-np.inf))


def csv_schreiben(f, pfad):
    e = f.erg
    s = _spitze(e)
    k = lambda x, n=2: "" if x is None or not np.isfinite(x) else f"{x:.{n}f}".replace(".", ",")            # noqa: E731
    with open(pfad, "w", newline="", encoding="utf-8-sig") as d:
        w = csv.writer(d, delimiter=";")
        w.writerow([f"{APP_NAME} {__version__}"])
        w.writerow([])
        w.writerows([n, x.replace("\u00a0", " ")] for n, x in bedingungen(e))
        w.writerow([])
        w.writerow(["Teil", "Leistung [W]", "Werkstoff", "am Ende [°C]", "höchstens [°C]", "zulässig [°C]"])
        for i, t in enumerate(e.teile):
            if np.isfinite(e.hoechst_ende[i]):
                w.writerow([t.name, k(t.leistung, 4), t.werkstoff if t.art != "platine" else (t.aufbau or e.auftrag.aufbau).traeger, k(e.hoechst_ende[i]), k(s[i]), k(t.grenze, 0)])
        w.writerow([])
        nach = {t.nr: i for i, t in enumerate(f.p.teile)}
        spalten = [(q.name, e.verlauf(np.array(q.ort) * 1e-3, nach.get(q.teil))) for q in f.p.fuehler]
        spalten += [(t.name + " (höchstens)", e.hoechst[i]) for i, t in enumerate(e.teile) if np.isfinite(e.hoechst_ende[i])]
        w.writerow(["Zeit [s]", "Umgebung [°C]", *(f"{n} [°C]" for n, _ in spalten)])
        for i, t in enumerate(e.zeiten):
            w.writerow([k(t, 1), k(e.umgebung[i]), *(k(v[i]) for _, v in spalten)])


def _bild_html(q: QImage, breite) -> str:
    with tempfile.TemporaryDirectory() as o:
        p = os.path.join(o, "b.png")
        q.save(p)
        with open(p, "rb") as f:
            return f'<img width="{breite}" src="data:image/png;base64,{base64.b64encode(f.read()).decode()}">'


def pdf_schreiben(f, pfad):
    """f: Hauptfenster mit Ergebnis."""
    e, s = f.erg, _spitze(f.erg)
    b = 690                                                    # Textbreite in Punkten der HTML-Seite
    with tempfile.TemporaryDirectory(prefix="platinenthermik_") as ordner:
        q = os.path.join(ordner, "a.png")
        f.ansichtsbild(q, (1500, 900))
        bild3d = _bild_html(QImage(q), b)
    dg = Zeitdiagramm("", leer="")
    r, g = f.reihen("teile")
    dg.setze(r, g)
    im = QImage(QSize(1500, 640), QImage.Format.Format_RGB32)
    im.fill(0xFFFFFFFF)
    p = QPainter(im)
    p.scale(2, 2)
    dg.zeichne(p, QRectF(6, 4, 738, 312), False, True)
    p.end()
    t_ = html.escape
    zelle = 'style="padding:3px 6px; border-bottom:1px solid #DDE1E6;"'
    kopf = 'style="padding:4px 6px; border-bottom:2px solid #1FA592; font-weight:bold;"'

    def tabelle(titel, zeilen, rechts=(), breiten=()):
        lage = ["right" if i in rechts else "left" for i in range(len(titel))]
        weit = [f' width="{x}%"' for x in breiten] or [""] * len(titel)
        k = "".join(f'<td {kopf} align="{lage[i]}"{weit[i]}>{t_(x)}</td>' for i, x in enumerate(titel))
        z_ = "".join("<tr>" + "".join(f'<td {zelle} align="{lage[i]}">{x}</td>' for i, x in enumerate(r)) + "</tr>" for r in zeilen)
        return f'<table width="100%" cellspacing="0" cellpadding="0"><tr>{k}</tr>{z_}</table>'
    teile = sorted((i for i, t in enumerate(e.teile) if np.isfinite(e.hoechst_ende[i]) and t.art != "kupfer"), key=lambda i: -s[i])
    zu_heiss = [i for i in teile if e.teile[i].grenze and s[i] > e.teile[i].grenze]
    knapp = [i for i in teile if e.teile[i].grenze and 0 <= e.teile[i].grenze - s[i] < 10]
    urteil = ("Zu heiß: " + ", ".join(e.teile[i].name for i in zu_heiss[:6]), "#C62828") if zu_heiss else \
        ("Knapp: " + ", ".join(e.teile[i].name for i in knapp[:6]), "#B26A00") if knapp else ("Alle Teile bleiben unter ihrer zulässigen Temperatur", "#1E8E4E")
    zeilen = []
    for i in teile[:34]:
        t = e.teile[i]
        res = t.grenze - s[i]
        fa, ze = ("#C62828", "✕") if res < 0 else ("#B26A00", "!") if res < 10 else ("#1E8E4E", "✓")
        zeilen.append((t_(t.name), watt(t.leistung) if t.leistung else "", t_(t.werkstoff if t.art != "platine" else (t.aufbau or e.auftrag.aufbau).traeger), z(e.hoechst_ende[i], 1), z(s[i], 1),
                       z(t.grenze, 0), f'<span style="color:{fa}">{ze} {z(res, 0)}</span>'))
    nach = {t.nr: i for i, t in enumerate(f.p.teile)}
    mess = {m.name: f.p.bild.wert(m) for m in f.p.bild.marken} if f.p.bild else {}
    nachg = {q.name: q.gerechnet for q in f.abgleich.punkte} if f.abgleich else {}
    fuehler = [(t_(q.name), z(mess[q.marke], 1) if q.marke in mess else "–", z(nachg[q.marke], 1) if q.marke in nachg else "–",
                z(e.messen(np.array(q.ort) * 1e-3, -1.0, nach.get(q.teil)), 1), ", ".join(z(x, 1) for x in q.ort)) for q in f.p.fuehler[:26]]
    q = e.bilanz_ende
    bil = [(n, watt(x)) for n, x in (("Konvektion", q.konvektion), ("Strahlung", q.strahlung), ("Auflage", q.auflage), ("Luftaustausch", q.lueftung)) if abs(x) > 1e-4]
    name = t_(f.p.platine.name if f.p.platine else "Platine")
    seiten = [f"""<h1 style="font-size:21pt; margin:0;">Thermische Simulation</h1><p style="font-size:12pt; color:#5A626E; margin-top:2px;">{name}</p>
        <p style="font-size:13pt; font-weight:bold; color:{urteil[1]};">{t_(urteil[0])}</p>
        <p>Heißeste Stelle <b>{grad(float(np.max(s)))}</b> ({t_(e.teile[int(np.argmax(s))].name)}), Verlustleistung <b>{watt(sum(t.leistung for t in e.teile))}</b>.</p>
        {bild3d}
        <h2 style="font-size:13pt;">Bedingungen</h2>{tabelle(("Eingabe", "Wert"), [(t_(a), t_(w)) for a, w in bedingungen(e)])}""",
              f"""<h2 style="font-size:13pt;">Temperaturen der Bauteile</h2>
        {tabelle(("Teil", "Leistung", "Werkstoff", "am Ende °C", "höchstens °C", "zulässig °C", "Reserve K"), zeilen, (1, 3, 4, 5, 6), (21, 10, 27, 11, 12, 11, 8))}
        {f'<p style="color:#5A626E;">Gezeigt sind die {len(zeilen)} heißesten von {len(teile)} Teilen, alle Werte enthält die CSV-Ausgabe.</p>' if len(teile) > len(zeilen) else ''}
        <p style="color:#5A626E;">Zulässige Temperaturen sind Richtwerte aus dem Programm, soweit sie nicht von Hand eingetragen wurden.</p>""",
              f"""<h2 style="font-size:13pt;">Verlauf über die Zeit</h2>{_bild_html(im, b)}
        <h2 style="font-size:13pt;">Wärmeabgabe im Endzustand</h2>{tabelle(("Weg", "Leistung"), bil, (1,))}"""
              + (f"""<h2 style="font-size:13pt;">Messpunkte</h2>{tabelle(("Punkt", "Wärmebild °C", "nachgerechnet °C", "Simulation am Ende °C", "Ort x, y, z in mm"), fuehler, (1, 2, 3, 4))}
        <p style="color:#5A626E;">„Nachgerechnet“ gilt für die Bedingungen der Aufnahme, „Simulation“ für die Bedingungen auf Seite 1.</p>""" if fuehler else "")]
    w = QPdfWriter(pfad)
    w.setPageLayout(QPageLayout(QPageSize(QPageSize.PageSizeId.A4), QPageLayout.Orientation.Portrait, QMarginsF(15, 14, 15, 14), QPageLayout.Unit.Millimeter))
    w.setResolution(300)
    w.setTitle(f"Thermische Simulation {f.p.platine.name if f.p.platine else ''}")
    w.setCreator(f"{APP_NAME} {__version__}")
    p = QPainter()
    if not p.begin(w):
        raise OSError("Die Datei ist gesperrt oder der Ordner schreibgeschützt")
    fl = QRectF(0, 0, w.width(), w.height())
    f_ = fl.width() / b
    hoch = fl.height() / f_ - 26
    nr, erste = 0, True
    for h in seiten:
        d = QTextDocument()
        d.setDefaultStyleSheet("body { color:#1B1F24; }")
        d.setHtml(f'<body style="font-family:Arial,\'DejaVu Sans\',sans-serif; font-size:9.5pt;">{h}</body>')
        d.setPageSize(QSize(b, int(hoch)).toSizeF())
        d.setDocumentMargin(0)
        for i in range(d.pageCount()):
            if not erste:
                w.newPage()
            erste = False
            nr += 1
            p.save()
            p.scale(f_, f_)
            p.save()
            p.translate(0, -i * hoch)
            d.drawContents(p, QRectF(0, i * hoch, b, hoch))
            p.restore()
            p.setPen(0x5A626E)
            q_ = p.font()
            q_.setPixelSize(10)
            p.setFont(q_)
            p.drawText(QRectF(0, hoch + 10, b, 14), 0x0001, f"{APP_NAME} {__version__}")
            p.drawText(QRectF(0, hoch + 10, b, 14), 0x0002, f"Seite {nr}")
            p.restore()
    p.end()
