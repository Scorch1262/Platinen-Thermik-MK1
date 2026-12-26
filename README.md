# Platinen-Thermik-MK1

Lokales Programm für Windows und Mac, das simuliert, wie warm eine Platine wird: offen, mit Kühlkörper, im Gehäuse, mit Lüfter oder bei wechselnder
Außentemperatur. Grundlage sind die STEP-Datei der Platine und ein Wärmebild mit benannten Messpunkten, zum Beispiel aus
Wärmebild-Studio MK1. Kein Browser, keine Cloud, keine Installation.

**Version 1.3.0**

![Erwärmung im Gehäuse mit Luftströmung](docs/animation.gif)

## Was das Programm macht

1. **Platine laden.** Aus der STEP-Datei erkennt es die Platine und alle Bauteile mit ihren Kennzeichen (U1, Q3, L1 …), egal wie die Platine im CAD liegt.
2. **Wärmebild dazuladen.** Heißt ein Messpunkt wie ein Bauteil, richtet sich das Bild von selbst auf der Platine aus. Sonst hilft der Umriss der warmen Platine
   oder du ziehst den Rahmen an Ecken und Kanten zurecht.
3. **Verlustleistungen berechnen.** Aus dem Wärmebild rechnet das Programm zurück, wie viel Watt jedes Bauteil abgibt.
4. **Kühlkörper und Gehäuse dazustellen**, Material und Umgebung wählen.
5. **Simulieren**: Endzustand, Erwärmung über die Zeit, Luftströmung und Wärmefluss als Animation, Temperatur an jeder beliebigen Stelle.

![Übersicht](docs/uebersicht.png)

## Funktionen

**Platine**
- FR4, High-Tg, CEM, Polyimid, Rogers, Teflon, Alu- und Kupferkern, Keramik
- Kupfer 18, 35, 70, 105, 140 oder 210 µm, 1 bis 10 Lagen, Flächenanteil je Seite, Durchkontaktierungen
- Enthält die STEP-Datei Leiterbahnen, nimmt das Programm deren wirklichen Verlauf
- Zwei oder mehr verbundene Platinen in einer Datei, jede mit eigenem Material und Kupfer (siehe unten)
- STEP-Dateien mit mehreren Hundert MB, gelesen auf mehreren Prozessorkernen mit Fortschrittsanzeige und Abbrechen

**Wärmebild**
- Radiometrische FLIR-Bilder mit echten Temperaturen
- Messpunkte aus Wärmebild-Studio MK1 oder direkt aus der Kamera, im Programm verschiebbar, umbenennbar und neu anlegbar
- Gewöhnliche JPEG- und PNG-Bilder über die Farbskala: Palette erkennen oder Farbbalken markieren, Grenztemperaturen eintragen
- Erkennt, ob das Bild die Ober- oder die Unterseite zeigt
- Anzeige auf dem 3D-Modell: gemessen, nachgerechnet und die Abweichung dazwischen. Verdeckte Flächen bleiben grau

> **Wichtig:** Wärmebild-Studio speichert die Messpunkte nicht im JPEG, sondern in der Datei `Bild.jpg.wbs.json` daneben. Beide Dateien müssen im selben Ordner
> liegen, dann werden die Messpunkte automatisch übernommen.

![Wärmebild auf die Platine ausrichten](docs/waermebild.png)

**Kühlkörper und Gehäuse**
- Beliebig viele STEP-Dateien mit eigenem Material: Alu blank oder eloxiert, Kupfer, Stahl, PLA, PETG, ABS, PA6, PC und viele mehr, dazu eigene Werkstoffe
- Aufsetzen auf ein Bauteil per Liste oder Klick, danach fein verschieben und drehen. Teile aus derselben CAD-Baugruppe sitzen sofort richtig
- Steckt der Kühlkörper schon in der STEP-Datei der Platine, lässt er sich dort markieren (siehe unten)
- Mit „mitrechnen“ ein- und ausschalten, um den Unterschied zu sehen
- Übergang wählbar: Wärmeleitpaste, Pad, Kleber, Glimmer, verschraubt, lose
- Innenraum: Luft, Vergussmasse, Schaumstoff oder Vakuum

**Umgebung**
- Feste Außentemperatur oder Verlauf über die Zeit: Punkte ziehen, Tabelle, CSV-Datei oder Vorlage, auch wiederholt
- Verbauort: ruhende Luft, enger Raum, Luftstrom mit Geschwindigkeit und Richtung, thermisch isoliert, Vakuum, unter Wasser
- Einbaulage liegend, hochkant oder über Kopf, Unterseite frei, aufliegend, verschraubt oder auf einer Kühlplatte
- Leistung dauernd oder als Verlauf, zum Beispiel für Schaltbetrieb

**Auswertung**
- Temperatur, Luftströmung, Wärmefluss, Wärmestromdichte und frei verschiebbarer Schnitt, alles über die Zeit animiert
- Messpunkte per Klick oder über Koordinaten: auf Oberflächen, im Inneren und in der Luft
- Verläufe als Diagramm, Tabelle aller Bauteile mit Reserve bis zur zulässigen Temperatur, Wärmebilanz
- Ausgabe als Video (MP4, MOV), Bild, PDF-Bericht und CSV. Projekte werden mit allen Dateien in einer `.thermik`-Datei gespeichert

| | |
|---|---|
| ![Gehäuse](docs/gehaeuse.png) | ![Schnitt](docs/schnitt.png) |
| Luftströmung im geschlossenen Gehäuse | Schnitt durch Platine, Kühlkörper und Luft |
| ![Wärmefluss](docs/waermefluss.png) | ![Verläufe](docs/verlauf.png) |
| Weg der Wärme durch die Platine | Erwärmung über die Zeit |

## Erste Schritte

Links **Beispiel laden** → *Motorregler mit Wärmebild*, dann **Leistungen aus dem Bild berechnen** und **Simulation starten**.
Beim allerersten Start übersetzt das Programm im Hintergrund seine Rechenfunktionen. Das dauert je nach Rechner bis zu einer Minute, danach entfällt es.

| Aktion | Bedienung |
|---|---|
| Ansicht drehen / verschieben / zoomen | linke Maustaste / mittlere Maustaste / Mausrad |
| Bauteil auswählen, Leistung und Material ändern | Klick in der 3D-Ansicht, dann rechts unter „Auswahl“ |
| Fühler setzen | **+ Messpunkt**, dann klicken. Bei eingeschaltetem **Schnitt** auch im Inneren und in der Luft |
| Dateien öffnen | ins Fenster ziehen: STEP, Wärmebild, `.wbs.json`, `.thermik` |
| Projekt neu / öffnen / speichern | `Strg+N` / `Strg+O` / `Strg+S` |

### Wärmebild auf die Platine legen

Nach dem Laden richtet sich das Bild selbst aus. Im Reiter **Wärmebild** lässt sich das prüfen und ändern:

- Ecken und Kanten des Rahmens ziehen, bis die türkisen Platinenumrisse zum Bild passen. Das Kreuz in der Mitte verschiebt alles.
- **Andere Seite** drücken, wenn das Bild seitenverkehrt auf dem Modell liegt. Der Rahmen bleibt dabei stehen. Dasselbe bewirkt links **Bild zeigt**.
- **↻ 90°** dreht das Bild auf der Platine weiter.
- Die Seite erkennt das Programm sicher, wenn mindestens drei Messpunkte wie ihre Bauteile heißen. Ohne Namen nimmt es im Zweifel die Oberseite.

### Zwei verbundene Platinen

Eine STEP-Datei darf mehrere Platinen enthalten: übereinander gesteckt, nebeneinander, in der Höhe versetzt oder rechtwinklig eingesteckt.

- Links steht, wie viele Platinen erkannt wurden. Unter **Gilt für** die Platine wählen, für die Material und Kupfer eingestellt werden. Solange nichts anderes
  eingestellt ist, gilt für alle der Aufbau der ersten Platine.
- Der Rahmen im Wärmebild umfasst alle Platinen. Zeigt das Foto nur eine, diese unter **Rahmen um** wählen.
- Die Wärme fließt durch die Stifte der Steckverbinder und durch den Luftspalt zwischen gestapelten Platinen. Sind die Stifte in der STEP-Datei nicht gezeichnet, rechnet das Programm mit 2 % Metall im Stecker.
- Wurde eine Platine nicht erkannt oder ein Teil zu Unrecht dafür gehalten: Teil anklicken und rechts die **Art** ändern.
- Von einer senkrecht stehenden Platine sieht die Kamera nur die Kante. Ihre Temperatur kommt dann allein aus der Rechnung.

![Zwei gesteckte Platinen mit Wärmebild](docs/zwei-platinen.png)

### Kühlkörper, die schon in der Platinen-Datei stecken

Links **Kühlkörper in der Platine markieren** drücken und die Kühlkörper in der 3D-Ansicht anklicken. Esc beendet das Markieren. Danach stehen sie links in der
Liste, wo sich Material und Übergang (Wärmeleitpaste, Pad …) einstellen lassen. **Wieder Bauteil** hebt die Markierung auf.

- Besteht ein Bauteil aus mehreren Körpern, fragt das Programm, was gemeint ist: das ganze Teil, alle Körper in derselben Farbe (Grundplatte und Rippen) oder nur
  der angeklickte. So lässt sich ein Kühlkörper auch vom Chip darunter trennen.
- Weitere Wege: Bauteil anklicken und rechts unter **Auswahl** die **Art** ändern, oder im Reiter **Bauteile** eine oder mehrere Zeilen wählen und rechts klicken.
  Dort gibt es auch „Als Gehäuse markieren“.
- Heißt ein Teil „Heatsink“, „Kühlkörper“ oder „HS1“, erkennt es das Programm beim Laden selbst.
- **Kühlkörper war montiert** beim Wärmebild ist danach eingeschaltet. Bitte ausschalten, wenn das Foto ohne Kühlkörper entstanden ist.

![Kühlkörper in der Platinen-Datei markieren](docs/markieren.png)

### Große STEP-Dateien

Gemessen unter Linux auf einem Rechner mit nur zwei Kernen und 8 GB Arbeitsspeicher. Die 230 und 253 MB großen Dateien sind aus echten Platinen
zusammengesetzt, die letzte ist künstlich erzeugt:

| Datei | Inhalt | Laden |
|---|---|---|
| 78 MB | Platine mit 161 Bauteilen | 8 s |
| 230 MB | fünf Platinen, 1201 Bauteile | 28 s |
| 253 MB | große Platine mit 6000 Bohrungen und 3480 Bauteilen, 21 473 Körper | 60 s |
| 620 MB | Kühlkörper aus 760 000 ebenen Facetten | 7 s |

- Beim zweiten Öffnen derselben Datei entfällt das Einlesen. Die fertigen Netze liegen unter `%LOCALAPPDATA%\Platinen-Thermik-MK1\eingelesen`
  (höchstens 1,5 GB) und lassen sich jederzeit löschen.
- Sehr große Modelle bekommen gröbere Rundungen. Auf das Ergebnis hat das kaum Einfluss, das Rechengitter ist ohnehin gröber.
- Steht unten „als Quader übernommen“, konnte der CAD-Kern einzelne Körper nicht lesen. Sie sitzen an der richtigen Stelle, aber ohne ihre genaue Form.
- Schlägt das Laden fehl, steht der Grund in `%LOCALAPPDATA%\Platinen-Thermik-MK1\einlesen-protokoll.txt`.

### Gute Ergebnisse aus dem Wärmebild

- Platine möglichst senkrecht von oben aufnehmen, bis sich die Temperaturen nicht mehr ändern (meist 15 bis 30 Minuten), ohne Luftzug.
- **Luft bei Aufnahme** richtig eintragen. Ein Grad Fehler verschiebt die ermittelte Gesamtleistung um einige Prozent.
- Blankes Metall (Elko-Becher, Lötflächen, blanke Kühlkörper) spiegelt und zeigt falsche Werte. Mattes Klebeband oder ein Tupfer Lack hilft. Solche Bauteile
  berücksichtigt das Programm nur, wenn ein Messpunkt darauf liegt.
- Ist die gesamte Verlustleistung bekannt (Leistung rein minus Leistung raus), trage sie unter **Verlust gesamt** ein. Dann gleicht das Programm zusätzlich den
  Wärmeübergang an die Luft ab.
- Kupferdicke und Kupferflächen beeinflussen das Ergebnis am stärksten. Bitte zuerst einstellen, dann rechnen.

## Wie genau ist das?

Das Programm löst die Wärmeleitung in allen Körpern auf einem Gitter, das sich an die Bauteilkanten anpasst. Dazu kommen Übergangswiderstände, Strahlung mit
Sichtfaktoren und die üblichen Fachformeln für den Wärmeübergang an die Luft. Die automatischen Tests vergleichen mit Lösungen, die sich von Hand ausrechnen lassen:

| Prüfung | Abweichung |
|---|---|
| Mittlere Erwärmung einer gleichmäßig beheizten Platte | unter 1 % |
| Temperaturabfall entlang eines Kupferstreifens (Rippe) | unter 3 % |
| Aufheizkurve einer Platte über drei Zeitkonstanten | unter 1,2 % des Hubs |
| Strahlung im Vakuum | unter 0,5 K |
| Energiebilanz im Endzustand | unter 0,2 % |
| Leitwert der Stifte zwischen zwei Platinen | unter 2 % |
| Bekannte Leistungen aus dem Beispielbild zurückgerechnet | Summe unter 1 %, einzelne Bauteile meist unter 5 % |

Das Beispielbild ist mit demselben Rechenmodell erzeugt, die letzte Zeile zeigt also den günstigsten Fall. **Ein Vergleich mit einer echten, vermessenen Platine
steht noch aus.** Bei echten Aufbauten sind 10 bis 20 % Abweichung in der Erwärmung realistisch, weil Kupferbild, Emissionsgrad und Luftbewegung nie genau bekannt sind.

Was das Programm nicht kann:

- Es zeigt die Temperatur des Bauteilgehäuses, nicht die der Sperrschicht. Dafür kommt der Wert R<sub>thJC</sub> aus dem Datenblatt mal Leistung dazu.
- Bauteile bestehen aus einem Ersatzwerkstoff für Gehäuse und Innenleben, nicht aus ihrem wirklichen Aufbau.
- Die Luftströmung ist für Bild, Lufttemperatur und Gehäuseluft gedacht. Der Wärmeübergang außen kommt aus den Fachformeln, weil das Strömungsgitter die dünne
  Grenzschicht nicht auflöst, vor allem an waagrechten Flächen.
- Im Spalt zwischen gestapelten Platinen rechnet das Programm mit Formeln für enge Kanäle, dazu mit Strahlung und Leitung quer durch die Luft. Aufsteigende
  Warmluft einer Platine, die eine andere anbläst, ist nicht erfasst.
- Zulässige Temperaturen sind Richtwerte. Maßgeblich ist immer das Datenblatt.

## exe und Mac-App bauen (GitHub Actions)

1. Den Inhalt dieser ZIP in ein GitHub-Repository kopieren, **auch den Ordner `.github`**. Unter macOS und Linux ist er versteckt.
2. Jeder Push auf `main` prüft die Rechnung, baut `Platinen-Thermik-MK1.exe` und die Mac-App (Apple-Chip) und testet beide.
3. Danach entsteht automatisch ein **Release** mit den fertigen Dateien. Nummer und Text kommen aus `platinenthermik/__init__.py` und `CHANGELOG.md`.

Ohne Internet auf dem Windows-Rechner geht es mit dem [Offline-Build-Kit](Offline-Build-Kit/ANLEITUNG.md).

**Mac:** Die App ist nicht bei Apple angemeldet. Beim ersten Start meldet macOS einen unbekannten Entwickler: *Systemeinstellungen → Datenschutz & Sicherheit →
Dennoch öffnen*.

## Aus dem Quelltext starten

```bash
pip install -r requirements.txt
python run.py
python -m pytest -q tests                      # Prüfungen
python tools/beispiele_erzeugen.py             # Beispielplatine, Kühlkörper und Gehäuse neu erzeugen
python tools/beispielbild_erzeugen.py          # passendes Wärmebild neu rechnen
```

Python 3.11 oder 3.12.

```
platinenthermik/
  kern/   step_lader, modell        STEP lesen, Platine und Bauteile erkennen, Teile platzieren
          step_gross, step_text     große Dateien in Paketen auf mehreren Kernen lesen
          step_eben, step_merken    Platinenseiten mit vielen Bohrungen zerlegen, gelesene Dateien merken
          gitter, waerme, mehrgitter  Rechengitter, Wärmerechnung, Gleichungslöser
          umgebung, stroemung       Wärmeübergang an die Luft, Luftströmung
          flir, waermebild          Wärmebilder und Messpunkte
          ausrichten, quellen       Bild auf die Platine legen, Leistungen zurückrechnen
          sicht                     verdeckte Flächen und Umrisse der Platinen
          rechnung, projekt         Ablauf der Simulation, Projektdatei
          werkstoffe, kurve         Werkstoffdaten, Verläufe über die Zeit
  ui/     fenster, ansicht3d, bildansicht, bauteiltabelle, diagramm, kurveneditor, video, bericht
beispiele/  tests/  tools/  docs/  assets/  Offline-Build-Kit/  .github/workflows/
```

## Lizenz

GPL 3, siehe [LICENSE](LICENSE). Verwendete Bausteine stehen in [LIZENZEN.md](LIZENZEN.md).
