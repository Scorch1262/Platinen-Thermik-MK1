# Änderungen

## 1.3.0

- Zwei oder mehr verbundene Platinen in einer STEP-Datei: gestapelt, nebeneinander, versetzt oder rechtwinklig gesteckt. Jede Platine hat eigenes Material und
  Kupfer, Bauteile gehören zu ihrer Platine, und die Wärme fließt über die Stifte der Steckverbinder und den Luftspalt von einer zur anderen
- Was als Platine zählt, lässt sich von Hand ändern: in der Auswahl unter „Art“ oder per Rechtsklick in der Bauteiltabelle
- Behoben: Bei verbundenen Platinen galt nur die größte als Platine. Dadurch konnte die ganze Baugruppe kopfstehen, das Wärmebild lag auf der falschen Seite und
  der Rahmen nur um eine Platine
- Behoben: Nach dem Verschieben des Rahmens oder dem Wechsel der Seite blieb das Wärmebild in der 3D-Ansicht an der alten Stelle liegen
- Behoben: Das Wärmebild lag auch auf Flächen, die unter einem anderen Teil verborgen sind. Es liegt jetzt nur dort, wohin die Kamera sieht, auch auf Kühlkörpern
- Behoben: War eine Platine nur an einer Stelle warm, umfasste der automatische Rahmen bloß diesen Bereich statt der ganzen Platine
- Das Programm erkennt an den Messpunkten und warmen Bauteilen, welche Seite das Bild zeigt. „Andere Seite“ wechselt, ohne dass der Rahmen im Bild verrutscht
- Rahmen mit Griffen an Ecken und Kantenmitten, dazu der wirkliche Umriss jeder Platine mit Ausschnitten. Alle Griffe bleiben im sichtbaren Bereich
- Zeigt das Bild die Rückseite, werden Bauteile auf der anderen Seite als Wärmequelle erkannt
- Hinweis, wenn die Namen der Messpunkte nicht zur eingestellten Lage passen

## 1.2.0

- Kühlkörper, die schon in der STEP-Datei der Platine stecken, lassen sich als solche markieren: per Klick in der 3D-Ansicht, in der Auswahl unter „Art“ oder
  per Rechtsklick in der Bauteiltabelle, dort auch mehrere Teile zusammen
- Steckt der Kühlkörper mit dem Chip in einem Bauteil, lassen sich auch einzelne Körper oder alle Körper einer Farbe markieren
- Gehäuseteile in derselben Datei lassen sich genauso markieren
- Teile mit Namen wie „Heatsink“, „Kühlkörper“ oder „HS1“ werden beim Laden selbst erkannt
- Wurde eine große Kühlplatte für die Platine gehalten, sucht das Programm nach dem Markieren die richtige Platine
- Kühlkörper und Gehäuse lassen sich mit „mitrechnen“ ausschalten, um mit und ohne zu vergleichen
- Wärmebild: Verdeckt ein Kühlkörper die Bauteile, wird seine Temperatur ihnen zugeordnet
- Behoben: Bei zwei gleichnamigen Teilen konnte das Entfernen mit einer Fehlermeldung abbrechen
- Rechnung für Platinen mit Tausenden Bauteilen beschleunigt

## 1.1.0

- Behoben: Das Laden stürzte ab, sobald ein Teil, Körper oder eine Fläche in der STEP-Datei keinen Namen hatte. Das betraf fast jede echte Platine
- Behoben: Platinen mit Tausenden Bohrungen brauchten mehr Arbeitsspeicher, als der Rechner hat. Platinenseiten mit vielen Löchern zerlegt das Programm jetzt selbst
- Große STEP-Dateien werden in Pakete geteilt und auf mehreren Prozessorkernen gelesen, auch über 200 MB
- Beim zweiten Öffnen derselben großen Datei entfällt das Einlesen
- Fortschritt und „Abbrechen“ stehen beim Laden direkt unter der Datei
- Stürzt der CAD-Kern an einem Körper ab, bleibt er hängen oder braucht er zu viel Speicher, wird nur dieser Körper durch einen Quader ersetzt
- Schlägt das Lesen ganz fehl, nennt die Meldung den Grund und schreibt ein Protokoll
- Bauteilnamen aus Fusion 360 und Eagle („0805:C1“) richtig zugeordnet, aufgesteckte Platinen werden in ihre Bauteile aufgeteilt
- Bauteilfarben so hell wie im CAD-Programm
- Erkennung, Rechengitter und 3D-Ansicht für Modelle mit Tausenden Bauteilen beschleunigt
- STEP-Dateien über 30 MB stehen im Projekt nur noch als fertiges Modell, das Original bleibt außen vor

## 1.0.0

- Erste Version
- Platine aus einer STEP-Datei laden, Bauteile mit Kennzeichen automatisch erkennen, Leiterbahnen aus der Datei übernehmen
- Platinenmaterial, Kupferdicke, Lagenzahl, Kupferflächen und Durchkontaktierungen einstellbar
- Wärmebild mit benannten Messpunkten aus Wärmebild-Studio MK1 laden, automatisch auf die Platine ausrichten und auf dem 3D-Modell zeigen
- Verlustleistung jedes Bauteils aus dem Wärmebild berechnen, auf Wunsch mit bekannter Gesamtleistung
- Kühlkörper und Gehäuse als STEP-Dateien mit eigenem Material, Aufsetzen per Liste oder Klick
- Außentemperatur fest oder als Verlauf über die Zeit, Verbauort, Einbaulage, Luftstrom, Dämmung, Vakuum, Wasser und Kühlplatte
- Endzustand und Erwärmung über die Zeit, animiert mit Luftströmung, Wärmefluss und Schnitt
- Virtuelle Messpunkte an jeder Stelle: Oberfläche, Inneres und Luft
- Ausgabe als Video, Bild, PDF-Bericht und CSV, Projektdatei mit allen Eingaben
- Windows-exe und Mac-App über GitHub Actions mit automatischem Release, Offline-Build-Kit für Windows 10
