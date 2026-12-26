# Verwendete Bausteine

| Baustein | Zweck | Lizenz |
|---|---|---|
| Open CASCADE über cadquery-ocp | STEP-Dateien lesen | LGPL 2.1 mit Ausnahme |
| Qt / PySide6 | Programmfenster | LGPL 3 |
| VTK | 3D-Darstellung | BSD |
| pyamg | Mehrgitter für große Gleichungssysteme | MIT |
| Pillow | Bilder lesen | MIT-CMU |
| PyAV | Videodateien schreiben | BSD |
| FFmpeg mit x264 und x265 (im PyAV-Paket enthalten) | H.264-Kodierung der Videos | GPL 2 oder neuer |
| psutil | Arbeitsspeicher und Prozesse überwachen | BSD |
| NumPy, SciPy, numba | Rechnen | BSD |

Platinen-Thermik-MK1 selbst steht unter der GPL 3, der Text liegt in `LICENSE`. Der Grund ist FFmpeg mit x264: Wer eine exe mit diesem Baustein weitergibt,
muss das ganze Programm unter die GPL stellen und den Quellcode mit anbieten. Er liegt im Repository, und GitHub hängt ihn jedem Release als
„Source code“ an.

Das Lesen der FLIR-Bilder stammt aus Wärmebild-Studio MK1 und folgt der öffentlichen Beschreibung des Formats durch ExifTool.
Die Dateien in `beispiele/` sind mit `tools/beispiele_erzeugen.py` und `tools/beispielbild_erzeugen.py` selbst erzeugt.
