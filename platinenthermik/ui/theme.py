"""Farbpalette und Stylesheet im Design der eigenen Dashboards (dunkel, Teal/Amber)."""
from __future__ import annotations

import os
import re
import sys

FENSTER = "#14171C"
FELD = "#0F1216"
KARTE = "#181C22"
KARTE_HOVER = "#1E232B"
LINIE = "#262B33"
TEXT = "#E6E9EE"
TEXT_GEDAEMPFT = "#8A92A0"
TEAL = "#35D0BA"
TEAL_DUNKEL = "#2AA897"
AMBER = "#FFB84D"
ROT = "#FF5C5C"
GRUEN = "#5BD67A"
BLAU = "#5DA9FF"
AUSWAHL = "#1D4943"
DUNKEL_SCHRIFT = "#0B0D10"

# Diagrammfarben in fester Reihenfolge (auf Farbfehlsichtigkeit und Kontrast vor der Kartenfarbe geprüft)
REIHEN = ("#1FA592", "#D08A1E", "#3D8BE8", "#E0559A", "#8F7AEE", "#6E9E2B")
REIHE_1, REIHE_2 = REIHEN[:2]

STATUS = {"gut": GRUEN, "achtung": AMBER, "kritisch": ROT, "info": BLAU}
STATUS_ZEICHEN = {"gut": "✓", "achtung": "!", "kritisch": "✕", "info": "i"}

SCHRIFT = {"win32": "Segoe UI", "darwin": "Helvetica Neue"}.get(sys.platform, "DejaVu Sans")
MONO = {"win32": "Consolas", "darwin": "Menlo"}.get(sys.platform, "DejaVu Sans Mono")
# macOS rechnet mit 72 Bildpunkten je Zoll, Windows mit 96. Ohne Ausgleich wäre jede Schrift dort um ein Viertel kleiner.
PT = 96 / 72 if sys.platform == "darwin" or os.environ.get("QT_FONT_DPI") == "72" else 1.0

# Farbskalen für die 3D-Ansicht: (Stützstelle 0..1, Farbe). „Glut“ wird gleichmäßig heller, „Eisen“ und „Regenbogen“ wie an der Kamera.
SKALEN = {
    "Glut": ((0.0, "#1C2A63"), (0.18, "#4A2C8C"), (0.38, "#9B2F88"), (0.56, "#DB4A5E"), (0.74, "#F68536"), (0.89, "#FCC746"), (1.0, "#FFF7C8")),
    "Eisen": ((0.0, "#12083A"), (0.12, "#2A0A72"), (0.27, "#64069E"), (0.42, "#B0108C"), (0.57, "#E23E3C"), (0.72, "#FA7E0B"), (0.87, "#FFC915"), (1.0, "#FFFFFF")),
    "Regenbogen": ((0.0, "#1E1478"), (0.15, "#0032D2"), (0.33, "#00A5E6"), (0.5, "#00C85A"), (0.66, "#AADC00"), (0.8, "#FFC800"), (0.92, "#FF4600"), (1.0, "#FFFFFF")),
    "Grau": ((0.0, "#23272E"), (1.0, "#FFFFFF")),
}
# Lufttemperatur: Umgebung tritt zurück, warme Luft fällt auf
SKALA_LUFT = ((0.0, "#4F7FB8"), (0.25, "#A9C3DC"), (0.5, "#F1D9A0"), (0.75, "#FFA23D"), (1.0, "#FF5C3C"))
# Abweichung Rechnung minus Messung: zweipolig mit neutraler Mitte
SKALA_ABW = ((0.0, "#3D8BE8"), (0.35, "#4E6484"), (0.5, "#59616E"), (0.65, "#8F6A4A"), (1.0, "#FF9A3C"))
SKALA_FLUSS = ((0.0, "#22272F"), (0.3, "#1E5A57"), (0.65, "#35D0BA"), (1.0, "#EAFFFB"))


def rgb(h: str) -> tuple[float, float, float]:
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))


STYLESHEET = f"""
* {{ font-family: "{SCHRIFT}"; font-size: 10pt; color: {TEXT}; }}
QMainWindow, QWidget#Hauptflaeche, QDialog {{ background: {FENSTER}; }}
QToolTip {{ background: {KARTE}; color: {TEXT}; border: 1px solid {LINIE};
    padding: 4px 6px; border-radius: 4px; }}

QFrame#Kopf {{ background: {KARTE}; border-bottom: 1px solid {LINIE}; }}
QLabel#Titel {{ font-size: 13pt; font-weight: 600; letter-spacing: 0.5px; }}
QLabel#Untertitel {{ color: {TEXT_GEDAEMPFT}; }}
QLabel#Punkt {{ color: {TEAL}; font-size: 14pt; }}
QLabel#Chip {{ color: {TEXT_GEDAEMPFT}; background: {FELD}; border: 1px solid {LINIE};
    border-radius: 10px; padding: 2px 10px; font-size: 9pt; }}
QLabel#ChipAktiv {{ color: {TEAL}; background: {AUSWAHL}; border: 1px solid {TEAL_DUNKEL};
    border-radius: 10px; padding: 2px 10px; font-size: 9pt; }}
QLabel#ChipArbeit {{ color: {AMBER}; background: #2A2418; border: 1px solid #5A4520;
    border-radius: 10px; padding: 2px 10px; font-size: 9pt; }}
QLabel#ChipFehler {{ color: {ROT}; background: #2A1A1A; border: 1px solid #5A2A2A;
    border-radius: 10px; padding: 2px 10px; font-size: 9pt; }}

QFrame#Karte {{ background: {KARTE}; border: 1px solid {LINIE}; border-radius: 10px; }}
QFrame#Ablage {{ background: {FELD}; border: 1px dashed {LINIE}; border-radius: 8px; }}
QFrame#Ablage[aktiv="true"] {{ border-color: {TEAL}; background: {AUSWAHL}; }}
QFrame#Kachel {{ background: {FELD}; border: 1px solid {LINIE}; border-radius: 8px; }}
QFrame#Zeile {{ background: transparent; border: none; border-radius: 6px; }}
QFrame#Zeile[klickbar="true"]:hover {{ background: {KARTE_HOVER}; }}
QLabel#KartenTitel {{ color: {TEXT_GEDAEMPFT}; font-size: 8pt; font-weight: 600; letter-spacing: 1px; }}
QToolButton#KartenKnopf {{ background: transparent; border: none; color: {TEXT_GEDAEMPFT}; font-size: 8pt;
    font-weight: 600; letter-spacing: 1px; padding: 0; text-align: left; }}
QToolButton#KartenKnopf:hover {{ color: {TEAL}; }}
QLabel#Gedaempft {{ color: {TEXT_GEDAEMPFT}; font-size: 9pt; }}
QLabel#Klein {{ color: {TEXT}; font-size: 9pt; }}
QLabel#Hinweis {{ color: {AMBER}; font-size: 9pt; }}
QLabel#Wert {{ color: {TEXT}; font-size: 10pt; font-weight: 600; }}
QLabel#KachelWert {{ color: {TEXT}; font-size: 13pt; font-weight: 600; }}
QLabel#KachelTitel {{ color: {TEXT_GEDAEMPFT}; font-size: 8pt; }}
QLabel#Urteil {{ font-size: 15pt; font-weight: 700; letter-spacing: 0.5px; }}
QLabel#ZeilenTitel {{ font-weight: 600; font-size: 9.5pt; }}

QPushButton {{ background: {FELD}; border: 1px solid {LINIE}; border-radius: 6px; padding: 6px 12px; }}
QPushButton:hover {{ border-color: {TEAL}; color: {TEAL}; }}
QPushButton:pressed {{ background: {AUSWAHL}; }}
QPushButton:disabled {{ color: #4A515C; border-color: {LINIE}; }}
QPushButton:checked {{ background: {AUSWAHL}; border-color: {TEAL}; color: {TEAL}; }}
QPushButton#Primaer {{ background: {TEAL}; color: {DUNKEL_SCHRIFT}; border: 1px solid {TEAL};
    font-weight: 600; padding: 9px 12px; }}
QPushButton#Primaer:hover {{ background: #4FE0CB; color: {DUNKEL_SCHRIFT}; }}
QPushButton#Primaer:pressed {{ background: {TEAL_DUNKEL}; }}
QPushButton#Primaer:disabled {{ background: #24453F; color: #6F8F8A; border-color: #24453F; }}
QPushButton#Gefahr {{ border-color: #5A2A2A; color: {ROT}; }}
QPushButton#Gefahr:hover {{ border-color: {ROT}; }}

QToolButton {{ background: {FELD}; border: 1px solid {LINIE}; border-radius: 6px; padding: 5px 9px; }}
QToolButton:hover {{ border-color: {TEAL}; color: {TEAL}; }}
QToolButton:checked {{ background: {AUSWAHL}; border-color: {TEAL}; color: {TEAL}; }}
QToolButton:disabled {{ color: #4A515C; }}
QToolButton::menu-indicator, QPushButton::menu-indicator {{ image: none; width: 0; }}

QTabWidget::pane {{ border: none; }}
QTabBar {{ background: transparent; }}
QTabBar::tab {{ background: transparent; color: {TEXT_GEDAEMPFT}; padding: 9px 18px;
    border: none; border-bottom: 2px solid transparent; font-weight: 600; }}
QTabBar::tab:hover {{ color: {TEXT}; }}
QTabBar::tab:selected {{ color: {TEAL}; border-bottom: 2px solid {TEAL}; }}

QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {{
    background: {FELD}; border: 1px solid {LINIE}; border-radius: 6px; padding: 5px 8px;
    selection-background-color: {AUSWAHL}; selection-color: {TEAL}; }}
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {{ border-color: {TEAL_DUNKEL}; }}
QDoubleSpinBox:disabled, QComboBox:disabled, QLineEdit:disabled {{ color: #4A515C; }}
QDoubleSpinBox::up-button, QDoubleSpinBox::down-button, QSpinBox::up-button, QSpinBox::down-button {{
    width: 0; border: none; }}
QComboBox::drop-down {{ border: none; width: 22px; }}
QComboBox QAbstractItemView {{ background: {KARTE}; border: 1px solid {LINIE};
    selection-background-color: {AUSWAHL}; selection-color: {TEAL}; outline: none; }}

QCheckBox {{ spacing: 7px; }}
QCheckBox::indicator {{ width: 15px; height: 15px; border: 1px solid {LINIE};
    border-radius: 4px; background: {FELD}; }}
QCheckBox::indicator:checked {{ background: {TEAL}; border-color: {TEAL}; }}
QCheckBox::indicator:hover {{ border-color: {TEAL}; }}

QSlider::groove:horizontal {{ height: 4px; background: {LINIE}; border-radius: 2px; }}
QSlider::sub-page:horizontal {{ background: {TEAL_DUNKEL}; border-radius: 2px; }}
QSlider::handle:horizontal {{ background: {TEAL}; width: 14px; height: 14px; margin: -6px 0; border-radius: 7px; }}

QProgressBar {{ background: {FELD}; border: 1px solid {LINIE}; border-radius: 5px; max-height: 9px;
    min-height: 9px; color: transparent; }}
QProgressBar::chunk {{ background: {TEAL}; border-radius: 4px; }}

QTableView, QTableWidget {{ background: {FELD}; alternate-background-color: #12161B;
    border: 1px solid {LINIE}; border-radius: 8px; gridline-color: {LINIE};
    selection-background-color: {AUSWAHL}; selection-color: {TEAL}; outline: none; }}
QHeaderView::section {{ background: {KARTE}; color: {TEXT_GEDAEMPFT}; border: none;
    border-bottom: 1px solid {LINIE}; padding: 5px 8px; font-weight: 600; font-size: 9pt; }}

QSplitter::handle {{ background: {FENSTER}; }}
QSplitter::handle:horizontal {{ width: 8px; }}

QPlainTextEdit {{ background: {FELD}; border: 1px solid {LINIE}; border-radius: 6px; selection-background-color: {AUSWAHL}; }}
QListWidget {{ background: {FELD}; border: 1px solid {LINIE}; border-radius: 8px; outline: none; padding: 3px; }}
QListWidget::item {{ padding: 5px 6px; border-radius: 5px; }}
QListWidget::item:hover {{ background: {KARTE_HOVER}; }}
QListWidget::item:selected {{ background: {AUSWAHL}; color: {TEAL}; }}

QStatusBar {{ background: {KARTE}; border-top: 1px solid {LINIE}; color: {TEXT_GEDAEMPFT}; }}
QStatusBar QLabel {{ color: {TEXT_GEDAEMPFT}; font-size: 9pt; }}

QScrollBar:vertical {{ background: {FENSTER}; width: 10px; margin: 0; }}
QScrollBar::handle:vertical {{ background: {LINIE}; border-radius: 5px; min-height: 30px; }}
QScrollBar::handle:vertical:hover {{ background: {TEAL_DUNKEL}; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; width: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}
QScrollBar:horizontal {{ background: {FENSTER}; height: 10px; margin: 0; }}
QScrollBar::handle:horizontal {{ background: {LINIE}; border-radius: 5px; min-width: 30px; }}
QScrollArea {{ border: none; background: transparent; }}
QScrollArea > QWidget > QWidget {{ background: transparent; }}

QMessageBox {{ background: {FENSTER}; }}
QMenu {{ background: {KARTE}; border: 1px solid {LINIE}; padding: 4px; }}
QMenu::item {{ padding: 6px 18px; border-radius: 4px; }}
QMenu::item:selected {{ background: {AUSWAHL}; color: {TEAL}; }}
"""
STYLESHEET = re.sub(r"(\d+(?:\.\d+)?)pt", lambda m: f"{float(m[1]) * PT:g}pt", STYLESHEET)


def stylesheet(pfeil="") -> str:
    """Stylesheet, auf Wunsch mit dem Pfeil für Auswahlfelder (Pfad einer PNG-Datei)."""
    if not pfeil or not os.path.isfile(pfeil):
        return STYLESHEET
    return STYLESHEET + f'QComboBox::down-arrow {{ image: url("{pfeil.replace(os.sep, "/")}"); width: 10px; height: 10px; margin-right: 8px; }}\n'


def dunkle_palette():
    """Grundfarben für alles, was das Stylesheet nicht erreicht (Auswahl, Platzhalter, Dateifenster von Qt)."""
    from PySide6.QtGui import QColor, QPalette
    p = QPalette()
    r = QPalette.ColorRole
    for k, c in ((r.Window, FENSTER), (r.WindowText, TEXT), (r.Base, FELD), (r.AlternateBase, KARTE), (r.Text, TEXT), (r.Button, KARTE), (r.ButtonText, TEXT),
                 (r.ToolTipBase, KARTE), (r.ToolTipText, TEXT), (r.Highlight, AUSWAHL), (r.HighlightedText, TEAL), (r.PlaceholderText, TEXT_GEDAEMPFT),
                 (r.Link, TEAL)):
        p.setColor(k, QColor(c))
    return p


def dunkle_titelleiste(fenster) -> None:
    """Schaltet unter Windows 10/11 die dunkle Titelleiste ein (macOS: siehe app.py)."""
    if sys.platform != "win32":
        return
    try:
        import ctypes
        hwnd = int(fenster.winId())
        wert = ctypes.c_int(1)
        for attribut in (20, 19):
            if ctypes.windll.dwmapi.DwmSetWindowAttribute(hwnd, attribut, ctypes.byref(wert),
                                                          ctypes.sizeof(wert)) == 0:
                break
        farbe = ctypes.c_int(0x001C1714)
        ctypes.windll.dwmapi.DwmSetWindowAttribute(hwnd, 35, ctypes.byref(farbe), ctypes.sizeof(farbe))
    except Exception:  # noqa: BLE001
        pass
