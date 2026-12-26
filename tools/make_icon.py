"""Erzeugt assets/icon.png, icon.ico, icon.icns (macOS) und start.png (Startbild). Aufruf: python tools/make_icon.py"""
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtCore import QPointF, QRectF, Qt  # noqa: E402
from PySide6.QtGui import QColor, QFont, QGuiApplication, QImage, QLinearGradient, QPainter, QPainterPath, QPen, QRadialGradient  # noqa: E402

WURZEL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ZIEL = os.path.join(WURZEL, "assets")


def zeichne(p, g):
    """Chip mit Wärmehof auf dunkler Kachel, darüber zwei aufsteigende Luftfäden; g: Kantenlänge."""
    v = QLinearGradient(0, 0, 0, g)
    v.setColorAt(0, QColor("#1E252E"))
    v.setColorAt(1, QColor("#0F1216"))
    p.setPen(QPen(QColor("#2B333D"), g * 0.012))
    p.setBrush(v)
    p.drawRoundedRect(QRectF(g * 0.02, g * 0.02, g * 0.96, g * 0.96), g * 0.2, g * 0.2)
    rahmen = QPainterPath()
    rahmen.addRoundedRect(QRectF(g * 0.035, g * 0.035, g * 0.93, g * 0.93), g * 0.185, g * 0.185)
    p.setClipPath(rahmen)
    m = QPointF(g * 0.5, g * 0.60)
    r = QRadialGradient(m, g * 0.50)
    for s, c, a in ((0.0, "#FFF1B8", 255), (0.28, "#FFB84D", 240), (0.52, "#E8583F", 190), (0.78, "#8A2C86", 95), (1.0, "#4A2C8C", 0)):
        q = QColor(c)
        q.setAlpha(a)
        r.setColorAt(s, q)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(r)
    p.drawEllipse(m, g * 0.50, g * 0.50)
    stift = QPen(QColor("#E6E9EE"), g * 0.036, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
    p.setPen(stift)
    k = g * 0.17
    for i in (-1, 0, 1):
        o = i * g * 0.105
        for s in (-1, 1):
            p.drawLine(QPointF(m.x() + s * k, m.y() + o), QPointF(m.x() + s * (k + g * 0.075), m.y() + o))
        p.drawLine(QPointF(m.x() + o, m.y() + k), QPointF(m.x() + o, m.y() + k + g * 0.075))
    p.setPen(QPen(QColor("#E6E9EE"), g * 0.03))
    p.setBrush(QColor("#14171C"))
    p.drawRoundedRect(QRectF(m.x() - k, m.y() - k, 2 * k, 2 * k), g * 0.045, g * 0.045)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor("#FFB84D"))
    p.drawEllipse(m, g * 0.052, g * 0.052)
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.setPen(QPen(QColor("#35D0BA"), g * 0.04, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
    for x in (-0.115, 0.0, 0.115):
        w = QPainterPath(QPointF(m.x() + x * g, g * 0.355))
        w.cubicTo(QPointF(m.x() + (x + 0.055) * g, g * 0.285), QPointF(m.x() + (x - 0.055) * g, g * 0.225), QPointF(m.x() + x * g, g * 0.145))
        p.drawPath(w)
    p.setClipping(False)


def bild(g, rand=0.0):
    from PIL import Image
    b = QImage(g, g, QImage.Format.Format_ARGB32)
    b.fill(0)
    p = QPainter(b)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.translate(g * rand, g * rand)
    zeichne(p, g * (1 - 2 * rand))
    p.end()
    pf = os.path.join(ZIEL, f"_{g}.png")
    b.save(pf)
    aus = Image.open(pf).convert("RGBA").copy()
    os.remove(pf)
    return aus


def main():
    app = QGuiApplication(sys.argv)
    os.makedirs(ZIEL, exist_ok=True)
    b = [bild(g) for g in (512, 256, 128, 64, 48, 32, 24, 16)]
    b[0].save(os.path.join(ZIEL, "icon.png"))
    b[1].save(os.path.join(ZIEL, "icon.ico"), sizes=[(i.width, i.height) for i in b[1:]], append_images=b[2:])
    m = [bild(g, 0.08) for g in (1024, 512, 256, 128, 64, 32, 16)]          # auf dem Mac haben Symbole rundum etwas Rand
    m[0].save(os.path.join(ZIEL, "icon.icns"), append_images=m[1:])
    s = QImage(480, 170, QImage.Format.Format_RGB32)
    s.fill(QColor("#14171C"))
    p = QPainter(s)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setPen(QPen(QColor("#35D0BA"), 2))
    p.drawRect(1, 1, 478, 168)
    p.save()
    p.translate(26, 35)
    zeichne(p, 100)
    p.restore()
    f = QFont("DejaVu Sans")
    f.setPointSizeF(18)
    f.setBold(True)
    p.setFont(f)
    p.setPen(QColor("#E6E9EE"))
    p.drawText(QPointF(148, 80), "Platinen-Thermik-MK1")
    f.setPointSizeF(10.5)
    f.setBold(False)
    p.setFont(f)
    p.setPen(QColor("#8A92A0"))
    p.drawText(QPointF(149, 108), "wird gestartet …")
    p.end()
    s.save(os.path.join(ZIEL, "start.png"))
    del app


if __name__ == "__main__":
    main()
