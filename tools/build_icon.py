"""Rebuild the Windows multi-size icon with the existing Qt dependency."""
from pathlib import Path
import struct
from PySide6.QtCore import QByteArray, QBuffer, QIODevice, Qt
from PySide6.QtGui import QImage, QPainter, QPainterPath, QLinearGradient, QColor, QPen


def frame(size):
    img = QImage(512, 512, QImage.Format_ARGB32_Premultiplied)
    img.fill(Qt.transparent)
    p = QPainter(img)
    p.setRenderHint(QPainter.Antialiasing)
    p.scale(2, 2)
    bg = QLinearGradient(10, 0, 170, 256)
    bg.setColorAt(0, QColor('#184e98'))
    bg.setColorAt(1, QColor('#071943'))
    p.setPen(Qt.NoPen)
    p.setBrush(bg)
    p.drawRoundedRect(4, 4, 248, 248, 57, 57)
    p.setBrush(Qt.NoBrush)
    # A sharp pump pulse and a broader delayed emission band.
    pulse = QPainterPath()
    pulse.moveTo(29, 162)
    pulse.lineTo(59, 162)
    pulse.cubicTo(80, 162, 80, 49, 99, 49)
    pulse.cubicTo(118, 49, 117, 200, 136, 200)
    pulse.cubicTo(157, 200, 158, 111, 178, 111)
    pulse.cubicTo(194, 111, 194, 162, 211, 162)
    pulse.lineTo(227, 162)
    spec = QLinearGradient(40, 0, 213, 0)
    for x, color in [(0,'#52e9ff'),(.36,'#b7fcff'),(.57,'#ffffff'),(.84,'#ffb05b'),(1,'#ff755b')]:
        spec.setColorAt(x, QColor(color))
    p.setPen(QPen(spec, 22 if size <= 24 else 17, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
    p.drawPath(pulse)
    p.end()
    data = QByteArray()
    buf = QBuffer(data)
    buf.open(QIODevice.WriteOnly)
    assert img.scaled(size, size, Qt.IgnoreAspectRatio, Qt.SmoothTransformation).save(buf, 'PNG')
    return bytes(data)


def build():
    sizes = [16, 20, 24, 32, 40, 48, 64, 128, 256]
    header = struct.pack('<HHH', 0, 1, len(sizes))
    payload = bytearray()
    for size in sizes:
        image = frame(size)
        header += struct.pack('<BBBBHHII', size % 256, size % 256, 0, 0, 1, 32,
                              len(image), 6 + 16 * len(sizes) + len(payload))
        payload.extend(image)
    target = Path(__file__).resolve().parents[1]/'trgui/assets/UltraSpecFlow.ico'
    target.parent.mkdir(exist_ok=True)
    target.write_bytes(header + payload)


if __name__ == '__main__':
    build()
