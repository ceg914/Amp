"""amp/app/theme/icons/sonatlas.svg → sonatlas.ico (16~256px)와 Setup 첫 화면 그림(sidebar.bmp).

아이콘을 바꿨을 때만 실행한다. PySide6와 Pillow가 필요하다.
"""

from __future__ import annotations

import io
import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PIL import Image
from PySide6.QtCore import QBuffer, QIODevice, Qt
from PySide6.QtGui import QGuiApplication, QImage, QPainter
from PySide6.QtSvg import QSvgRenderer

ICONS = Path(__file__).resolve().parents[1] / "amp" / "app" / "theme" / "icons"
SIZES = (16, 20, 24, 32, 40, 48, 64, 128, 256)


def render(size: int) -> Image.Image:
    img = QImage(size, size, QImage.Format.Format_ARGB32)
    img.fill(Qt.GlobalColor.transparent)
    p = QPainter(img)
    QSvgRenderer(str(ICONS / "sonatlas.svg")).render(p)
    p.end()
    buf = QBuffer()
    buf.open(QIODevice.OpenModeFlag.WriteOnly)
    img.save(buf, "PNG")
    return Image.open(io.BytesIO(bytes(buf.data()))).convert("RGBA")


if __name__ == "__main__":
    app = QGuiApplication([])
    images = [render(s) for s in SIZES]
    images[-1].save(ICONS / "sonatlas.ico", sizes=[(s, s) for s in SIZES], append_images=images[:-1])
    side = Image.new("RGB", (164, 314), "#201E27")  # NSIS가 정한 크기. 색은 theme/tokens.py의 BG_PANEL
    logo = render(96)
    side.paste(logo, ((164 - 96) // 2, 84), logo)
    side.save(Path(__file__).with_name("sidebar.bmp"))
