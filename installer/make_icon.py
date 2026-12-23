"""amp/app/theme/icons/sonatlas.svg → sonatlas.ico (16~256px). 아이콘을 바꿨을 때만 실행한다. PySide6와 Pillow가 필요하다."""

from __future__ import annotations

import io
import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PIL import Image  # noqa: E402
from PySide6.QtCore import QBuffer, QIODevice, Qt  # noqa: E402
from PySide6.QtGui import QGuiApplication, QImage, QPainter  # noqa: E402
from PySide6.QtSvg import QSvgRenderer  # noqa: E402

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
    print(ICONS / "sonatlas.ico", (ICONS / "sonatlas.ico").stat().st_size)
