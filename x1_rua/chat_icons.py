"""Shared line icons for the native conversation and workbench header."""

from functools import lru_cache

from PyQt5 import QtGui as G
from PyQt5.QtCore import Qt
from PyQt5.QtSvg import QSvgRenderer

PATHS = {
    "arm": "M3 21h14M6 21v-4h8v4M10 17l-3-6m3-3 7-4m3-2-3 2 1 4 4 1m-2-7 2 1M10 8a3 3 0 1 1-6 0 3 3 0 0 1 6 0",
    "history": "M3 11a9 9 0 1 1 2.6 7.4M3 5v6h6M12 7.5V12l3 1.8",
    "focus": "M3 4h18v16H3zM10 4v16",
    "camera": "M5 5h9q2 0 2 2v10q0 2-2 2H5q-2 0-2-2V7q0-2 2-2zM16 10l5.5-3v10L16 14z",
    "expand": "M9 4H4v5m11-5h5v5M4 15v5h5m11-5v5h-5",
    "shrink": "M4 9h5V4m6 0v5h5M4 15h5v5m6 0v-5h5",
    "cube": "M12 2 3 7v10l9 5 9-5V7zM3 7l9 5 9-5m-9 5v10M7.5 4.5l9 5",
    "layers": "M12 2 2 7l10 5 10-5zM2 17l10 5 10-5M2 12l10 5 10-5",
    "chevron": "M6 9l6 6 6-6",
    "code": "M7 7l-5 5 5 5m10-10 5 5-5 5m-3-13-4 16",
    "log": "M5 4h10l4 4v12H5zM9 12h6M9 16h4",
    "lift": "M12 3v18M8 7l4-4 4 4M8 17l4 4 4-4",
    "power": "M18.36 6.64a9 9 0 1 1-12.73 0M12 2v10",
    "home": "M3 10.5L12 3l9 7.5M5 9.5V20h14V9.5",
    "grip": "M9 3h6v4H9zM12 7v3M5 10h14M7 10l-3 5 3 6m10-11 3 5-3 6",
    "pause": "M6.5 5h3v14h-3zM14.5 5h3v14h-3z",
    "settings": "M3 7h4m4 0h10M3 17h10m4 0h4M11 7a2 2 0 1 1-4 0 2 2 0 0 1 4 0M17 17a2 2 0 1 1-4 0 2 2 0 0 1 4 0",
    "plus": "M5 12h14M12 5v14",
    "send": "M12 20V4m-7 7 7-7 7 7",
    "stop": "M6 6h12v12H6z",
    "completed": "M5 12l5 5L20 7",
    "waiting": "M12 5v7l4 3M21 12a9 9 0 1 1-18 0 9 9 0 0 1 18 0",
    "executing": "M21 12a9 9 0 1 1-9-9",
    "error": "M21 12a9 9 0 1 1-18 0 9 9 0 0 1 18 0M12 8v5m0 3.5h.01",
}


@lru_cache(None)
def icon(name, color="#475452"):
    fill = color if name in ("stop", "pause") else "none"
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
           f'<path d="{PATHS[name]}" fill="{fill}" stroke="{color}" stroke-width="1.75" '
           'stroke-linejoin="round" stroke-linecap="round"/></svg>')
    pix = G.QPixmap(72, 72)
    pix.fill(Qt.transparent)
    painter = G.QPainter(pix)
    QSvgRenderer(svg.encode()).render(painter)
    painter.end()
    return G.QIcon(pix)
