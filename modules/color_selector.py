"""Toolbar hit-testing for color and brush-size choices."""

from typing import Optional, Tuple

from config import (
    BRUSH_SIZES,
    COLOR_SWATCH_GAP,
    COLOR_SWATCH_SIZE,
    COLOR_SWATCH_START,
    COLORS,
    TOOLBAR_HEIGHT,
)

Rect = Tuple[int, int, int, int]


class ColorSelector:
    """Describe palette and brush-size controls and hit-test fingertip taps."""

    def __init__(self) -> None:
        self.color_rects: dict[str, Rect] = {}
        self.size_rects: dict[str, Rect] = {}
        self._layout()

    def _layout(self) -> None:
        x, y = COLOR_SWATCH_START
        width, height = COLOR_SWATCH_SIZE
        for name in COLORS:
            self.color_rects[name] = (x, y, x + width, y + height)
            x += width + COLOR_SWATCH_GAP

        size_x = x + 5
        size_y = 24
        for name in BRUSH_SIZES:
            self.size_rects[name] = (size_x, size_y, size_x + 82, size_y + 38)
            size_x += 91

    @staticmethod
    def _contains(rect: Rect, point: tuple[int, int]) -> bool:
        x1, y1, x2, y2 = rect
        return x1 <= point[0] <= x2 and y1 <= point[1] <= y2

    def select_at(self, point: tuple[int, int]) -> Optional[tuple[str, str]]:
        if point[1] >= TOOLBAR_HEIGHT:
            return None
        for name, rect in self.color_rects.items():
            if self._contains(rect, point):
                return ("color", name)
        for name, rect in self.size_rects.items():
            if self._contains(rect, point):
                return ("size", name)
        return None
