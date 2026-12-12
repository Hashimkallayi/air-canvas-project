"""Frame-scaled toolbar geometry and gesture hit-testing."""

from typing import NamedTuple, Optional, Tuple

from air_canvas.config.settings import BRUSH_SIZES, COLORS

Rect = Tuple[int, int, int, int]


class ToolbarItem(NamedTuple):
    kind: str
    name: str


class ColorSelector:
    """Build a centred colour, brush, and action toolbar."""

    ACTIONS = ("Undo", "Redo", "Clear", "Save")

    def __init__(self, frame_width: int, scale: float) -> None:
        self.frame_width = frame_width
        self.scale = scale
        self.color_rects: dict[str, Rect] = {}
        self.size_rects: dict[str, Rect] = {}
        self.action_rects: dict[str, Rect] = {}
        self.dividers: list[tuple[int, int, int, int]] = []
        self.panel_rect: Rect = (0, 0, 0, 0)
        self._layout()

    def _px(self, value: float) -> int:
        return max(1, int(round(value * self.scale)))

    def _layout(self) -> None:
        padding = self._px(14)
        gap = self._px(5)
        color_width = self._px(25)
        color_gap = self._px(4)
        size_width = self._px(44)
        action_width = self._px(50)
        item_height = self._px(40)
        divider_gap = self._px(12)
        color_total = len(COLORS) * color_width + (len(COLORS) - 1) * color_gap
        size_total = len(BRUSH_SIZES) * size_width + (len(BRUSH_SIZES) - 1) * gap
        action_total = len(self.ACTIONS) * action_width + (len(self.ACTIONS) - 1) * gap
        divider_width = self._px(1)
        total_width = (
            padding * 2 + color_total + size_total + action_total
            + divider_gap * 4 + divider_width * 2
        )
        left = (self.frame_width - total_width) // 2
        panel_height = self._px(56)
        top = self._px(10)
        self.panel_rect = (left, top, left + total_width, top + panel_height)
        item_top = top + (panel_height - item_height) // 2
        cursor = left + padding

        for name in COLORS:
            self.color_rects[name] = (
                cursor, item_top, cursor + color_width, item_top + item_height
            )
            cursor += color_width + color_gap
        cursor -= color_gap

        cursor += divider_gap
        center_y = top + panel_height // 2
        self.dividers.append((
            cursor, center_y - self._px(15), cursor + divider_width,
            center_y + self._px(15),
        ))
        cursor += divider_width + divider_gap

        for name in BRUSH_SIZES:
            self.size_rects[name] = (
                cursor, item_top, cursor + size_width, item_top + item_height
            )
            cursor += size_width + gap
        cursor -= gap

        cursor += divider_gap
        self.dividers.append((
            cursor, center_y - self._px(15), cursor + divider_width,
            center_y + self._px(15),
        ))
        cursor += divider_width + divider_gap

        for name in self.ACTIONS:
            self.action_rects[name] = (
                cursor, item_top, cursor + action_width, item_top + item_height
            )
            cursor += action_width + gap

    def item_at(self, point: tuple[int, int], margin: int = 0) -> Optional[ToolbarItem]:
        x, y = point
        for kind, rects in (
            ("color", self.color_rects),
            ("size", self.size_rects),
            ("action", self.action_rects),
        ):
            for name, (x1, y1, x2, y2) in rects.items():
                if x1 - margin <= x <= x2 + margin and y1 - margin <= y <= y2 + margin:
                    return ToolbarItem(kind, name)
        return None

    select_at = item_at

    def rect_of(self, item: ToolbarItem) -> Rect:
        rectangles = {
            "color": self.color_rects,
            "size": self.size_rects,
            "action": self.action_rects,
        }.get(item.kind)
        if rectangles is None or item.name not in rectangles:
            raise ValueError(f"Unknown toolbar item: {item}")
        return rectangles[item.name]
