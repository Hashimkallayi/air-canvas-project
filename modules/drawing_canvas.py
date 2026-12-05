"""Persistent drawing surface and transparent overlay operations."""

from typing import Optional, Tuple

import cv2
import numpy as np

from config import BRUSH_SIZES, COLORS, DEFAULT_BRUSH_SIZE, DEFAULT_COLOR, ERASER_SIZE

Point = Tuple[int, int]


class DrawingCanvas:
    """Store colored strokes separately from the live camera image."""

    def __init__(self, width: int, height: int) -> None:
        self.width = width
        self.height = height
        self.image = np.zeros((height, width, 3), dtype=np.uint8)
        self.color_name = DEFAULT_COLOR
        self.brush_size_name = DEFAULT_BRUSH_SIZE
        self.previous_point: Optional[Point] = None
        self._previous_erasing: Optional[bool] = None

    @property
    def color(self) -> tuple[int, int, int]:
        return COLORS[self.color_name]

    @property
    def brush_size(self) -> int:
        return BRUSH_SIZES[self.brush_size_name]

    def set_color(self, name: str) -> None:
        if name not in COLORS:
            raise ValueError(f"Unknown brush color: {name}")
        self.color_name = name

    def set_brush_size(self, name: str) -> None:
        if name not in BRUSH_SIZES:
            raise ValueError(f"Unknown brush size: {name}")
        self.brush_size_name = name

    def draw(self, point: Point, erasing: bool = False) -> None:
        if self._previous_erasing is not None and self._previous_erasing != erasing:
            self.stop_stroke()
        x = int(np.clip(point[0], 0, self.width - 1))
        y = int(np.clip(point[1], 0, self.height - 1))
        current = (x, y)
        thickness = ERASER_SIZE if erasing else self.brush_size
        color = (0, 0, 0) if erasing else self.color

        if self.previous_point is not None:
            cv2.line(
                self.image, self.previous_point, current, color,
                thickness=thickness, lineType=cv2.LINE_AA,
            )
        cv2.circle(self.image, current, max(thickness // 2, 1), color, -1, cv2.LINE_AA)
        self.previous_point = current
        self._previous_erasing = erasing

    def stop_stroke(self) -> None:
        self.previous_point = None
        self._previous_erasing = None

    def clear(self) -> None:
        self.image.fill(0)
        self.stop_stroke()

    def overlay(self, frame: np.ndarray) -> np.ndarray:
        """Blend only painted pixels so untouched camera areas remain unchanged."""
        mask = np.any(self.image != 0, axis=2)
        if np.any(mask):
            output = frame.copy()
            output[mask] = cv2.addWeighted(frame[mask], 0.32, self.image[mask], 0.68, 0)
            return output
        return frame
