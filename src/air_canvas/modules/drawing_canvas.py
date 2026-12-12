"""Premultiplied transparent drawing layer with stroke-based undo and redo."""

from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np

from air_canvas.config.settings import (
    BRUSH_SIZES,
    COLORS,
    DEFAULT_BRUSH_SIZE,
    DEFAULT_COLOR,
    ERASER_SIZE,
    MAX_JUMP_PX,
    UNDO_LIMIT,
)

Point = Tuple[int, int]
Snapshot = tuple[np.ndarray, np.ndarray]


class DrawingCanvas:
    """Keep paint color premultiplied by a separate per-pixel coverage mask."""

    def __init__(self, width: int, height: int) -> None:
        self.width = width
        self.height = height
        self.image = np.zeros((height, width, 3), dtype=np.uint8)
        self.coverage = np.zeros((height, width), dtype=np.uint8)
        self.color_name = DEFAULT_COLOR
        self.brush_size_name = DEFAULT_BRUSH_SIZE
        self.previous_point: Optional[Point] = None
        self._previous_erasing: Optional[bool] = None
        self._stroke_active = False
        self._undo: deque[Snapshot] = deque(maxlen=UNDO_LIMIT)
        self._redo: deque[Snapshot] = deque(maxlen=UNDO_LIMIT)
        self._painted_pixel_count = 0

    @property
    def color(self) -> tuple[int, int, int]:
        return COLORS[self.color_name]

    @property
    def brush_size(self) -> int:
        return BRUSH_SIZES[self.brush_size_name]

    @property
    def has_content(self) -> bool:
        return self._painted_pixel_count > 0

    @property
    def can_undo(self) -> bool:
        return bool(self._undo)

    @property
    def can_redo(self) -> bool:
        return bool(self._redo)

    def set_color(self, name: str) -> None:
        if name not in COLORS:
            raise ValueError(f"Unknown brush color: {name}")
        self.color_name = name

    def set_brush_size(self, name: str) -> None:
        if name not in BRUSH_SIZES:
            raise ValueError(f"Unknown brush size: {name}")
        self.brush_size_name = name

    def _snapshot(self) -> Snapshot:
        return self.image.copy(), self.coverage.copy()

    def _restore(self, snapshot: Snapshot) -> None:
        np.copyto(self.image, snapshot[0])
        np.copyto(self.coverage, snapshot[1])
        self._painted_pixel_count = int(np.count_nonzero(self.coverage))

    def _begin_stroke(self) -> None:
        self._undo.append(self._snapshot())
        self._redo.clear()
        self._stroke_active = True

    def draw(self, point: Point, erasing: bool = False) -> None:
        if self._previous_erasing is not None and self._previous_erasing != erasing:
            self.stop_stroke()
        x = int(np.clip(point[0], 0, self.width - 1))
        y = int(np.clip(point[1], 0, self.height - 1))
        current = (x, y)
        thickness = ERASER_SIZE if erasing else self.brush_size

        if self.previous_point is not None:
            jump = float(np.hypot(
                current[0] - self.previous_point[0],
                current[1] - self.previous_point[1],
            ))
            if jump > MAX_JUMP_PX:
                self.stop_stroke()
        if not self._stroke_active:
            self._begin_stroke()

        radius = max(thickness // 2, 1)
        points = [current]
        if self.previous_point is not None:
            points.append(self.previous_point)
        x1 = max(0, min(p[0] for p in points) - radius - 2)
        y1 = max(0, min(p[1] for p in points) - radius - 2)
        x2 = min(self.width, max(p[0] for p in points) + radius + 3)
        y2 = min(self.height, max(p[1] for p in points) + radius + 3)
        mask = np.zeros((y2 - y1, x2 - x1), dtype=np.uint8)
        local_current = (x - x1, y - y1)
        if self.previous_point is not None:
            previous = (self.previous_point[0] - x1, self.previous_point[1] - y1)
            cv2.line(mask, previous, local_current, 255, thickness, cv2.LINE_AA)
        cv2.circle(mask, local_current, radius, 255, -1, cv2.LINE_AA)

        alpha = mask.astype(np.float32)[..., None] / 255.0
        image_roi = self.image[y1:y2, x1:x2]
        coverage_roi = self.coverage[y1:y2, x1:x2]
        painted_before = int(np.count_nonzero(coverage_roi))
        if erasing:
            keep = 1.0 - alpha
            image_roi[:] = np.rint(image_roi.astype(np.float32) * keep).astype(np.uint8)
            coverage_roi[:] = np.rint(
                coverage_roi.astype(np.float32) * keep[..., 0]
            ).astype(np.uint8)
        else:
            source = np.asarray(self.color, dtype=np.float32)
            image_roi[:] = np.rint(
                image_roi.astype(np.float32) * (1.0 - alpha) + source * alpha
            ).astype(np.uint8)
            coverage_roi[:] = np.rint(
                coverage_roi.astype(np.float32) * (1.0 - alpha[..., 0])
                + 255.0 * alpha[..., 0]
            ).astype(np.uint8)
        self._painted_pixel_count += (
            int(np.count_nonzero(coverage_roi)) - painted_before
        )
        self.previous_point = current
        self._previous_erasing = erasing

    def stop_stroke(self) -> None:
        self.previous_point = None
        self._previous_erasing = None
        self._stroke_active = False

    def clear(self) -> None:
        self.stop_stroke()
        if self.has_content:
            self._undo.append(self._snapshot())
            self._redo.clear()
        self.image.fill(0)
        self.coverage.fill(0)
        self._painted_pixel_count = 0

    def undo(self) -> bool:
        self.stop_stroke()
        if not self._undo:
            return False
        self._redo.append(self._snapshot())
        self._restore(self._undo.pop())
        return True

    def redo(self) -> bool:
        self.stop_stroke()
        if not self._redo:
            return False
        self._undo.append(self._snapshot())
        self._restore(self._redo.pop())
        return True

    def overlay(self, frame: np.ndarray, opacity: float = 0.9) -> np.ndarray:
        """Composite only covered pixels, preserving transparent canvas edges."""
        opacity = float(np.clip(opacity, 0.0, 1.0))
        if opacity == 0.0 or not self.has_content:
            return frame.copy()
        output = frame.copy()
        mask = self.coverage > 0
        alpha = self.coverage[mask].astype(np.float32)[:, None] / 255.0
        alpha *= opacity
        foreground = self.image[mask].astype(np.float32) * opacity
        background = frame[mask].astype(np.float32)
        output[mask] = np.clip(
            np.rint(background * (1.0 - alpha) + foreground), 0, 255
        ).astype(np.uint8)
        return output

    def to_bgra(self) -> np.ndarray:
        """Return un-premultiplied BGR paint plus its alpha coverage."""
        output = np.zeros((self.height, self.width, 4), dtype=np.uint8)
        mask = self.coverage > 0
        alpha = self.coverage[mask].astype(np.float32)[:, None]
        output[mask, :3] = np.clip(
            np.rint(self.image[mask].astype(np.float32) * 255.0 / alpha),
            0,
            255,
        ).astype(np.uint8)
        output[mask, 3] = self.coverage[mask]
        return output

    def save_png(self, directory: Optional[Path] = None) -> Path:
        """Write a transparent PNG into exports/ or the specified directory."""
        target_dir = Path(directory) if directory is not None else (
            Path(__file__).resolve().parent.parent / "exports"
        )
        target_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        destination = target_dir / f"air_canvas_{timestamp}.png"
        if not cv2.imwrite(str(destination), self.to_bgra()):
            raise OSError(f"Could not save canvas PNG to {destination}")
        return destination
