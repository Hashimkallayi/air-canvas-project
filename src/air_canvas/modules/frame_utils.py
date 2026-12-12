"""Aspect-preserving frame fitting and source-image geometry."""

from typing import Tuple

import cv2
import numpy as np

from air_canvas.config.settings import FRAME_HEIGHT, FRAME_WIDTH

Rect = Tuple[int, int, int, int]


def fit_geometry(
    source_width: int,
    source_height: int,
    target_width: int = FRAME_WIDTH,
    target_height: int = FRAME_HEIGHT,
) -> Rect:
    """Return the letterboxed (x, y, width, height) bounds for a source image."""
    if min(source_width, source_height, target_width, target_height) <= 0:
        raise ValueError("Frame dimensions must be positive")
    scale = min(target_width / source_width, target_height / source_height)
    width = max(1, int(round(source_width * scale)))
    height = max(1, int(round(source_height * scale)))
    return ((target_width - width) // 2, (target_height - height) // 2, width, height)


def fit_frame(
    frame: np.ndarray,
    target_width: int = FRAME_WIDTH,
    target_height: int = FRAME_HEIGHT,
) -> np.ndarray:
    """Resize a BGR frame without changing its aspect ratio, adding letterbox bars."""
    if frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError("Expected a three-channel BGR frame")
    source_height, source_width = frame.shape[:2]
    x, y, width, height = fit_geometry(
        source_width, source_height, target_width, target_height
    )
    scale = min(target_width / source_width, target_height / source_height)
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    resized = cv2.resize(frame, (width, height), interpolation=interpolation)
    fitted = np.zeros((target_height, target_width, 3), dtype=np.uint8)
    fitted[y:y + height, x:x + width] = resized
    return fitted
