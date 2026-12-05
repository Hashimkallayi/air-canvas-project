"""OpenCV drawing helpers for the toolbar, hand feedback, and status panel."""

import time
from typing import Optional

import cv2
import numpy as np

from config import (
    COLORS,
    STATUS_HEIGHT,
    TOOLBAR_HEIGHT,
)
from modules.color_selector import ColorSelector
from modules.drawing_canvas import DrawingCanvas
from modules.gesture_detector import GestureState
from modules.hand_tracker import TrackedHand


class UIManager:
    """Render a compact, readable control bar over the camera feed."""

    def __init__(self, selector: ColorSelector) -> None:
        self.selector = selector
        self.notification = ""
        self.notification_until = 0.0

    def notify(self, message: str, duration: float = 1.2) -> None:
        self.notification = message
        self.notification_until = time.monotonic() + duration

    def draw(
        self,
        frame: np.ndarray,
        canvas: DrawingCanvas,
        hand: Optional[TrackedHand],
        gesture: Optional[GestureState],
        fps: float,
        status: str,
        recognized_text: str = "",
    ) -> np.ndarray:
        output = frame.copy()
        cv2.rectangle(output, (0, 0), (output.shape[1], TOOLBAR_HEIGHT), (27, 31, 37), -1)
        cv2.rectangle(
            output, (0, output.shape[0] - STATUS_HEIGHT),
            (output.shape[1], output.shape[0]), (27, 31, 37), -1,
        )

        for name, rect in self.selector.color_rects.items():
            x1, y1, x2, y2 = rect
            cv2.rectangle(output, (x1, y1), (x2, y2), COLORS[name], -1)
            border = (255, 255, 255) if name == canvas.color_name else (105, 111, 120)
            thickness = 3 if name == canvas.color_name else 1
            cv2.rectangle(output, (x1, y1), (x2, y2), border, thickness)
            cv2.putText(
                output, name, (x1, y2 + 19), cv2.FONT_HERSHEY_SIMPLEX,
                0.38, (222, 225, 230), 1, cv2.LINE_AA,
            )

        cv2.putText(output, "BRUSH", (635, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.39,
                    (165, 174, 185), 1, cv2.LINE_AA)
        for name, rect in self.selector.size_rects.items():
            x1, y1, x2, y2 = rect
            selected = name == canvas.brush_size_name
            fill = (65, 105, 151) if selected else (47, 53, 61)
            cv2.rectangle(output, (x1, y1), (x2, y2), fill, -1)
            cv2.rectangle(output, (x1, y1), (x2, y2), (125, 135, 148), 1)
            cv2.putText(output, name, (x1 + 8, y1 + 25), cv2.FONT_HERSHEY_SIMPLEX,
                        0.46, (240, 242, 245), 1, cv2.LINE_AA)

        cv2.putText(output, f"Color: {canvas.color_name}", (930, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (238, 240, 244), 1, cv2.LINE_AA)
        cv2.putText(output, f"Size: {canvas.brush_size_name}", (930, 65),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (195, 202, 211), 1, cv2.LINE_AA)

        if hand is not None:
            for point in hand.landmarks:
                cv2.circle(output, point, 3, (85, 225, 185), -1, cv2.LINE_AA)
            cv2.circle(output, hand.index_tip, 7, (255, 255, 255), 1, cv2.LINE_AA)

        mode = gesture.mode if gesture else "No hand"
        hand_status = "Hand tracked" if hand is not None else "Hand not detected"
        recognized = " ".join(recognized_text.splitlines())
        cv2.putText(
            output, f"Text: {recognized[:78]}", (18, output.shape[0] - 47),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (196, 205, 215), 1, cv2.LINE_AA,
        )
        cv2.putText(output, f"{hand_status}  |  {mode}  |  {fps:.0f} FPS",
                    (18, output.shape[0] - 19), cv2.FONT_HERSHEY_SIMPLEX,
                    0.53, (238, 240, 244), 1, cv2.LINE_AA)
        cv2.putText(output, status, (output.shape[1] - 350, output.shape[0] - 19),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (167, 193, 176), 1, cv2.LINE_AA)

        if time.monotonic() < self.notification_until:
            text_size = cv2.getTextSize(self.notification, cv2.FONT_HERSHEY_SIMPLEX, 0.75, 2)[0]
            x = max((output.shape[1] - text_size[0]) // 2, 8)
            y = output.shape[0] // 2
            cv2.rectangle(output, (x - 14, y - 34), (x + text_size[0] + 14, y + 14),
                          (27, 31, 37), -1)
            cv2.putText(output, self.notification, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                        0.75, (245, 245, 245), 2, cv2.LINE_AA)

        return output
