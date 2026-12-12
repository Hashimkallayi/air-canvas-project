"""Scaled OpenCV interface, hand feedback, and camera/board presentation."""

import time
from typing import Optional

import cv2
import numpy as np

from air_canvas.config.settings import (
    ACCENT_COLOR,
    BOARD_COLOR,
    COLORS,
    DIM_COLOR,
    MUTED_COLOR,
    PANEL_COLOR,
    STATUS_HEIGHT,
    TEXT_COLOR,
    WARN_COLOR,
    px,
)
from air_canvas.modules.color_selector import ColorSelector, ToolbarItem
from air_canvas.modules.drawing_canvas import DrawingCanvas
from air_canvas.modules.frame_utils import Rect
from air_canvas.modules.gesture_detector import GestureState
from air_canvas.modules.hand_tracker import TrackedHand

HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15),
    (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
)


class UIManager:
    """Render a minimal, responsive overlay without mutating supplied frames."""

    def __init__(self, selector: ColorSelector, scale: float) -> None:
        self.selector = selector
        self.scale = scale
        self.notification = ""
        self.notification_until = 0.0

    def _px(self, value: float) -> int:
        return px(value, self.scale)

    def notify(self, message: str, duration: float = 1.2) -> None:
        self.notification = message
        self.notification_until = time.monotonic() + duration

    def _panel(self, image: np.ndarray, rect: Rect, alpha: float = 0.82) -> None:
        x1, y1, x2, y2 = rect
        height, width = image.shape[:2]
        x1, x2 = max(0, x1), min(width, x2)
        y1, y2 = max(0, y1), min(height, y2)
        if x1 >= x2 or y1 >= y2:
            return
        overlay = image[y1:y2, x1:x2].copy()
        radius = min(self._px(12), (x2 - x1) // 2, (y2 - y1) // 2)
        color = PANEL_COLOR
        cv2.rectangle(overlay, (radius, 0), (x2 - x1 - radius - 1, y2 - y1 - 1), color, -1)
        cv2.rectangle(overlay, (0, radius), (x2 - x1 - 1, y2 - y1 - radius - 1), color, -1)
        for center in (
            (radius, radius), (x2 - x1 - radius - 1, radius),
            (radius, y2 - y1 - radius - 1),
            (x2 - x1 - radius - 1, y2 - y1 - radius - 1),
        ):
            cv2.circle(overlay, center, radius, color, -1, cv2.LINE_AA)
        image[y1:y2, x1:x2] = cv2.addWeighted(
            overlay, alpha, image[y1:y2, x1:x2], 1.0 - alpha, 0
        )

    @staticmethod
    def _rounded_mask(width: int, height: int, radius: int) -> np.ndarray:
        mask = np.zeros((height, width), dtype=np.uint8)
        cv2.rectangle(mask, (radius, 0), (width - radius - 1, height - 1), 255, -1)
        cv2.rectangle(mask, (0, radius), (width - 1, height - radius - 1), 255, -1)
        for center in (
            (radius, radius), (width - radius - 1, radius),
            (radius, height - radius - 1), (width - radius - 1, height - radius - 1),
        ):
            cv2.circle(mask, center, radius, 255, -1, cv2.LINE_AA)
        return mask

    def _blit_rounded(
        self, destination: np.ndarray, source: np.ndarray, rect: Rect
    ) -> None:
        x1, y1, x2, y2 = rect
        width, height = x2 - x1, y2 - y1
        if width <= 0 or height <= 0:
            return
        source = cv2.resize(source, (width, height), interpolation=cv2.INTER_AREA)
        radius = min(self._px(12), width // 2, height // 2)
        mask = self._rounded_mask(width, height, radius).astype(np.float32)[..., None] / 255.0
        destination[y1:y2, x1:x2] = np.rint(
            destination[y1:y2, x1:x2].astype(np.float32) * (1.0 - mask)
            + source.astype(np.float32) * mask
        ).astype(np.uint8)
        cv2.rectangle(destination, (x1, y1), (x2 - 1, y2 - 1), MUTED_COLOR, 1, cv2.LINE_AA)

    def tile_rect(
        self,
        frame_width: int,
        frame_height: int,
        camera_geometry: Optional[Rect] = None,
    ) -> Rect:
        margin = self._px(16)
        geometry = camera_geometry or (0, 0, frame_width, frame_height)
        aspect = geometry[2] / max(geometry[3], 1)
        available_height = max(
            self._px(48),
            frame_height - px(STATUS_HEIGHT, self.scale) - margin * 2,
        )
        width = min(self._px(280), max(self._px(96), frame_width - margin * 2))
        height = int(round(width / aspect))
        if height > available_height:
            height = available_height
            width = int(round(height * aspect))
        bottom = frame_height - px(STATUS_HEIGHT, self.scale) - margin
        return (frame_width - margin - width, bottom - height,
                frame_width - margin, bottom)

    @staticmethod
    def _camera_crop(frame: np.ndarray, geometry: Optional[Rect]) -> np.ndarray:
        if geometry is None:
            return frame
        x, y, width, height = geometry
        return frame[y:y + height, x:x + width]

    def _draw_hand(
        self, image: np.ndarray, hand: TrackedHand, gesture: Optional[GestureState]
    ) -> None:
        points = hand.landmarks
        for first, second in HAND_CONNECTIONS:
            cv2.line(image, points[first], points[second], PANEL_COLOR, self._px(5), cv2.LINE_AA)
            cv2.line(image, points[first], points[second], ACCENT_COLOR, self._px(2), cv2.LINE_AA)
        for point in points:
            cv2.circle(image, point, self._px(3), TEXT_COLOR, -1, cv2.LINE_AA)
        raised = gesture.fingers if gesture is not None else (False,) * 5
        for finger_index, landmark_index in enumerate((4, 8, 12, 16, 20)):
            point = points[landmark_index]
            if raised[finger_index]:
                cv2.circle(image, point, self._px(7), ACCENT_COLOR, -1, cv2.LINE_AA)
            else:
                cv2.circle(image, point, self._px(7), PANEL_COLOR, self._px(2), cv2.LINE_AA)

        height, width = image.shape[:2]
        x_values = [point[0] for point in points]
        y_values = [point[1] for point in points]
        left, top = max(0, min(x_values) - self._px(12)), max(0, min(y_values) - self._px(12))
        right, bottom = min(width - 1, max(x_values) + self._px(12)), min(
            height - 1, max(y_values) + self._px(12)
        )
        radius = min(self._px(12), max(1, (right - left) // 2), max(1, (bottom - top) // 2))
        thickness = self._px(1)
        cv2.line(image, (left + radius, top), (right - radius, top),
                 ACCENT_COLOR, thickness, cv2.LINE_AA)
        cv2.line(image, (left + radius, bottom), (right - radius, bottom),
                 ACCENT_COLOR, thickness, cv2.LINE_AA)
        cv2.line(image, (left, top + radius), (left, bottom - radius),
                 ACCENT_COLOR, thickness, cv2.LINE_AA)
        cv2.line(image, (right, top + radius), (right, bottom - radius),
                 ACCENT_COLOR, thickness, cv2.LINE_AA)
        for center, start, end in (
            ((left + radius, top + radius), 180, 270),
            ((right - radius, top + radius), 270, 360),
            ((right - radius, bottom - radius), 0, 90),
            ((left + radius, bottom - radius), 90, 180),
        ):
            cv2.ellipse(image, center, (radius, radius), 0, start, end,
                        ACCENT_COLOR, thickness, cv2.LINE_AA)
        label = f"{hand.handedness} | {gesture.mode if gesture else 'Ready'}"
        size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.44 * self.scale, 1)[0]
        label_rect = (left, max(0, top - self._px(28)), left + size[0] + self._px(18),
                      max(0, top - self._px(2)))
        self._panel(image, label_rect, 0.9)
        cv2.putText(image, label, (left + self._px(9), top - self._px(9)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.44 * self.scale, TEXT_COLOR,
                    max(1, self._px(1)), cv2.LINE_AA)

    def _draw_toolbar(
        self,
        image: np.ndarray,
        canvas: DrawingCanvas,
        hovered: Optional[ToolbarItem],
    ) -> None:
        self._panel(image, self.selector.panel_rect, 0.86)
        for name, rect in self.selector.color_rects.items():
            x1, y1, x2, y2 = rect
            center = ((x1 + x2) // 2, (y1 + y2) // 2)
            if hovered == ToolbarItem("color", name):
                cv2.circle(image, center, self._px(15), ACCENT_COLOR, self._px(2), cv2.LINE_AA)
            cv2.circle(image, center, self._px(10), COLORS[name], -1, cv2.LINE_AA)
            if name == canvas.color_name:
                cv2.circle(image, center, self._px(13), TEXT_COLOR, self._px(2), cv2.LINE_AA)
        for name, rect in self.selector.size_rects.items():
            x1, y1, x2, y2 = rect
            center = ((x1 + x2) // 2, (y1 + y2) // 2)
            if hovered == ToolbarItem("size", name):
                cv2.rectangle(image, (x1, y1), (x2 - 1, y2 - 1), ACCENT_COLOR,
                              self._px(2), cv2.LINE_AA)
            radius = self._px({"Small": 3, "Medium": 5, "Large": 7}[name])
            dot_color = ACCENT_COLOR if name == canvas.brush_size_name else MUTED_COLOR
            cv2.circle(image, (center[0], center[1] - self._px(5)), radius,
                       dot_color, -1, cv2.LINE_AA)
            label = name[0]
            size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX,
                                   0.36 * self.scale, 1)[0]
            cv2.putText(image, label, (center[0] - size[0] // 2,
                                       center[1] + self._px(13)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.36 * self.scale,
                        TEXT_COLOR, 1, cv2.LINE_AA)
        for x1, y1, x2, y2 in self.selector.dividers:
            cv2.line(image, (x1, y1), (x2, y2), MUTED_COLOR, self._px(1), cv2.LINE_AA)

        for name, rect in self.selector.action_rects.items():
            x1, y1, x2, y2 = rect
            item = ToolbarItem("action", name)
            available = {
                "Undo": canvas.can_undo,
                "Redo": canvas.can_redo,
                "Clear": canvas.has_content,
                "Save": canvas.has_content,
            }[name]
            color = TEXT_COLOR if available else DIM_COLOR
            if hovered == item and available:
                cv2.rectangle(image, (x1, y1), (x2 - 1, y2 - 1),
                              ACCENT_COLOR, self._px(2), cv2.LINE_AA)
            text_size = cv2.getTextSize(name, cv2.FONT_HERSHEY_SIMPLEX,
                                        0.4 * self.scale, 1)[0]
            cv2.putText(image, name, (x1 + (x2 - x1 - text_size[0]) // 2,
                                      (y1 + y2 + text_size[1]) // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4 * self.scale,
                        color, 1, cv2.LINE_AA)

    def draw(
        self,
        frame: np.ndarray,
        canvas: DrawingCanvas,
        hand: Optional[TrackedHand] = None,
        gesture: Optional[GestureState] = None,
        fps: float = 0.0,
        status: str = "",
        recognized_text: str = "",
        view_mode: str = "camera",
        show_hand_overlay: bool = True,
        hovered_item: Optional[ToolbarItem] = None,
        camera_geometry: Optional[Rect] = None,
    ) -> np.ndarray:
        """Return a composed display image; the supplied camera frame is unchanged."""
        camera = frame
        if view_mode == "board" and show_hand_overlay and hand is not None:
            camera = frame.copy()
            self._draw_hand(camera, hand, gesture)

        height, width = frame.shape[:2]
        tile_rect = self.tile_rect(width, height, camera_geometry)
        if view_mode == "board":
            board = np.full((height, width, 3), BOARD_COLOR, dtype=np.uint8)
            output = canvas.overlay(board, opacity=1.0)
            self._blit_rounded(output, self._camera_crop(camera, camera_geometry), tile_rect)
        else:
            output = canvas.overlay(frame, opacity=0.9)
            if show_hand_overlay and hand is not None:
                self._draw_hand(output, hand, gesture)

            x1, y1, x2, y2 = tile_rect
            tile_width, tile_height = x2 - x1, y2 - y1
            geometry = camera_geometry or (0, 0, width, height)
            gx, gy, gw, gh = geometry
            crop = canvas.image[gy:gy + gh, gx:gx + gw]
            coverage = canvas.coverage[gy:gy + gh, gx:gx + gw]
            tile = np.full((tile_height, tile_width, 3), PANEL_COLOR, dtype=np.uint8)
            if canvas.has_content:
                tile_paint = cv2.resize(
                    crop, (tile_width, tile_height), interpolation=cv2.INTER_AREA
                )
                tile_coverage = cv2.resize(
                    coverage, (tile_width, tile_height), interpolation=cv2.INTER_AREA
                )
                alpha = tile_coverage.astype(np.float32)[..., None] / 255.0
                tile[:] = np.rint(
                    tile.astype(np.float32) * (1.0 - alpha) + tile_paint
                ).astype(np.uint8)
            if hand is not None:
                px_point, py_point = hand.index_tip
                if gx <= px_point < gx + gw and gy <= py_point < gy + gh:
                    dot = (
                        int((px_point - gx) * tile_width / max(gw, 1)),
                        int((py_point - gy) * tile_height / max(gh, 1)),
                    )
                    cv2.circle(tile, dot, self._px(4), ACCENT_COLOR, -1, cv2.LINE_AA)
            self._blit_rounded(output, tile, tile_rect)
            cv2.putText(output, "CANVAS", (x1 + self._px(10), y1 + self._px(18)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38 * self.scale,
                        TEXT_COLOR, 1, cv2.LINE_AA)

        self._draw_toolbar(output, canvas, hovered_item)
        status_height = px(STATUS_HEIGHT, self.scale)
        status_rect = (0, height - status_height, width, height)
        self._panel(output, status_rect, 0.88)

        mode = gesture.mode if gesture else ("Ready" if hand else "No hand")
        status_text = f"{mode}" if hand else "No hand detected"
        cv2.circle(output, (self._px(18), height - status_height // 2),
                   self._px(5), ACCENT_COLOR if hand else DIM_COLOR, -1, cv2.LINE_AA)
        cv2.putText(output, status_text, (self._px(31), height - self._px(15)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45 * self.scale, TEXT_COLOR, 1, cv2.LINE_AA)

        hints = "U/Z Undo   Y Redo   C Clear   S Save   R Text   V View   H Hands   Esc Quit"
        hint_scale = 0.38 * self.scale
        hint_size = cv2.getTextSize(hints, cv2.FONT_HERSHEY_SIMPLEX, hint_scale, 1)[0]
        hint_x = max(self._px(140), (width - hint_size[0]) // 2)
        cv2.putText(output, hints, (hint_x, height - self._px(15)),
                    cv2.FONT_HERSHEY_SIMPLEX, hint_scale, MUTED_COLOR, 1, cv2.LINE_AA)
        cv2.putText(output, f"{fps:.0f} FPS", (width - self._px(76), height - self._px(15)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42 * self.scale, TEXT_COLOR, 1, cv2.LINE_AA)

        if recognized_text:
            text = " ".join(recognized_text.splitlines())
            size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.46 * self.scale, 1)[0]
            pill_width = min(width - self._px(24), size[0] + self._px(24))
            pill = ((width - pill_width) // 2, height - status_height - self._px(48),
                    (width + pill_width) // 2, height - status_height - self._px(12))
            self._panel(output, pill, 0.9)
            cv2.putText(output, text[:120], (pill[0] + self._px(12), pill[3] - self._px(11)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.46 * self.scale,
                        TEXT_COLOR, 1, cv2.LINE_AA)
        if time.monotonic() < self.notification_until:
            message = self.notification
            text_size = cv2.getTextSize(message, cv2.FONT_HERSHEY_SIMPLEX,
                                        0.48 * self.scale, 1)[0]
            pill_width = text_size[0] + self._px(24)
            pill_top = self.selector.panel_rect[3] + self._px(4)
            pill_bottom = min(
                px(88, self.scale), pill_top + self._px(31)
            )
            pill = (
                (width - pill_width) // 2,
                pill_top,
                (width + pill_width) // 2,
                pill_bottom,
            )
            self._panel(output, pill, 0.92)
            cv2.putText(output, message, (pill[0] + self._px(12), pill[3] - self._px(5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48 * self.scale,
                        WARN_COLOR if "clear" in message.lower() else TEXT_COLOR,
                        1, cv2.LINE_AA)
        return output
