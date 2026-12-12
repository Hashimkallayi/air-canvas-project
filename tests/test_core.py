import unittest

import numpy as np

from air_canvas.modules.color_selector import ColorSelector
from air_canvas.modules.drawing_canvas import DrawingCanvas
from air_canvas.modules.gesture_detector import GestureDetector
from air_canvas.modules.hand_tracker import OneEuroFilter, TrackedHand
from air_canvas.modules.handwriting_recognizer import (
    HandwritingRecognizer,
    extract_text_lines,
)
from air_canvas.modules.frame_utils import fit_frame


def make_hand(
    index_up=False,
    middle_up=False,
    ring_up=False,
    pinky_up=False,
    thumb_extended=False,
    index_tip=(520, 300),
    thumb_tip=None,
):
    points = [(640, 500)] * 21
    points[0] = (600, 650)
    points[5] = (520, 450)
    points[17] = (680, 450)
    for tip, pip, mcp, raised, x in (
        (8, 6, 5, index_up, 520),
        (12, 10, 9, middle_up, 560),
        (16, 14, 13, ring_up, 600),
        (20, 18, 17, pinky_up, 640),
    ):
        points[mcp] = (x, 480)
        points[pip] = (x, 390 if raised else 450)
        points[tip - 1] = (x, 345 if raised else 470)
        points[tip] = (x, 300 if raised else 490)
    points[4] = thumb_tip or ((420, 480) if thumb_extended else (535, 475))
    if index_tip is not None:
        points[8] = index_tip
    return TrackedHand(points, "Right")


class GestureTests(unittest.TestCase):
    def test_detects_drawing_eraser_and_open_palm_states(self):
        detector = GestureDetector()
        detector.update(make_hand(index_up=True), now=1.0)
        drawing = detector.update(make_hand(index_up=True), now=1.06)
        self.assertTrue(drawing.drawing)
        self.assertFalse(drawing.erasing)

        detector.update(make_hand(index_up=True, middle_up=True), now=2.0)
        erasing = detector.update(make_hand(index_up=True, middle_up=True), now=2.16)
        self.assertTrue(erasing.erasing)

        open_hand = make_hand(
            index_up=True, middle_up=True, ring_up=True, pinky_up=True,
            thumb_extended=True,
        )
        self.assertTrue(all(detector.finger_states(open_hand)))

    def test_open_palm_clear_requires_hold_and_respects_cooldown(self):
        detector = GestureDetector()
        palm = make_hand(
            index_up=True, middle_up=True, ring_up=True, pinky_up=True,
            thumb_extended=True,
        )
        self.assertFalse(detector.update(palm, now=1.0).clear_requested)
        self.assertTrue(detector.update(palm, now=2.2).clear_requested)
        self.assertFalse(detector.update(palm, now=2.3).clear_requested)

    def test_pinch_selection_fires_once_until_released(self):
        detector = GestureDetector()
        hand = make_hand(
            index_up=True, index_tip=(42, 42), thumb_tip=(50, 42)
        )
        first = detector.update(hand, now=1.0)
        held = detector.update(hand, now=1.3)
        self.assertTrue(first.pinching)
        self.assertTrue(held.pinching)
        released = detector.update(
            make_hand(index_up=True, index_tip=(520, 300), thumb_tip=(590, 300)),
            now=1.4,
        )
        self.assertTrue(released.pinch_released)
        self.assertFalse(detector.update(
            make_hand(index_up=True, index_tip=(520, 300), thumb_tip=(590, 300)),
            now=1.5,
        ).pinch_released)

        scaled = TrackedHand(
            [(x // 2, y // 2) for x, y in hand.landmarks], hand.handedness
        )
        self.assertTrue(GestureDetector().update(scaled, now=2.0).pinching)

    def test_finger_state_is_robust_to_rotated_hand(self):
        hand = make_hand(index_up=True)
        rotated = TrackedHand(
            [(-y, x) for x, y in hand.landmarks], hand.handedness
        )
        detector = GestureDetector()
        detector.update(rotated, now=1.0)
        self.assertTrue(detector.update(rotated, now=1.06).drawing)


class CanvasTests(unittest.TestCase):
    def test_strokes_persist_overlay_and_erase(self):
        canvas = DrawingCanvas(100, 80)
        canvas.set_color("Red")
        canvas.draw((20, 20))
        canvas.draw((60, 20))
        saved = canvas.image.copy()
        self.assertGreater(np.count_nonzero(saved), 0)

        frame = np.full((80, 100, 3), 100, dtype=np.uint8)
        overlay = canvas.overlay(frame)
        self.assertFalse(np.array_equal(overlay[20, 40], frame[20, 40]))
        self.assertTrue(np.array_equal(overlay[70, 90], frame[70, 90]))

        canvas.draw((40, 20), erasing=True)
        self.assertFalse(np.any(canvas.image[20, 40]))

    def test_clear_and_brush_size_updates(self):
        canvas = DrawingCanvas(60, 60)
        canvas.draw((20, 20))
        canvas.set_brush_size("Large")
        self.assertEqual(canvas.brush_size_name, "Large")
        canvas.clear()
        self.assertFalse(np.any(canvas.image))
        self.assertIsNone(canvas.previous_point)

    def test_one_euro_filter_reduces_jitter_and_tracks_fast_motion(self):
        smoother = OneEuroFilter()
        smoother.apply(np.array([[0.0, 0.0]], dtype=np.float32), 1 / 30)
        slow = smoother.apply(np.array([[1.0, 0.0]], dtype=np.float32), 1 / 30)
        fast = smoother.apply(np.array([[101.0, 0.0]], dtype=np.float32), 1 / 30)
        self.assertGreater(float(slow[0, 0]), 0.0)
        self.assertLess(float(slow[0, 0]), 1.0)
        self.assertGreater(float(fast[0, 0] - slow[0, 0]), 50.0)

    def test_camera_resize_preserves_aspect_ratio(self):
        source = np.full((480, 640, 3), 127, dtype=np.uint8)
        fitted = fit_frame(source)
        self.assertEqual(fitted.shape, (720, 1280, 3))
        self.assertTrue(np.all(fitted[:, :150] == 0))
        self.assertTrue(np.all(fitted[:, 200:1000] == 127))

    def test_handwriting_lines_are_separated_and_inverted(self):
        canvas = np.zeros((200, 300, 3), dtype=np.uint8)
        canvas[20:35, 20:30] = 255
        canvas[130:150, 100:112] = 255
        lines = extract_text_lines(canvas)
        self.assertEqual(len(lines), 2)
        self.assertTrue(np.all(lines[0][0, 0] == 255))
        self.assertTrue(np.all(lines[0][15, 15] == 0))

    def test_blank_canvas_skips_model_loading(self):
        recognizer = HandwritingRecognizer()
        blank = np.zeros((80, 120, 3), dtype=np.uint8)
        self.assertEqual(recognizer.recognize(blank), "")
        self.assertIsNone(recognizer._model)


class ToolbarTests(unittest.TestCase):
    def test_color_and_brush_items_hit_test(self):
        selector = ColorSelector(1280, 1.0)
        self.assertGreaterEqual(min(rect[0] for rect in selector.color_rects.values()), 160)
        self.assertLessEqual(max(rect[2] for rect in selector.size_rects.values()), 1120)

        color_rect = selector.color_rects["Red"]
        color_point = ((color_rect[0] + color_rect[2]) // 2, (color_rect[1] + color_rect[3]) // 2)
        self.assertEqual(selector.select_at(color_point), ("color", "Red"))

        size_rect = selector.size_rects["Large"]
        size_point = ((size_rect[0] + size_rect[2]) // 2, (size_rect[1] + size_rect[3]) // 2)
        self.assertEqual(selector.select_at(size_point), ("size", "Large"))
        self.assertIsNone(selector.select_at((10, 200)))


if __name__ == "__main__":
    unittest.main()
