import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from air_canvas.config.settings import COLORS
from air_canvas.modules.color_selector import ColorSelector, ToolbarItem
from air_canvas.modules.drawing_canvas import DrawingCanvas
from air_canvas.modules.frame_utils import fit_frame, fit_geometry
from air_canvas.modules.gesture_detector import GestureDetector
from air_canvas.modules.hand_tracker import HandTracker, OneEuroFilter, TrackedHand
from air_canvas.modules.ui_manager import UIManager


def synthetic_hand(
    index=False,
    middle=False,
    ring=False,
    pinky=False,
    thumb=False,
    index_tip=None,
    thumb_tip=None,
):
    landmarks = [(640, 500)] * 21
    landmarks[0] = (600, 650)
    landmarks[5] = (520, 450)
    landmarks[17] = (680, 450)
    for tip, pip, mcp, raised, x in (
        (8, 6, 5, index, 520),
        (12, 10, 9, middle, 560),
        (16, 14, 13, ring, 600),
        (20, 18, 17, pinky, 640),
    ):
        landmarks[mcp] = (x, 480)
        landmarks[pip] = (x, 390 if raised else 450)
        landmarks[tip - 1] = (x, 345 if raised else 470)
        landmarks[tip] = (x, 300 if raised else 490)
    landmarks[4] = thumb_tip if thumb_tip is not None else (
        (420, 480) if thumb else (535, 475)
    )
    if index_tip is not None:
        landmarks[8] = index_tip
    return TrackedHand(landmarks, "Right")


def drawing_hand(thumb=False):
    return synthetic_hand(index=True, thumb=thumb)


class GestureChangeTests(unittest.TestCase):
    def test_drawing_ignores_thumb_pose_and_debounces_entry(self):
        for thumb in (False, True):
            detector = GestureDetector()
            self.assertFalse(detector.update(drawing_hand(thumb), now=0.0).drawing)
            self.assertTrue(detector.update(drawing_hand(thumb), now=0.06).drawing)

    def test_single_flicker_does_not_end_stroke_at_normal_or_four_fps(self):
        for flicker_interval in (1 / 30, 0.25):
            detector = GestureDetector()
            detector.update(drawing_hand(), now=0.0)
            self.assertTrue(detector.update(drawing_hand(), now=0.06).drawing)
            idle = synthetic_hand(thumb=True)
            held = detector.update(idle, now=0.06 + flicker_interval)
            self.assertTrue(held.stroke_alive)
            resumed = detector.update(
                drawing_hand(), now=0.06 + 2 * flicker_interval
            )
            self.assertTrue(resumed.drawing)
            self.assertTrue(resumed.stroke_alive)

    def test_stroke_ends_after_idle_pose_is_debounced(self):
        detector = GestureDetector()
        detector.update(drawing_hand(), now=0.0)
        self.assertTrue(detector.update(drawing_hand(), now=0.06).stroke_alive)
        idle = synthetic_hand(thumb=True)
        self.assertTrue(detector.update(idle, now=0.20).stroke_alive)
        ended = detector.update(idle, now=0.36)
        self.assertFalse(ended.stroke_alive)
        self.assertEqual(ended.mode, "Ready")

    def test_erase_pose_ignores_thumb(self):
        detector = GestureDetector()
        pose = synthetic_hand(index=True, middle=True, thumb=True)
        detector.update(pose, now=1.0)
        state = detector.update(pose, now=1.06)
        self.assertTrue(state.erasing)
        self.assertFalse(state.drawing)

    def test_pinch_hysteresis_and_one_frame_release_event(self):
        detector = GestureDetector()
        pinched = synthetic_hand(index=True, index_tip=(520, 300), thumb_tip=(525, 300))
        self.assertTrue(detector.update(pinched, now=0.0).pinching)
        # 0.31 palm widths is above the start threshold but below the release threshold.
        between = synthetic_hand(index=True, index_tip=(520, 300), thumb_tip=(555, 300))
        self.assertTrue(detector.update(between, now=0.1).pinching)
        released_hand = synthetic_hand(
            index=True, index_tip=(520, 300), thumb_tip=(570, 300)
        )
        self.assertTrue(detector.update(released_hand, now=0.2).pinch_released)
        self.assertFalse(detector.update(released_hand, now=0.3).pinch_released)

    def test_reset_prevents_stale_palm_clear_and_preserves_cooldown(self):
        detector = GestureDetector()
        palm = synthetic_hand(True, True, True, True, True)
        detector.update(palm, now=0.0)
        detector.update(palm, now=0.8)
        detector.reset()
        self.assertFalse(detector.update(palm, now=1.3).clear_requested)
        self.assertFalse(detector.update(palm, now=2.4).clear_requested)
        self.assertTrue(detector.update(palm, now=2.51).clear_requested)

    def test_reset_keeps_a_previous_clear_cooldown(self):
        detector = GestureDetector()
        palm = synthetic_hand(True, True, True, True, True)
        detector.update(palm, now=0.0)
        self.assertTrue(detector.update(palm, now=1.2).clear_requested)
        detector.reset()
        detector.update(palm, now=1.3)
        self.assertFalse(detector.update(palm, now=2.4).clear_requested)
        self.assertFalse(detector.update(palm, now=3.0).clear_requested)
        self.assertTrue(detector.update(palm, now=3.2).clear_requested)

    def test_palm_hold_clears_once_and_reports_progress(self):
        detector = GestureDetector()
        palm = synthetic_hand(True, True, True, True, True)
        self.assertEqual(detector.update(palm, now=0.0).clear_progress, 0.0)
        halfway = detector.update(palm, now=0.6)
        self.assertAlmostEqual(halfway.clear_progress, 0.5, places=2)
        self.assertTrue(detector.update(palm, now=1.2).clear_requested)
        self.assertFalse(detector.update(palm, now=1.3).clear_requested)
        detector.update(synthetic_hand(thumb=True), now=1.4)
        detector.update(palm, now=1.5)
        self.assertFalse(detector.update(palm, now=2.6).clear_requested)


class CanvasChangeTests(unittest.TestCase):
    def test_connected_line_separate_strokes_and_single_dot(self):
        canvas = DrawingCanvas(1280, 100)
        canvas.draw((20, 50))
        canvas.draw((100, 50))
        self.assertTrue(np.all(canvas.coverage[50, 25:96] > 0))
        canvas.stop_stroke()
        canvas.draw((160, 50))
        self.assertFalse(np.any(canvas.coverage[50, 110:145]))
        dot = DrawingCanvas(100, 80)
        dot.draw((40, 35))
        self.assertGreater(np.count_nonzero(dot.coverage), 1)

    def test_jump_guard_starts_a_separate_stroke(self):
        canvas = DrawingCanvas(1280, 100)
        canvas.draw((20, 50))
        canvas.draw((900, 50))
        self.assertFalse(np.any(canvas.coverage[50, 100:800]))
        self.assertGreater(canvas.coverage[50, 900], 0)

    def test_undo_redo_restore_exact_arrays_without_replacing_them(self):
        canvas = DrawingCanvas(160, 120)
        image_ref, coverage_ref = canvas.image, canvas.coverage
        canvas.draw((30, 30))
        first_image, first_coverage = canvas.image.copy(), canvas.coverage.copy()
        canvas.stop_stroke()
        canvas.set_color("Red")
        canvas.draw((100, 80))
        second_image, second_coverage = canvas.image.copy(), canvas.coverage.copy()
        self.assertTrue(canvas.undo())
        np.testing.assert_array_equal(canvas.image, first_image)
        np.testing.assert_array_equal(canvas.coverage, first_coverage)
        self.assertTrue(canvas.redo())
        np.testing.assert_array_equal(canvas.image, second_image)
        np.testing.assert_array_equal(canvas.coverage, second_coverage)
        self.assertIs(canvas.image, image_ref)
        self.assertIs(canvas.coverage, coverage_ref)

    def test_clear_is_undoable_and_new_stroke_discards_redo(self):
        canvas = DrawingCanvas(120, 80)
        canvas.draw((25, 25))
        before = canvas.coverage.copy()
        canvas.clear()
        self.assertFalse(canvas.has_content)
        self.assertTrue(canvas.undo())
        np.testing.assert_array_equal(canvas.coverage, before)
        self.assertTrue(canvas.redo())
        self.assertFalse(canvas.has_content)
        canvas.draw((70, 50))
        self.assertFalse(canvas.can_redo)

    def test_history_is_limited_to_twenty_snapshots(self):
        canvas = DrawingCanvas(240, 180)
        for index in range(21):
            canvas.draw((10 + (index % 7) * 30, 10 + (index // 7) * 30))
            canvas.stop_stroke()
        for _ in range(20):
            self.assertTrue(canvas.undo())
        self.assertFalse(canvas.can_undo)

    def test_erase_removes_paint_and_overlay_changes_only_covered_pixels(self):
        canvas = DrawingCanvas(100, 80)
        canvas.set_color("Red")
        canvas.draw((40, 40))
        frame = np.full((80, 100, 3), 100, dtype=np.uint8)
        output = canvas.overlay(frame, opacity=1.0)
        self.assertFalse(np.array_equal(output[40, 40], frame[40, 40]))
        self.assertTrue(np.array_equal(output[5, 5], frame[5, 5]))
        canvas.draw((40, 40), erasing=True)
        self.assertFalse(canvas.has_content)

    def test_transparent_export_is_valid_bgra_png(self):
        canvas = DrawingCanvas(80, 60)
        canvas.draw((20, 20))
        bgra = canvas.to_bgra()
        self.assertEqual(bgra.shape, (60, 80, 4))
        self.assertEqual(int(bgra[0, 0, 3]), 0)
        self.assertEqual(tuple(bgra[20, 20, :3]), COLORS[canvas.color_name])
        with tempfile.TemporaryDirectory() as directory:
            path = canvas.save_png(Path(directory))
            loaded = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
            self.assertIsNotNone(loaded)
            self.assertEqual(loaded.shape, bgra.shape)
            self.assertEqual(path.parent, Path(directory))
            self.assertRegex(path.name, r"^air_canvas_\d{8}_\d{6}\.png$")


class ToolbarChangeTests(unittest.TestCase):
    def test_all_items_hit_and_outside_misses(self):
        selector = ColorSelector(1280, 1.0)
        all_items = (
            [ToolbarItem("color", name) for name in selector.color_rects]
            + [ToolbarItem("size", name) for name in selector.size_rects]
            + [ToolbarItem("action", name) for name in selector.action_rects]
        )
        for item in all_items:
            x1, y1, x2, y2 = selector.rect_of(item)
            self.assertEqual(selector.item_at(((x1 + x2) // 2, (y1 + y2) // 2)), item)
        self.assertIsNone(selector.item_at((0, 0)))
        self.assertIsNone(selector.item_at((1280, 719)))

    def test_layout_centres_items_and_stays_separated_at_multiple_scales(self):
        for width, scale in ((1280, 1.0), (960, 0.75), (640, 0.5)):
            selector = ColorSelector(width, scale)
            rects = [
                *selector.color_rects.values(),
                *selector.size_rects.values(),
                *selector.action_rects.values(),
            ]
            self.assertGreaterEqual(selector.panel_rect[0], 0)
            self.assertLessEqual(selector.panel_rect[2], width)
            self.assertAlmostEqual(
                (selector.panel_rect[0] + selector.panel_rect[2]) / 2,
                width / 2,
                delta=1,
            )
            for x1, y1, x2, y2 in rects:
                self.assertGreaterEqual(x1, selector.panel_rect[0])
                self.assertLessEqual(x2, selector.panel_rect[2])
                self.assertGreaterEqual(y1, selector.panel_rect[1])
                self.assertLessEqual(y2, selector.panel_rect[3])
            for first_index, first in enumerate(rects):
                for second in rects[first_index + 1:]:
                    overlap_x = min(first[2], second[2]) - max(first[0], second[0])
                    overlap_y = min(first[3], second[3]) - max(first[1], second[1])
                    self.assertFalse(overlap_x > 0 and overlap_y > 0)


class UISmokeTests(unittest.TestCase):
    def test_render_scales_without_mutating_the_camera_frame(self):
        for width, height in ((1280, 720), (960, 540), (640, 360)):
            scale = height / 720
            frame = np.full((height, width, 3), 127, dtype=np.uint8)
            original = frame.copy()
            selector = ColorSelector(width, scale)
            ui = UIManager(selector, scale)
            canvas = DrawingCanvas(width, height)
            hand = synthetic_hand(index=True)
            output = ui.draw(
                frame,
                canvas,
                hand=hand,
                fps=30.0,
                recognized_text="Recognizing...",
                camera_geometry=fit_geometry(width, height, width, height),
            )
            self.assertEqual(output.shape, frame.shape)
            self.assertFalse(np.shares_memory(output, frame))
            np.testing.assert_array_equal(frame, original)
            self.assertFalse(np.array_equal(output, original))

    def test_fit_geometry_and_letterbox_match_their_declared_dimensions(self):
        self.assertEqual(fit_geometry(640, 480, 1280, 720), (160, 0, 960, 720))
        source = np.full((480, 640, 3), 127, dtype=np.uint8)
        fitted = fit_frame(source, 1280, 720)
        self.assertEqual(fitted.shape, (720, 1280, 3))
        self.assertTrue(np.all(fitted[:, :160] == 0))
        self.assertTrue(np.all(fitted[:, 160:1120] == 127))


class TrackerChangeTests(unittest.TestCase):
    def test_pinch_point_is_the_thumb_index_midpoint(self):
        hand = synthetic_hand(index_tip=(100, 120), thumb_tip=(20, 40))
        self.assertEqual(hand.pinch_point, (60, 80))

    def test_tracker_holds_last_hand_for_three_misses_then_resets(self):
        landmarks = [
            SimpleNamespace(x=index / 20, y=index / 20)
            for index in range(21)
        ]
        detected = SimpleNamespace(
            hand_landmarks=[landmarks],
            handedness=[[SimpleNamespace(category_name="Right")]],
        )
        missing = SimpleNamespace(hand_landmarks=[], handedness=[])

        class FakeLandmarker:
            def __init__(self):
                self.results = [detected, missing, missing, missing, missing]

            def detect_for_video(self, image, timestamp):
                return self.results.pop(0)

            def close(self):
                pass

        tracker = HandTracker.__new__(HandTracker)
        tracker._landmarker = FakeLandmarker()
        tracker._mp = SimpleNamespace(
            ImageFormat=SimpleNamespace(SRGB=1),
            Image=lambda **kwargs: SimpleNamespace(**kwargs),
        )
        tracker._filter = OneEuroFilter()
        tracker._last_filter_timestamp_ms = None
        tracker._last_timestamp_ms = -1
        tracker._last_hand = None
        tracker._missed_frames = 0
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        first = tracker.detect(frame)
        self.assertIsNotNone(first)
        self.assertEqual(len(first.landmarks), 21)
        self.assertIs(tracker.detect(frame), first)
        self.assertIs(tracker.detect(frame), first)
        self.assertIs(tracker.detect(frame), first)
        self.assertIsNone(tracker.detect(frame))
        self.assertIsNone(tracker._filter._filtered)
        tracker.close()


if __name__ == "__main__":
    unittest.main()
