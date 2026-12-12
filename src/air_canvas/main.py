"""Run Air Canvas with webcam gestures, undoable paint, and optional OCR."""

import sys
import threading
import time
from typing import Optional

import cv2

from air_canvas.config.settings import (
    CAMERA_INDEX,
    FRAME_HEIGHT,
    FRAME_WIDTH,
    STATUS_HEIGHT,
    TOOLBAR_HEIGHT,
    UI_SCALE,
    px,
)
from air_canvas.modules.color_selector import ColorSelector, ToolbarItem
from air_canvas.modules.drawing_canvas import DrawingCanvas
from air_canvas.modules.frame_utils import Rect, fit_frame, fit_geometry
from air_canvas.modules.gesture_detector import GestureDetector, GestureState
from air_canvas.modules.hand_tracker import HandTracker, TrackedHand
from air_canvas.modules.ui_manager import UIManager

WINDOW_NAME = "Air Canvas"


def _is_drawable(
    point: tuple[int, int],
    ui: UIManager,
    camera_geometry: Rect,
) -> bool:
    x, y = point
    height, width = FRAME_HEIGHT, FRAME_WIDTH
    if y < px(TOOLBAR_HEIGHT, UI_SCALE) or y >= height - px(STATUS_HEIGHT, UI_SCALE):
        return False
    tile = ui.tile_rect(width, height, camera_geometry)
    if tile[0] <= x < tile[2] and tile[1] <= y < tile[3]:
        return False
    return True


def _apply_toolbar_item(
    item: ToolbarItem,
    canvas: DrawingCanvas,
    ui: UIManager,
) -> None:
    if item.kind == "color":
        canvas.set_color(item.name)
        ui.notify(f"{item.name} selected")
    elif item.kind == "size":
        canvas.set_brush_size(item.name)
        ui.notify(f"{item.name} brush")
    elif item.kind == "action":
        if item.name == "Undo" and canvas.undo():
            ui.notify("Undo")
        elif item.name == "Redo" and canvas.redo():
            ui.notify("Redo")
        elif item.name == "Clear" and canvas.has_content:
            canvas.clear()
            ui.notify("Canvas cleared", 1.5)
        elif item.name == "Save" and canvas.has_content:
            saved = canvas.save_png()
            ui.notify(f"Saved {saved.name}", 2.0)


def _start_recognition(
    canvas: DrawingCanvas,
    ui: UIManager,
    state: dict,
    lock: threading.Lock,
) -> None:
    with lock:
        if state["busy"]:
            ui.notify("Recognition is already running")
            return
        state["busy"] = True
        state["text"] = "Recognizing..."
        state["error"] = ""
    canvas_snapshot = canvas.image.copy()

    def recognize() -> None:
        try:
            from air_canvas.modules.handwriting_recognizer import HandwritingRecognizer

            recognizer = state.get("recognizer")
            if recognizer is None:
                recognizer = HandwritingRecognizer()
                state["recognizer"] = recognizer
            result = recognizer.recognize(canvas_snapshot)
            with lock:
                state["text"] = result or "No writing found"
        except (ImportError, OSError, RuntimeError, ValueError) as error:
            with lock:
                state["error"] = str(error)
                state["text"] = "Recognition failed; see terminal"
            print(f"Handwriting recognition failed: {error}", file=sys.stderr)
        finally:
            with lock:
                state["busy"] = False

    threading.Thread(target=recognize, name="air-canvas-ocr", daemon=True).start()


def _handle_gesture(
    hand: TrackedHand,
    gesture: GestureState,
    canvas: DrawingCanvas,
    selector: ColorSelector,
    ui: UIManager,
    hovered: list[Optional[ToolbarItem]],
    camera_geometry: Rect,
) -> None:
    point = hand.index_tip
    if gesture.pinching:
        canvas.stop_stroke()
        hovered[0] = selector.item_at(hand.pinch_point)
    elif gesture.pinch_released:
        canvas.stop_stroke()
        if hovered[0] is not None:
            _apply_toolbar_item(hovered[0], canvas, ui)
        hovered[0] = None
    elif gesture.clear_requested:
        canvas.clear()
        ui.notify("Canvas cleared", 1.5)
    elif gesture.drawing:
        if _is_drawable(point, ui, camera_geometry):
            canvas.draw(point)
        else:
            canvas.stop_stroke()
    elif gesture.erasing:
        if _is_drawable(point, ui, camera_geometry):
            canvas.draw(point, erasing=True)
        else:
            canvas.stop_stroke()
    elif gesture.stroke_alive:
        pass
    else:
        canvas.stop_stroke()


def main() -> int:
    """Open the camera and run the gesture-driven drawing loop."""
    backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
    camera = cv2.VideoCapture(CAMERA_INDEX, backend)
    if not camera.isOpened():
        camera.release()
        print(
            f"Error: Could not open webcam at camera index {CAMERA_INDEX}. "
            "Check that it is connected and not in use by another application.",
            file=sys.stderr,
        )
        return 1

    camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    camera.set(cv2.CAP_PROP_FPS, 30)
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    tracker = None
    try:
        tracker = HandTracker()
        selector = ColorSelector(FRAME_WIDTH, UI_SCALE)
        detector = GestureDetector()
        ui = UIManager(selector, UI_SCALE)
        canvas = DrawingCanvas(FRAME_WIDTH, FRAME_HEIGHT)
        view_mode = "camera"
        show_hand_overlay = True
        hovered: list[Optional[ToolbarItem]] = [None]
        ocr_lock = threading.Lock()
        ocr_state = {"busy": False, "text": "", "error": "", "recognizer": None}
        last_frame_time = time.monotonic()
        fps = 0.0
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
        print("Air Canvas running. Pinch to select toolbar items; press Esc to exit.")

        while True:
            success, raw_frame = camera.read()
            if not success or raw_frame is None:
                print("Error: Webcam stopped returning frames.", file=sys.stderr)
                return 1

            raw_height, raw_width = raw_frame.shape[:2]
            camera_geometry = fit_geometry(
                raw_width, raw_height, FRAME_WIDTH, FRAME_HEIGHT
            )
            frame = cv2.flip(fit_frame(raw_frame), 1)
            hand = tracker.detect(frame)
            if hand is None:
                detector.reset()
                canvas.stop_stroke()
                hovered[0] = None
                gesture = None
            else:
                gesture = detector.update(hand)
                _handle_gesture(
                    hand,
                    gesture,
                    canvas,
                    selector,
                    ui,
                    hovered,
                    camera_geometry,
                )

            now = time.monotonic()
            elapsed = now - last_frame_time
            if elapsed > 0:
                instant_fps = 1.0 / elapsed
                fps = instant_fps if fps == 0 else fps * 0.9 + instant_fps * 0.1
            last_frame_time = now
            with ocr_lock:
                recognized_text = ocr_state["text"]
            display = ui.draw(
                frame,
                canvas,
                hand,
                gesture,
                fps,
                recognized_text=recognized_text,
                view_mode=view_mode,
                show_hand_overlay=show_hand_overlay,
                hovered_item=hovered[0],
                camera_geometry=camera_geometry,
            )
            cv2.imshow(WINDOW_NAME, display)

            key = cv2.waitKey(1) & 0xFF
            if key == 27:
                break
            if key in (ord("u"), ord("z")):
                if canvas.undo():
                    ui.notify("Undo")
            elif key == ord("y"):
                if canvas.redo():
                    ui.notify("Redo")
            elif key == ord("c"):
                if canvas.has_content:
                    canvas.clear()
                    ui.notify("Canvas cleared", 1.5)
            elif key == ord("s"):
                if canvas.has_content:
                    saved = canvas.save_png()
                    ui.notify(f"Saved {saved.name}", 2.0)
                else:
                    ui.notify("Nothing to save")
            elif key == ord("r"):
                _start_recognition(canvas, ui, ocr_state, ocr_lock)
            elif key == ord("v"):
                view_mode = "board" if view_mode == "camera" else "camera"
            elif key == ord("h"):
                show_hand_overlay = not show_hand_overlay
            try:
                if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                    break
            except cv2.error:
                break
    except KeyboardInterrupt:
        print("\nAir Canvas stopped.")
    except (
        cv2.error, FileNotFoundError, ImportError, OSError, RuntimeError, ValueError
    ) as error:
        print(f"Error starting or running Air Canvas: {error}", file=sys.stderr)
        return 1
    finally:
        if tracker is not None:
            tracker.close()
        camera.release()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
