"""Run Air Canvas with a webcam, hand gestures, and an OpenCV interface."""

import sys
import time

import cv2
import numpy as np

from config import CAMERA_INDEX, FRAME_HEIGHT, FRAME_WIDTH, TOOLBAR_HEIGHT
from modules.color_selector import ColorSelector
from modules.drawing_canvas import DrawingCanvas
from modules.gesture_detector import GestureDetector
from modules.handwriting_recognizer import HandwritingRecognizer
from modules.hand_tracker import HandTracker
from modules.ui_manager import UIManager

WINDOW_NAME = "Air Canvas"


def fit_frame(frame: np.ndarray) -> np.ndarray:
    """Resize without changing hand proportions, padding to the canvas aspect."""
    height, width = frame.shape[:2]
    scale = min(FRAME_WIDTH / width, FRAME_HEIGHT / height)
    resized_width = max(1, int(round(width * scale)))
    resized_height = max(1, int(round(height * scale)))
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    resized = cv2.resize(frame, (resized_width, resized_height), interpolation=interpolation)
    fitted = np.zeros((FRAME_HEIGHT, FRAME_WIDTH, 3), dtype=np.uint8)
    x = (FRAME_WIDTH - resized_width) // 2
    y = (FRAME_HEIGHT - resized_height) // 2
    fitted[y:y + resized_height, x:x + resized_width] = resized
    return fitted


def main() -> int:
    """Open the camera and run the gesture-driven drawing loop."""
    camera = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
    if not camera.isOpened():
        camera.release()
        print(
            f"Error: Could not open webcam at camera index {CAMERA_INDEX}. "
            "Check that it is connected and not in use by another application.",
            file=sys.stderr,
        )
        return 1

    camera.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    tracker = None
    try:
        tracker = HandTracker()
        selector = ColorSelector()
        detector = GestureDetector()
        ui = UIManager(selector)
        canvas = DrawingCanvas(FRAME_WIDTH, FRAME_HEIGHT)
        recognizer = None
        recognized_text = ""
        last_frame_time = time.monotonic()
        fps = 0.0

        print("Air Canvas running. Pinch to select toolbar items; press ESC to exit.")
        while True:
            success, frame = camera.read()
            if not success or frame is None:
                print("Error: Webcam stopped returning frames.", file=sys.stderr)
                return 1

            frame = fit_frame(frame)
            frame = cv2.flip(frame, 1)
            hand = tracker.detect(frame)
            gesture = detector.update(hand) if hand is not None else None
            status = "R: Recognize text | ESC: Exit"

            if hand is None:
                canvas.stop_stroke()
            elif gesture is not None:
                point = hand.index_tip
                if gesture.pinching:
                    canvas.stop_stroke()
                    if gesture.selecting and point[1] < TOOLBAR_HEIGHT:
                        selected = selector.select_at(point)
                        if selected:
                            kind, name = selected
                            if kind == "color":
                                canvas.set_color(name)
                                ui.notify(f"{name} selected")
                            else:
                                canvas.set_brush_size(name)
                                ui.notify(f"{name} brush selected")
                elif gesture.clear_requested:
                    canvas.clear()
                    recognized_text = ""
                    ui.notify("Canvas Cleared", 1.5)
                elif gesture.drawing:
                    canvas.draw(point)
                    recognized_text = ""
                elif gesture.erasing:
                    canvas.draw(point, erasing=True)
                    recognized_text = ""
                else:
                    canvas.stop_stroke()
                if gesture.open_palm:
                    status = "Hold palm to clear"

            composed = canvas.overlay(frame)
            now = time.monotonic()
            elapsed = now - last_frame_time
            if elapsed > 0:
                instant_fps = 1.0 / elapsed
                fps = instant_fps if fps == 0 else fps * 0.9 + instant_fps * 0.1
            last_frame_time = now
            display = ui.draw(
                composed, canvas, hand, gesture, fps, status, recognized_text
            )
            cv2.imshow(WINDOW_NAME, display)

            key = cv2.waitKey(1) & 0xFF
            if key == 27:
                break
            if key in (ord("r"), ord("R")):
                try:
                    if recognizer is None:
                        recognizer = HandwritingRecognizer()
                    recognized_text = recognizer.recognize(canvas.image)
                    ui.notify("Text recognized" if recognized_text else "No writing found")
                except (ImportError, OSError, RuntimeError, ValueError) as error:
                    print(f"Handwriting recognition failed: {error}", file=sys.stderr)
                    ui.notify("Recognition failed; see terminal", 2.5)
    except KeyboardInterrupt:
        print("\nAir Canvas stopped.")
    except (cv2.error, FileNotFoundError, ImportError, RuntimeError, ValueError) as error:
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
