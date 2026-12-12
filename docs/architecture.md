# Architecture

Air Canvas is a desktop application with a small `src`-layout Python package.
The repository-root `main.py` is a compatibility launcher; the application
entry point is `air_canvas.main:main`.

## Frame processing

1. OpenCV captures a webcam frame and fits it to the configured output size
   without changing the source aspect ratio.
2. MediaPipe Tasks Hand Landmarker detects up to the configured number of hands
   and returns 21 landmarks. A One Euro filter smooths landmark coordinates.
3. The gesture detector derives finger states, applies hysteresis/debounce,
   and exposes stable draw, erase, pinch-selection, and open-palm-clear states.
4. The drawing canvas stores premultiplied BGR paint and a separate coverage
   mask. It composites the strokes on the camera or board view and keeps
   bounded undo/redo snapshots.
5. The UI manager draws the toolbar, hand feedback, canvas preview, and status
   information. Optional TrOCR inference runs off the video loop.

## Package map

- `src/air_canvas/main.py` coordinates capture, gestures, drawing, UI, and OCR.
- `src/air_canvas/config/settings.py` holds frame, palette, model, and gesture
  settings. Asset paths are resolved relative to the repository root.
- `src/air_canvas/modules/hand_tracker.py` wraps MediaPipe Tasks and smoothing.
- `src/air_canvas/modules/gesture_detector.py` classifies and debounces poses.
- `src/air_canvas/modules/drawing_canvas.py` manages paint, alpha, history, and
  transparent PNG export.
- `src/air_canvas/modules/color_selector.py` lays out and hit-tests controls.
- `src/air_canvas/modules/frame_utils.py` fits camera frames and computes
  letterbox geometry.
- `src/air_canvas/modules/ui_manager.py` renders the camera/board interface.
- `src/air_canvas/modules/handwriting_recognizer.py` extracts lines and
  optionally recognizes them with TrOCR.
- `assets/models/hand_landmarker.task` is the included MediaPipe model asset.
- `tests/` contains deterministic synthetic gesture, canvas, tracking, and UI
  tests; they do not require a webcam.

## Runtime dependencies

OpenCV, MediaPipe, and NumPy support capture, landmarks, and image operations.
PyTorch, Transformers, Pillow, and SentencePiece support optional handwriting
recognition. TrOCR weights are fetched from the configured Hugging Face model
on first recognition and then used locally.
