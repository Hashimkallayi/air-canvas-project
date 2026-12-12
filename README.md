# Air Canvas

[![Tests](https://github.com/Hashimkallayi/air-canvas-project/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/Hashimkallayi/air-canvas-project/actions/workflows/tests.yml)

Draw in the air with a webcam and your index finger. Air Canvas uses OpenCV
for video and display, MediaPipe Tasks for 21-point hand tracking, and NumPy
for its persistent drawing surface. Optional TrOCR handwriting recognition is
available from within the app.

> **Status:** Desktop application for Windows, macOS, and Linux. A browser demo
> is not currently available.

## The problem

Touch-free drawing interfaces can be useful for demonstrations, classrooms,
presentations, and interactive displays. Air Canvas explores a webcam-based
approach: track a hand, interpret simple poses, and convert fingertip movement
into strokes without a touch surface.

## Features

- Mirrored webcam view with aspect-ratio-preserving letterboxing.
- MediaPipe Hand Landmarker tracking and smoothed 21-landmark hand overlay.
- Index-finger drawing and two-finger erasing.
- Gesture-based color, brush size, and toolbar selection.
- Undo/redo, undoable clear, and transparent PNG export.
- Camera and charcoal-board views with a canvas preview.
- Optional TrOCR text recognition, run outside the video loop.
- Synthetic unit tests for gesture, canvas, tracking, and UI behavior.

## Technology

- Python 3.10–3.13
- OpenCV (`opencv-contrib-python`)
- MediaPipe Tasks Hand Landmarker
- NumPy
- PyTorch and Transformers for optional TrOCR recognition

The hand-tracking model is included at
[`assets/models/hand_landmarker.task`](assets/models/hand_landmarker.task).
TrOCR weights are downloaded from Hugging Face when **R** is used for the
first time. Handwriting inference then runs locally.

## Architecture

```text
air_canvas/
├── .github/workflows/tests.yml
├── assets/models/hand_landmarker.task
├── docs/
│   ├── architecture.md
│   ├── installation.md
│   └── user-guide.md
├── src/air_canvas/
│   ├── config/settings.py
│   ├── main.py
│   └── modules/
│       ├── color_selector.py
│       ├── drawing_canvas.py
│       ├── frame_utils.py
│       ├── gesture_detector.py
│       ├── hand_tracker.py
│       ├── handwriting_recognizer.py
│       └── ui_manager.py
├── tests/
│   ├── test_changes.py
│   └── test_core.py
├── main.py
├── pyproject.toml
├── requirements.txt
└── README.md
```

`src/air_canvas/main.py` coordinates capture, tracking, gestures, drawing,
interface rendering, and OCR. Focused modules implement tracking, gesture
state, frame geometry, canvas history/compositing, toolbar hit-testing, and
the OpenCV UI. The repository-root `main.py` preserves the simple
`python main.py` launch command.

More detail: [architecture](docs/architecture.md),
[installation](docs/installation.md), and [user guide](docs/user-guide.md).

## Installation

Install CPython 3.10–3.13. In Windows PowerShell, from the project directory:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e .
```

If PowerShell blocks activation, enable it only for the current terminal:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

The MediaPipe task file is included, so it does not need a separate setup or
download. The first TrOCR request needs internet access to download its model.
See the [installation guide](docs/installation.md) for additional details.

## Run

Connect a webcam and launch from the repository root:

```powershell
python main.py
```

After editable installation, `air-canvas` is also available as a command.

## Gesture and keyboard controls

| Action | Control |
| --- | --- |
| Draw | Raise and move the index finger; thumb position is ignored. |
| Erase | Raise index and middle fingers; fold ring and little fingers. |
| Select a toolbar item | Pinch thumb and index, move their midpoint over an item, release. |
| Clear | Hold an open palm for 1.2 seconds; a cooldown prevents repeats. |
| Undo | **U** or **Z** |
| Redo | **Y** |
| Clear | **C** |
| Save transparent PNG | **S** (writes to `exports/`) |
| Recognize text | **R** |
| Toggle camera/board view | **V** |
| Toggle hand overlay | **H** |
| Quit | **Esc** or close the window |

The toolbar also provides seven colors and Small, Medium, and Large brush
sizes. See the [user guide](docs/user-guide.md) for more.

## Screenshots and demo

No screenshots or demo video are currently included. Contributions with
screenshots or a short recording from the running desktop application are
welcome.

## Limitations

- Interactive drawing requires a working webcam and sufficient lighting.
- Tracking or gesture classification can be affected by camera angle,
  occlusion, background, or individual hand movement.
- TrOCR is optional and its first model load requires internet access.
- Handwriting recognition is model-dependent; cursive and ambiguous writing
  may be recognized incorrectly.
- This is a desktop OpenCV application, not a hosted web demo.

## Tests

Run the unit tests from the project root:

```powershell
python -m unittest discover -s tests -v
```

The GitHub Actions workflow runs the unit tests across Python 3.10–3.13.

## Future work

- Add representative screenshots and a short demo recording.
- Explore additional backgrounds, camera options, and handwriting calibration.
- Improve platform-specific packaging and installation guidance.

## License

No license has been selected or included yet. Until one is added, the project
is not explicitly licensed for reuse or redistribution.
