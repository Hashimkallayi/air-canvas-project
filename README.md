# Air Canvas

Air Canvas is a real-time drawing application controlled by hand gestures in front of a webcam. It uses OpenCV for video and display, MediaPipe Hand Landmarker for 21-point tracking, and NumPy for a persistent drawing layer. The camera image is mirrored to make movement feel natural.

## Real-world applications

- Touch-free whiteboards for classrooms, presentations, and brainstorming.
- Interactive kiosks and installations where shared touch surfaces are impractical.
- Prototyping gesture-based user interfaces and computer-vision demonstrations.
- Accessible creative interaction experiments.

## Technologies

- Python 3.10–3.13
- OpenCV (`opencv-contrib-python`) for webcam capture, compositing, and display.
- MediaPipe Tasks Hand Landmarker for real-time hand landmarks.
- NumPy for adaptive landmark smoothing and the persistent canvas.
- PyTorch and Transformers for local handwritten text recognition with TrOCR.

The MediaPipe model is included at `assets/hand_landmarker.task`. TrOCR weights are downloaded from Hugging Face the first time you request text recognition; your canvas image is processed locally and is not uploaded.

## Project architecture

```text
air_canvas/
├── main.py                    # Webcam loop and module integration
├── config.py                  # Resolution, colors, thresholds, brush settings
├── requirements.txt
├── README.md
├── .gitignore
├── modules/
│   ├── __init__.py
│   ├── hand_tracker.py        # MediaPipe detection and adaptive smoothing
│   ├── gesture_detector.py    # Finger states and gesture recognition
│   ├── drawing_canvas.py      # Persistent strokes and transparent overlay
│   ├── color_selector.py      # Toolbar layout and hit-testing
│   ├── handwriting_recognizer.py # Local handwritten line recognition
│   └── ui_manager.py          # OpenCV toolbar, status, and feedback
├── assets/
    └── hand_landmarker.task   # MediaPipe model
└── tests/
    └── test_core.py           # Gesture, toolbar, and canvas tests
```

## Installation (Windows PowerShell)

Install Python 3.10–3.13 and make sure `python` is available in PowerShell. From the project folder:

```powershell
cd C:\path\to\air_canvas
python --version
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell blocks activation, allow activation for the current terminal only, then activate the environment:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

## Run

Connect a webcam, activate the virtual environment, then run:

```powershell
python main.py
```

The app opens the default webcam and preserves the camera's aspect ratio to avoid distorting hand shapes. Press **Esc** in the Air Canvas window to quit. Camera index, resolution, colors, and tracking thresholds can be adjusted in `config.py`.

### Handwriting and text recognition

- Write with the **Small** brush for clearer letters; the app adapts landmark smoothing to reduce hand jitter without adding as much lag during faster movement.
- Press **R** to recognize the canvas. Text is read line-by-line and shown in the bottom status area.
- The first recognition request downloads the TrOCR model (internet required once). Inference then runs locally on the CPU or available CUDA GPU.
- For best results, write large, separated English letters and numbers on distinct lines. TrOCR is trained primarily on handwritten English lines; recognition of personal cursive, unusual styles, and ambiguous letters is not guaranteed. The original drawing remains on the canvas.

## Gesture controls

| Action | Gesture |
| --- | --- |
| Draw | Raise only the index finger and move it. |
| Erase | Raise the index and middle fingers; fold the ring and little fingers. |
| Select a color or brush size | Pinch thumb and index together, hold briefly, and point the index fingertip at a toolbar item. |
| Clear the canvas | Hold an open palm (all five fingers extended) for about one second. A cooldown prevents repeated clears. |
| Pause drawing | Fold the index finger or move the hand out of view. |

The top toolbar offers Red, Green, Blue, Yellow, White, Purple, and Orange, plus Small, Medium, and Large brush sizes. The eraser uses a larger fixed size. Selected color and brush size are outlined/highlighted. The bottom status area shows hand tracking, current mode, and approximate FPS.

## Troubleshooting

- **Could not open webcam:** Check the camera connection and OS camera permissions, close other camera apps, and try another camera by changing `CAMERA_INDEX` in `config.py`.
- **No hand detected:** Use adequate, even lighting; keep the whole hand in view; avoid a busy background; and make sure the included model asset exists.
- **Unresponsive gestures:** Face the palm toward the camera. Keep the index raised for drawing; the toolbar selection requires a pinch held briefly with the index tip over the item.
- **Text recognition cannot load:** Press **R** while connected to the internet on first use, and confirm the PyTorch/Transformers dependencies installed successfully. Recognition errors are also printed in the terminal.
- **Incorrect recognized letters:** Use the Small brush, write larger and more slowly, and leave clear gaps between text lines. The recognizer works on handwritten line images and may confuse similar characters.
- **Slow or choppy video:** Lower `FRAME_WIDTH` and `FRAME_HEIGHT` in `config.py`, close other camera-intensive applications, or use a faster computer.
- **Dependency installation fails:** Confirm the selected interpreter is Python 3.10–3.13 and that the project virtual environment is active, then rerun `python -m pip install -r requirements.txt`.
- **Window will not close:** Focus the Air Canvas window and press **Esc**.

## Tests

Run the gesture, toolbar, drawing, adaptive-filter, resize, and OCR line-segmentation tests from the project directory:

```powershell
python -m unittest discover -s tests -v
```

## Future improvements

- Support multiple cameras, hands, and configurable gesture mappings.
- Add undo/redo, save/export, and background selection.
- Offer a GUI toolkit front end while retaining the current tracking and canvas modules.
- Add user calibration for varied camera positions and handwriting styles.
