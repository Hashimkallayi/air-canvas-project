# Installation

## Requirements

- Windows 10/11, macOS, or Linux.
- CPython 3.10, 3.11, 3.12, or 3.13.
- A webcam for interactive use.
- Internet access on the first TrOCR recognition request.

The MediaPipe Hand Landmarker task model is included at
`assets/models/hand_landmarker.task`; no separate model download is needed for
hand tracking.

## Windows PowerShell

From the project checkout:

```powershell
cd C:\path\to\air_canvas
python --version
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e .
```

If PowerShell prevents environment activation, allow it for the current
terminal only:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

## Run and test

Run from the repository root:

```powershell
python main.py
```

Or, after the editable install:

```powershell
air-canvas
```

Run the test suite:

```powershell
python -m unittest discover -s tests -v
```

The tests cover core image, gesture, and UI behavior and do not open the webcam.
TrOCR is lazy-loaded only when text recognition is requested with **R**.
