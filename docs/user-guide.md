# User guide

Start the application with `python main.py` from the repository root. Keep the
hand visible in the webcam, with enough light and the palm facing the camera.

## Gestures

| Action | Gesture |
| --- | --- |
| Draw | Raise the index finger and move it; thumb position is ignored. |
| Erase | Raise index and middle fingers; fold ring and little fingers. |
| Select a toolbar control | Pinch thumb and index, move their midpoint over a control, then release. |
| Clear | Hold an open palm for 1.2 seconds; a cooldown prevents repeated clears. |

## Keyboard

| Key | Action |
| --- | --- |
| **U** or **Z** | Undo |
| **Y** | Redo |
| **C** | Clear (undoable) |
| **S** | Save a transparent PNG in `exports/` |
| **R** | Recognize handwriting (optional TrOCR) |
| **V** | Switch between camera and board views |
| **H** | Toggle hand-landmark overlay |
| **Esc** | Quit |

The top toolbar also provides seven colors, three brush sizes, Undo, Redo,
Clear, and Save. In board view, strokes are shown on a charcoal background and
the camera appears in a corner preview.

For legible recognition, use the Small brush and write large, separated
English letters or numbers. Handwriting recognition is model-dependent and
may misread cursive or ambiguous characters.
