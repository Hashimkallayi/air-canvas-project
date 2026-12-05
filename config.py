"""Application settings for Air Canvas."""

from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent
ASSETS_DIR = ROOT_DIR / "assets"
MODEL_PATH = ASSETS_DIR / "hand_landmarker.task"
OCR_MODEL_ID = "microsoft/trocr-small-handwritten"

CAMERA_INDEX = 0
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720
MAX_HANDS = 1
DETECTION_CONFIDENCE = 0.6
PRESENCE_CONFIDENCE = 0.6
TRACKING_CONFIDENCE = 0.55

TOOLBAR_HEIGHT = 100
STATUS_HEIGHT = 76
COLORS = {
    "Red": (45, 55, 235),
    "Green": (65, 185, 70),
    "Blue": (220, 115, 45),
    "Yellow": (35, 220, 245),
    "White": (245, 245, 245),
    "Purple": (190, 75, 175),
    "Orange": (30, 145, 245),
}
COLOR_SWATCH_SIZE = (52, 48)
COLOR_SWATCH_GAP = 12
# Keep the controls inside the visible area when a 4:3 camera is letterboxed.
COLOR_SWATCH_START = (178, 19)
BRUSH_SIZES = {"Small": 5, "Medium": 11, "Large": 19}
ERASER_SIZE = 38
DEFAULT_COLOR = "Blue"
DEFAULT_BRUSH_SIZE = "Small"

CLEAR_HOLD_SECONDS = 0.9
CLEAR_COOLDOWN_SECONDS = 2.0
SELECTION_HOLD_SECONDS = 0.18
SELECTION_PINCH_PALM_RATIO = 0.28
SELECTION_NOTIFICATION_SECONDS = 1.2
FILTER_MIN_CUTOFF = 1.4
FILTER_BETA = 0.02
FILTER_DERIVATIVE_CUTOFF = 1.0
