"""Application settings for Air Canvas."""

from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[3]
ASSETS_DIR = ROOT_DIR / "assets"
MODEL_PATH = ASSETS_DIR / "models" / "hand_landmarker.task"
OCR_MODEL_ID = "microsoft/trocr-small-handwritten"

CAMERA_INDEX = 0
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720
MAX_HANDS = 1
DETECTION_CONFIDENCE = 0.6
PRESENCE_CONFIDENCE = 0.6
TRACKING_CONFIDENCE = 0.55

TOOLBAR_HEIGHT = 88
STATUS_HEIGHT = 44
UI_SCALE = FRAME_HEIGHT / 720
COLORS = {
    "Red": (45, 55, 235),
    "Green": (65, 185, 70),
    "Blue": (220, 115, 45),
    "Yellow": (35, 220, 245),
    "White": (245, 245, 245),
    "Purple": (190, 75, 175),
    "Orange": (30, 145, 245),
}
BRUSH_SIZES = {"Small": 5, "Medium": 11, "Large": 19}
ERASER_SIZE = 38
DEFAULT_COLOR = "Blue"
DEFAULT_BRUSH_SIZE = "Small"

CLEAR_HOLD_SECONDS = 1.2
CLEAR_COOLDOWN_SECONDS = 2.0
SELECTION_PINCH_PALM_RATIO = 0.28
FILTER_MIN_CUTOFF = 1.4
FILTER_BETA = 0.02 * 1280 / FRAME_WIDTH
FILTER_DERIVATIVE_CUTOFF = 1.0
MAX_JUMP_PX = int(FRAME_WIDTH * 0.35)
UNDO_LIMIT = 20
BOARD_COLOR = (54, 50, 46)

PANEL_COLOR = (30, 27, 25)
TEXT_COLOR = (240, 238, 234)
MUTED_COLOR = (165, 160, 154)
DIM_COLOR = (100, 96, 92)
ACCENT_COLOR = (240, 195, 120)
WARN_COLOR = (95, 125, 240)


def px(value: float, scale: float = UI_SCALE) -> int:
    """Scale a design-space measurement to the current frame height."""
    return max(1, int(round(value * scale)))
