"""MediaPipe Tasks hand landmark tracking."""

import time
from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np

from air_canvas.config.settings import (
    DETECTION_CONFIDENCE,
    FILTER_BETA,
    FILTER_DERIVATIVE_CUTOFF,
    FILTER_MIN_CUTOFF,
    MAX_HANDS,
    MODEL_PATH,
    PRESENCE_CONFIDENCE,
    TRACKING_CONFIDENCE,
)

Point = Tuple[int, int]


@dataclass
class TrackedHand:
    """A hand's smoothed landmark coordinates in frame pixels."""

    landmarks: list[Point]
    handedness: str

    @property
    def index_tip(self) -> Point:
        return self.landmarks[8]

    @property
    def thumb_tip(self) -> Point:
        return self.landmarks[4]

    @property
    def middle_tip(self) -> Point:
        return self.landmarks[12]

    @property
    def pinch_point(self) -> Point:
        return (
            (self.landmarks[4][0] + self.landmarks[8][0]) // 2,
            (self.landmarks[4][1] + self.landmarks[8][1]) // 2,
        )


class OneEuroFilter:
    """Reduce small hand jitter while adapting quickly to intentional motion."""

    def __init__(
        self,
        min_cutoff: float = FILTER_MIN_CUTOFF,
        beta: float = FILTER_BETA,
        derivative_cutoff: float = FILTER_DERIVATIVE_CUTOFF,
    ) -> None:
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.derivative_cutoff = derivative_cutoff
        self._previous_raw: Optional[np.ndarray] = None
        self._filtered: Optional[np.ndarray] = None
        self._filtered_derivative: Optional[np.ndarray] = None

    @staticmethod
    def _alpha(cutoff: np.ndarray | float, dt: float) -> np.ndarray | float:
        tau = 1.0 / (2.0 * np.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def reset(self) -> None:
        self._previous_raw = None
        self._filtered = None
        self._filtered_derivative = None

    def apply(self, values: np.ndarray, dt: float) -> np.ndarray:
        values = np.asarray(values, dtype=np.float32)
        dt = max(float(dt), 1e-3)
        if self._filtered is None:
            self._previous_raw = values.copy()
            self._filtered = values.copy()
            self._filtered_derivative = np.zeros_like(values)
            return self._filtered.copy()

        derivative = (values - self._previous_raw) / dt
        derivative_alpha = self._alpha(self.derivative_cutoff, dt)
        self._filtered_derivative += derivative_alpha * (
            derivative - self._filtered_derivative
        )
        cutoff = self.min_cutoff + self.beta * np.abs(self._filtered_derivative)
        value_alpha = self._alpha(cutoff, dt)
        self._filtered += value_alpha * (values - self._filtered)
        self._previous_raw = values.copy()
        return self._filtered.copy()


class HandTracker:
    """Detect one hand and smooth all 21 landmarks between frames."""

    def __init__(self) -> None:
        import mediapipe as mp
        from mediapipe.tasks import python
        from mediapipe.tasks.python import vision

        if not MODEL_PATH.is_file():
            raise FileNotFoundError(
                f"MediaPipe hand model not found: {MODEL_PATH}. "
                "Restore assets/models/hand_landmarker.task from the project package."
            )

        options = vision.HandLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=str(MODEL_PATH)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=MAX_HANDS,
            min_hand_detection_confidence=DETECTION_CONFIDENCE,
            min_hand_presence_confidence=PRESENCE_CONFIDENCE,
            min_tracking_confidence=TRACKING_CONFIDENCE,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self._mp = mp
        self._filter = OneEuroFilter()
        self._last_filter_timestamp_ms: Optional[int] = None
        self._last_timestamp_ms = -1
        self._last_hand: Optional[TrackedHand] = None
        self._missed_frames = 0

    def detect(self, frame_bgr: np.ndarray) -> Optional[TrackedHand]:
        """Return a smoothed hand in pixel coordinates, or None if not visible."""
        height, width = frame_bgr.shape[:2]
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = self._mp.Image(
            image_format=self._mp.ImageFormat.SRGB, data=frame_rgb
        )
        timestamp_ms = max(int(time.monotonic() * 1000), self._last_timestamp_ms + 1)
        self._last_timestamp_ms = timestamp_ms
        result = self._landmarker.detect_for_video(mp_image, timestamp_ms)

        if not result.hand_landmarks:
            self._missed_frames += 1
            if self._last_hand is not None and self._missed_frames <= 3:
                return self._last_hand
            self._filter.reset()
            self._last_filter_timestamp_ms = None
            self._last_hand = None
            return None

        self._missed_frames = 0
        raw = np.array(
            [[landmark.x * width, landmark.y * height] for landmark in result.hand_landmarks[0]],
            dtype=np.float32,
        )
        dt = (
            1.0 / 30.0
            if self._last_filter_timestamp_ms is None
            else (timestamp_ms - self._last_filter_timestamp_ms) / 1000.0
        )
        self._last_filter_timestamp_ms = timestamp_ms
        smoothed = self._filter.apply(raw, dt)

        handedness = "Unknown"
        if result.handedness and result.handedness[0]:
            handedness = result.handedness[0][0].category_name
        points = [
            (int(np.clip(point[0], 0, width - 1)), int(np.clip(point[1], 0, height - 1)))
            for point in smoothed
        ]
        self._last_hand = TrackedHand(points, handedness)
        return self._last_hand

    def close(self) -> None:
        self._landmarker.close()

    def __enter__(self) -> "HandTracker":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()
