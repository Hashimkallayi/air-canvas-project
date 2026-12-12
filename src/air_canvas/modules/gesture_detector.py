"""Debounced hand-pose and gesture recognition."""

import time
from dataclasses import dataclass
from typing import Optional

import numpy as np

from air_canvas.config.settings import CLEAR_COOLDOWN_SECONDS, CLEAR_HOLD_SECONDS
from air_canvas.modules.hand_tracker import TrackedHand


@dataclass(frozen=True)
class GestureState:
    fingers: tuple[bool, bool, bool, bool, bool]
    drawing: bool
    erasing: bool
    pinching: bool
    pinch_released: bool
    open_palm: bool
    clear_requested: bool
    clear_progress: float
    stroke_alive: bool
    mode: str


class GestureDetector:
    """Recognize stable draw/erase poses while bridging short tracking glitches."""

    def __init__(self) -> None:
        self._finger_states = [False] * 5
        self._pinching = False
        self._open_palm_since: Optional[float] = None
        self._last_clear_at = float("-inf")
        self._palm_clear_latched = False
        self._stable_mode = "idle"
        self._candidate_mode: Optional[str] = None
        self._candidate_since: Optional[float] = None
        self._candidate_frames = 0

    @staticmethod
    def _distance(points: np.ndarray, first: int, second: int) -> float:
        return float(np.linalg.norm(points[first] - points[second]))

    def finger_states(self, hand: TrackedHand) -> tuple[bool, bool, bool, bool, bool]:
        points = np.asarray(hand.landmarks, dtype=np.float32)
        palm_width = max(self._distance(points, 5, 17), 1.0)
        thumb_ratio = self._distance(points, 4, 5) / palm_width
        if thumb_ratio > 0.55:
            self._finger_states[0] = True
        elif thumb_ratio < 0.45:
            self._finger_states[0] = False

        for index, (tip, pip, mcp) in enumerate(
            ((8, 6, 5), (12, 10, 9), (16, 14, 13), (20, 18, 17)),
            start=1,
        ):
            tip_ratio = self._distance(points, tip, mcp) / max(
                self._distance(points, pip, mcp), 1.0
            )
            if tip_ratio > 1.15:
                self._finger_states[index] = True
            elif tip_ratio < 1.05:
                self._finger_states[index] = False
        return tuple(self._finger_states)

    def _debounce_mode(self, raw_mode: str, now: float) -> None:
        if raw_mode == self._stable_mode:
            self._candidate_mode = None
            self._candidate_since = None
            self._candidate_frames = 0
            return
        if raw_mode != self._candidate_mode:
            self._candidate_mode = raw_mode
            self._candidate_since = now
            self._candidate_frames = 1
            return
        self._candidate_frames += 1
        elapsed = now - (self._candidate_since if self._candidate_since is not None else now)
        delay = 0.15 if self._stable_mode in ("draw", "erase") else 0.06
        if self._candidate_frames >= 2 and elapsed >= delay:
            self._stable_mode = raw_mode
            self._candidate_mode = None
            self._candidate_since = None
            self._candidate_frames = 0

    def update(self, hand: TrackedHand, now: Optional[float] = None) -> GestureState:
        now = time.monotonic() if now is None else now
        fingers = self.finger_states(hand)
        thumb, index, middle, ring, pinky = fingers
        open_palm = all(fingers)

        if open_palm:
            if self._open_palm_since is None and not self._palm_clear_latched:
                self._open_palm_since = now
        else:
            self._open_palm_since = None
            self._palm_clear_latched = False
        elapsed_palm = (
            now - self._open_palm_since if self._open_palm_since is not None else 0.0
        )
        clear_requested = (
            open_palm
            and self._open_palm_since is not None
            and elapsed_palm >= CLEAR_HOLD_SECONDS
            and now - self._last_clear_at >= CLEAR_COOLDOWN_SECONDS
        )
        if clear_requested:
            self._last_clear_at = now
            self._open_palm_since = None
            self._palm_clear_latched = True

        points = np.asarray(hand.landmarks, dtype=np.float32)
        palm_width = max(self._distance(points, 5, 17), 1.0)
        pinch_distance = self._distance(points, 4, 8)
        was_pinching = self._pinching
        if was_pinching:
            self._pinching = pinch_distance <= palm_width * 0.38
        else:
            self._pinching = pinch_distance <= palm_width * 0.28
        pinch_released = was_pinching and not self._pinching

        if open_palm:
            raw_mode = "open_palm"
        elif self._pinching:
            raw_mode = "pinch"
        elif index and middle and not ring and not pinky:
            raw_mode = "erase"
        elif index and not middle and not ring and not pinky:
            raw_mode = "draw"
        else:
            raw_mode = "idle"
        self._debounce_mode(raw_mode, now)

        drawing = self._stable_mode == "draw" and raw_mode == "draw"
        erasing = self._stable_mode == "erase" and raw_mode == "erase"
        if open_palm:
            mode = "Hold to clear"
        elif self._pinching or self._stable_mode == "pinch":
            mode = "Select"
        elif drawing:
            mode = "Draw"
        elif erasing:
            mode = "Erase"
        else:
            mode = "Ready"
        progress = min(1.0, elapsed_palm / CLEAR_HOLD_SECONDS) if open_palm else 0.0
        return GestureState(
            fingers=fingers,
            drawing=drawing,
            erasing=erasing,
            pinching=self._pinching,
            pinch_released=pinch_released,
            open_palm=open_palm,
            clear_requested=clear_requested,
            clear_progress=progress,
            stroke_alive=self._stable_mode in ("draw", "erase"),
            mode=mode,
        )

    def reset(self) -> None:
        """Reset hand-dependent state without resetting the clear cooldown."""
        self._finger_states = [False] * 5
        self._pinching = False
        self._open_palm_since = None
        self._palm_clear_latched = False
        self._stable_mode = "idle"
        self._candidate_mode = None
        self._candidate_since = None
        self._candidate_frames = 0
