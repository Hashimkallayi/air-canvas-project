"""Hand finger-state and Air Canvas gesture recognition."""

import time
from dataclasses import dataclass
from typing import Optional

import numpy as np

from config import (
    CLEAR_COOLDOWN_SECONDS,
    CLEAR_HOLD_SECONDS,
    SELECTION_HOLD_SECONDS,
    SELECTION_PINCH_PALM_RATIO,
)
from modules.hand_tracker import TrackedHand


@dataclass
class GestureState:
    fingers: tuple[bool, bool, bool, bool, bool]
    drawing: bool
    erasing: bool
    pinching: bool
    selecting: bool
    open_palm: bool
    clear_requested: bool
    mode: str


class GestureDetector:
    """Recognize drawing, erasing, palette selection, and canvas clearing."""

    def __init__(self) -> None:
        self._open_palm_since: Optional[float] = None
        self._last_clear_at = float("-inf")
        self._pinch_since: Optional[float] = None
        self._selection_latched = False

    @staticmethod
    def finger_states(hand: TrackedHand) -> tuple[bool, bool, bool, bool, bool]:
        points = np.asarray(hand.landmarks, dtype=np.float32)
        palm_width = max(float(np.linalg.norm(points[5] - points[17])), 1.0)
        thumb_extended = float(np.linalg.norm(points[4] - points[5])) > palm_width * 0.55
        other_fingers = tuple(
            np.linalg.norm(points[tip] - points[mcp])
            > np.linalg.norm(points[pip] - points[mcp]) * 1.15
            for tip, pip, mcp in (
                (8, 6, 5), (12, 10, 9), (16, 14, 13), (20, 18, 17)
            )
        )
        return (thumb_extended, *other_fingers)

    def update(self, hand: TrackedHand, now: Optional[float] = None) -> GestureState:
        now = time.monotonic() if now is None else now
        fingers = self.finger_states(hand)
        thumb, index, middle, ring, pinky = fingers
        open_palm = all(fingers)

        if open_palm:
            if self._open_palm_since is None:
                self._open_palm_since = now
        else:
            self._open_palm_since = None

        clear_requested = (
            self._open_palm_since is not None
            and now - self._open_palm_since >= CLEAR_HOLD_SECONDS
            and now - self._last_clear_at >= CLEAR_COOLDOWN_SECONDS
        )
        if clear_requested:
            self._last_clear_at = now
            self._open_palm_since = None

        pinch_distance = float(np.linalg.norm(
            np.asarray(hand.index_tip, dtype=np.float32)
            - np.asarray(hand.thumb_tip, dtype=np.float32)
        ))
        palm_width = max(
            float(np.linalg.norm(
                np.asarray(hand.landmarks[5], dtype=np.float32)
                - np.asarray(hand.landmarks[17], dtype=np.float32)
            )),
            1.0,
        )
        pinching = pinch_distance <= palm_width * SELECTION_PINCH_PALM_RATIO
        if pinching:
            if self._pinch_since is None:
                self._pinch_since = now
        else:
            self._pinch_since = None
            self._selection_latched = False
        selecting = (
            pinching
            and self._pinch_since is not None
            and now - self._pinch_since >= SELECTION_HOLD_SECONDS
            and not self._selection_latched
        )
        if selecting:
            self._selection_latched = True

        drawing = index and not thumb and not middle and not ring and not pinky
        erasing = index and middle and not ring and not pinky

        if clear_requested or open_palm:
            mode = "Open palm - hold to clear"
        elif selecting or pinching:
            mode = "Pinch - select toolbar item"
        elif erasing:
            mode = "Eraser"
        elif drawing:
            mode = "Drawing"
        else:
            mode = "Idle"

        return GestureState(
            fingers, drawing, erasing, pinching, selecting, open_palm, clear_requested, mode
        )
