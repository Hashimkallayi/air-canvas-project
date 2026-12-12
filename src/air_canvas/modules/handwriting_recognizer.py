"""Local, line-by-line handwriting recognition using Microsoft's TrOCR model."""

import re

import numpy as np

from air_canvas.config.settings import OCR_MODEL_ID


def extract_text_lines(canvas: np.ndarray) -> list[np.ndarray]:
    """Convert colored canvas strokes into padded, white-background text lines."""
    ink = np.any(canvas != 0, axis=2)
    rows = np.flatnonzero(np.any(ink, axis=1))
    if rows.size == 0:
        return []

    max_blank_rows = max(18, int(canvas.shape[0] * 0.025))
    bands: list[tuple[int, int]] = []
    start = previous = int(rows[0])
    for row_value in rows[1:]:
        row = int(row_value)
        if row - previous > max_blank_rows:
            bands.append((start, previous + 1))
            start = row
        previous = row
    bands.append((start, previous + 1))

    padding = max(12, canvas.shape[1] // 100)
    lines = []
    for top, bottom in bands:
        band = ink[top:bottom]
        columns = np.flatnonzero(np.any(band, axis=0))
        if columns.size == 0:
            continue
        left = max(0, int(columns[0]) - padding)
        right = min(canvas.shape[1], int(columns[-1]) + padding + 1)
        y1 = max(0, top - padding)
        y2 = min(canvas.shape[0], bottom + padding)
        line_ink = ink[y1:y2, left:right]
        image = np.full((line_ink.shape[0], line_ink.shape[1], 3), 255, dtype=np.uint8)
        image[line_ink] = 0
        lines.append(image)
    return lines


class HandwritingRecognizer:
    """Load TrOCR on demand and recognize English letters and digits locally."""

    def __init__(self) -> None:
        self._torch = None
        self._processor = None
        self._model = None
        self._device = "cpu"

    def _load_model(self) -> None:
        if self._model is not None:
            return
        try:
            import torch
            from transformers import TrOCRProcessor, VisionEncoderDecoderModel
        except ImportError as error:
            raise RuntimeError(
                "Text recognition packages are missing. Install the project "
                "requirements with: python -m pip install -r requirements.txt"
            ) from error

        self._torch = torch
        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        print(
            f"Loading {OCR_MODEL_ID} on {self._device}; the first load may download model files."
        )
        self._processor = TrOCRProcessor.from_pretrained(OCR_MODEL_ID, use_fast=False)
        self._model = VisionEncoderDecoderModel.from_pretrained(OCR_MODEL_ID)
        self._model.to(self._device)
        self._model.eval()

    def recognize(self, canvas: np.ndarray) -> str:
        """Return recognized text in top-to-bottom line order."""
        lines = extract_text_lines(canvas)
        if not lines:
            return ""
        self._load_model()

        recognized = []
        for line in lines:
            pixel_values = self._processor(
                images=line, return_tensors="pt"
            ).pixel_values.to(self._device)
            with self._torch.inference_mode():
                generated = self._model.generate(
                    pixel_values, max_new_tokens=96, num_beams=3
                )
            text = self._processor.batch_decode(
                generated, skip_special_tokens=True
            )[0]
            text = re.sub(r"[^A-Za-z0-9 ]", "", text)
            text = re.sub(r"\s+", " ", text).strip()
            if text:
                recognized.append(text)
        return "\n".join(recognized)
