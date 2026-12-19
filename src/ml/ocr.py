import re
from pathlib import Path
from typing import Optional, Union

import numpy as np
from PIL import Image


_WORD_RE = re.compile(r"[a-zа-яё0-9]+", re.IGNORECASE)
_ALNUM_RE = re.compile(r"[a-zа-яё0-9]", re.IGNORECASE)
_MULTI_SPACE_RE = re.compile(r"\s+")
_UI_COUNTER_RE = re.compile(
    r"^(?:\d+(?:[.,:/]\d+)*\s*(?:тыс\.?|млн|k|m)?|[oq]?\d+\s*[gq]?\d*)$",
    re.IGNORECASE,
)


def clean_ocr_text(text: str) -> str:
    """Normalize extracted OCR text for embeddings and display."""
    if not text:
        return ""
    normalized = text.replace("ё", "е").replace("Ё", "Е")
    normalized = _MULTI_SPACE_RE.sub(" ", normalized).strip()
    return normalized


def tokenize_for_bm25(text: str) -> list[str]:
    """Tokenize Russian/English text into lowercase terms (>= 2 chars) for BM25."""
    if not text:
        return []
    cleaned = clean_ocr_text(text).lower()
    return [tok for tok in _WORD_RE.findall(cleaned) if len(tok) >= 2]


def _is_noise_box(text: str, box_height_ratio: float) -> bool:
    """Filter UI counters, stray symbols, and tiny non-meme artifacts."""
    stripped = text.strip()
    if not stripped:
        return True

    alnum_chars = _ALNUM_RE.findall(stripped)
    if not alnum_chars:
        return True

    # Reject garbage strings dominated by punctuation/waves like '~~ ~vv ~~~~'
    if len(alnum_chars) / len(stripped.replace(" ", "")) < 0.45:
        return True

    # Reject isolated social UI numbers/counters like '180', '202', '4,3 тыс.', '1/2', '21'
    if _UI_COUNTER_RE.match(stripped) and len(stripped) <= 10:
        return True

    # Reject tiny 1-2 character avatar monograms / stray artifacts
    if len(alnum_chars) <= 2 and box_height_ratio < 0.08:
        return True

    return False


class MemeOCR:
    """Bilingual (RU + EN) OCR extractor powered by RapidOCR (PP-OCRv5 Cyrillic)."""

    def __init__(
        self,
        languages: Optional[list[str]] = None,
        use_gpu: bool = False,
        min_confidence: float = 0.78,
    ) -> None:
        self.languages = languages or ["ru", "en"]
        self.use_gpu = use_gpu
        self.min_confidence = min_confidence
        self._engine = None

    @property
    def engine(self):
        if self._engine is None:
            from rapidocr import LangRec, ModelType, OCRVersion, RapidOCR

            self._engine = RapidOCR(
                params={
                    "Rec.ocr_version": OCRVersion.PPOCRV5,
                    "Rec.lang_type": LangRec.CYRILLIC,
                    "Rec.model_type": ModelType.MOBILE,
                }
            )
        return self._engine

    def extract_text(self, image: Union[Path, str, Image.Image]) -> str:
        """Extract meme captions in reading order while filtering UI and symbol noise."""
        if isinstance(image, (str, Path)):
            with Image.open(image) as img:
                rgb_img = img.convert("RGB")
                rgb_array = np.array(rgb_img)
        else:
            rgb_img = image.convert("RGB")
            rgb_array = np.array(rgb_img)

        img_height = max(1, rgb_array.shape[0])
        res = self.engine(rgb_array)
        if not res or not res.txts or res.boxes is None:
            return ""

        kept: list[tuple[float, float, str]] = []
        for box, text, conf in zip(res.boxes, res.txts, res.scores):
            if conf is None or float(conf) < self.min_confidence:
                continue
            ys = [float(pt[1]) for pt in box]
            xs = [float(pt[0]) for pt in box]
            box_h_ratio = (max(ys) - min(ys)) / img_height
            if _is_noise_box(text, box_h_ratio):
                continue
            kept.append((min(ys), min(xs), text.strip()))

        if not kept:
            return ""

        # Sort lines top-to-bottom, then left-to-right
        kept.sort(key=lambda item: (round(item[0] / max(10.0, img_height * 0.03)), item[1]))
        raw_text = " ".join(text for _, _, text in kept)
        return clean_ocr_text(raw_text)
