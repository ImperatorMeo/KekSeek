"""Unit tests for k-NN hybrid index, RapidOCR noise filtering, and threshold gating."""

from pathlib import Path

import numpy as np
from PIL import Image

from src.ml.index import HybridMemeIndex
from src.ml.ocr import _is_noise_box, clean_ocr_text, tokenize_for_bm25
from src.ml.search import MemeSearchEngine
from src.storage.db import MemeDatabase


class DummyEncoder:
    """Deterministic SigLIP-like encoder with calibrated probabilities for offline tests."""

    def compute_visual_probs(self, cosine_sims: np.ndarray) -> np.ndarray:
        logits = np.asarray(cosine_sims, dtype=np.float32) * 112.669 - 16.772
        logits = np.clip(logits, -40.0, 40.0)
        return 1.0 / (1.0 + np.exp(-logits))

    def encode_single_image(self, image) -> np.ndarray:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)

    def encode_single_text(self, text: str) -> np.ndarray:
        t = text.lower()
        if "тони" in t or "tony" in t:
            return np.array([0.25, 0.0, 0.0, 0.0], dtype=np.float32)
        if "cat" in t or "кот" in t:
            return np.array([0.0, 0.0, 0.25, 0.0], dtype=np.float32)
        if "monday" in t or "coffee" in t:
            return np.array([0.0, 0.0, 0.0, 0.25], dtype=np.float32)
        return np.array([0.0, 0.05, 0.0, 0.0], dtype=np.float32)


class DummyTextEmbedder:
    """Deterministic E5-like text embedder (4-d for tests)."""

    @property
    def embedding_dim(self) -> int:
        return 4

    def encode_passages(self, texts, batch_size: int = 32) -> np.ndarray:
        return np.zeros((len(list(texts)), 4), dtype=np.float32)

    def encode_query(self, query: str) -> np.ndarray:
        t = query.lower()
        if "тони" in t or "вирус" in t:
            return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        if "monday" in t or "coffee" in t:
            return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
        return np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)


class DummyOCR:
    def extract_text(self, image) -> str:
        return "тест OCR"


def test_clean_tokenize_and_noise_filter():
    assert clean_ocr_text("  Ёжик   в тумане \n") == "Ежик в тумане"
    assert tokenize_for_bm25("Тот самый Тони 1 я!") == ["тот", "самый", "тони"]
    assert _is_noise_box("180", 0.04) is True
    assert _is_noise_box("4,3 тыс.", 0.04) is True
    assert _is_noise_box("~~ ~vv ~~~~", 0.08) is True
    assert _is_noise_box("JM", 0.04) is True
    assert _is_noise_box("что смотришь?", 0.15) is False


def test_hybrid_search_thresholds_and_similar(tmp_path: Path):
    db = MemeDatabase(tmp_path / "memes.db")
    img1 = tmp_path / "tony.jpg"
    img2 = tmp_path / "cat.jpg"
    img3 = tmp_path / "coffee.jpg"
    img4 = tmp_path / "cat2.jpg"
    for p, col in [(img1, "red"), (img2, "blue"), (img3, "green"), (img4, "yellow")]:
        Image.new("RGB", (32, 32), color=col).save(p)

    id1 = db.add_meme(
        str(img1),
        source="test",
        ocr_text="ТОТ САМЫЙ ОПАСНЫЙВИРУС В МИРЕ",
        ocr_clean="ТОТ САМЫЙ ОПАСНЫЙВИРУС В МИРЕ",
        file_hash="hash1",
    )
    id2 = db.add_meme(str(img2), source="test", ocr_text="", ocr_clean="", file_hash="hash2")
    id3 = db.add_meme(
        str(img3),
        source="test",
        ocr_text="monday morning coffee mood",
        ocr_clean="monday morning coffee mood",
        file_hash="hash3",
    )
    id4 = db.add_meme(str(img4), source="test", ocr_text="", ocr_clean="", file_hash="hash4")

    index = HybridMemeIndex(tmp_path / "index", db, embedding_dim=4)
    # Visual unit vectors
    img_vecs = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],  # tony
            [0.0, 0.0, 1.0, 0.0],  # cat 1
            [0.0, 0.0, 0.0, 1.0],  # coffee
            [0.0, 0.0, 1.0, 0.0],  # cat 2 (visually identical to cat 1)
        ],
        dtype=np.float32,
    )
    ocr_vecs = np.array(
        [
            [0.95, 0.31, 0.0, 0.0],  # tony / virus OCR
            [0.0, 0.0, 0.0, 0.0],    # cat 1 has no OCR
            [0.0, 0.0, 0.1, 0.99],   # coffee EN OCR
            [0.0, 0.0, 0.0, 0.0],    # cat 2 has no OCR
        ],
        dtype=np.float32,
    )
    index.build_and_save([id1, id2, id3, id4], img_vecs, ocr_vecs)

    engine = MemeSearchEngine(
        db=db,
        encoder=DummyEncoder(),
        text_embedder=DummyTextEmbedder(),
        ocr=DummyOCR(),
        index=index,
    )

    # Dynamic count: id2 and id4 are visually identical (cos=1.0, both empty OCR),
    # so search-time deduplication keeps 1 representative instead of returning duplicates!
    res_cats = engine.search_by_text("кот", mode="weighted")
    assert len(res_cats) == 1
    assert res_cats[0].meme.id in {id2, id4}

    # Glued Impact word fallback ('вирус' inside 'опасныйвирус') + E5 semantic match
    res_virus = engine.search_by_text("вирус", mode="weighted")
    assert len(res_virus) == 1
    assert res_virus[0].meme.id == id1
    assert res_virus[0].ocr_bm25_score > 0

    # Unrelated query -> threshold filters everything out (0 results!)
    res_none = engine.search_by_text("несуществующая кракозябра", mode="weighted")
    assert res_none == []

    # Image-to-image similar threshold filters out non-similar templates
    sim_cats = engine.search_similar_to_id(id2)
    assert [r.meme.id for r in sim_cats] == [id4]

    # Random meme selection excludes previous ID when >1 items exist
    rand_meme = engine.get_random_meme(exclude_meme_id=id1)
    assert rand_meme is not None and rand_meme.id != id1
