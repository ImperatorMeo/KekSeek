from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.neighbors import NearestNeighbors

from src.ml.ocr import _is_noise_box, tokenize_for_bm25
from src.storage.db import MemeDatabase, MemeRecord


@dataclass
class IndexData:
    """In-memory k-NN and BM25 structures synchronized with MemeDatabase."""

    meme_ids: np.ndarray  # shape (N,), int64
    id_to_pos: dict[int, int]
    image_embeddings: np.ndarray  # shape (N, D_img), float32, L2-normalized
    ocr_embeddings: np.ndarray  # shape (N, D_ocr), float32, L2-normalized or zero
    visual_knn: Optional[NearestNeighbors]
    ocr_knn: Optional[NearestNeighbors]
    ocr_knn_positions: np.ndarray  # maps ocr_knn row -> position in 0..N-1
    bm25: Optional[BM25Okapi]
    bm25_corpus: list[list[str]]
    ocr_texts_lower: list[str]


class HybridMemeIndex:
    """Manages persistent embeddings and scikit-learn k-NN + BM25 indices."""

    def __init__(self, index_dir: Path, db: MemeDatabase, embedding_dim: int = 768) -> None:
        self.index_dir = Path(index_dir)
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.db = db
        self.embedding_dim = embedding_dim

        self.ids_path = self.index_dir / "meme_ids.npy"
        self.img_emb_path = self.index_dir / "image_embeddings.npy"
        self.ocr_emb_path = self.index_dir / "ocr_embeddings.npy"

        self.data: Optional[IndexData] = None

    def exists(self) -> bool:
        return (
            self.ids_path.exists()
            and self.img_emb_path.exists()
            and self.ocr_emb_path.exists()
        )

    def build_and_save(
        self,
        meme_ids: list[int],
        image_embeddings: np.ndarray,
        ocr_embeddings: np.ndarray,
    ) -> IndexData:
        """Persist embeddings to disk and build k-NN + BM25 indices in memory."""
        ids_arr = np.asarray(meme_ids, dtype=np.int64)
        img_arr = np.asarray(image_embeddings, dtype=np.float32)
        ocr_arr = np.asarray(ocr_embeddings, dtype=np.float32)

        np.save(self.ids_path, ids_arr)
        np.save(self.img_emb_path, img_arr)
        np.save(self.ocr_emb_path, ocr_arr)

        self.data = self._fit_structures(ids_arr, img_arr, ocr_arr)
        return self.data

    def load(self) -> IndexData:
        """Load persisted embeddings and fit k-NN + BM25 indices."""
        if not self.exists():
            empty_ids = np.empty((0,), dtype=np.int64)
            empty_img = np.empty((0, self.embedding_dim), dtype=np.float32)
            empty_ocr = np.empty((0, 384), dtype=np.float32)
            self.data = self._fit_structures(empty_ids, empty_img, empty_ocr)
            return self.data

        ids_arr = np.load(self.ids_path)
        img_arr = np.load(self.img_emb_path)
        ocr_arr = np.load(self.ocr_emb_path)
        self.data = self._fit_structures(ids_arr, img_arr, ocr_arr)
        return self.data

    def add_single(
        self,
        meme_id: int,
        image_embedding: np.ndarray,
        ocr_embedding: np.ndarray,
    ) -> None:
        """Append one new meme embedding and update k-NN/BM25 indices."""
        if self.data is None:
            self.load()
        assert self.data is not None

        img_vec = np.asarray(image_embedding, dtype=np.float32).reshape(1, -1)
        ocr_vec = np.asarray(ocr_embedding, dtype=np.float32).reshape(1, -1)

        if len(self.data.meme_ids) == 0:
            ids_arr = np.asarray([meme_id], dtype=np.int64)
            img_arr = img_vec
            ocr_arr = ocr_vec
        else:
            ids_arr = np.concatenate([self.data.meme_ids, np.asarray([meme_id], dtype=np.int64)])
            img_arr = np.vstack([self.data.image_embeddings, img_vec])
            ocr_arr = np.vstack([self.data.ocr_embeddings, ocr_vec])

        self.build_and_save(ids_arr.tolist(), img_arr, ocr_arr)

    def _fit_structures(
        self,
        ids_arr: np.ndarray,
        img_arr: np.ndarray,
        ocr_arr: np.ndarray,
    ) -> IndexData:
        id_to_pos = {int(mid): pos for pos, mid in enumerate(ids_arr)}

        visual_knn: Optional[NearestNeighbors] = None
        if len(ids_arr) > 0:
            visual_knn = NearestNeighbors(metric="cosine", algorithm="brute")
            visual_knn.fit(img_arr)

        # Fit BM25 over OCR text fetched from SQLite in matching meme_ids order
        memes_map: dict[int, MemeRecord] = self.db.get_memes_by_ids(ids_arr.tolist())
        corpus: list[list[str]] = []
        texts_lower: list[str] = []
        valid_ocr_mask = np.zeros(len(ids_arr), dtype=bool)
        has_any_tokens = False
        for i, mid in enumerate(ids_arr.tolist()):
            rec = memes_map.get(int(mid))
            raw_clean = (rec.ocr_clean if rec else "").lower()
            is_junk = _is_noise_box(raw_clean, 0.05)
            texts_lower.append("" if is_junk else raw_clean)
            tokens = [] if is_junk else tokenize_for_bm25(raw_clean)
            if tokens:
                has_any_tokens = True
                valid_ocr_mask[i] = True
            corpus.append(tokens)

        # Fit OCR k-NN only on non-zero AND non-junk OCR rows
        ocr_norms = np.linalg.norm(ocr_arr, axis=1) if len(ids_arr) > 0 else np.empty((0,))
        ocr_positions = np.where((ocr_norms > 1e-6) & valid_ocr_mask)[0]
        ocr_knn: Optional[NearestNeighbors] = None
        if len(ocr_positions) > 0:
            ocr_knn = NearestNeighbors(metric="cosine", algorithm="brute")
            ocr_knn.fit(ocr_arr[ocr_positions])

        bm25 = BM25Okapi(corpus) if (len(corpus) > 0 and has_any_tokens) else None

        return IndexData(
            meme_ids=ids_arr,
            id_to_pos=id_to_pos,
            image_embeddings=img_arr,
            ocr_embeddings=ocr_arr,
            visual_knn=visual_knn,
            ocr_knn=ocr_knn,
            ocr_knn_positions=ocr_positions,
            bm25=bm25,
            bm25_corpus=corpus,
            ocr_texts_lower=texts_lower,
        )
