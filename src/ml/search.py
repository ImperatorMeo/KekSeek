import difflib
import random
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

import numpy as np
from PIL import Image

from src.config import BASE_DIR, settings
from src.ml.encoder import SiglipEncoder, TextEmbedder
from src.ml.index import HybridMemeIndex
from src.ml.ocr import MemeOCR, clean_ocr_text, tokenize_for_bm25
from src.storage.db import MemeDatabase, MemeRecord, compute_file_hash


@dataclass
class SearchResult:
    """Single ranked meme returned by the search engine."""

    meme: MemeRecord
    score: float
    visual_score: float = 0.0
    visual_prob: float = 0.0
    ocr_semantic_score: float = 0.0
    ocr_bm25_score: float = 0.0


class MemeSearchEngine:
    """High-level service combining SigLIP 2, multilingual-e5, RapidOCR, BM25, and k-NN."""

    def __init__(
        self,
        db: Optional[MemeDatabase] = None,
        encoder: Optional[SiglipEncoder] = None,
        text_embedder: Optional[TextEmbedder] = None,
        ocr: Optional[MemeOCR] = None,
        index: Optional[HybridMemeIndex] = None,
    ) -> None:
        settings.ensure_dirs()
        self.db = db or MemeDatabase(settings.db_path)
        self.encoder = encoder or SiglipEncoder(
            model_id=settings.siglip_model_id,
            device=settings.device,
            max_text_length=settings.max_text_length,
            default_logit_scale=settings.siglip_logit_scale,
            default_logit_bias=settings.siglip_logit_bias,
        )
        self.text_embedder = text_embedder or TextEmbedder(
            model_id=settings.ocr_embed_model_id,
            device=settings.device,
        )
        self.ocr = ocr or MemeOCR(
            languages=settings.ocr_languages,
            use_gpu=settings.device.startswith("cuda"),
        )
        self.index = index or HybridMemeIndex(settings.index_dir, self.db)
        self.index.load()
        self._write_lock = threading.RLock()

    @property
    def total_memes(self) -> int:
        if self.index.data is None:
            return 0
        return int(len(self.index.data.meme_ids))

    @property
    def uses_dedicated_text_embedder(self) -> bool:
        data = self.index.data
        if data is None or data.ocr_embeddings.size == 0:
            return True
        return data.ocr_embeddings.shape[1] == self.text_embedder.embedding_dim

    def index_new_meme(
        self,
        file_path: Path,
        source: str = "telegram",
        telegram_file_id: Optional[str] = None,
    ) -> tuple[int, bool, str]:
        """Extract SigLIP + RapidOCR + E5 features for one new meme and add to DB + index."""
        with self._write_lock:
            file_hash = compute_file_hash(file_path)
            existing_id = self.db.exists_by_hash(file_hash)
            if existing_id is not None:
                rec = self.db.get_meme_by_id(existing_id)
                return existing_id, True, (rec.ocr_text if rec else "")

            ocr_text = self.ocr.extract_text(file_path)
            ocr_clean = clean_ocr_text(ocr_text)
            img_vec = self.encoder.encode_single_image(file_path)

            data = self.index.data
            target_ocr_dim = (
                data.ocr_embeddings.shape[1]
                if (data is not None and data.ocr_embeddings.ndim == 2 and len(data.meme_ids) > 0)
                else self.text_embedder.embedding_dim
            )
            if not ocr_clean:
                ocr_vec = np.zeros((target_ocr_dim,), dtype=np.float32)
            elif target_ocr_dim == self.text_embedder.embedding_dim:
                ocr_vec = self.text_embedder.encode_passages([ocr_clean], batch_size=1)[0]
            else:
                ocr_vec = self.encoder.encode_single_text(ocr_clean)

            try:
                stored_path = file_path.resolve().relative_to(BASE_DIR.resolve()).as_posix()
            except ValueError:
                stored_path = str(file_path)

            meme_id = self.db.add_meme(
                file_path=stored_path,
                source=source,
                ocr_text=ocr_text,
                ocr_clean=ocr_clean,
                file_hash=file_hash,
                telegram_file_id=telegram_file_id,
            )
            self.index.add_single(meme_id, img_vec, ocr_vec)
            return meme_id, False, ocr_text

    def search_by_text(
        self,
        query: str,
        top_k: Optional[int] = None,
        mode: Optional[str] = None,
        candidate_k: Optional[int] = None,
        use_threshold: bool = True,
    ) -> list[SearchResult]:
        """Search memes using calibrated SigLIP 2 probabilities, E5 OCR k-NN, and BM25.

        When `use_threshold=True`, only memes clearing at least one modality's relevance gate
        are returned (up to `top_k` or `settings.max_results`), avoiding padded junk results.
        """
        data = self.index.data
        if data is None or len(data.meme_ids) == 0:
            return []

        query = query.strip()
        if not query:
            return []

        fusion_mode = mode or settings.fusion_method
        limit = top_k if top_k is not None else settings.max_results
        n_items = len(data.meme_ids)
        k_cand = min(max(candidate_k or settings.knn_candidates, limit), n_items)

        # 1. Visual k-NN + SigLIP 2 calibrated probability
        query_vis_vec = self.encoder.encode_single_text(query).reshape(1, -1)
        vis_raw_scores: dict[int, float] = {}
        vis_probs: dict[int, float] = {}
        vis_ranks: list[int] = []
        if data.visual_knn is not None:
            dists, idxs = data.visual_knn.kneighbors(query_vis_vec, n_neighbors=k_cand)
            sims = np.clip(1.0 - dists[0], 0.0, 1.0)
            probs = self.encoder.compute_visual_probs(sims)
            for sim, prob, pos in zip(sims, probs, idxs[0]):
                mid = int(data.meme_ids[pos])
                vis_raw_scores[mid] = float(sim)
                vis_probs[mid] = float(prob)
                vis_ranks.append(mid)

        # 2. OCR semantic k-NN (enabled when E5 embeddings match, avoiding uncalibrated SigLIP text noise)
        ocr_sem_scores: dict[int, float] = {}
        ocr_sem_passed: set[int] = set()
        ocr_sem_ranks: list[int] = []
        if (
            data.ocr_knn is not None
            and len(data.ocr_knn_positions) > 0
            and self.uses_dedicated_text_embedder
        ):
            q_ocr_vec = self.text_embedder.encode_query(query).reshape(1, -1)
            # Compute baseline mean/std across OCR embeddings for Z-score gating
            ocr_matrix = data.ocr_embeddings[data.ocr_knn_positions]
            all_ocr_sims = ocr_matrix @ q_ocr_vec[0]
            ocr_mean = float(all_ocr_sims.mean())
            ocr_std = max(float(all_ocr_sims.std()), 1e-4)

            use_z_gate = len(data.ocr_knn_positions) >= 20
            k_ocr = min(k_cand, len(data.ocr_knn_positions))
            dists, idxs = data.ocr_knn.kneighbors(q_ocr_vec, n_neighbors=k_ocr)
            for dist, ocr_idx in zip(dists[0], idxs[0]):
                pos = int(data.ocr_knn_positions[ocr_idx])
                mid = int(data.meme_ids[pos])
                sim = float(max(0.0, 1.0 - dist))
                z_ocr = (sim - ocr_mean) / ocr_std
                ocr_sem_scores[mid] = sim
                ocr_sem_ranks.append(mid)
                if sim >= settings.min_ocr_sim and (not use_z_gate or z_ocr >= settings.min_ocr_zscore):
                    ocr_sem_passed.add(mid)

        # 3. OCR lexical BM25 + substring fallback strictly inside glued tokens (>= 12 chars)
        bm25_scores: dict[int, float] = {}
        bm25_ranks: list[int] = []
        query_tokens = tokenize_for_bm25(query)
        if query_tokens:
            raw_bm25 = (
                data.bm25.get_scores(query_tokens).astype(np.float32)
                if data.bm25 is not None
                else np.zeros(n_items, dtype=np.float32)
            )
            long_terms = [t for t in query_tokens if len(t) >= 5]
            if long_terms:
                for pos, doc_tokens in enumerate(data.bm25_corpus):
                    if raw_bm25[pos] == 0.0 and doc_tokens:
                        glued_tokens = [dt for dt in doc_tokens if len(dt) >= 12]
                        if glued_tokens:
                            hits = sum(
                                1 for term in long_terms if any(term in gt for gt in glued_tokens)
                            )
                            if hits > 0:
                                raw_bm25[pos] = 2.0 * hits

            top_bm25_pos = np.argsort(raw_bm25)[::-1][:k_cand]
            for pos in top_bm25_pos:
                score = float(raw_bm25[pos])
                if score > 0.0:
                    mid = int(data.meme_ids[pos])
                    bm25_scores[mid] = score
                    bm25_ranks.append(mid)

        # 4. Combine & optionally gate by calibrated relevance thresholds
        candidate_ids = set(vis_raw_scores) | set(ocr_sem_scores) | set(bm25_scores)
        if use_threshold:
            if fusion_mode == "visual":
                candidate_ids = {m for m in vis_probs if vis_probs[m] >= settings.min_visual_prob}
            elif fusion_mode == "ocr_semantic":
                candidate_ids = set(ocr_sem_passed)
            elif fusion_mode == "ocr_bm25":
                candidate_ids = set(bm25_scores)
            else:
                candidate_ids = {
                    m
                    for m in candidate_ids
                    if (vis_probs.get(m, 0.0) >= settings.min_visual_prob)
                    or (m in ocr_sem_passed)
                    or (bm25_scores.get(m, 0.0) > 0.0)
                }

        if not candidate_ids:
            return []

        final_scores: dict[int, float] = {}
        if fusion_mode == "visual":
            final_scores = {m: vis_probs.get(m, 0.0) for m in candidate_ids}
        elif fusion_mode == "ocr_semantic":
            final_scores = {m: ocr_sem_scores.get(m, 0.0) for m in candidate_ids}
        elif fusion_mode == "ocr_bm25":
            final_scores = {m: bm25_scores.get(m, 0.0) for m in candidate_ids}
        elif fusion_mode == "rrf":
            rrf_k = settings.rrf_k
            for rank, mid in enumerate(vis_ranks, start=1):
                if mid in candidate_ids:
                    final_scores[mid] = final_scores.get(mid, 0.0) + settings.weight_visual / (rrf_k + rank)
            for rank, mid in enumerate(ocr_sem_ranks, start=1):
                if mid in candidate_ids:
                    final_scores[mid] = final_scores.get(mid, 0.0) + settings.weight_ocr_semantic / (rrf_k + rank)
            for rank, mid in enumerate(bm25_ranks, start=1):
                if mid in candidate_ids:
                    final_scores[mid] = final_scores.get(mid, 0.0) + settings.weight_ocr_bm25 / (rrf_k + rank)
        else:
            # Calibrated weighted fusion (no artificial min-max stretching of unrelated items)
            for mid in candidate_ids:
                p_vis = vis_probs.get(mid, 0.0)
                ocr_raw = ocr_sem_scores.get(mid, 0.0)
                ocr_active = (mid in ocr_sem_passed) or (not use_threshold and ocr_raw >= 0.80)
                ocr_cal = float(np.clip((ocr_raw - 0.80) / 0.12, 0.0, 1.0)) if ocr_active else 0.0
                bm25_raw = bm25_scores.get(mid, 0.0)
                bm25_cal = bm25_raw / (bm25_raw + 3.0) if bm25_raw > 0.0 else 0.0

                final_scores[mid] = (
                    settings.weight_visual * p_vis
                    + settings.weight_ocr_semantic * ocr_cal
                    + settings.weight_ocr_bm25 * bm25_cal
                )

        ranked_ids = sorted(final_scores, key=lambda m: final_scores[m], reverse=True)
        if use_threshold and ranked_ids and fusion_mode == "weighted":
            top_score = final_scores[ranked_ids[0]]
            cutoff = max(settings.min_final_score, top_score * settings.min_relative_ratio)
            ranked_ids = [m for m in ranked_ids if final_scores[m] >= cutoff]

        # Keep extra pool before deduplicating visual reposts
        pool_ids = ranked_ids[: min(len(ranked_ids), limit * 3)]
        memes_map = self.db.get_memes_by_ids(pool_ids)

        results: list[SearchResult] = []
        kept_vecs: list[np.ndarray] = []
        kept_ocrs: list[str] = []

        for mid in pool_ids:
            rec = memes_map.get(mid)
            if rec is None:
                continue
            pos = data.id_to_pos.get(mid)
            if pos is not None:
                vec = data.image_embeddings[pos]
                ocr_low = rec.ocr_clean.lower()
                is_dup = False
                for kv, k_ocr in zip(kept_vecs, kept_ocrs):
                    vis_sim = float(vec @ kv)
                    if vis_sim >= 0.985:
                        is_dup = True
                        break
                    if vis_sim >= 0.96:
                        txt_ratio = (
                            1.0
                            if (not ocr_low and not k_ocr)
                            else difflib.SequenceMatcher(None, ocr_low, k_ocr).ratio()
                        )
                        if txt_ratio >= 0.75:
                            is_dup = True
                            break
                if is_dup:
                    continue
                kept_vecs.append(vec)
                kept_ocrs.append(ocr_low)

            results.append(
                SearchResult(
                    meme=rec,
                    score=final_scores[mid],
                    visual_score=vis_raw_scores.get(mid, 0.0),
                    visual_prob=vis_probs.get(mid, 0.0),
                    ocr_semantic_score=ocr_sem_scores.get(mid, 0.0),
                    ocr_bm25_score=bm25_scores.get(mid, 0.0),
                )
            )
            if len(results) >= limit:
                break
        return results

    def search_by_image(
        self,
        image: Union[Path, str, Image.Image],
        top_k: int = 30,
        exclude_meme_id: Optional[int] = None,
        use_threshold: bool = True,
    ) -> list[SearchResult]:
        """Image-to-image k-NN search using visual SigLIP embeddings."""
        data = self.index.data
        if data is None or data.visual_knn is None or len(data.meme_ids) == 0:
            return []

        vec = self.encoder.encode_single_image(image).reshape(1, -1)
        return self._similar_from_vector(vec, top_k=top_k, exclude_meme_id=exclude_meme_id, use_threshold=use_threshold)

    def search_similar_to_id(
        self,
        meme_id: int,
        top_k: int = 30,
        use_threshold: bool = True,
    ) -> list[SearchResult]:
        """Find visually similar memes to an already-indexed meme by its ID."""
        data = self.index.data
        if data is None or data.visual_knn is None or meme_id not in data.id_to_pos:
            return []

        pos = data.id_to_pos[meme_id]
        vec = data.image_embeddings[pos].reshape(1, -1)
        return self._similar_from_vector(vec, top_k=top_k, exclude_meme_id=meme_id, use_threshold=use_threshold)

    def get_random_meme(self, exclude_meme_id: Optional[int] = None) -> Optional[MemeRecord]:
        """Return a random meme record from the active index."""
        data = self.index.data
        if data is None or len(data.meme_ids) == 0:
            return None

        ids = data.meme_ids.tolist()
        if exclude_meme_id is not None and len(ids) > 1:
            candidates = [mid for mid in ids if mid != exclude_meme_id]
            chosen_id = int(random.choice(candidates))
        else:
            chosen_id = int(random.choice(ids))
        return self.db.get_meme_by_id(chosen_id)

    def _similar_from_vector(
        self,
        vec: np.ndarray,
        top_k: int,
        exclude_meme_id: Optional[int],
        use_threshold: bool,
    ) -> list[SearchResult]:
        data = self.index.data
        assert data is not None and data.visual_knn is not None

        k_query = min(top_k + (1 if exclude_meme_id is not None else 0), len(data.meme_ids))
        dists, idxs = data.visual_knn.kneighbors(vec, n_neighbors=k_query)

        ranked: list[tuple[int, float]] = []
        for dist, nbr_pos in zip(dists[0], idxs[0]):
            mid = int(data.meme_ids[nbr_pos])
            if exclude_meme_id is not None and mid == exclude_meme_id:
                continue
            sim = float(max(0.0, 1.0 - dist))
            if use_threshold and sim < settings.min_similar_sim:
                continue
            ranked.append((mid, sim))
            if len(ranked) >= top_k:
                break

        memes_map = self.db.get_memes_by_ids(mid for mid, _ in ranked)
        return [
            SearchResult(meme=memes_map[mid], score=sim, visual_score=sim)
            for mid, sim in ranked
            if mid in memes_map
        ]
