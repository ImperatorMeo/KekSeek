"""Upgrade OCR text (RapidOCR PP-OCRv5) and OCR embeddings (multilingual-e5-small) in-place.

Preserves existing SigLIP 2 visual embeddings (`image_embeddings.npy`) and tracks
per-meme progress in SQLite (`ocr_version` column) so the script can be safely
interrupted and resumed at any time.
"""

import argparse
import sqlite3
from pathlib import Path

from tqdm import tqdm

from src.config import BASE_DIR, settings
from src.ml.encoder import TextEmbedder
from src.ml.index import HybridMemeIndex
from src.ml.ocr import MemeOCR, clean_ocr_text
from src.storage.db import MemeDatabase


TARGET_OCR_VERSION = "rapidocr_ppocrv5_cyr"


def ensure_ocr_version_column(db_path: Path) -> None:
    with sqlite3.connect(db_path) as conn:
        cols = {row[1] for row in conn.execute("PRAGMA table_info(memes)").fetchall()}
        if "ocr_version" not in cols:
            conn.execute("ALTER TABLE memes ADD COLUMN ocr_version TEXT NOT NULL DEFAULT 'easyocr_v1'")
            conn.commit()


def main() -> None:
    parser = argparse.ArgumentParser(description="Upgrade OCR and E5 text embeddings without re-encoding images.")
    parser.add_argument(
        "--sources",
        type=str,
        default="",
        help="Comma-separated sources to re-OCR (e.g. 'mymemes,kaggle_ru'). Empty = all.",
    )
    parser.add_argument("--batch-commit", type=int, default=25, help="Commit SQLite every N images")
    parser.add_argument("--skip-ocr", action="store_true", help="Only rebuild E5 embeddings from current DB text")
    parser.add_argument("--device", type=str, default=settings.device, help="cpu or cuda")
    args = parser.parse_args()

    ensure_ocr_version_column(settings.db_path)
    db = MemeDatabase(settings.db_path)
    index = HybridMemeIndex(settings.index_dir, db)
    data = index.load()
    if len(data.meme_ids) == 0:
        print("Index is empty.")
        return

    target_sources = {s.strip() for s in args.sources.split(",") if s.strip()}

    if not args.skip_ocr:
        ocr = MemeOCR(languages=settings.ocr_languages, use_gpu=args.device.startswith("cuda"))
        with sqlite3.connect(settings.db_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT id, file_path, source, ocr_version FROM memes ORDER BY "
                "CASE source WHEN 'mymemes' THEN 0 WHEN 'kaggle_ru' THEN 1 ELSE 2 END, id ASC"
            ).fetchall()

            todo = [
                r
                for r in rows
                if r["ocr_version"] != TARGET_OCR_VERSION
                and (not target_sources or r["source"] in target_sources)
            ]
            print(f"Memes pending RapidOCR upgrade: {len(todo)} / {len(rows)}")

            pending_updates: list[tuple[str, str, str, int]] = []
            for row in tqdm(todo, desc="RapidOCR PP-OCRv5"):
                p = Path(row["file_path"])
                full_path = p if p.is_absolute() else (BASE_DIR / p)
                try:
                    txt = ocr.extract_text(full_path) if full_path.exists() else ""
                except Exception:
                    txt = ""
                cleaned = clean_ocr_text(txt)
                pending_updates.append((txt, cleaned, TARGET_OCR_VERSION, int(row["id"])))

                if len(pending_updates) >= args.batch_commit:
                    conn.executemany(
                        "UPDATE memes SET ocr_text = ?, ocr_clean = ?, ocr_version = ? WHERE id = ?",
                        pending_updates,
                    )
                    conn.commit()
                    pending_updates.clear()

            if pending_updates:
                conn.executemany(
                    "UPDATE memes SET ocr_text = ?, ocr_clean = ?, ocr_version = ? WHERE id = ?",
                    pending_updates,
                )
                conn.commit()

    # Rebuild E5 OCR embeddings in exact meme_ids order
    memes_map = db.get_memes_by_ids(data.meme_ids.tolist())
    ordered_texts = [
        memes_map[int(mid)].ocr_clean if int(mid) in memes_map else ""
        for mid in data.meme_ids.tolist()
    ]
    print(f"Encoding {len(ordered_texts)} OCR texts with {settings.ocr_embed_model_id}...")
    embedder = TextEmbedder(model_id=settings.ocr_embed_model_id, device=args.device)
    ocr_vecs = embedder.encode_passages(ordered_texts, batch_size=32)

    index.build_and_save(data.meme_ids.tolist(), data.image_embeddings, ocr_vecs)
    print(f"Done! Upgraded ocr_embeddings.npy -> shape {ocr_vecs.shape}")


if __name__ == "__main__":
    main()
