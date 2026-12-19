"""Find and remove near-duplicate meme reposts from memes.db and k-NN indices."""

import argparse
import difflib
import shutil
import sqlite3
from pathlib import Path

import numpy as np
from tqdm import tqdm

from src.config import BASE_DIR, settings
from src.ml.index import HybridMemeIndex
from src.storage.db import MemeDatabase


SOURCE_PRIORITY = {
    "mymemes": 0,
    "telegram": 1,
    "kaggle_ru": 2,
    "lurkmoartg_memes": 3,
    "kaggle_reddit_en": 4,
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Deduplicate visually identical meme reposts.")
    parser.add_argument("--apply", action="store_true", help="Actually update memes.db and .npy files")
    parser.add_argument("--delete-files", action="store_true", help="Also delete duplicate image files from disk")
    parser.add_argument("--vis-strict", type=float, default=0.985, help="Visual cosine threshold without text check")
    parser.add_argument("--vis-pair", type=float, default=0.96, help="Visual cosine threshold with text check")
    parser.add_argument("--text-ratio", type=float, default=0.75, help="Min OCR text similarity for vis-pair")
    args = parser.parse_args()

    db = MemeDatabase(settings.db_path)
    index = HybridMemeIndex(settings.index_dir, db)
    data = index.load()
    n = len(data.meme_ids)
    if n == 0:
        print("Index is empty.")
        return

    memes = db.get_memes_by_ids(data.meme_ids.tolist())
    embs = data.image_embeddings

    # Rank each item so we keep the highest-priority / cleanest-OCR representative
    def item_rank(pos: int) -> tuple[int, int, int]:
        mid = int(data.meme_ids[pos])
        m = memes[mid]
        return (
            SOURCE_PRIORITY.get(m.source, 99),
            -len(m.ocr_clean),
            mid,
        )

    ordered_positions = sorted(range(n), key=item_rank)
    pos_to_order = {p: idx for idx, p in enumerate(ordered_positions)}

    removed = np.zeros(n, dtype=bool)
    batch = 1000
    for i0 in tqdm(range(0, n, batch), desc="Scanning near-duplicates"):
        i1 = min(n, i0 + batch)
        sims = embs[i0:i1] @ embs.T
        for local_r in range(i1 - i0):
            r = i0 + local_r
            if removed[r]:
                continue
            row = sims[local_r]
            cands = np.where(row >= args.vis_pair)[0]
            r_mid = int(data.meme_ids[r])
            t1 = memes[r_mid].ocr_clean.lower()

            for c in cands:
                if c == r or removed[c]:
                    continue
                s = float(row[c])
                c_mid = int(data.meme_ids[c])
                t2 = memes[c_mid].ocr_clean.lower()
                is_dup = s >= args.vis_strict
                if not is_dup:
                    ratio = 1.0 if (not t1 and not t2) else difflib.SequenceMatcher(None, t1, t2).ratio()
                    is_dup = ratio >= args.text_ratio
                if is_dup:
                    # Drop whichever has worse priority
                    if pos_to_order[r] < pos_to_order[c]:
                        removed[c] = True
                    else:
                        removed[r] = True
                        break

    keep_mask = ~removed
    keep_count = int(keep_mask.sum())
    drop_count = int(removed.sum())
    print(f"\nTotal memes: {n}")
    print(f"Unique memes to keep: {keep_count}")
    print(f"Duplicate reposts found: {drop_count}")

    if not args.apply:
        print("\nDry run only. Re-run with --apply to clean memes.db and index files.")
        return

    backup_dir = settings.data_dir / "backup_before_dedup"
    backup_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(settings.db_path, backup_dir / "memes.db")
    shutil.copy2(index.ids_path, backup_dir / "meme_ids.npy")
    shutil.copy2(index.img_emb_path, backup_dir / "image_embeddings.npy")
    shutil.copy2(index.ocr_emb_path, backup_dir / "ocr_embeddings.npy")
    print(f"Backup saved to {backup_dir}")

    drop_ids = [int(mid) for mid in data.meme_ids[removed].tolist()]
    with sqlite3.connect(settings.db_path) as conn:
        for start in range(0, len(drop_ids), 500):
            chunk = drop_ids[start : start + 500]
            placeholders = ",".join("?" for _ in chunk)
            conn.execute(f"DELETE FROM memes WHERE id IN ({placeholders})", chunk)
        conn.commit()

    if args.delete_files:
        for mid in drop_ids:
            m = memes.get(mid)
            if m:
                m.resolved_path(BASE_DIR).unlink(missing_ok=True)

    keep_ids = data.meme_ids[keep_mask].tolist()
    keep_img = data.image_embeddings[keep_mask]
    keep_ocr = data.ocr_embeddings[keep_mask]
    index.build_and_save(keep_ids, keep_img, keep_ocr)
    print(f"Done! Cleaned DB & index now contain {len(keep_ids)} unique memes.")


if __name__ == "__main__":
    main()
