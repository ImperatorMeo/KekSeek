"""Batch index local meme images into SQLite + k-NN + BM25."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

from src.config import BASE_DIR, settings
from src.ml.encoder import SiglipEncoder, TextEmbedder
from src.ml.index import HybridMemeIndex
from src.ml.ocr import MemeOCR, clean_ocr_text
from src.storage.db import MemeDatabase, compute_file_hash


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def iter_images(root_dir: Path) -> list[Path]:
    return sorted(
        p for p in root_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )


def to_stored_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(BASE_DIR.resolve()).as_posix()
    except ValueError:
        return str(path.resolve())


def main() -> None:
    parser = argparse.ArgumentParser(description="Build meme search index from image folder.")
    parser.add_argument("--input-dir", type=Path, required=True, help="Folder containing meme images")
    parser.add_argument("--source", type=str, default="local_collection", help="Dataset source tag")
    parser.add_argument("--limit", type=int, default=0, help="Max images to process (0 = all)")
    parser.add_argument("--batch-size", type=int, default=16, help="SigLIP encoding batch size")
    parser.add_argument("--device", type=str, default=settings.device, help="cpu or cuda")
    parser.add_argument("--skip-ocr", action="store_true", help="Skip RapidOCR (visual embeddings only)")
    args = parser.parse_args()

    settings.ensure_dirs()
    db = MemeDatabase(settings.db_path)
    encoder = SiglipEncoder(
        model_id=settings.siglip_model_id,
        device=args.device,
        max_text_length=settings.max_text_length,
    )
    text_embedder = TextEmbedder(
        model_id=settings.ocr_embed_model_id,
        device=args.device,
    )
    ocr = None if args.skip_ocr else MemeOCR(
        languages=settings.ocr_languages,
        use_gpu=args.device.startswith("cuda"),
    )

    image_paths = iter_images(args.input_dir)
    if args.limit > 0:
        image_paths = image_paths[: args.limit]

    if not image_paths:
        print(f"No images found in {args.input_dir}")
        return

    print(f"Found {len(image_paths)} images. Deduplicating & validating...")
    valid_paths: list[Path] = []
    valid_hashes: list[str] = []
    for path in tqdm(image_paths, desc="Hashing"):
        try:
            with Image.open(path) as img:
                img.verify()
            fhash = compute_file_hash(path)
            if db.exists_by_hash(fhash) is None:
                valid_paths.append(path)
                valid_hashes.append(fhash)
        except Exception:
            continue

    if not valid_paths:
        print("All images are already indexed or unreadable.")
        return

    print(f"Encoding {len(valid_paths)} new memes with {settings.siglip_model_id} on {args.device}...")
    img_vecs = encoder.encode_images(valid_paths, batch_size=args.batch_size)

    ocr_texts: list[str] = []
    if ocr is not None:
        for path in tqdm(valid_paths, desc="RapidOCR (RU+EN)"):
            try:
                ocr_texts.append(ocr.extract_text(path))
            except Exception:
                ocr_texts.append("")
    else:
        ocr_texts = [""] * len(valid_paths)

    ocr_cleans = [clean_ocr_text(t) for t in ocr_texts]
    print(f"Encoding OCR texts with {settings.ocr_embed_model_id}...")
    ocr_vecs = text_embedder.encode_passages(ocr_cleans, batch_size=max(16, args.batch_size))

    new_ids: list[int] = []
    for path, fhash, raw_ocr, clean_ocr in zip(valid_paths, valid_hashes, ocr_texts, ocr_cleans):
        mid = db.add_meme(
            file_path=to_stored_path(path),
            source=args.source,
            ocr_text=raw_ocr,
            ocr_clean=clean_ocr,
            file_hash=fhash,
        )
        new_ids.append(mid)

    index = HybridMemeIndex(settings.index_dir, db, embedding_dim=img_vecs.shape[1])
    if index.exists():
        old_data = index.load()
        all_ids = old_data.meme_ids.tolist() + new_ids
        all_img = np.vstack([old_data.image_embeddings, img_vecs]) if len(old_data.meme_ids) else img_vecs
        all_ocr = np.vstack([old_data.ocr_embeddings, ocr_vecs]) if len(old_data.meme_ids) else ocr_vecs
    else:
        all_ids = new_ids
        all_img = img_vecs
        all_ocr = ocr_vecs

    index.build_and_save(all_ids, all_img, all_ocr)
    print(f"Done! Total indexed memes: {len(all_ids)}")


if __name__ == "__main__":
    main()
