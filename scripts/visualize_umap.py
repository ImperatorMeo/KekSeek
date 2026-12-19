"""Generate a 2D UMAP projection of SigLIP meme embeddings for the presentation."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import umap

from src.config import settings
from src.ml.index import HybridMemeIndex
from src.storage.db import MemeDatabase


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot 2D UMAP of meme image embeddings.")
    parser.add_argument("--out", type=Path, default=settings.eval_dir / "umap_clusters.png")
    parser.add_argument("--limit", type=int, default=2000)
    args = parser.parse_args()

    db = MemeDatabase(settings.db_path)
    index = HybridMemeIndex(settings.index_dir, db)
    data = index.load()

    if len(data.meme_ids) < 10:
        print("Need at least 10 indexed memes for UMAP visualization.")
        return

    n = min(args.limit, len(data.meme_ids))
    # Stratified/random sample across the full index so all sources appear
    import numpy as np
    rng = np.random.default_rng(42)
    sample_idx = np.sort(rng.choice(len(data.meme_ids), size=n, replace=False))
    vecs = data.image_embeddings[sample_idx]
    sample_ids = data.meme_ids[sample_idx].tolist()
    memes = db.get_memes_by_ids(sample_ids)
    sources = [memes[int(mid)].source if int(mid) in memes else "unknown" for mid in sample_ids]

    reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, metric="cosine", random_state=42)
    coords = reducer.fit_transform(vecs)

    unique_sources = sorted(set(sources))
    plt.figure(figsize=(10, 7), dpi=150)
    for src in unique_sources:
        mask = [s == src for s in sources]
        plt.scatter(coords[mask, 0], coords[mask, 1], s=14, alpha=0.7, label=src)

    plt.title(f"2D UMAP Projection of SigLIP Meme Embeddings (N={n})")
    plt.xlabel("UMAP-1")
    plt.ylabel("UMAP-2")
    plt.legend()
    plt.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(args.out)
    print(f"Saved UMAP plot to {args.out}")


if __name__ == "__main__":
    main()
