"""Evaluate retrieval quality (Recall@K, MRR, NDCG@K) across search modes."""

import argparse
import json
import math
import random
from pathlib import Path

from src.config import settings
from src.ml.search import MemeSearchEngine
from src.storage.db import MemeDatabase


def recall_at_k(ranked_ids: list[int], relevant_ids: set[int], k: int) -> float:
    return 1.0 if any(mid in relevant_ids for mid in ranked_ids[:k]) else 0.0


def reciprocal_rank(ranked_ids: list[int], relevant_ids: set[int]) -> float:
    for rank, mid in enumerate(ranked_ids, start=1):
        if mid in relevant_ids:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(ranked_ids: list[int], relevant_ids: set[int], k: int) -> float:
    dcg = 0.0
    for idx, mid in enumerate(ranked_ids[:k]):
        if mid in relevant_ids:
            dcg += 1.0 / math.log2(idx + 2)
    ideal_hits = min(len(relevant_ids), k)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(ideal_hits))
    return (dcg / idcg) if idcg > 0 else 0.0


def create_eval_template(out_path: Path, sample_size: int = 30, seed: int = 42) -> None:
    """Create a starter JSON file by sampling memes from the database for manual query labeling."""
    db = MemeDatabase(settings.db_path)
    all_memes = db.get_all_memes()
    if not all_memes:
        print("Database is empty. Index some memes first.")
        return

    rng = random.Random(seed)
    sample = rng.sample(all_memes, min(sample_size, len(all_memes)))
    items = [
        {
            "query": "",
            "relevant_ids": [m.id],
            "hint_file": m.file_path,
            "hint_ocr": m.ocr_text[:120],
        }
        for m in sample
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Template written to {out_path} ({len(items)} items). Fill in 'query' for each item!")


def run_evaluation(eval_path: Path, plot_path: Path | None = None) -> None:
    import matplotlib.pyplot as plt

    data = json.loads(eval_path.read_text(encoding="utf-8"))
    cases = [c for c in data if c.get("query", "").strip() and c.get("relevant_ids")]
    if not cases:
        print("No labeled queries found in", eval_path)
        return

    engine = MemeSearchEngine()
    modes = ["visual", "ocr_semantic", "ocr_bm25", "weighted", "rrf"]

    print(f"Evaluating {len(cases)} queries across {engine.total_memes} indexed memes...\n")
    print(f"{'Mode':<15} | {'R@1':>7} | {'R@5':>7} | {'R@10':>7} | {'MRR':>7} | {'NDCG@10':>7}")
    print("-" * 65)

    summary: dict[str, dict[str, float]] = {}
    for mode in modes:
        r1, r5, r10, mrr, ndcg10 = [], [], [], [], []
        for case in cases:
            rel = set(int(x) for x in case["relevant_ids"])
            results = engine.search_by_text(case["query"], top_k=10, mode=mode, use_threshold=False)
            ranked = [r.meme.id for r in results]
            r1.append(recall_at_k(ranked, rel, 1))
            r5.append(recall_at_k(ranked, rel, 5))
            r10.append(recall_at_k(ranked, rel, 10))
            mrr.append(reciprocal_rank(ranked, rel))
            ndcg10.append(ndcg_at_k(ranked, rel, 10))

        n = len(cases)
        metrics = {
            "R@1": sum(r1) / n,
            "R@5": sum(r5) / n,
            "R@10": sum(r10) / n,
            "MRR": sum(mrr) / n,
            "NDCG@10": sum(ndcg10) / n,
        }
        summary[mode] = metrics
        print(
            f"{mode:<15} | "
            f"{metrics['R@1']:>7.3f} | "
            f"{metrics['R@5']:>7.3f} | "
            f"{metrics['R@10']:>7.3f} | "
            f"{metrics['MRR']:>7.3f} | "
            f"{metrics['NDCG@10']:>7.3f}"
        )

    if plot_path is not None:
        metric_names = ["R@1", "R@5", "R@10", "MRR", "NDCG@10"]
        x = list(range(len(metric_names)))
        width = 0.15
        fig, ax = plt.subplots(figsize=(10, 5.5), dpi=150)
        for idx, mode in enumerate(modes):
            offsets = [xi + (idx - 2) * width for xi in x]
            vals = [summary[mode][m] for m in metric_names]
            ax.bar(offsets, vals, width=width, label=mode)
        ax.set_xticks(x)
        ax.set_xticklabels(metric_names)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("Score")
        ax.set_title(f"Comparison of Retrieval Modes (N={engine.total_memes} memes, {len(cases)} queries)")
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.legend()
        fig.tight_layout()
        plot_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(plot_path)
        print(f"\nSaved metrics comparison chart to {plot_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate hybrid meme search metrics.")
    parser.add_argument("--eval-file", type=Path, default=settings.eval_dir / "queries.json")
    parser.add_argument("--create-template", action="store_true", help="Sample memes into eval template")
    parser.add_argument("--sample-size", type=int, default=30)
    parser.add_argument("--plot", type=Path, default=settings.eval_dir / "metrics_comparison.png")
    args = parser.parse_args()

    if args.create_template:
        create_eval_template(args.eval_file, sample_size=args.sample_size)
    else:
        run_evaluation(args.eval_file, plot_path=args.plot)


if __name__ == "__main__":
    main()
