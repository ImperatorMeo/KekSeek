from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Application configuration loaded from environment variables or .env."""

    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Paths
    data_dir: Path = BASE_DIR / "data"
    raw_dir: Path = BASE_DIR / "data" / "raw"
    processed_dir: Path = BASE_DIR / "data" / "processed"
    index_dir: Path = BASE_DIR / "data" / "index"
    eval_dir: Path = BASE_DIR / "data" / "eval"
    db_path: Path = BASE_DIR / "data" / "processed" / "memes.db"

    # Models
    siglip_model_id: str = "google/siglip2-base-patch16-224"
    ocr_embed_model_id: str = "intfloat/multilingual-e5-small"
    device: str = "cpu"
    ocr_languages: list[str] = ["ru", "en"]
    max_text_length: int = 64

    # SigLIP 2 native calibration defaults (overridden from loaded model)
    siglip_logit_scale: float = 112.669
    siglip_logit_bias: float = -16.772

    # Hybrid Search, k-NN & Relevance Thresholds
    knn_candidates: int = 250
    top_k_results: int = 60
    max_results: int = 60
    min_visual_prob: float = 0.15
    min_ocr_sim: float = 0.855
    min_ocr_zscore: float = 2.6
    min_final_score: float = 0.12
    min_relative_ratio: float = 0.25
    min_similar_sim: float = 0.76

    weight_visual: float = 0.35
    weight_ocr_semantic: float = 0.40
    weight_ocr_bm25: float = 0.25
    fusion_method: str = "weighted"  # "weighted" or "rrf"
    rrf_k: int = 60

    # Telegram Bot
    bot_token: str = ""
    admin_ids: str = ""

    def ensure_dirs(self) -> None:
        """Create required data directories if they do not exist."""
        for path in (
            self.data_dir,
            self.raw_dir,
            self.processed_dir,
            self.index_dir,
            self.eval_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)

    def parsed_admin_ids(self) -> set[int]:
        """Parse comma-separated Telegram admin user IDs."""
        if not self.admin_ids.strip():
            return set()
        return {int(x.strip()) for x in self.admin_ids.split(",") if x.strip().isdigit()}


settings = Settings()
