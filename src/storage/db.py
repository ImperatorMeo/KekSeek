import hashlib
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional


@dataclass
class MemeRecord:
    """Represents a single meme stored in the local catalog."""

    id: int
    file_path: str
    source: str
    ocr_text: str
    ocr_clean: str
    telegram_file_id: Optional[str] = None
    file_hash: Optional[str] = None

    def resolved_path(self, base_dir: Path) -> Path:
        """Resolve stored path whether relative to project root or absolute."""
        p = Path(self.file_path)
        return p if p.is_absolute() else (base_dir / p)


def compute_file_hash(file_path: Path) -> str:
    """Compute SHA-256 hash of a file to prevent duplicate entries."""
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class MemeDatabase:
    """SQLite persistence layer for meme metadata and OCR text."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS memes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    file_path TEXT UNIQUE NOT NULL,
                    source TEXT NOT NULL DEFAULT 'unknown',
                    ocr_text TEXT NOT NULL DEFAULT '',
                    ocr_clean TEXT NOT NULL DEFAULT '',
                    telegram_file_id TEXT,
                    file_hash TEXT UNIQUE,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_memes_hash ON memes(file_hash)"
            )
            conn.commit()

    def exists_by_hash(self, file_hash: str) -> Optional[int]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT id FROM memes WHERE file_hash = ?", (file_hash,)
            ).fetchone()
            return int(row["id"]) if row else None

    def add_meme(
        self,
        file_path: str,
        source: str,
        ocr_text: str = "",
        ocr_clean: str = "",
        file_hash: Optional[str] = None,
        telegram_file_id: Optional[str] = None,
    ) -> int:
        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO memes (file_path, source, ocr_text, ocr_clean, telegram_file_id, file_hash)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (file_path, source, ocr_text, ocr_clean, telegram_file_id, file_hash),
            )
            conn.commit()
            return int(cursor.lastrowid)

    def get_all_memes(self) -> list[MemeRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, file_path, source, ocr_text, ocr_clean, telegram_file_id, file_hash
                FROM memes
                ORDER BY id ASC
                """
            ).fetchall()
            return [MemeRecord(**dict(row)) for row in rows]

    def get_meme_by_id(self, meme_id: int) -> Optional[MemeRecord]:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT id, file_path, source, ocr_text, ocr_clean, telegram_file_id, file_hash
                FROM memes
                WHERE id = ?
                """,
                (meme_id,),
            ).fetchone()
            return MemeRecord(**dict(row)) if row else None

    def get_memes_by_ids(self, meme_ids: Iterable[int]) -> dict[int, MemeRecord]:
        ids = list(meme_ids)
        if not ids:
            return {}
        placeholders = ",".join("?" for _ in ids)
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT id, file_path, source, ocr_text, ocr_clean, telegram_file_id, file_hash
                FROM memes
                WHERE id IN ({placeholders})
                """,
                ids,
            ).fetchall()
            return {int(row["id"]): MemeRecord(**dict(row)) for row in rows}

    def update_telegram_file_id(self, meme_id: int, file_id: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE memes SET telegram_file_id = ? WHERE id = ?",
                (file_id, meme_id),
            )
            conn.commit()

    def count_memes(self) -> int:
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM memes").fetchone()
            return int(row["cnt"])
