"""
CorpusDB -- SQLite-backed vector store for PDF reference corpus.

Embeddings are stored as raw binary blobs (numpy float32 arrays).
Cosine similarity search is done in Python via numpy after loading
the embedding column. Fast enough for tens of thousands of entries.

Schema
------
chunks (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    content       TEXT NOT NULL,
    embedding     BLOB,
    source_file   TEXT NOT NULL,
    page_num      INTEGER,
    section       TEXT,
    doc_type      TEXT NOT NULL DEFAULT 'unknown',
    chunk_index   INTEGER NOT NULL DEFAULT 0,
    word_count    INTEGER,
    model_version TEXT,
    ingested_at   TEXT NOT NULL
)

ingested_files (
    source_file     TEXT PRIMARY KEY,
    file_hash       TEXT NOT NULL,
    content_hash    TEXT,
    chunk_count     INTEGER NOT NULL,
    page_count      INTEGER,
    extraction_mode TEXT,
    ingested_at     TEXT NOT NULL
)
"""

import json
import logging
import sqlite3
import struct
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS chunks (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    content       TEXT NOT NULL,
    embedding     BLOB,
    source_file   TEXT NOT NULL,
    page_num      INTEGER,
    section       TEXT,
    doc_type      TEXT NOT NULL DEFAULT 'unknown',
    chunk_index   INTEGER NOT NULL DEFAULT 0,
    word_count    INTEGER,
    model_version TEXT,
    content_type  TEXT DEFAULT 'prose',
    ingested_at   TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS ingested_files (
    source_file     TEXT PRIMARY KEY,
    file_hash       TEXT NOT NULL,
    content_hash    TEXT,
    chunk_count     INTEGER NOT NULL,
    page_count      INTEGER,
    extraction_mode TEXT,
    ingested_at     TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_chunks_source ON chunks(source_file);
CREATE INDEX IF NOT EXISTS idx_chunks_doc_type ON chunks(doc_type);
CREATE INDEX IF NOT EXISTS idx_chunks_page ON chunks(source_file, page_num);
CREATE INDEX IF NOT EXISTS idx_chunks_model ON chunks(model_version);
CREATE INDEX IF NOT EXISTS idx_chunks_content_type ON chunks(content_type);
"""


def _vec_to_blob(vec: list[float]) -> bytes:
    """Pack a list of float32 values into a bytes blob."""
    return struct.pack(f"{len(vec)}f", *vec)


def _blob_to_vec(blob: bytes) -> np.ndarray:
    """Unpack a bytes blob into a float32 numpy array."""
    return np.frombuffer(blob, dtype=np.float32)


def _cosine_similarity(query: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """
    Compute cosine similarity between a query vector and a matrix of row vectors.
    Returns a 1-D array of similarity scores in [-1, 1].
    """
    query_norm = query / (np.linalg.norm(query) + 1e-10)
    row_norms = np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-10
    normed = matrix / row_norms
    return normed @ query_norm


class CorpusDB:
    """
    SQLite wrapper with in-Python cosine similarity search for PDF corpus.

    Usage
    -----
    db = CorpusDB(Path("./corpus.db"))
    chunk_id = db.insert_chunk(chunk, embedding=[0.1, 0.2, ...])
    results = db.search(query_embedding=[0.1, 0.2, ...], k=5, threshold=0.40)
    """

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._init_schema()
        logger.debug(f"CorpusDB opened at {db_path}")

    def _init_schema(self) -> None:
        self._conn.executescript(_SCHEMA)
        self._conn.commit()
        # Run migrations for existing databases
        self._migrate_schema()

    def _migrate_schema(self) -> None:
        """Apply schema migrations for existing databases."""
        # Check if content_type column exists
        cursor = self._conn.execute("PRAGMA table_info(chunks)")
        columns = {row[1] for row in cursor.fetchall()}

        if "content_type" not in columns:
            logger.info("Migrating schema: adding content_type column to chunks")
            self._conn.execute(
                "ALTER TABLE chunks ADD COLUMN content_type TEXT DEFAULT 'prose'"
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_chunks_content_type ON chunks(content_type)"
            )
            self._conn.commit()

    # ------------------------------------------------------------------
    # Write - Chunks
    # ------------------------------------------------------------------

    def insert_chunk(
        self,
        content: str,
        embedding: Optional[list[float]],
        source_file: str,
        page_num: Optional[int] = None,
        section: Optional[str] = None,
        doc_type: str = "unknown",
        chunk_index: int = 0,
        word_count: Optional[int] = None,
        model_version: Optional[str] = None,
        content_type: str = "prose",
    ) -> int:
        """
        Insert a chunk and return its new row ID.
        embedding may be None if Ollama was unavailable.

        Args:
            content_type: "table" or "prose" - used for scorer routing
        """
        now = datetime.now(timezone.utc).isoformat()
        blob = _vec_to_blob(embedding) if embedding else None
        cursor = self._conn.execute(
            """
            INSERT INTO chunks (
                content, embedding, source_file, page_num, section,
                doc_type, chunk_index, word_count, model_version, content_type, ingested_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                content,
                blob,
                source_file,
                page_num,
                section,
                doc_type,
                chunk_index,
                word_count,
                model_version,
                content_type,
                now,
            ),
        )
        self._conn.commit()
        return cursor.lastrowid

    def delete_chunks_for_file(self, source_file: str) -> int:
        """Delete all chunks for a source file. Returns count deleted."""
        cursor = self._conn.execute(
            "DELETE FROM chunks WHERE source_file = ?", (source_file,)
        )
        self._conn.commit()
        return cursor.rowcount

    # ------------------------------------------------------------------
    # Write - File Records
    # ------------------------------------------------------------------

    def insert_file_record(
        self,
        source_file: str,
        file_hash: str,
        chunk_count: int,
        content_hash: Optional[str] = None,
        page_count: Optional[int] = None,
        extraction_mode: Optional[str] = None,
    ) -> None:
        """Insert or replace a file record."""
        now = datetime.now(timezone.utc).isoformat()
        self._conn.execute(
            """
            INSERT OR REPLACE INTO ingested_files (
                source_file, file_hash, content_hash, chunk_count,
                page_count, extraction_mode, ingested_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                source_file,
                file_hash,
                content_hash,
                chunk_count,
                page_count,
                extraction_mode,
                now,
            ),
        )
        self._conn.commit()

    def delete_file_record(self, source_file: str) -> bool:
        """Delete a file record. Returns True if deleted."""
        cursor = self._conn.execute(
            "DELETE FROM ingested_files WHERE source_file = ?", (source_file,)
        )
        self._conn.commit()
        return cursor.rowcount > 0

    def delete_file(self, source_file: str) -> int:
        """Delete file record and all its chunks. Returns chunks deleted."""
        chunks_deleted = self.delete_chunks_for_file(source_file)
        self.delete_file_record(source_file)
        return chunks_deleted

    # ------------------------------------------------------------------
    # Read - File Records
    # ------------------------------------------------------------------

    def get_file_hash(self, source_file: str) -> Optional[str]:
        """Get the stored hash for a file, or None if not ingested."""
        row = self._conn.execute(
            "SELECT file_hash FROM ingested_files WHERE source_file = ?",
            (source_file,),
        ).fetchone()
        return row["file_hash"] if row else None

    def get_content_hash(self, source_file: str) -> Optional[str]:
        """Get the stored content hash for a file, or None if not ingested."""
        row = self._conn.execute(
            "SELECT content_hash FROM ingested_files WHERE source_file = ?",
            (source_file,),
        ).fetchone()
        return row["content_hash"] if row else None

    def list_files(self, doc_type: Optional[str] = None) -> list[dict]:
        """List all ingested files with their metadata."""
        if doc_type:
            # Join with chunks to filter by doc_type
            rows = self._conn.execute(
                """
                SELECT DISTINCT f.*
                FROM ingested_files f
                JOIN chunks c ON f.source_file = c.source_file
                WHERE c.doc_type = ?
                ORDER BY f.ingested_at DESC
                """,
                (doc_type,),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM ingested_files ORDER BY ingested_at DESC"
            ).fetchall()

        return [
            {
                "source_file": r["source_file"],
                "file_hash": r["file_hash"],
                "content_hash": r["content_hash"],
                "chunk_count": r["chunk_count"],
                "page_count": r["page_count"],
                "extraction_mode": r["extraction_mode"],
                "ingested_at": r["ingested_at"],
            }
            for r in rows
        ]

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------

    def search(
        self,
        query_embedding: list[float],
        k: int = 5,
        threshold: float = 0.40,
        doc_type: Optional[str] = None,
        source_file: Optional[str] = None,
    ) -> list[dict]:
        """
        Return up to k chunks whose embedding has cosine similarity >= threshold
        to the query_embedding, sorted by similarity descending.

        Optional filters: doc_type, source_file.

        Returns list of dicts with keys:
            id, content, source_file, page_num, section, doc_type,
            chunk_index, word_count, similarity, ingested_at
        """
        sql = "SELECT * FROM chunks WHERE embedding IS NOT NULL"
        params: list = []

        if doc_type is not None:
            sql += " AND doc_type = ?"
            params.append(doc_type)
        if source_file is not None:
            sql += " AND source_file = ?"
            params.append(source_file)

        rows = self._conn.execute(sql, params).fetchall()
        if not rows:
            return []

        query_vec = np.array(query_embedding, dtype=np.float32)
        ids, blobs = zip(*[(r["id"], r["embedding"]) for r in rows])
        matrix = np.stack([_blob_to_vec(b) for b in blobs])

        similarities = _cosine_similarity(query_vec, matrix)

        row_map = {r["id"]: r for r in rows}
        scored = [
            (ids[i], float(similarities[i]))
            for i in range(len(ids))
            if similarities[i] >= threshold
        ]
        scored.sort(key=lambda x: x[1], reverse=True)
        top = scored[:k]

        return [
            {
                "id": chunk_id,
                "content": row_map[chunk_id]["content"],
                "source_file": row_map[chunk_id]["source_file"],
                "page_num": row_map[chunk_id]["page_num"],
                "section": row_map[chunk_id]["section"],
                "doc_type": row_map[chunk_id]["doc_type"],
                "chunk_index": row_map[chunk_id]["chunk_index"],
                "word_count": row_map[chunk_id]["word_count"],
                "content_type": row_map[chunk_id].get("content_type", "prose"),
                "similarity": round(sim, 4),
                "ingested_at": row_map[chunk_id]["ingested_at"],
            }
            for chunk_id, sim in top
        ]

    # ------------------------------------------------------------------
    # Stats & Utilities
    # ------------------------------------------------------------------

    def get_stats(self) -> dict:
        """Return summary counts for the corpus database."""
        total_chunks = self._conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        with_embedding = self._conn.execute(
            "SELECT COUNT(*) FROM chunks WHERE embedding IS NOT NULL"
        ).fetchone()[0]
        total_files = self._conn.execute(
            "SELECT COUNT(*) FROM ingested_files"
        ).fetchone()[0]

        by_doc_type = {
            row["doc_type"]: row["cnt"]
            for row in self._conn.execute(
                "SELECT doc_type, COUNT(*) as cnt FROM chunks GROUP BY doc_type"
            ).fetchall()
        }

        by_model = {
            str(row["model_version"] or "none"): row["cnt"]
            for row in self._conn.execute(
                "SELECT model_version, COUNT(*) as cnt FROM chunks GROUP BY model_version"
            ).fetchall()
        }

        total_pages = self._conn.execute(
            "SELECT SUM(page_count) FROM ingested_files"
        ).fetchone()[0] or 0

        return {
            "total_chunks": total_chunks,
            "with_embedding": with_embedding,
            "without_embedding": total_chunks - with_embedding,
            "total_files": total_files,
            "total_pages": total_pages,
            "by_doc_type": by_doc_type,
            "by_model": by_model,
        }

    def get_chunks_without_embedding(self, limit: int = 100) -> list[dict]:
        """Return chunks that need embedding (for verify/reindex)."""
        rows = self._conn.execute(
            """
            SELECT id, content, source_file, page_num, section, doc_type
            FROM chunks WHERE embedding IS NULL
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
        return [dict(r) for r in rows]

    def get_chunks_by_model(
        self, model_version: Optional[str], limit: int = 100
    ) -> list[dict]:
        """Return chunks with a specific model version (for reindex)."""
        if model_version is None:
            rows = self._conn.execute(
                "SELECT id, content FROM chunks WHERE model_version IS NULL LIMIT ?",
                (limit,),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT id, content FROM chunks WHERE model_version = ? LIMIT ?",
                (model_version, limit),
            ).fetchall()
        return [dict(r) for r in rows]

    def update_chunk_embedding(
        self, chunk_id: int, embedding: list[float], model_version: str
    ) -> None:
        """Update a chunk's embedding and model version."""
        blob = _vec_to_blob(embedding)
        self._conn.execute(
            "UPDATE chunks SET embedding = ?, model_version = ? WHERE id = ?",
            (blob, model_version, chunk_id),
        )
        self._conn.commit()

    def close(self) -> None:
        """Close the database connection."""
        self._conn.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
