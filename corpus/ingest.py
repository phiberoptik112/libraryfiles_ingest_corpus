"""
CorpusIngester -- Orchestrates the PDF ingestion pipeline.

Pipeline:
    PDF -> extract (pdfplumber/pytesseract) -> chunk -> embed -> store

Features:
- Incremental ingestion (skip unchanged files)
- Progress tracking with rich
- Error collection for reporting
- Checkpointing for long runs
"""

import hashlib
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TaskProgressColumn,
    TextColumn,
    TimeElapsedColumn,
)

from corpus.chunker import Chunk, chunk_pages
from corpus.db import CorpusDB
from corpus.extractor import ExtractedPage, PDFExtractor

logger = logging.getLogger(__name__)


def _check_chunk_size_recommendation(
    pages: list[ExtractedPage],
    chunk_size: int,
    source_file: str,
) -> None:
    """Warn if chunk size may be too small for table-heavy documents.

    NRC performance tables and similar structured data benefit from larger
    chunks so that sections a), b), and c) of the same table stay together
    for cross-section comparative questions.
    """
    if not pages:
        return

    table_pages = sum(1 for p in pages if p.content_type == "table")
    ratio = table_pages / len(pages) if pages else 0

    if ratio > 0.5 and chunk_size < 400:
        logger.warning(
            f"WARNING: {ratio:.0%} of pages in {source_file} are table-type. "
            f"Recommend chunk_size >= 400 to avoid splitting related table sections. "
            f"Current setting: {chunk_size}"
        )


@dataclass
class IngestStats:
    """Statistics from an ingestion run."""

    files_processed: int = 0
    files_skipped: int = 0
    chunks_created: int = 0
    pages_extracted: int = 0
    ocr_pages: int = 0
    errors: list[tuple[str, str]] = field(default_factory=list)

    def __str__(self) -> str:
        error_summary = f", {len(self.errors)} errors" if self.errors else ""
        return (
            f"Processed: {self.files_processed} files, "
            f"Skipped: {self.files_skipped}, "
            f"Chunks: {self.chunks_created}, "
            f"Pages: {self.pages_extracted} ({self.ocr_pages} OCR)"
            f"{error_summary}"
        )


class CorpusIngester:
    """
    Orchestrates PDF ingestion into the corpus.

    Usage
    -----
    ingester = CorpusIngester(db, embedder, model_version="nomic-embed-text")
    stats = ingester.ingest_directory(Path("./pdfs/standards/"), doc_type="standard")
    print(stats)
    """

    def __init__(
        self,
        db: CorpusDB,
        embedder,  # OllamaEmbedder from engineering_hub
        model_version: str = "nomic-embed-text",
        chunk_size: int = 600,
        chunk_overlap: int = 80,
        min_chunk_size: int = 50,
    ) -> None:
        self.db = db
        self.embedder = embedder
        self.model_version = model_version
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.min_chunk_size = min_chunk_size
        self.extractor = PDFExtractor()

    @classmethod
    def from_config(cls, config_path: Path, db: CorpusDB) -> "CorpusIngester":
        """Create ingester from config file."""
        import yaml

        with open(config_path) as f:
            config = yaml.safe_load(f) or {}

        # Load embedder
        try:
            from engineering_hub.memory.embedder import OllamaEmbedder

            ollama_config = config.get("ollama", {})
            embedder = OllamaEmbedder(
                model=ollama_config.get("model", "nomic-embed-text"),
                host=ollama_config.get("host", "http://localhost:11434"),
            )
            model_version = ollama_config.get("model", "nomic-embed-text")
        except ImportError:
            raise ImportError(
                "engineering_hub required for ingestion. "
                "Install with: pip install -e ../engineeringhub_controlinterface"
            )

        # Load chunking config
        chunk_config = config.get("chunking", {})

        return cls(
            db=db,
            embedder=embedder,
            model_version=model_version,
            chunk_size=chunk_config.get("chunk_size", 600),
            chunk_overlap=chunk_config.get("chunk_overlap", 80),
            min_chunk_size=chunk_config.get("min_chunk_size", 50),
        )

    def ingest_directory(
        self,
        pdf_dir: Path,
        doc_type: str = "unknown",
        incremental: bool = False,
        progress: bool = True,
        verbose: bool = False,
    ) -> IngestStats:
        """
        Ingest all PDFs in a directory (recursively).

        Args:
            pdf_dir: Directory containing PDFs
            doc_type: Category for all files (standard, building_code, etc.)
            incremental: If True, skip files whose hash hasn't changed
            progress: Show progress bar with per-file, per-page, and per-chunk tasks
            verbose: Print a status line after each page is extracted

        Returns:
            IngestStats with counts and errors
        """
        pdf_dir = Path(pdf_dir)
        if not pdf_dir.exists():
            raise FileNotFoundError(f"Directory not found: {pdf_dir}")

        pdf_files = list(pdf_dir.rglob("*.pdf")) + list(pdf_dir.rglob("*.PDF"))
        logger.info(f"Found {len(pdf_files)} PDF files in {pdf_dir}")

        stats = IngestStats()

        if progress:
            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                BarColumn(),
                MofNCompleteColumn(),
                TaskProgressColumn(),
                TimeElapsedColumn(),
            ) as progress_bar:
                file_task = progress_bar.add_task(
                    f"[bold]Files[/bold]  [dim]{doc_type}[/dim]",
                    total=len(pdf_files),
                )
                page_task = progress_bar.add_task(
                    "Pages", total=1, completed=0, visible=False
                )
                embed_task = progress_bar.add_task(
                    "Embedding", total=1, completed=0, visible=False
                )

                for pdf_path in pdf_files:
                    self._ingest_single_file(
                        pdf_path,
                        doc_type,
                        incremental,
                        stats,
                        progress_bar=progress_bar,
                        file_task=file_task,
                        page_task=page_task,
                        embed_task=embed_task,
                        verbose=verbose,
                    )
                    progress_bar.update(file_task, advance=1)

                # Hide sub-tasks when done so only final file count shows
                progress_bar.update(page_task, visible=False)
                progress_bar.update(embed_task, visible=False)
        else:
            for pdf_path in pdf_files:
                self._ingest_single_file(
                    pdf_path, doc_type, incremental, stats, verbose=verbose
                )

        return stats

    def _ingest_single_file(
        self,
        pdf_path: Path,
        doc_type: str,
        incremental: bool,
        stats: IngestStats,
        progress_bar: Optional[Progress] = None,
        file_task=None,
        page_task=None,
        embed_task=None,
        verbose: bool = False,
    ) -> None:
        """Ingest a single PDF file."""
        source_file = pdf_path.name

        def _print(msg: str) -> None:
            if progress_bar is not None:
                progress_bar.console.print(msg)
            else:
                print(msg)

        try:
            t_start = time.perf_counter()

            # Announce which file is starting
            if file_task is not None:
                progress_bar.update(
                    file_task,
                    description=f"[bold]Files[/bold]  [dim]{source_file}[/dim]",
                )

            file_hash = self._compute_file_hash(pdf_path)

            if incremental:
                existing_hash = self.db.get_file_hash(source_file)
                if existing_hash == file_hash:
                    logger.debug(f"Skipping unchanged file: {source_file}")
                    stats.files_skipped += 1
                    return

            self.db.delete_file(source_file)

            # --- Extraction phase ---
            if page_task is not None:
                progress_bar.update(
                    page_task,
                    description=f"[cyan]Pages[/cyan]    [dim]{source_file}[/dim]",
                    total=1,
                    completed=0,
                    visible=True,
                )

            def _on_page(page: ExtractedPage, total_pages: int) -> None:
                if page_task is not None:
                    if page.page_num == 1:
                        progress_bar.update(page_task, total=total_pages, completed=0)
                    progress_bar.update(page_task, completed=page.page_num)
                if verbose:
                    if page.content_type == "table":
                        detail = f"{len(page.tables)} table(s)"
                    else:
                        detail = (
                            f"{len(page.text):,} chars"
                            + (
                                f"  {len(page.headings)} heading(s)"
                                if page.headings
                                else ""
                            )
                        )
                    mode_tag = "[yellow]ocr[/yellow]" if page.is_ocr else "[green]native[/green]"
                    _print(
                        f"  [dim]p.{page.page_num:<3}[/dim]  "
                        f"[bold]{page.content_type:<5}[/bold]  "
                        f"{detail:<28}  {mode_tag}  [dim]{source_file}[/dim]"
                    )

            pages = self.extractor.extract(pdf_path, on_page=_on_page)

            if page_task is not None:
                progress_bar.update(page_task, visible=False)

            extraction_mode = self.extractor.get_extraction_mode(pages)
            stats.pages_extracted += len(pages)
            stats.ocr_pages += sum(1 for p in pages if p.is_ocr)

            _check_chunk_size_recommendation(pages, self.chunk_size, source_file)

            all_text = " ".join(p.text for p in pages)
            content_hash = hashlib.sha256(all_text[:10000].encode()).hexdigest()[:32]

            for existing_file in self.db.list_files():
                if existing_file["content_hash"] == content_hash:
                    logger.warning(
                        f"Content duplicate detected: {source_file} "
                        f"matches {existing_file['source_file']}"
                    )

            # --- Chunk phase ---
            chunks = chunk_pages(
                pages=pages,
                source_file=source_file,
                doc_type=doc_type,
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap,
                min_chunk_size=self.min_chunk_size,
            )

            # --- Embedding phase ---
            if embed_task is not None:
                progress_bar.update(
                    embed_task,
                    description=f"[magenta]Embedding[/magenta] [dim]{source_file}[/dim]",
                    total=len(chunks),
                    completed=0,
                    visible=True,
                )

            chunks_stored = 0
            for chunk in chunks:
                try:
                    if self.embedder is not None:
                        embedding = self.embedder.embed(chunk.content)
                    else:
                        embedding = None
                except RuntimeError as e:
                    logger.warning(f"Embedding failed for chunk: {e}")
                    embedding = None

                self.db.insert_chunk(
                    content=chunk.content,
                    embedding=embedding,
                    source_file=chunk.source_file,
                    page_num=chunk.page_num,
                    section=chunk.section,
                    doc_type=chunk.doc_type,
                    chunk_index=chunk.chunk_index,
                    word_count=chunk.word_count,
                    model_version=self.model_version if embedding else None,
                    content_type=chunk.content_type,
                )
                chunks_stored += 1
                if embed_task is not None:
                    progress_bar.update(embed_task, completed=chunks_stored)

            if embed_task is not None:
                progress_bar.update(embed_task, visible=False)

            self.db.insert_file_record(
                source_file=source_file,
                file_hash=file_hash,
                content_hash=content_hash,
                chunk_count=chunks_stored,
                page_count=len(pages),
                extraction_mode=extraction_mode,
            )

            stats.files_processed += 1
            stats.chunks_created += chunks_stored

            elapsed = time.perf_counter() - t_start
            mode_display = (
                "[yellow]ocr[/yellow]"
                if extraction_mode == "ocr"
                else "[green]native[/green]"
                if extraction_mode == "native"
                else "[cyan]mixed[/cyan]"
            )
            _print(
                f"  [bold green]✓[/bold green] [bold]{source_file}[/bold]  "
                f"{len(pages)} pages  {mode_display}  "
                f"{chunks_stored} chunks  "
                f"[dim]{elapsed:.1f}s[/dim]"
            )

            logger.info(
                f"Ingested {source_file}: {len(pages)} pages, "
                f"{chunks_stored} chunks ({extraction_mode})"
            )

        except Exception as e:
            if page_task is not None:
                progress_bar.update(page_task, visible=False)
            if embed_task is not None:
                progress_bar.update(embed_task, visible=False)
            logger.error(f"Failed to ingest {source_file}: {e}")
            stats.errors.append((source_file, str(e)))

    def ingest_file(
        self,
        pdf_path: Path,
        doc_type: str = "unknown",
    ) -> int:
        """
        Ingest a single PDF file.

        Returns the number of chunks created.
        """
        stats = IngestStats()
        self._ingest_single_file(pdf_path, doc_type, incremental=False, stats=stats)

        if stats.errors:
            raise RuntimeError(f"Ingestion failed: {stats.errors[0][1]}")

        return stats.chunks_created

    def _compute_file_hash(self, file_path: Path) -> str:
        """Compute SHA256 hash of file contents."""
        sha256 = hashlib.sha256()
        with open(file_path, "rb") as f:
            for block in iter(lambda: f.read(65536), b""):
                sha256.update(block)
        return sha256.hexdigest()

    def reindex(
        self,
        model: Optional[str] = None,
        batch_size: int = 100,
        progress: bool = True,
    ) -> int:
        """
        Re-embed all chunks with a new (or current) model.

        Args:
            model: New model to use, or None to use current
            batch_size: Number of chunks to process at a time
            progress: Show progress bar

        Returns:
            Number of chunks re-embedded
        """
        if model and self.embedder is not None:
            # Update embedder model
            self.embedder.model = model
            self.model_version = model

        # Get total count of chunks that need reindexing
        stats = self.db.get_stats()
        total = stats.get("total_chunks", 0)

        if total == 0:
            logger.info("No chunks to reindex")
            return 0

        reindexed = 0
        offset = 0

        if progress:
            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                BarColumn(),
                MofNCompleteColumn(),
                TaskProgressColumn(),
                TimeElapsedColumn(),
            ) as progress_bar:
                task = progress_bar.add_task("Reindexing...", total=total)

                while offset < total:
                    # Get batch of chunks
                    rows = self.db._conn.execute(
                        "SELECT id, content FROM chunks LIMIT ? OFFSET ?",
                        (batch_size, offset),
                    ).fetchall()

                    if not rows:
                        break

                    for row in rows:
                        try:
                            if self.embedder is not None:
                                embedding = self.embedder.embed(row["content"])
                                self.db.update_chunk_embedding(
                                    row["id"], embedding, self.model_version
                                )
                                reindexed += 1
                        except Exception as e:
                            logger.warning(f"Failed to reindex chunk {row['id']}: {e}")

                        progress_bar.update(task, advance=1)

                    offset += batch_size
        else:
            while offset < total:
                rows = self.db._conn.execute(
                    "SELECT id, content FROM chunks LIMIT ? OFFSET ?",
                    (batch_size, offset),
                ).fetchall()

                if not rows:
                    break

                for row in rows:
                    try:
                        if self.embedder is not None:
                            embedding = self.embedder.embed(row["content"])
                            self.db.update_chunk_embedding(
                                row["id"], embedding, self.model_version
                            )
                            reindexed += 1
                    except Exception as e:
                        logger.warning(f"Failed to reindex chunk {row['id']}: {e}")

                offset += batch_size

        logger.info(f"Reindexed {reindexed} chunks with model {self.model_version}")
        return reindexed

    def verify(self) -> dict:
        """
        Verify corpus integrity.

        Returns dict with:
            - missing_embeddings: count of chunks without embeddings
            - model_versions: dict of model -> count
            - orphaned_files: files in DB but not matching any chunks
        """
        stats = self.db.get_stats()

        # Check for orphaned file records
        file_records = self.db.list_files()
        orphaned = []
        for record in file_records:
            rows = self.db._conn.execute(
                "SELECT COUNT(*) FROM chunks WHERE source_file = ?",
                (record["source_file"],),
            ).fetchone()
            if rows[0] != record["chunk_count"]:
                orphaned.append(
                    {
                        "source_file": record["source_file"],
                        "expected": record["chunk_count"],
                        "actual": rows[0],
                    }
                )

        return {
            "missing_embeddings": stats.get("without_embedding", 0),
            "model_versions": stats.get("by_model", {}),
            "orphaned_files": orphaned,
            "total_chunks": stats.get("total_chunks", 0),
            "total_files": stats.get("total_files", 0),
        }
