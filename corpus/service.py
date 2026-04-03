"""
CorpusService -- the public interface to the PDF reference corpus.

This is the facade that Engineering Hub and CLI tools interact with.
Hides all implementation details of CorpusDB and embedding.

Search flow:
    query -> OllamaEmbedder.embed() -> CorpusDB.search() -> list[ChunkResult]

All failures are non-fatal: if Ollama is down or the DB query fails,
a warning is logged and an empty result is returned.
"""

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import yaml

from corpus.db import CorpusDB

logger = logging.getLogger(__name__)


@dataclass
class ChunkResult:
    """A single result returned from a corpus search."""

    id: int
    content: str
    source_file: str
    page_num: Optional[int]
    section: Optional[str]
    doc_type: str
    similarity: float
    content_type: str = "prose"  # "table" | "prose" - for scorer routing

    def as_context_snippet(self, max_chars: int = 600) -> str:
        """Format this result as a citable reference block for prompt injection."""
        # Build source citation
        source = f"{self.source_file}"
        if self.page_num:
            source += f" p.{self.page_num}"
        if self.section:
            # Truncate long section names
            section_display = self.section[:60] + "..." if len(self.section) > 60 else self.section
            source += f" — {section_display}"

        # Include content type indicator for table chunks
        type_indicator = f"[{self.doc_type.upper()}]"
        if self.content_type == "table":
            type_indicator = f"[{self.doc_type.upper()}/TABLE]"

        header = f"**{type_indicator} {source}** _{self.similarity:.0%} match_"

        body = self.content
        if len(body) > max_chars:
            body = body[:max_chars].rstrip() + "..."

        return f"{header}\n{body}"


class CorpusService:
    """
    Facade over CorpusDB + OllamaEmbedder.

    Instantiated once; can be injected into Engineering Hub's ContextManager.
    Can be disabled cleanly without affecting application execution.
    """

    def __init__(
        self,
        db: CorpusDB,
        embedder,  # OllamaEmbedder from engineering_hub.memory.embedder
        enabled: bool = True,
        search_k: int = 5,
        search_threshold: float = 0.40,
    ) -> None:
        self.db = db
        self.embedder = embedder
        self.enabled = enabled
        self.search_k = search_k
        self.search_threshold = search_threshold

    @classmethod
    def from_config(cls, config_path: Path) -> "CorpusService":
        """
        Load service from a config.yaml file.

        Config structure:
            db_path: "./corpus.db"
            ollama:
              host: "http://localhost:11434"
              model: "nomic-embed-text"
            search:
              k: 5
              threshold: 0.40
        """
        config_path = Path(config_path)
        if not config_path.exists():
            raise FileNotFoundError(f"Config file not found: {config_path}")

        with open(config_path) as f:
            config = yaml.safe_load(f) or {}

        # Load DB
        db_path = Path(config.get("db_path", "./corpus.db")).expanduser()
        db = CorpusDB(db_path)

        # Load embedder from engineering_hub
        try:
            from engineering_hub.memory.embedder import OllamaEmbedder

            ollama_config = config.get("ollama", {})
            embedder = OllamaEmbedder(
                model=ollama_config.get("model", "nomic-embed-text"),
                host=ollama_config.get("host", "http://localhost:11434"),
            )
        except ImportError:
            logger.warning(
                "engineering_hub not installed. Install with: "
                "pip install -e ../engineeringhub_controlinterface"
            )
            embedder = None

        # Load search settings
        search_config = config.get("search", {})

        service = cls(
            db=db,
            embedder=embedder,
            enabled=embedder is not None and embedder.is_available(),
            search_k=search_config.get("k", 5),
            search_threshold=search_config.get("threshold", 0.40),
        )

        if service.enabled:
            logger.info(f"Corpus service ready -- DB: {db_path}")
        else:
            logger.warning(
                "Corpus service initialized but embedder not available. "
                "Search will return empty results."
            )

        return service

    @classmethod
    def from_db_path(
        cls,
        db_path: Path,
        ollama_host: str = "http://localhost:11434",
        ollama_model: str = "nomic-embed-text",
        search_k: int = 5,
        search_threshold: float = 0.40,
    ) -> "CorpusService":
        """
        Convenience constructor when not using a config file.
        """
        db = CorpusDB(db_path)

        try:
            from engineering_hub.memory.embedder import OllamaEmbedder

            embedder = OllamaEmbedder(model=ollama_model, host=ollama_host)
        except ImportError:
            logger.warning("engineering_hub not installed, embedder unavailable")
            embedder = None

        return cls(
            db=db,
            embedder=embedder,
            enabled=embedder is not None and embedder.is_available(),
            search_k=search_k,
            search_threshold=search_threshold,
        )

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------

    def search(
        self,
        query: str,
        k: Optional[int] = None,
        threshold: Optional[float] = None,
        doc_type: Optional[str] = None,
        source_file: Optional[str] = None,
    ) -> list[ChunkResult]:
        """
        Semantic search over the corpus.

        Returns up to k ChunkResults above the similarity threshold,
        sorted by relevance.

        doc_type and source_file are optional pre-filters that reduce
        the candidate set before cosine scoring.
        """
        if not self.enabled or not query.strip():
            return []

        if self.embedder is None:
            logger.warning("No embedder available for search")
            return []

        k = k if k is not None else self.search_k
        threshold = threshold if threshold is not None else self.search_threshold

        try:
            query_embedding = self.embedder.embed(query)
        except RuntimeError as e:
            logger.warning(f"Search embedding failed (non-fatal): {e}")
            return []

        try:
            rows = self.db.search(
                query_embedding=query_embedding,
                k=k,
                threshold=threshold,
                doc_type=doc_type,
                source_file=source_file,
            )
        except Exception as e:
            logger.warning(f"Corpus search failed (non-fatal): {e}")
            return []

        return [
            ChunkResult(
                id=r["id"],
                content=r["content"],
                source_file=r["source_file"],
                page_num=r.get("page_num"),
                section=r.get("section"),
                doc_type=r["doc_type"],
                similarity=r["similarity"],
                content_type=r.get("content_type", "prose"),
            )
            for r in rows
        ]

    # ------------------------------------------------------------------
    # Context formatting
    # ------------------------------------------------------------------

    def format_for_context(
        self,
        results: list[ChunkResult],
        max_results: int = 5,
    ) -> str:
        """
        Format search results as a markdown context block suitable
        for injection into an agent prompt.

        Returns empty string if no results.
        """
        if not results:
            return ""

        lines = ["### Reference Sources", ""]
        for r in results[:max_results]:
            lines.append(r.as_context_snippet())
            lines.append("")

        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Stats & Info
    # ------------------------------------------------------------------

    def get_stats(self) -> dict:
        """Return summary statistics about the corpus."""
        try:
            return self.db.get_stats()
        except Exception as e:
            logger.warning(f"Corpus stats failed (non-fatal): {e}")
            return {}

    def list_files(self, doc_type: Optional[str] = None) -> list[dict]:
        """List all ingested files."""
        try:
            return self.db.list_files(doc_type=doc_type)
        except Exception as e:
            logger.warning(f"List files failed (non-fatal): {e}")
            return []

    def is_available(self) -> bool:
        """Check if the service is operational."""
        return self.enabled and self.embedder is not None

    def close(self) -> None:
        """Close the database connection."""
        self.db.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
