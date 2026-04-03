# Engineering Hub — PDF Corpus Integration Plan

> **Goal:** A standalone reference library service that ingests a static PDF corpus
> (standards, codes, research) into a queryable vector database, then exposes it
> to the Engineering Hub as an external context source — separate from working
> memory, with no Django dependency, and fully air-gap capable.

---

## Relationship to Existing Systems

This system is the third leg of the Engineering Hub's context stack:

```
ContextManager.build_context()
    │
    ├── _enrich_with_staged_files()      ← existing: local file refs
    ├── _enrich_with_task_file_refs()    ← existing: task-linked files
    ├── _enrich_with_memory()            ← standalone memory layer (memory.db)
    └── _enrich_with_corpus()            ← NEW: PDF reference corpus (corpus.db)
```

| System | Purpose | Write cadence | Query pattern |
|---|---|---|---|
| `memory.db` | Working memory — agent outputs, notes, task summaries | Continuous (every task) | "What have I seen before on this topic?" |
| `corpus.db` | Reference library — standards, codes, research | One-time batch + incremental updates | "What does the authoritative literature say about X?" |
| Django API | Project/client/billing context | External | "What is the project context for ID 42?" |

These three are independently queryable and independently maintainable.
Engineering Hub treats the corpus as an external read-only context source —
it has no ingestion logic and no dependency on how the corpus was built.

---

## Architecture

```
┌──────────────────────────────────────────────────────────────┐
│                    pdf-corpus/ (standalone)                  │
│                                                              │
│  ┌─────────────────────────────────┐                        │
│  │       PHASE 1: CORPUS BUILDER   │                        │
│  │       (CLI, run once or batch)  │                        │
│  │                                 │                        │
│  │  PDFs → extract → chunk →       │                        │
│  │  embed → write to corpus.db     │                        │
│  └──────────────────┬──────────────┘                        │
│                     │                                        │
│              corpus.db (SQLite)                              │
│                     │                                        │
│  ┌──────────────────▼──────────────┐                        │
│  │      PHASE 2: QUERY LAYER       │                        │
│  │      (called per question)      │                        │
│  │                                 │                        │
│  │  question → embed → cosine      │                        │
│  │  search → return top-k chunks   │                        │
│  └──────────────────┬──────────────┘                        │
│                     │                                        │
└─────────────────────┼────────────────────────────────────────┘
                      │ top-k chunks (plain text)
                      ▼
┌──────────────────────────────────────────────────────────────┐
│              Engineering Hub (Python)                        │
│                                                              │
│  ContextManager._enrich_with_corpus()                        │
│      → injects chunks into agent prompt                      │
│      → agent sees: [memory context] + [corpus chunks]        │
│        + [task description]                                  │
└──────────────────────────────────────────────────────────────┘
```

---

## Project Structure

```
pdf-corpus/
├── corpus/
│   ├── __init__.py
│   ├── ingest.py          # orchestrates full ingestion pipeline
│   ├── extractor.py       # PDF → raw text (pdfplumber + pytesseract)
│   ├── chunker.py         # text → overlapping chunks with metadata
│   ├── embedder.py        # OllamaEmbedder (shared pattern with memory layer)
│   └── db.py              # SQLite R/W, cosine similarity search
├── cli.py                 # corpus ingest / search / stats / reindex
├── config.yaml            # paths, model settings, chunk parameters
├── corpus.db              # produced by ingest; queried by everything else
├── pyproject.toml
└── README.md
```

**Relationship to Engineering Hub source:**
`embedder.py` is the same `OllamaEmbedder` class from `engineering_hub/memory/embedder.py`.
Copy or share via a small internal package. All other modules are corpus-specific.

---

## Phase 1: Corpus Builder

### 1a. Text Extraction (`extractor.py`)

Two code paths depending on PDF type:

**Native PDFs** (text-based, machine-generated):
- `pdfplumber` for layout-aware extraction
- Preserves table structure as markdown tables
- Detects and tags section headings (ALL-CAPS short lines, numbered sections)
- Extracts page number per block

**Scanned PDFs** (image-based):
- Detect via low text/image ratio heuristic
- Convert pages to images with `pdf2image`
- Run `pytesseract` with `--psm 6` (uniform block of text)
- Post-process: fix hyphenation, normalize whitespace, strip artifacts

```python
class PDFExtractor:
    def extract(self, pdf_path: Path) -> list[ExtractedPage]:
        """Returns list of ExtractedPage(text, page_num, is_ocr, tables)."""
        ...

    def _is_scanned(self, pdf_path: Path) -> bool:
        """Heuristic: if <10% of pages contain extractable text, use OCR."""
        ...
```

Output per PDF: a list of `ExtractedPage` objects — one per page, with raw text
and any detected table structures preserved.

### 1b. Chunking (`chunker.py`)

Splits extracted pages into overlapping chunks suitable for embedding.

**Parameters (configurable in `config.yaml`):**

| Parameter | Default | Notes |
|---|---|---|
| `chunk_size` | 600 words | Fits well within nomic-embed-text's 8192 token limit |
| `chunk_overlap` | 80 words | ~13% overlap prevents hard context cuts at boundaries |
| `min_chunk_size` | 50 words | Discard fragments shorter than this |

**Metadata preserved per chunk:**

```python
@dataclass
class Chunk:
    content: str
    source_file: str      # "ASTM_E336.pdf"
    page_num: int
    section: str | None   # "Section 7.3 — Measurement Uncertainty" if detected
    doc_type: str         # "standard" | "building_code" | "report" | "research"
    chunk_index: int      # position within the document
```

`doc_type` is inferred from the source directory name during ingestion
(e.g. `pdfs/standards/` → `"standard"`).

### 1c. Embedding

Uses the same `OllamaEmbedder` from the memory layer:

```bash
# Pull once before first ingestion run
ollama pull nomic-embed-text     # 274MB, 768-dim, fast — recommended
ollama pull mxbai-embed-large    # 670MB, 1024-dim, higher quality
```

`nomic-embed-text` is the right default. Switch to `mxbai-embed-large` only if
retrieval quality is noticeably poor on your specific corpus after testing.

### 1d. Database Schema (`db.py`)

```sql
CREATE TABLE IF NOT EXISTS chunks (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    content     TEXT    NOT NULL,
    embedding   BLOB,                   -- float32 vector, packed bytes
    source_file TEXT    NOT NULL,
    page_num    INTEGER,
    section     TEXT,
    doc_type    TEXT    NOT NULL DEFAULT 'unknown',
    chunk_index INTEGER NOT NULL DEFAULT 0,
    word_count  INTEGER,
    ingested_at TEXT    NOT NULL        -- ISO 8601
);

CREATE INDEX IF NOT EXISTS idx_chunks_source   ON chunks (source_file);
CREATE INDEX IF NOT EXISTS idx_chunks_doc_type ON chunks (doc_type);
CREATE INDEX IF NOT EXISTS idx_chunks_page     ON chunks (source_file, page_num);

-- Track which files have been ingested (for incremental runs)
CREATE TABLE IF NOT EXISTS ingested_files (
    source_file  TEXT PRIMARY KEY,
    file_hash    TEXT NOT NULL,         -- SHA256 of file contents
    chunk_count  INTEGER NOT NULL,
    ingested_at  TEXT NOT NULL
);
```

The `ingested_files` table enables `--incremental` mode: skip any file whose
SHA256 hash hasn't changed since last ingestion.

### 1e. Ingestion Orchestrator (`ingest.py`)

```python
class CorpusIngester:
    def ingest_directory(
        self,
        pdf_dir: Path,
        doc_type: str = "unknown",
        incremental: bool = False,
    ) -> IngestStats:
        """
        Walk pdf_dir recursively, process each PDF, write chunks to DB.
        If incremental=True, skip files whose hash matches ingested_files table.
        Returns counts of files processed, chunks written, files skipped.
        """
```

Expected throughput on M5 MacBook Pro (128GB):
- Native PDF extraction: ~50–200 pages/minute
- OCR (scanned): ~5–20 pages/minute
- Embedding: ~100–300 chunks/minute (nomic-embed-text via Ollama)

A 500-PDF corpus of mixed standards documents might take 2–6 hours for a
full initial run. This is expected — run it overnight.

---

## Phase 2: Query Layer

### Search (`db.py`)

The search implementation is structurally identical to `LocalMemDB.search()`
in the memory layer — cosine similarity in numpy over embeddings loaded from SQLite:

```python
def search(
    self,
    query_embedding: list[float],
    k: int = 5,
    threshold: float = 0.35,
    doc_type: str | None = None,      # pre-filter by document category
    source_file: str | None = None,   # pre-filter to specific document
) -> list[ChunkResult]:
    """
    Return up to k chunks with cosine similarity >= threshold,
    sorted by similarity descending.
    """
```

**Optional pre-filters** reduce the candidate set before cosine scoring:
- `doc_type="standard"` — search only ASTM/ISO/ANSI documents
- `source_file="ASTM_E336.pdf"` — search within a specific document
- Combine for "find relevant sections within this specific standard"

### CorpusService (facade)

```python
class CorpusService:
    """
    Public interface for corpus queries. Mirrors MemoryService pattern.
    Instantiated once; injected into ContextManager.
    All failures are non-fatal — returns empty list on error.
    """

    @classmethod
    def from_config(cls, config_path: Path) -> "CorpusService":
        """Load DB path and embedder settings from config.yaml."""

    def search(
        self,
        query: str,
        k: int = 5,
        threshold: float = 0.35,
        doc_type: str | None = None,
        source_file: str | None = None,
    ) -> list[ChunkResult]:
        """Embed query, run cosine search, return top-k ChunkResults."""

    def format_for_context(
        self,
        results: list[ChunkResult],
        max_results: int = 5,
    ) -> str:
        """Format results as a markdown context block for prompt injection."""

    def get_stats(self) -> dict:
        """Chunk counts, file coverage, DB size."""
```

### ChunkResult

```python
@dataclass
class ChunkResult:
    id: int
    content: str
    source_file: str
    page_num: int | None
    section: str | None
    doc_type: str
    similarity: float

    def as_context_snippet(self, max_chars: int = 600) -> str:
        """Format as a citable reference block for prompt injection."""
        source = f"{self.source_file}"
        if self.page_num:
            source += f" p.{self.page_num}"
        if self.section:
            source += f" — {self.section}"
        header = f"**[{self.doc_type.upper()}] {source}** _{self.similarity:.0%} match_"
        body = self.content[:max_chars].rstrip()
        if len(self.content) > max_chars:
            body += "…"
        return f"{header}\n{body}"
```

---

## Engineering Hub Integration

### New files

```
src/engineering_hub/
└── corpus/
    ├── __init__.py
    └── client.py       # thin wrapper: reads corpus.db path from settings,
                        # delegates to CorpusService
```

This keeps the corpus logic in `pdf-corpus/` and gives Engineering Hub
a minimal client that just knows where the DB file lives.

### Settings additions (`config/settings.py`)

```python
# -- Corpus settings --
corpus_enabled: bool = Field(
    default=False,              # off until corpus.db exists
    description="Enable PDF reference corpus context injection",
)
corpus_db_path: Path | None = Field(
    default=None,
    description="Path to corpus.db produced by pdf-corpus ingest",
)
corpus_search_k: int = Field(
    default=5,
    description="Max corpus chunks injected per task",
)
corpus_search_threshold: float = Field(
    default=0.40,
    description="Min cosine similarity for corpus results. "
                "Higher than memory threshold (0.35) — reference text "
                "should be a tighter match than working memory.",
)
```

`config.example.yaml` addition:

```yaml
# ── PDF reference corpus ──────────────────────────────────────────
corpus:
  enabled: false          # set to true once corpus.db exists
  db_path: "~/org-roam/engineering-hub/corpus.db"
  search_k: 5
  threshold: 0.40
```

### ContextManager addition (`context/manager.py`)

```python
def _enrich_with_corpus(
    self,
    context: ProjectContext,
    task: ParsedTask,
) -> ProjectContext:
    """
    Query the PDF reference corpus with the task description and inject
    matching chunks into context.metadata for prompt formatters.

    Runs after _enrich_with_memory() so both blocks appear in context.
    Corpus results are kept separate from memory results in metadata.
    """
    if self.corpus_service is None:
        return context

    query = task.description
    if task.context:
        query = f"{task.description}. {task.context}"

    results = self.corpus_service.search(
        query=query,
        k=self.corpus_service.search_k,
        threshold=self.corpus_service.search_threshold,
    )

    if results:
        context.metadata["corpus_results"] = [
            {
                "content":     r.content,
                "source_file": r.source_file,
                "page_num":    r.page_num,
                "section":     r.section,
                "doc_type":    r.doc_type,
                "similarity":  r.similarity,
            }
            for r in results
        ]
        context.metadata["corpus_context_block"] = (
            self.corpus_service.format_for_context(results)
        )

    return context
```

### Formatter addition (`context/formatters.py`)

```python
@classmethod
def _append_corpus_block(cls, lines: list[str], context: ProjectContext) -> None:
    """Append corpus reference block after memory block if present."""
    block = context.metadata.get("corpus_context_block", "")
    if block:
        lines.extend(["", "---", "", "### Reference Sources", "", block])
```

The resulting agent prompt structure becomes:

```
[System prompt / agent role]
[Project context from Django API]
[Staged files]
[Task file refs]

---

### Relevant Past Context         ← memory layer
**Prior output · project 42 — 2026-02-14** _82% match_
...

---

### Reference Sources             ← corpus layer (NEW)
**[STANDARD] ASTM_E336.pdf p.23 — Section 7.3** _89% match_
Field measurement uncertainty arises from...

**[BUILDING_CODE] IBC_2021.pdf p.441 — Section 1207** _76% match_
Maximum permissible interior sound levels...

[Task description]
```

---

## CLI (`cli.py`)

```bash
# Ingest a directory of PDFs, labeling them as standards
corpus ingest ./pdfs/standards/ --doc-type standard

# Ingest another category
corpus ingest ./pdfs/codes/ --doc-type building_code

# Skip already-processed files on subsequent runs
corpus ingest ./pdfs/ --incremental

# Verify retrieval is working
corpus search "ASTM E336 field measurement uncertainty"

# Check corpus coverage
corpus stats

# Re-embed entire corpus with a higher-quality model
corpus reindex --model mxbai-embed-large

# List all ingested source files
corpus files
```

---

## Performance Expectations

### Ingestion (one-time)

| Corpus size | Estimated time (M5, 128GB) | Resulting DB size |
|---|---|---|
| 50 PDFs (~500 pages) | 20–60 min | ~200MB |
| 200 PDFs (~3,000 pages) | 2–4 hours | ~800MB |
| 500 PDFs (~8,000 pages) | 4–10 hours | ~2GB |

Run overnight. Use `--incremental` for subsequent updates.

### Query (per task)

| Operation | Time |
|---|---|
| Embed query string | ~50ms (nomic-embed-text, local) |
| Cosine search (50,000 chunks) | ~30ms (numpy in-memory) |
| Total retrieval latency | < 100ms |

The search is fast because numpy loads all embeddings into RAM and
does the cosine comparison in a single matrix operation. At 50,000 chunks
with 768-dim float32 vectors, the full embedding matrix is ~150MB in RAM —
trivial on 128GB.

### Memory overhead

At 200,000 chunks (large corpus), the embedding matrix is ~600MB. This is
loaded on first query and stays resident. Not significant on 128GB, but worth
tracking if running concurrently with large local models.

---

## Where This Helps vs. Where Cloud Still Wins

| Task | Local corpus RAG sufficient? | Notes |
|---|---|---|
| "What does E336 §7.3 say about X?" | ✓ Yes | Direct retrieval — model just reads and formats |
| "Summarize the key measurement requirements in E336" | ✓ Yes | Summarization over retrieved chunks |
| "Does IBC 1207 conflict with this project's design?" | Partially | Retrieval is fine; complex judgment may benefit from Opus |
| "How have ASTM standards on this topic evolved since 2010?" | ✗ No | Requires cross-document synthesis + temporal reasoning |
| "What would a jurisdiction-specific amendment likely say?" | ✗ No | Requires world-knowledge beyond the corpus |

The corpus RAG closes the gap on factual lookup and direct-citation tasks.
It does not close the gap on reasoning tasks that require synthesis across
many retrieved documents with conflicting or incomplete information — those
still benefit from frontier cloud models.

---

## Implementation Order

| Phase | What | Effort |
|---|---|---|
| **1** | `extractor.py` — native PDF extraction with pdfplumber | ~2h |
| **2** | `extractor.py` — scanned PDF OCR path + detection heuristic | ~2h |
| **3** | `chunker.py` — overlap chunking + metadata extraction | ~1.5h |
| **4** | `db.py` — schema, insert, cosine search (copy/adapt from memory layer) | ~1h |
| **5** | `embedder.py` — copy OllamaEmbedder from memory layer | ~15min |
| **6** | `ingest.py` — orchestrator + `ingested_files` tracking | ~1h |
| **7** | `cli.py` — ingest / search / stats / files / reindex commands | ~1h |
| **8** | First full ingest run on real corpus + search validation | ~varies |
| **9** | `CorpusService` facade + Engineering Hub `corpus/client.py` | ~1h |
| **10** | `_enrich_with_corpus()` in ContextManager + formatter addition | ~30min |
| **11** | Settings additions + config.example.yaml | ~20min |
| **12** | End-to-end test: task → corpus retrieval → prompt injection → output | ~1h |

**Total implementation: ~12–14 hours, excluding the initial corpus ingest run.**

Phases 1–8 produce a fully functional standalone corpus tool.
Phases 9–12 wire it into Engineering Hub. They're independent — build and
validate the corpus tool first before touching Engineering Hub.

---

## Key Design Decisions

**Why a separate project, not inside Engineering Hub?**
The ingestion pipeline is heavy, has its own dependencies (`pdfplumber`,
`pytesseract`, `pdf2image`), and the corpus is a static artifact that other
tools (Django app, standalone scripts, future services) may want to query.
Embedding it inside Engineering Hub would create unnecessary coupling.

**Why not ChromaDB or a dedicated vector store?**
Same reasoning as the memory layer: SQLite + numpy is zero infrastructure,
single file, trivially portable, and fast enough for tens of thousands of
chunks. If the corpus grows to millions of chunks, migrating the DB backend
is a one-afternoon job because `CorpusService`'s interface doesn't change.

**Why a higher similarity threshold (0.40) than memory (0.35)?**
Reference text should be a tighter semantic match to the query than working
memory. A loose corpus match (low similarity) is more likely to be noise
than a loose memory match — you want the agent citing authoritative sources
only when the match is genuinely strong.

**Why keep corpus results separate from memory results in context?**
Different provenance, different formatting, different trust level. Memory
is "what I've done"; corpus is "what the standard says." Keeping them in
separate context blocks makes the distinction clear to the agent and to you
when reviewing outputs.