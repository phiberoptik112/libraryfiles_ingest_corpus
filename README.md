# libraryfiles-corpus

PDF corpus ingestion and semantic search for **Engineering Hub**: extract text from standards, codes, and reports; chunk and embed with a local Ollama model; store vectors in SQLite; query via cosine similarity.

## Requirements

- **Python** 3.11+
- **[Ollama](https://ollama.com/)** running locally with an embedding model (default: `nomic-embed-text`)

  ```bash
  ollama pull nomic-embed-text
  ```

- **Engineering Hub** (for embeddings and ingestion): the ingest pipeline and search use `OllamaEmbedder` from `engineering_hub.memory.embedder`.

  ```bash
  pip install -e ../engineeringhub_controlinterface
  ```

  Adjust the path if your `engineeringhub_controlinterface` checkout lives elsewhere.

- **OCR (scanned PDFs)**: [Tesseract](https://github.com/tesseract-ocr/tesseract) and [Poppler](https://poppler.freedesktop.org/) (for `pdf2image`). Native text PDFs work with `pdfplumber` only.

## Install

```bash
cd libraryfiles_corpus
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e .
```

Optional dev tools:

```bash
pip install -e ".[dev]"
```

## Configuration

Edit `config.yaml` (or pass `-c /path/to/config.yaml` to CLI commands):

| Section | Purpose |
|--------|---------|
| `db_path` | SQLite database path (default `./corpus.db`) |
| `ollama` | `host`, `model` for embeddings |
| `chunking` | `chunk_size`, `chunk_overlap`, `min_chunk_size` (words) |
| `search` | Default `k` and `threshold` for retrieval |

## CLI

After install, the `corpus` command is available:

| Command | Description |
|--------|-------------|
| `corpus ingest <pdf_dir> [--doc-type TYPE] [--incremental]` | Ingest PDFs recursively; label with `standard`, `building_code`, `report`, `research`, or `unknown` |
| `corpus search "<query>" [-k N] [--threshold X] [-t doc_type] [-f source_file]` | Semantic search (requires Ollama + embedder) |
| `corpus stats` | Chunk/file counts, embeddings, breakdown by doc type and model |
| `corpus files` | List ingested source files |
| `corpus delete-file "<filename.pdf>"` | Remove a file and its chunks |
| `corpus reindex [--model MODEL]` | Re-embed all chunks |
| `corpus verify` | Check missing embeddings and orphaned file records |

Examples:

```bash
corpus ingest ./pdfs/standards/ --doc-type standard
corpus ingest ./pdfs/ --incremental
corpus search "measurement uncertainty ASTM"
corpus reindex --model mxbai-embed-large
```

Run from the package directory so the default config resolves, or always pass `--config`.

## Project layout

| Path | Role |
|------|------|
| `corpus/extractor.py` | PDF text: `pdfplumber` (tables as Markdown, heading heuristics) or OCR path |
| `corpus/chunker.py` | Word-overlap chunks; table splitting with header context |
| `corpus/db.py` | SQLite schema, inserts, numpy cosine search |
| `corpus/ingest.py` | Orchestration: hash-based incremental ingest, embed, `verify` / `reindex` |
| `corpus/service.py` | `CorpusService` facade for apps (search, `format_for_context`) |
| `cli.py` | Click CLI |
| `config.yaml` | Defaults for DB, Ollama, chunking, search |

Chunks store `content_type` (`table` / `prose`) for structured vs prose content.

## Integration

Designed to plug into Engineering Hub as a read-only reference layer (`corpus.db` + `CorpusService`). See `pdf_corpus_projectOverview.md` for architecture and Hub integration notes.

## License

See repository root for license information if applicable.
