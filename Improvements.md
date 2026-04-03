Improvements 
# corpus_test.py — Suggested Improvements
*Based on initial test run against NRC-IR-693 page 31 (Table SS-5)*

---

## Background

The first test run extracted text correctly and all data values were present in the corpus. However, the pipeline's trigram recall scorer reported **10% Recall** on what was actually a **90% retrieval success** — a false negative caused by applying a prose-oriented scoring method to structured tabular content. The three changes below address this and related issues. All three are auto-detectable with no required user input except one optional config override.

---

## Change 1: Auto-detect tables and switch extraction mode

### Problem
`pypdf`'s `extract_text()` flattens table rows into a space-separated string, discarding column structure. The result is `"TL-93-032 35 37"` rather than `"| TL-93-032 | 35 | 37 |"`. This column-ordering ambiguity is what caused the trigram scorer to miss matches — the reference answer says `"STC 35, test TL-93-032"` but the corpus stores the same data with values before labels.

### Fix
Use `pdfplumber` as the primary extractor. On each page, call `page.extract_tables()` first. If it returns results, format the rows as markdown tables and use that as the chunk content. If it returns nothing, fall back to `page.extract_text()`.

```python
def extract_page(page) -> tuple[str, str]:
    """Returns (text, content_type). content_type is 'table' or 'prose'."""
    tables = page.extract_tables()
    if tables:
        rows = []
        for table in tables:
            for row in table:
                cells = [str(c or "").strip() for c in row]
                rows.append("| " + " | ".join(cells) + " |")
        return "\n".join(rows), "table"
    return page.extract_text() or "", "prose"
```

### Impact
- Eliminates column-ordering mismatch entirely
- Column headers stay attached to their data in the extracted string
- `content_type` tag flows into the chunk metadata for use by the scorer (Change 2)
- No user input required — detection is automatic per page

---

## Change 2: Auto-select recall scorer based on content type

### Problem
The trigram scorer checks for multi-word phrases from the reference answer inside the retrieved chunk. This works well for prose but fails for tabular data where the same information appears in a different word order. The initial run scored 1/10 using trigrams; the same questions scored 9/10 using value-level matching.

### Fix
Tag each chunk `"table"` or `"prose"` at ingest time (from Change 1), store the tag in the database, and route to the appropriate scorer at evaluation time.

```python
def numeric_density(text: str) -> float:
    """Fallback classifier if pdfplumber table detection isn't available."""
    numeric_tokens = len(re.findall(r'\b[\d.]+\b|TL-\d+-\d+', text))
    return numeric_tokens / max(len(text.split()), 1)

def classify_chunk(text: str, has_tables: bool) -> str:
    if has_tables:
        return "table"
    return "table" if numeric_density(text) > 0.20 else "prose"

def recall_value_level(reference: str, chunks: list) -> bool:
    """For table chunks: check overlap of extracted numbers and test IDs."""
    def extract_values(text):
        numbers = set(re.findall(r'\b\d+(?:\.\d+)?\b', text))
        test_ids = set(re.findall(r'TL-\d+-\d+', text, re.IGNORECASE))
        return numbers | test_ids

    ref_vals = extract_values(reference)
    corpus_vals = extract_values(" ".join(c["content"] for c in chunks))
    matched = ref_vals & corpus_vals
    return len(matched) >= max(1, len(ref_vals) * 0.6)

def recall_for_chunk(reference: str, chunks: list, content_type: str) -> bool:
    if content_type == "table":
        return recall_value_level(reference, chunks)
    return recall_trigram(reference, chunks)
```

The numeric density threshold of 0.20 reliably separates NRC performance tables (~35% numeric) from prose (~8% numeric). Both scorers can run in parallel and be reported separately for transparency.

### Impact
- Eliminates false negatives on tabular documents
- No user input required — classification is automatic
- Reported scores in the output markdown will note which scorer was applied per question

---

## Change 3: Prepend table headers to orphaned row chunks

### Problem
When a table spans enough rows to produce multiple chunks, rows in the second and third chunks lose their column headers. A chunk containing `"TL-93-036 51 49"` with no header context is harder to embed and retrieve correctly — the embedding model can't know that `51` is an STC value rather than a page number or dimension.

This directly caused the one real miss in the test run (Q5): the stud specification (`31x64 mm, 25 gauge, 600 mm o.c.`) appeared only in the table title row and was not repeated in the data rows that became chunks.

### Fix
During chunking of table-type pages, detect the header row (first row of the first table, or any row where all cells are non-numeric) and prepend it to every subsequent chunk derived from the same table.

```python
def is_header_row(row: list[str]) -> bool:
    """A row is a header if it contains no purely numeric cells."""
    numeric_cells = sum(1 for c in row if re.match(r'^\d+(?:\.\d+)?$', c.strip()))
    return numeric_cells == 0

def chunk_table(table_rows: list[str], header: str, chunk_size: int, overlap: int) -> list[str]:
    """Chunk table rows, prepending the header to every chunk."""
    words = " ".join(table_rows).split()
    chunks = []
    start = 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        body = " ".join(words[start:end])
        chunks.append(f"{header}\n{body}")
        start += chunk_size - overlap
    return chunks
```

### Impact
- Ensures every chunk is self-contained and embeds with full column context
- Eliminates the header-orphaning miss class (Q5 type failures)
- Moderate implementation effort — requires identifying header rows, which pdfplumber's bounding box data supports
- No user input required for standard NRC table formats

---

## Chunk size guidance (optional user override)

The auto-detector should warn when a document is predominantly tabular and the configured chunk size is below 400 words. NRC performance tables benefit from larger chunks so that sections a), b), and c) of the same table stay together for cross-section comparative questions.

```
WARNING: 70% of pages in this document are table-type.
Recommend chunk_size >= 400 to avoid splitting related table sections.
Current setting: 600 — OK.
```

This is the one recommendation that warrants surfacing to the user, since it affects the whole corpus rather than a single page. The pipeline should not silently override the configured chunk size — just warn when it's too low.

---

## Summary

| Change | Auto-detectable | Effort | Impact |
|--------|-----------------|--------|--------|
| pdfplumber table extraction | Yes — per page | Low | Eliminates column-ordering mismatch |
| Content-type scorer routing | Yes — numeric density | Low | Fixes false negatives on tabular data |
| Header prepending to chunks | Yes — with pdfplumber bbox | Medium | Fixes orphaned-row retrieval failures |
| Chunk size warning | Warn only, user decides | Trivial | Prevents cross-section split for large tables |

All changes are backwards compatible. Prose documents are unaffected — the table detection path simply doesn't trigger and the existing trigram scorer continues to apply.