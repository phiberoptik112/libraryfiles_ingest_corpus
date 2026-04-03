"""
Chunker -- Split extracted pages into overlapping chunks for embedding.

Features:
- Word-based chunking with configurable size and overlap
- Section/heading tracking across chunks
- Table handling (keeps tables intact when possible)
- Metadata preservation (page numbers, sections)
"""

import re
from dataclasses import dataclass
from typing import Optional

from corpus.extractor import DetectedHeading, ExtractedPage


@dataclass
class Chunk:
    """A single chunk ready for embedding."""

    content: str
    source_file: str
    page_num: int  # Page where chunk starts
    section: Optional[str]  # Most recent heading
    doc_type: str
    chunk_index: int
    word_count: int
    content_type: str = "prose"  # "table" | "prose" - for scorer routing


def chunk_pages(
    pages: list[ExtractedPage],
    source_file: str,
    doc_type: str = "unknown",
    chunk_size: int = 600,
    chunk_overlap: int = 80,
    min_chunk_size: int = 50,
) -> list[Chunk]:
    """
    Split extracted pages into overlapping chunks.

    Args:
        pages: List of ExtractedPage objects from extractor
        source_file: Name of the source PDF file
        doc_type: Category (standard, building_code, report, research, etc.)
        chunk_size: Target chunk size in words
        chunk_overlap: Overlap between chunks in words
        min_chunk_size: Minimum chunk size; smaller chunks are discarded

    Returns:
        List of Chunk objects ready for embedding
    """
    # Build a unified document structure with position tracking
    doc_parts = _build_document_parts(pages)

    # Chunk the document
    chunks = _chunk_document(
        doc_parts,
        source_file=source_file,
        doc_type=doc_type,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        min_chunk_size=min_chunk_size,
    )

    return chunks


@dataclass
class _DocumentPart:
    """Internal representation of a document segment."""

    text: str
    page_num: int
    is_table: bool
    heading: Optional[str]  # If this part is a heading
    word_count: int
    content_type: str = "prose"  # "table" | "prose" - propagated from page


def _build_document_parts(pages: list[ExtractedPage]) -> list[_DocumentPart]:
    """
    Build a flat list of document parts from extracted pages.

    Preserves page numbers, headings, and content type, and marks tables separately.
    """
    parts = []
    current_heading = None

    for page in pages:
        # Process headings first (they define sections)
        heading_positions = {h.y_position: h for h in page.headings}

        # Split page text into paragraphs
        paragraphs = _split_into_paragraphs(page.text)

        for para in paragraphs:
            para = para.strip()
            if not para:
                continue

            word_count = len(para.split())

            # Check if this paragraph might be a heading
            # (match against detected headings by content)
            is_heading = False
            for heading in page.headings:
                if _text_matches(heading.text, para):
                    current_heading = heading.text
                    is_heading = True
                    break

            if is_heading:
                parts.append(
                    _DocumentPart(
                        text=para,
                        page_num=page.page_num,
                        is_table=False,
                        heading=para,  # This part IS a heading
                        word_count=word_count,
                        content_type=page.content_type,
                    )
                )
            else:
                parts.append(
                    _DocumentPart(
                        text=para,
                        page_num=page.page_num,
                        is_table=False,
                        heading=None,
                        word_count=word_count,
                        content_type=page.content_type,
                    )
                )

        # Add tables as separate parts (keep them intact)
        # Tables always have content_type="table"
        for table_md in page.tables:
            word_count = len(table_md.split())
            parts.append(
                _DocumentPart(
                    text=table_md,
                    page_num=page.page_num,
                    is_table=True,
                    heading=None,
                    word_count=word_count,
                    content_type="table",
                )
            )

    return parts


def _split_into_paragraphs(text: str) -> list[str]:
    """Split text into paragraphs (double newline or significant whitespace)."""
    # Normalize line endings
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Split on double newlines or more
    paragraphs = re.split(r"\n\s*\n", text)

    # Also split on single newlines followed by a capital letter (new sentence/section)
    result = []
    for para in paragraphs:
        # Keep paragraphs that look like continuous text together
        result.append(para.replace("\n", " ").strip())

    return [p for p in result if p.strip()]


def _text_matches(heading_text: str, para_text: str) -> bool:
    """Check if a paragraph matches a detected heading."""
    # Normalize both texts
    h_norm = re.sub(r"\s+", " ", heading_text.strip().lower())
    p_norm = re.sub(r"\s+", " ", para_text.strip().lower())

    # Check if paragraph starts with the heading text
    return p_norm.startswith(h_norm) or h_norm.startswith(p_norm)


def _is_header_row(row_text: str) -> bool:
    """Check if a markdown table row is a header (no purely numeric cells).

    A row is considered a header if it contains no purely numeric cells,
    indicating it contains column labels rather than data values.
    """
    # Skip separator rows (e.g., "| --- | --- |")
    if re.match(r"^\s*\|[\s\-|]+\|\s*$", row_text):
        return False

    cells = row_text.split("|")
    # Filter out empty cells from split
    cells = [c.strip() for c in cells if c.strip()]
    if not cells:
        return False

    numeric_cells = sum(1 for c in cells if re.match(r"^\d+(?:\.\d+)?$", c.strip()))
    return numeric_cells == 0


def _chunk_table_with_headers(
    table_text: str,
    chunk_size: int,
    chunk_overlap: int,
) -> list[str]:
    """Split table content, prepending header to every chunk.

    When a large table needs to be split into multiple chunks, this ensures
    each chunk retains the column headers for context. This is critical
    for proper embedding and retrieval of table data.

    Args:
        table_text: Markdown-formatted table text
        chunk_size: Target chunk size in words
        chunk_overlap: Overlap between chunks in words

    Returns:
        List of table chunk strings, each with headers prepended
    """
    lines = table_text.split("\n")
    if len(lines) < 3:
        # Too small to split meaningfully
        return [table_text]

    # First line is header, second is separator (| --- | --- |)
    header_line = lines[0]
    separator_line = lines[1] if len(lines) > 1 and "---" in lines[1] else ""
    header = f"{header_line}\n{separator_line}" if separator_line else header_line

    # Body starts after header and separator
    body_start = 2 if separator_line else 1
    body_lines = lines[body_start:]

    if not body_lines:
        return [table_text]

    # Check if table is small enough to not need splitting
    total_words = sum(len(line.split()) for line in body_lines)
    header_words = len(header.split())

    if total_words + header_words <= chunk_size:
        return [table_text]

    # Split body lines into chunks
    chunks = []
    current_chunk_lines = []
    current_word_count = header_words  # Account for header in each chunk

    for line in body_lines:
        line_words = len(line.split())

        if current_word_count + line_words > chunk_size and current_chunk_lines:
            # Emit chunk with header
            body = "\n".join(current_chunk_lines)
            chunks.append(f"{header}\n{body}")

            # Overlap: keep last few lines
            overlap_lines = []
            overlap_words = 0
            for prev_line in reversed(current_chunk_lines):
                prev_words = len(prev_line.split())
                if overlap_words + prev_words > chunk_overlap:
                    break
                overlap_lines.insert(0, prev_line)
                overlap_words += prev_words

            current_chunk_lines = overlap_lines
            current_word_count = header_words + overlap_words

        current_chunk_lines.append(line)
        current_word_count += line_words

    # Emit final chunk
    if current_chunk_lines:
        body = "\n".join(current_chunk_lines)
        chunks.append(f"{header}\n{body}")

    return chunks if chunks else [table_text]


def _chunk_document(
    parts: list[_DocumentPart],
    source_file: str,
    doc_type: str,
    chunk_size: int,
    chunk_overlap: int,
    min_chunk_size: int,
) -> list[Chunk]:
    """
    Chunk document parts with overlap, preserving section context and content type.
    """
    if not parts:
        return []

    chunks = []
    chunk_index = 0

    # Track current section heading
    current_section = None
    # Track content type - "table" if any part in chunk is table
    current_content_type = "prose"

    # Accumulate words for current chunk
    current_words = []
    current_page = parts[0].page_num
    chunk_start_page = current_page

    for part in parts:
        # Update section tracking if we hit a heading
        if part.heading:
            current_section = part.heading

        # Update page tracking
        if part.page_num != current_page:
            current_page = part.page_num

        words = part.text.split()

        # Handle tables: try to keep them in one chunk if possible
        if part.is_table:
            # If table is too big, split it with header prepending
            if len(words) > chunk_size * 1.5:
                # Emit current chunk first
                if current_words:
                    chunk_text = " ".join(current_words)
                    if len(current_words) >= min_chunk_size:
                        chunks.append(
                            Chunk(
                                content=chunk_text,
                                source_file=source_file,
                                page_num=chunk_start_page,
                                section=current_section,
                                doc_type=doc_type,
                                chunk_index=chunk_index,
                                word_count=len(current_words),
                                content_type=current_content_type,
                            )
                        )
                        chunk_index += 1

                    # Keep overlap
                    overlap_words = current_words[-chunk_overlap:] if chunk_overlap > 0 else []
                    current_words = overlap_words
                    chunk_start_page = current_page
                    current_content_type = "prose"  # Reset for next chunk

                # Split large table with header prepending
                table_chunks = _chunk_table_with_headers(
                    part.text, chunk_size, chunk_overlap
                )
                for table_chunk in table_chunks:
                    chunks.append(
                        Chunk(
                            content=table_chunk,
                            source_file=source_file,
                            page_num=part.page_num,
                            section=current_section,
                            doc_type=doc_type,
                            chunk_index=chunk_index,
                            word_count=len(table_chunk.split()),
                            content_type="table",
                        )
                    )
                    chunk_index += 1
                continue
            else:
                # Table fits - check if it would overflow current chunk
                if len(current_words) + len(words) > chunk_size * 1.2:
                    # Emit current chunk, then add table to next
                    if current_words and len(current_words) >= min_chunk_size:
                        chunk_text = " ".join(current_words)
                        chunks.append(
                            Chunk(
                                content=chunk_text,
                                source_file=source_file,
                                page_num=chunk_start_page,
                                section=current_section,
                                doc_type=doc_type,
                                chunk_index=chunk_index,
                                word_count=len(current_words),
                                content_type=current_content_type,
                            )
                        )
                        chunk_index += 1

                    # Start new chunk with overlap + table
                    overlap_words = current_words[-chunk_overlap:] if chunk_overlap > 0 else []
                    current_words = overlap_words + words
                    chunk_start_page = part.page_num
                    current_content_type = "table"  # Chunk contains table
                else:
                    # Add table to current chunk
                    current_words.extend(words)
                    current_content_type = "table"  # Chunk contains table
                continue

        # Regular text part - update content_type if part is from table-dominant page
        if part.content_type == "table":
            current_content_type = "table"

        # If adding this part would exceed chunk size, emit chunk
        if len(current_words) + len(words) > chunk_size:
            if current_words and len(current_words) >= min_chunk_size:
                chunk_text = " ".join(current_words)
                chunks.append(
                    Chunk(
                        content=chunk_text,
                        source_file=source_file,
                        page_num=chunk_start_page,
                        section=current_section,
                        doc_type=doc_type,
                        chunk_index=chunk_index,
                        word_count=len(current_words),
                        content_type=current_content_type,
                    )
                )
                chunk_index += 1

            # Start new chunk with overlap
            overlap_words = current_words[-chunk_overlap:] if chunk_overlap > 0 else []
            current_words = overlap_words
            chunk_start_page = part.page_num
            current_content_type = part.content_type  # Start fresh with this part's type

        # Add words to current chunk
        current_words.extend(words)

        # Mark start page if this is first content
        if len(current_words) == len(words):
            chunk_start_page = part.page_num

    # Emit final chunk
    if current_words and len(current_words) >= min_chunk_size:
        chunk_text = " ".join(current_words)
        chunks.append(
            Chunk(
                content=chunk_text,
                source_file=source_file,
                page_num=chunk_start_page,
                section=current_section,
                doc_type=doc_type,
                content_type=current_content_type,
                chunk_index=chunk_index,
                word_count=len(current_words),
            )
        )

    return chunks
