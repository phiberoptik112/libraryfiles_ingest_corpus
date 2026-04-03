"""
PDFExtractor -- Extract text from PDFs using pdfplumber (native) or pytesseract (OCR).

Features:
- Automatic detection of scanned vs. native PDFs
- Table extraction as markdown
- Heading detection using font heuristics
- Page-level extraction with metadata
"""

import logging
import re
import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import pdfplumber
from PIL import Image

logger = logging.getLogger(__name__)


def numeric_density(text: str) -> float:
    """Compute ratio of numeric tokens to total tokens.

    Used as a fallback classifier when pdfplumber table detection isn't available
    (e.g., for OCR'd pages). NRC performance tables typically have ~35% numeric
    density while prose has ~8%.

    Args:
        text: Text to analyze

    Returns:
        Ratio of numeric tokens to total tokens (0.0 to 1.0)
    """
    # Match numbers and test IDs like TL-93-032
    numeric_tokens = len(re.findall(r"\b[\d.]+\b|TL-\d+-\d+", text, re.IGNORECASE))
    total_tokens = max(len(text.split()), 1)
    return numeric_tokens / total_tokens


def classify_content_type(text: str, has_tables: bool) -> str:
    """Classify content as table or prose.

    Uses pdfplumber table detection when available, falls back to numeric
    density heuristic for OCR'd pages or when table detection fails.

    Args:
        text: Extracted text content
        has_tables: Whether pdfplumber detected tables on this page

    Returns:
        "table" or "prose"
    """
    if has_tables:
        return "table"
    # Fallback: high numeric density suggests tabular data
    return "table" if numeric_density(text) > 0.20 else "prose"


@dataclass
class DetectedHeading:
    """A heading detected via font heuristics."""

    text: str
    y_position: float
    page_num: int
    confidence: float  # 0.0-1.0 based on how many heuristics matched


@dataclass
class ExtractedPage:
    """Extracted content from a single PDF page."""

    text: str
    page_num: int  # 1-indexed
    is_ocr: bool
    tables: list[str] = field(default_factory=list)  # Markdown-formatted tables
    headings: list[DetectedHeading] = field(default_factory=list)
    content_type: str = "prose"  # "table" | "prose" - for scorer routing


class PDFExtractor:
    """
    Extract text and structure from PDF files.

    Usage
    -----
    extractor = PDFExtractor()
    pages = extractor.extract(Path("document.pdf"))
    for page in pages:
        print(f"Page {page.page_num}: {len(page.text)} chars, {len(page.tables)} tables")
    """

    def __init__(
        self,
        ocr_threshold: float = 0.10,
        tesseract_lang: str = "eng",
        tesseract_config: str = "--psm 6",
    ) -> None:
        """
        Args:
            ocr_threshold: If less than this fraction of pages have extractable text,
                          treat the PDF as scanned and use OCR.
            tesseract_lang: Language for tesseract OCR.
            tesseract_config: Config string for tesseract (--psm 6 = uniform block).
        """
        self.ocr_threshold = ocr_threshold
        self.tesseract_lang = tesseract_lang
        self.tesseract_config = tesseract_config

    def extract(
        self,
        pdf_path: Path,
        on_page: Optional[Callable[["ExtractedPage", int], None]] = None,
    ) -> list[ExtractedPage]:
        """
        Extract all pages from a PDF.

        Automatically detects whether to use native extraction or OCR.
        Returns a list of ExtractedPage objects, one per page.

        Args:
            pdf_path: Path to the PDF file.
            on_page: Optional callback invoked after each page is extracted.
                     Receives (page: ExtractedPage, total_pages: int).
        """
        pdf_path = Path(pdf_path)
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF not found: {pdf_path}")

        is_scanned = self._is_scanned(pdf_path)
        logger.info(
            f"Extracting {pdf_path.name}: {'OCR' if is_scanned else 'native'} mode"
        )

        if is_scanned:
            return self._extract_ocr(pdf_path, on_page=on_page)
        else:
            return self._extract_native(pdf_path, on_page=on_page)

    def _is_scanned(self, pdf_path: Path) -> bool:
        """
        Heuristic: if <10% of pages contain extractable text, use OCR.

        Checks the first 10 pages (or all pages if fewer) to make the determination.
        """
        try:
            with pdfplumber.open(pdf_path) as pdf:
                pages_to_check = min(len(pdf.pages), 10)
                pages_with_text = 0

                for i in range(pages_to_check):
                    page = pdf.pages[i]
                    text = page.extract_text() or ""
                    # Consider a page to have text if it has >50 non-whitespace chars
                    if len(text.strip()) > 50:
                        pages_with_text += 1

                ratio = pages_with_text / pages_to_check if pages_to_check > 0 else 0
                return ratio < self.ocr_threshold
        except Exception as e:
            logger.warning(f"Error checking if scanned, assuming native: {e}")
            return False

    def _extract_native(
        self,
        pdf_path: Path,
        on_page: Optional[Callable[["ExtractedPage", int], None]] = None,
    ) -> list[ExtractedPage]:
        """Extract text from a native (text-based) PDF using pdfplumber.

        Uses table-first extraction: tables are detected first and their regions
        are excluded from plain text extraction to avoid duplicating table data
        in a flattened format that loses column structure.
        """
        pages = []

        with pdfplumber.open(pdf_path) as pdf:
            total_pages = len(pdf.pages)
            for i, page in enumerate(pdf.pages):
                page_num = i + 1

                # Detect tables first
                found_tables = page.find_tables()
                tables_md = self._extract_tables(page)

                # Determine content type based on table presence
                has_tables = bool(found_tables)
                content_type = "table" if has_tables else "prose"

                # Extract text, excluding table regions to avoid duplication
                if has_tables:
                    table_bboxes = [t.bbox for t in found_tables]
                    text = self._extract_text_excluding_regions(page, table_bboxes)
                else:
                    text = page.extract_text() or ""

                # Detect headings using font heuristics
                headings = self._detect_headings(page, page_num)

                ep = ExtractedPage(
                    text=text,
                    page_num=page_num,
                    is_ocr=False,
                    tables=tables_md,
                    headings=headings,
                    content_type=content_type,
                )
                pages.append(ep)

                if on_page is not None:
                    on_page(ep, total_pages)

        return pages

    def _extract_text_excluding_regions(
        self, page, exclude_bboxes: list[tuple[float, float, float, float]]
    ) -> str:
        """Extract text while excluding specified bounding box regions.

        Used to exclude table regions from text extraction so table data
        isn't duplicated in flattened form.

        Args:
            page: pdfplumber page object
            exclude_bboxes: List of (x0, y0, x1, y1) bounding boxes to exclude

        Returns:
            Extracted text with excluded regions filtered out
        """
        if not exclude_bboxes:
            return page.extract_text() or ""

        def not_in_excluded_region(obj):
            """Filter function to exclude objects within any excluded bbox."""
            obj_x0 = obj.get("x0", 0)
            obj_y0 = obj.get("top", 0)
            obj_x1 = obj.get("x1", 0)
            obj_y1 = obj.get("bottom", 0)

            for bbox in exclude_bboxes:
                bx0, by0, bx1, by1 = bbox
                # Check if object center is within the excluded region
                obj_cx = (obj_x0 + obj_x1) / 2
                obj_cy = (obj_y0 + obj_y1) / 2
                if bx0 <= obj_cx <= bx1 and by0 <= obj_cy <= by1:
                    return False
            return True

        # Filter out characters within excluded regions
        filtered_page = page.filter(not_in_excluded_region)
        return filtered_page.extract_text() or ""

    def _extract_ocr(
        self,
        pdf_path: Path,
        on_page: Optional[Callable[["ExtractedPage", int], None]] = None,
    ) -> list[ExtractedPage]:
        """Extract text from a scanned PDF using OCR."""
        try:
            import pytesseract
            from pdf2image import convert_from_path
        except ImportError as e:
            raise ImportError(
                "OCR dependencies not installed. Run: pip install pytesseract pdf2image"
            ) from e

        pages = []

        # Convert PDF pages to images
        images = convert_from_path(pdf_path, dpi=300)
        total_pages = len(images)

        for i, image in enumerate(images):
            page_num = i + 1

            # Run OCR
            text = pytesseract.image_to_string(
                image, lang=self.tesseract_lang, config=self.tesseract_config
            )

            # Post-process OCR text
            text = self._postprocess_ocr(text)

            content_type = classify_content_type(text, has_tables=False)

            ep = ExtractedPage(
                text=text,
                page_num=page_num,
                is_ocr=True,
                tables=[],
                headings=[],
                content_type=content_type,
            )
            pages.append(ep)

            if on_page is not None:
                on_page(ep, total_pages)

        return pages

    def _extract_tables(self, page) -> list[str]:
        """Extract tables from a page and convert to markdown format."""
        tables_md = []

        try:
            tables = page.extract_tables()
            for table in tables:
                if not table or not table[0]:
                    continue

                md_lines = []

                # Header row
                header = table[0]
                header_clean = [str(cell or "").strip().replace("\n", " ") for cell in header]
                md_lines.append("| " + " | ".join(header_clean) + " |")
                md_lines.append("| " + " | ".join(["---"] * len(header)) + " |")

                # Data rows
                for row in table[1:]:
                    row_clean = [str(cell or "").strip().replace("\n", " ") for cell in row]
                    md_lines.append("| " + " | ".join(row_clean) + " |")

                tables_md.append("\n".join(md_lines))

        except Exception as e:
            logger.warning(f"Error extracting tables: {e}")

        return tables_md

    def _detect_headings(self, page, page_num: int) -> list[DetectedHeading]:
        """
        Detect headings using font heuristics.

        Detection rules:
        1. Font size > 1.2x median font size on page
        2. Bold weight (fontname contains 'Bold' or 'Heavy')
        3. ALL CAPS text of 3-50 chars
        4. Numbered patterns: "Section X.Y", "Chapter N", "X.Y.Z Title"
        5. Line is short (<100 chars) and isolated
        """
        headings = []

        try:
            chars = page.chars
            if not chars:
                return []

            # Get font sizes and calculate median
            font_sizes = [c.get("size", 10) for c in chars if c.get("size")]
            if not font_sizes:
                return []

            median_size = statistics.median(font_sizes)

            # Group characters into lines by y-position
            lines = self._group_chars_into_lines(chars)

            for line_chars, y_pos in lines:
                line_text = "".join(c.get("text", "") for c in line_chars).strip()
                if not line_text or len(line_text) < 3:
                    continue

                confidence = 0.0
                matches = 0

                # Get line properties
                line_sizes = [c.get("size", 10) for c in line_chars if c.get("size")]
                avg_size = statistics.mean(line_sizes) if line_sizes else median_size
                fontnames = [c.get("fontname", "") for c in line_chars]

                # Rule 1: Larger font size
                if avg_size > median_size * 1.2:
                    matches += 1

                # Rule 2: Bold font
                if any("Bold" in fn or "Heavy" in fn for fn in fontnames):
                    matches += 1

                # Rule 3: ALL CAPS (3-50 chars)
                if (
                    3 <= len(line_text) <= 50
                    and line_text.isupper()
                    and line_text.replace(" ", "").isalpha()
                ):
                    matches += 1

                # Rule 4: Numbered section pattern
                section_patterns = [
                    r"^(Section|SECTION)\s+\d+(\.\d+)*",
                    r"^(Chapter|CHAPTER)\s+\d+",
                    r"^\d+(\.\d+)+\s+[A-Z]",
                    r"^[A-Z]\.\d+(\.\d+)*\s+",
                ]
                for pattern in section_patterns:
                    if re.match(pattern, line_text):
                        matches += 2  # Stronger signal
                        break

                # Rule 5: Short line (likely a title, not body text)
                if len(line_text) < 100:
                    matches += 0.5

                # Calculate confidence
                if matches >= 2:
                    confidence = min(matches / 4.0, 1.0)
                    headings.append(
                        DetectedHeading(
                            text=line_text[:200],  # Truncate very long headings
                            y_position=y_pos,
                            page_num=page_num,
                            confidence=confidence,
                        )
                    )

        except Exception as e:
            logger.warning(f"Error detecting headings on page {page_num}: {e}")

        # Sort by y-position (top to bottom)
        headings.sort(key=lambda h: h.y_position)
        return headings

    def _group_chars_into_lines(
        self, chars: list[dict], y_tolerance: float = 3.0
    ) -> list[tuple[list[dict], float]]:
        """Group characters into lines based on y-position."""
        if not chars:
            return []

        # Sort by y-position (top of char), then x-position
        sorted_chars = sorted(chars, key=lambda c: (c.get("top", 0), c.get("x0", 0)))

        lines = []
        current_line = [sorted_chars[0]]
        current_y = sorted_chars[0].get("top", 0)

        for char in sorted_chars[1:]:
            char_y = char.get("top", 0)

            if abs(char_y - current_y) <= y_tolerance:
                current_line.append(char)
            else:
                # New line
                if current_line:
                    lines.append((current_line, current_y))
                current_line = [char]
                current_y = char_y

        if current_line:
            lines.append((current_line, current_y))

        return lines

    def _postprocess_ocr(self, text: str) -> str:
        """Clean up OCR output."""
        # Fix common OCR artifacts
        text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)  # Fix hyphenation
        text = re.sub(r"\n{3,}", "\n\n", text)  # Normalize blank lines
        text = re.sub(r"[ \t]+", " ", text)  # Normalize whitespace
        text = re.sub(r"[^\x00-\x7F]+", "", text)  # Remove non-ASCII artifacts

        return text.strip()

    def get_extraction_mode(self, pages: list[ExtractedPage]) -> str:
        """Determine the extraction mode used for a set of pages."""
        if not pages:
            return "unknown"

        ocr_count = sum(1 for p in pages if p.is_ocr)

        if ocr_count == 0:
            return "native"
        elif ocr_count == len(pages):
            return "ocr"
        else:
            return "mixed"
