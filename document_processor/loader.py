"""Document loader supporting PDF, TXT, and Markdown files with page-level metadata."""

from pathlib import Path
import pymupdf

from config import ALLOWED_UPLOAD_EXTENSIONS
from utils.logger import get_logger

logger = get_logger(__name__)


def load_pdf(file_path: str | Path) -> list[dict]:
    """Extract non-empty text pages from a PDF file."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF file not found: {path}")

    documents: list[dict] = []
    with pymupdf.open(path) as pdf:
        for page_number, page in enumerate(pdf, start=1):
            text = page.get_text("text").strip()
            if text:
                documents.append(
                    {
                        "text": text,
                        "source": path.name,
                        "page": page_number,
                    }
                )
    logger.info("Loaded PDF '%s' (%d non-empty pages).", path.name, len(documents))
    return documents


def load_text_file(file_path: str | Path, chars_per_page: int = 2500) -> list[dict]:
    """Load a TXT or Markdown file and split into logical pages for citation parity."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Text file not found: {path}")

    raw_text = path.read_text(encoding="utf-8", errors="replace").strip()
    if not raw_text:
        logger.warning("Text file '%s' is empty.", path.name)
        return []

    documents: list[dict] = []
    start = 0
    page_number = 1
    while start < len(raw_text):
        segment = raw_text[start : start + chars_per_page].strip()
        if segment:
            documents.append(
                {
                    "text": segment,
                    "source": path.name,
                    "page": page_number,
                }
            )
            page_number += 1
        start += chars_per_page

    logger.info("Loaded text file '%s' (%d logical pages).", path.name, len(documents))
    return documents


def load_document(file_path: str | Path) -> list[dict]:
    """Load any supported document (.pdf, .txt, .md) into page records."""
    path = Path(file_path)
    suffix = path.suffix.lower()
    if suffix not in ALLOWED_UPLOAD_EXTENSIONS:
        raise ValueError(
            f"Unsupported document extension '{suffix}' for '{path.name}'. "
            f"Supported: {sorted(ALLOWED_UPLOAD_EXTENSIONS)}"
        )
    if suffix == ".pdf":
        return load_pdf(path)
    return load_text_file(path)


def load_folder(folder: str | Path) -> list[dict]:
    """Load all supported documents from a directory."""
    folder_path = Path(folder)
    if not folder_path.exists():
        raise FileNotFoundError(f"Documents folder not found: {folder_path}")

    all_pages: list[dict] = []
    for file_path in sorted(folder_path.iterdir()):
        if file_path.is_file() and file_path.suffix.lower() in ALLOWED_UPLOAD_EXTENSIONS:
            try:
                all_pages.extend(load_document(file_path))
            except Exception as exc:
                logger.error("Failed loading '%s': %s", file_path.name, exc)
    return all_pages
