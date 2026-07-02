"""Document loading helpers for text, Markdown, PDF, and DOCX files."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List


SUPPORTED_EXTENSIONS = {".txt", ".md", ".pdf", ".docx"}


@dataclass
class Document:
    """A loaded document before chunking."""

    text: str
    source: str
    metadata: dict


def _read_text_file(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")


def _read_pdf(path: Path) -> str:
    try:
        from pypdf import PdfReader
    except Exception as exc:  # pragma: no cover - optional dependency guard
        raise ImportError("Install pypdf to parse PDF files: pip install pypdf") from exc

    reader = PdfReader(str(path))
    pages = []
    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            pages.append(f"\n[Page {page_number}]\n{text}")
    return "\n".join(pages)


def _read_docx(path: Path) -> str:
    try:
        import docx
    except Exception as exc:  # pragma: no cover - optional dependency guard
        raise ImportError("Install python-docx to parse DOCX files: pip install python-docx") from exc

    document = docx.Document(str(path))
    return "\n".join(paragraph.text for paragraph in document.paragraphs)


def load_document(path: str | Path) -> Document:
    """Load one supported document into a Document object."""

    file_path = Path(path)
    suffix = file_path.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '{suffix}'. Supported: {sorted(SUPPORTED_EXTENSIONS)}"
        )

    if suffix in {".txt", ".md"}:
        text = _read_text_file(file_path)
    elif suffix == ".pdf":
        text = _read_pdf(file_path)
    else:
        text = _read_docx(file_path)

    return Document(
        text=text.strip(),
        source=file_path.name,
        metadata={"path": str(file_path), "extension": suffix},
    )


def load_documents(directory: str | Path) -> List[Document]:
    """Load all supported files from a directory recursively."""

    root = Path(directory)
    if not root.exists():
        raise FileNotFoundError(f"Document directory not found: {root}")

    documents: list[Document] = []
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
            doc = load_document(path)
            if doc.text:
                documents.append(doc)
    return documents


def load_documents_from_paths(paths: Iterable[str | Path]) -> List[Document]:
    """Load documents from explicit file paths."""

    return [load_document(path) for path in paths]
