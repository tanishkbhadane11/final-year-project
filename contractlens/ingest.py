"""Contract ingestion: read a PDF or text file and return clean text.

Character positions in the returned text are what the detector reports,
so the UI can highlight clauses exactly.
"""

import re


class ScannedDocumentError(ValueError):
    """Raised when a PDF has no text layer (OCR is planned for phase 2)."""


def _clean(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace(" ", " ")
    text = re.sub(r"[ \t]+\n", "\n", text)       # trailing spaces
    text = re.sub(r"\n{3,}", "\n\n", text)       # long blank gaps
    return text.strip()


def extract_text(data: bytes, filename: str) -> str:
    """Return the contract text from raw file bytes.

    Supports .pdf (via PyMuPDF) and .txt. Raises ScannedDocumentError when a
    PDF contains no extractable text.
    """
    name = filename.lower()
    if name.endswith(".pdf"):
        import pymupdf  # imported lazily so text-only use needs no PDF library

        with pymupdf.open(stream=data, filetype="pdf") as doc:
            pages = [page.get_text("text") for page in doc]
        text = _clean("\n\n".join(pages))
        if len(text) < 50:
            raise ScannedDocumentError(
                "This PDF has no readable text layer (it looks scanned). "
                "OCR support is planned for the next phase; please upload a digital PDF or a .txt file."
            )
        return text
    if name.endswith(".txt"):
        for enc in ("utf-8", "utf-16", "latin-1"):
            try:
                return _clean(data.decode(enc))
            except UnicodeDecodeError:
                continue
    raise ValueError("Unsupported file type. Please upload a .pdf or .txt contract.")


def extract_text_from_path(path: str) -> str:
    with open(path, "rb") as fh:
        return extract_text(fh.read(), path)
