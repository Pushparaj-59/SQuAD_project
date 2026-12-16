"""Turns an upload or pasted text into plain text, or raises a readable error."""
from io import BytesIO
from pathlib import Path

ALLOWED = {".txt", ".pdf", ".docx"}
MAX_CHARS = 60_000
MAX_QUESTION_CHARS = 300


class InputError(ValueError):
    """The user can fix this. The message is shown on the page."""


def read_upload(filename, data):
    suffix = Path(filename).suffix.lower()
    if suffix not in ALLOWED:
        raise InputError(
            f"'{filename}' is not a supported file type. Upload a .txt, .pdf or .docx file."
        )
    try:
        if suffix == ".txt":
            return data.decode("utf-8-sig")
        if suffix == ".pdf":
            from pypdf import PdfReader
            return "\n".join(p.extract_text() or "" for p in PdfReader(BytesIO(data)).pages)
        from docx import Document
        return "\n".join(p.text for p in Document(BytesIO(data)).paragraphs)
    except Exception as exc:  # parsers raise many types; all mean "unreadable file"
        raise InputError(f"'{filename}' could not be read. It may be damaged.") from exc


def check_inputs(question, document):
    question, document = question.strip(), document.strip()
    if not document:
        raise InputError("The document is empty. Paste some text or upload a file that contains text.")
    if not question:
        raise InputError("Type a question first.")
    if len(question) > MAX_QUESTION_CHARS:
        raise InputError(f"The question is too long (limit {MAX_QUESTION_CHARS} characters).")
    if len(document) > MAX_CHARS:
        raise InputError(f"The document is too long (limit {MAX_CHARS:,} characters).")
    return question, document
