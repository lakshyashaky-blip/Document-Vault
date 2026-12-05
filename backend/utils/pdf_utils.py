import re

from pypdf import PdfReader


class PDFExtractionError(Exception):
    pass


def extract_pages(file_path: str):
    """
    Returns a list of {"page": int, "text": str} for every page in the PDF,
    plus the total page count.
    """
    try:
        reader = PdfReader(file_path)
    except Exception as exc:
        raise PDFExtractionError(f"Could not read PDF: {exc}")

    if reader.is_encrypted:
        try:
            reader.decrypt("")
        except Exception:
            raise PDFExtractionError("PDF is password-protected and could not be opened")

    pages = []
    for i, page in enumerate(reader.pages):
        try:
            text = page.extract_text() or ""
        except Exception:
            text = ""
        pages.append({"page": i + 1, "text": text.strip()})

    return pages, len(reader.pages)


# ---------------------------------------------------------------------------
# Sentence-aware chunking
# ---------------------------------------------------------------------------

# Sentence boundary: ., ! or ? (optionally followed by closing quotes/brackets),
# then whitespace, then something that looks like the start of a new sentence.
_SENTENCE_END = re.compile(r'(?<=[.!?])["\')\]]*\s+(?=["\'(\[]?[A-Z0-9])')
_BULLET_START = re.compile(r"^\s*([\u2022\u25cf\u25aa\-\*\u2013]|\d{1,3}[.)]|[a-zA-Z][.)])\s+")
_SHORT_LINE = 45  # lines shorter than this (headings, table rows) stay on their own


def _paragraph_units(paragraph: str):
    """
    pypdf returns text with hard line wraps. Re-join wrapped prose lines, but keep
    short lines (headings, table rows, "Label: value" lines) and bullets separate.
    """
    units, buf, last_len = [], "", 0
    for raw in paragraph.split("\n"):
        line = raw.strip()
        if not line:
            continue
        if buf and (last_len < _SHORT_LINE or _BULLET_START.match(line)):
            units.append(buf)
            buf = ""
        buf = f"{buf} {line}" if buf else line
        last_len = len(line)
    if buf:
        units.append(buf)
    return units


def split_sentences(text: str):
    """Split extracted page text into sentence-like units (never empty strings)."""
    text = re.sub(r"[ \t\u00a0]+", " ", text.replace("\r\n", "\n"))
    sentences = []
    for paragraph in re.split(r"\n\s*\n", text):
        for unit in _paragraph_units(paragraph):
            sentences.extend(s.strip() for s in _SENTENCE_END.split(unit) if s and s.strip())
    return sentences


def _hard_split(sentence: str, limit: int):
    """A 'sentence' longer than the chunk size (tables, run-ons): cut at word boundaries."""
    if len(sentence) <= limit:
        return [sentence]
    pieces, current = [], ""
    for word in sentence.split(" "):
        if current and len(current) + 1 + len(word) > limit:
            pieces.append(current)
            current = word
        else:
            current = f"{current} {word}" if current else word
        while len(current) > limit:  # a single giant "word"
            pieces.append(current[:limit])
            current = current[limit:]
    if current:
        pieces.append(current)
    return pieces


def _overlap_tail(sentences, overlap: int):
    """Trailing whole sentences (up to ~overlap characters) to repeat in the next chunk."""
    if overlap <= 0 or not sentences:
        return [], 0
    tail, total = [], 0
    for s in reversed(sentences):
        if total + len(s) + 1 > overlap:
            break
        tail.insert(0, s)
        total += len(s) + 1
    if not tail and len(sentences[-1]) <= overlap * 2:
        # Last sentence is a bit longer than the overlap budget, but repeating it
        # is still better than starting the next chunk with no shared context.
        tail, total = [sentences[-1]], len(sentences[-1]) + 1
    return tail, total


def chunk_text(pages, chunk_size=800, overlap=150):
    """
    Sentence-aware, overlapping chunking.

    - Chunks are built from whole sentences (up to ~chunk_size characters), so a
      chunk never starts or ends in the middle of a sentence.
    - Consecutive chunks share ~`overlap` characters of trailing sentences, so an
      answer sitting on a boundary is still fully visible in at least one chunk.
    - Chunks never span pages, so every chunk has one exact page number to cite.

    Returns list of {"page": int, "chunk_index": int, "text": str}
    """
    chunks = []
    global_index = 0

    for p in pages:
        text = (p.get("text") or "").strip()
        if not text:
            continue

        current, current_len, has_new = [], 0, False

        def flush():
            nonlocal global_index
            chunks.append({"page": p["page"], "chunk_index": global_index, "text": " ".join(current)})
            global_index += 1

        for sentence in split_sentences(text):
            for piece in _hard_split(sentence, chunk_size):
                if current and has_new and current_len + len(piece) + 1 > chunk_size:
                    flush()
                    current, current_len = _overlap_tail(current, overlap)
                    has_new = False
                if current and not has_new and current_len + len(piece) + 1 > chunk_size:
                    current, current_len = [], 0  # overlap + piece too big: drop the overlap
                current.append(piece)
                current_len += len(piece) + 1
                has_new = True

        if current and has_new:
            flush()

    return chunks
