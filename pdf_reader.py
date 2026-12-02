"""Read PDFs, run Tesseract OCR on scanned pages, and search matching text."""

import os
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from threading import Lock

import pymupdf
import pytesseract
from PIL import Image
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


pdf_lock = Lock()  # PyMuPDF and pytesseract globals must not overlap across threads.

TOKEN_RE = re.compile(r"(?u)\b\w+\b")
QUERY_STOP_WORDS = ENGLISH_STOP_WORDS | {
    "does", "did", "doing", "tell", "explain", "define",
    "s", "t", "d", "m", "ll", "ve", "re",
}


class RequestError(Exception):
    """User-facing error with an HTTP status code."""

    def __init__(self, message, status=400):
        super().__init__(message)
        self.status = status


def tokenize(text):
    return TOKEN_RE.findall(text.lower())


def query_terms(question):
    """Extract unique meaningful words from a question."""
    return [token for token in dict.fromkeys(tokenize(question)) if token not in QUERY_STOP_WORDS]


def normalize_for_match(text):
    return " ".join(tokenize(text))


def term_variants(term, vocabulary):
    """Include singular/plural/verb forms of a word that appear in the PDF."""
    variants = [term]
    if len(term) < 4:
        return variants
    candidates = {
        term + "s", term + "es", term + "ed", term + "ing", term + "d", term + "er", term + "ers",
    }
    if term.endswith("y"):
        candidates.add(term[:-1] + "ies")
    if term.endswith("ies"):
        candidates.add(term[:-3] + "y")
    if term.endswith("s"):
        candidates.add(term[:-1])
    if term.endswith("es"):
        candidates.add(term[:-2])
    if term.endswith("ed"):
        candidates.update((term[:-2], term[:-1]))
    if term.endswith("ing"):
        candidates.update((term[:-3], term[:-3] + "e"))
    for candidate in sorted(candidates):
        if candidate in vocabulary and candidate != term:
            variants.append(candidate)
    return variants


@dataclass
class Passage:
    page: int
    text: str


@dataclass
class Document:
    pages: list[str]
    passages: list[Passage]
    vectorizer: TfidfVectorizer
    matrix: csr_matrix

    def retrieve(self, question):
        """Return top matching passages plus surrounding document context."""
        terms = query_terms(question)
        expanded = [v for t in terms for v in term_variants(t, self.vectorizer.vocabulary_)]
        query_text = " ".join(expanded) if expanded else question
        query = self.vectorizer.transform([query_text])
        scores = cosine_similarity(query, self.matrix)[0]
        ranked = scores.argsort(kind="stable")[::-1]
        selected = [self.passages[i] for i in ranked[:12] if scores[i] > 0]
        total_chars = sum(len(p.text) for p in selected)
        seen = {(p.page, p.text) for p in selected}
        for passage in self.passages:
            if len(selected) >= 24 or total_chars >= 45_000:
                break
            key = (passage.page, passage.text)
            if key not in seen:
                seen.add(key)
                selected.append(passage)
                total_chars += len(passage.text)
        return selected


def find_tesseract():
    """Find tesseract.exe from .env, PATH, or standard Windows install folders."""
    configured = os.getenv("TESSERACT_CMD", "").strip()
    if configured and Path(configured).is_file():
        return configured
    on_path = shutil.which("tesseract")
    if on_path:
        return on_path
    candidates = [
        Path(os.getenv("PROGRAMFILES", r"C:\Program Files")) / "Tesseract-OCR" / "tesseract.exe",
        Path(os.getenv("PROGRAMFILES(X86)", r"C:\Program Files (x86)")) / "Tesseract-OCR" / "tesseract.exe",
        Path.home() / "AppData" / "Local" / "Programs" / "Tesseract-OCR" / "tesseract.exe",
        Path.home() / "AppData" / "Local" / "Tesseract-OCR" / "tesseract.exe",
    ]
    for path in candidates:
        if path.is_file():
            return str(path)
    return None


def ocr_page(page, tesseract_cmd):
    """Render a scanned PDF page to an image and read its text with Tesseract OCR."""
    pytesseract.pytesseract.tesseract_cmd = tesseract_cmd
    pix = page.get_pixmap(dpi=250, colorspace=pymupdf.csRGB, alpha=False)
    image = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    lang = os.getenv("TESSERACT_LANG", "").strip() or "eng"
    return " ".join(pytesseract.image_to_string(image, lang=lang).split())


def _clean_pdf_text(text):
    # Replace Private Use Area icon-font glyphs (e.g. FontAwesome phone/mail icons) with spaces.
    cleaned = re.sub(r"[\ue000-\uf8ff]+", " ", text)
    return " ".join(cleaned.split())


def read_pages(data):
    """Extract text from each PDF page, automatically running OCR on scanned pages."""
    if b"%PDF-" not in data[:1024]:
        raise RequestError("This file isn't a valid PDF.")
    try:
        with pdf_lock, pymupdf.open(stream=data, filetype="pdf") as pdf:
            if pdf.needs_pass:
                raise RequestError("This PDF is password-protected. Upload an unlocked copy.")
            tesseract_cmd = None
            tesseract_checked = False
            pages = []
            for page in pdf:
                text = _clean_pdf_text(page.get_text("text"))
                has_images = bool(page.get_images())
                needs_ocr = (not re.search(r"\w", text) and (has_images or bool(page.get_drawings()))) or (
                    has_images and len(text.split()) < 15
                )
                if needs_ocr:
                    if not tesseract_checked:
                        tesseract_cmd = find_tesseract()
                        tesseract_checked = True
                    if tesseract_cmd:
                        try:
                            ocr_text = ocr_page(page, tesseract_cmd)
                            if len(ocr_text.split()) > len(text.split()):
                                text = ocr_text
                        except (OSError, pytesseract.TesseractError):
                            pass
                extra_links = []
                for link in page.get_links():
                    uri = (link.get("uri") or "").strip()
                    if uri.lower().startswith(("tel:", "mailto:")):
                        value = uri.split(":", 1)[1].strip()
                        if value and value not in text:
                            extra_links.append(value)
                if extra_links:
                    text = " ".join([text, *extra_links]).strip()
                pages.append(text)
            return pages
    except (RuntimeError, ValueError, pymupdf.FileDataError) as exc:
        raise RequestError("This PDF could not be read. Try opening and exporting it again.") from exc


def index_pdf(data):
    """Split extracted pages into overlapping passages and build a search index."""
    pages = read_pages(data)
    passages = []
    for page, text in enumerate(pages, start=1):
        words = text.split()
        for start in range(0, len(words), 160):
            chunk = " ".join(words[start:start + 200])
            if re.search(r"\w", chunk):
                passages.append(Passage(page, chunk))
            if start + 200 >= len(words):
                break
    if not passages:
        if find_tesseract() is None:
            raise RequestError("No selectable text was found, and Tesseract OCR is not installed on this system.", 422)
        raise RequestError("No readable text was found in this PDF, even after running Tesseract OCR.", 422)
    vectorizer = TfidfVectorizer(token_pattern=r"(?u)\b\w+\b", sublinear_tf=True)
    matrix = vectorizer.fit_transform(p.text for p in passages)
    return Document(pages, passages, vectorizer, matrix)
