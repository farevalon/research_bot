"""Download open-access PDFs and extract their text (best effort)."""

import io
import logging
from concurrent.futures import ThreadPoolExecutor

import requests
from pypdf import PdfReader

from reserarch_bot.openalex import Paper

log = logging.getLogger(__name__)

MAX_PAGES = 10
MAX_CHARS = 12_000
MAX_PDF_BYTES = 30 * 1024 * 1024
HEADERS = {"User-Agent": "research-bot/0.1 (academic literature digest)"}


def extract_pdf_text(pdf_url: str) -> str:
    """Return the first pages of a PDF as text, or "" if unavailable."""
    try:
        response = requests.get(pdf_url, headers=HEADERS, timeout=40)
        response.raise_for_status()
        content = response.content
        if not content.startswith(b"%PDF") or len(content) > MAX_PDF_BYTES:
            return ""  # Publisher served an HTML landing/paywall page instead
        reader = PdfReader(io.BytesIO(content))
        parts: list[str] = []
        for page in reader.pages[:MAX_PAGES]:
            parts.append(page.extract_text() or "")
            if sum(map(len, parts)) >= MAX_CHARS:
                break
        return " ".join(" ".join(parts).split())[:MAX_CHARS]
    except Exception as exc:  # Network errors, malformed PDFs, ...
        log.info("Full text unavailable for %s: %s", pdf_url, exc)
        return ""


def fetch_full_texts(papers: list[Paper], max_workers: int = 6) -> dict[str, str]:
    """Map paper id -> extracted text for open-access papers with a PDF."""
    targets = [p for p in papers if p.is_open_access and p.pdf_url]
    if not targets:
        return {}
    with ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
        texts = pool.map(lambda p: extract_pdf_text(p.pdf_url), targets)
    return {p.id: text for p, text in zip(targets, texts) if text}
