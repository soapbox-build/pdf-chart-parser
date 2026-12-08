"""Read named pages of a PDF over upstream's 50 MB URL cap (FLT-985).

The case, 2026-12-03 and 2026-12-06: drawing sets of 57 to 243 MB (an architectural set of 154 MB and 196 pages, a
mechanical set of 243 MB) could not be read by any seat. extract_pdf_document and count_pdf_page_chars refused them at
the fetch ("PDF at URL exceeds 50 MB size limit"), get_document_file returns a file whole only up to 20 MB, and the
scanned sets have no extracted text. The document-coverage gate needs every page viewed, so a coordinator rendered the
pages by hand, and on one run the renders pushed the sandbox over its checkpoint cap.

The 50 MB was upstream's pathological-input guard (io_utils._MAX_URL_BYTES), sized when the instance was 2 GiB and ran
extractions without limit. It is now 8 GiB and runs one extraction at a time (bounded_extract.py), and the cost of a
call that names its pages is the pages it reads, not the file: OCR, layout analysis and page images all run on the
selected pages only. So:
(a) extract_pdf_document fetches a file up to MAX_LARGE_URL_BYTES (300 MB, PDF_MAX_LARGE_URL_BYTES) when the call names
    at most MAX_LARGE_PAGES pages (10, PDF_MAX_LARGE_PAGES), the same 10 a page-image call reads;
(b) a call that names no pages, or more than 10, keeps upstream's 50 MB, and the refusal says how to read the file;
(c) count_pdf_page_chars, which returns counts and renders nothing, fetches up to MAX_LARGE_URL_BYTES.
"""

from __future__ import annotations

import functools
import os
import threading

try:
    import httpx

    _HTTP_STATUS_ERROR, _HTTP_REQUEST_ERROR = httpx.HTTPStatusError, httpx.RequestError
except ImportError:  # a test that passes its own stream needs no httpx; `except ()` catches nothing
    httpx = None
    _HTTP_STATUS_ERROR = _HTTP_REQUEST_ERROR = ()

MB = 1024 * 1024
SMALL_URL_BYTES = 50 * MB  # upstream's io_utils._MAX_URL_BYTES
MAX_LARGE_URL_BYTES = int(os.environ.get("PDF_MAX_LARGE_URL_BYTES", str(300 * MB)))
MAX_LARGE_PAGES = int(os.environ.get("PDF_MAX_LARGE_PAGES", "10"))

_call = threading.local()  # the URL cap of THIS thread's current extraction


def url_cap() -> int:
    return getattr(_call, "url_bytes", SMALL_URL_BYTES)


def over_cap_message(cap: int) -> str:
    message = f"PDF at URL exceeds {cap // MB} MB size limit"
    if cap < MAX_LARGE_URL_BYTES:
        message += (
            f"; a call naming at most {MAX_LARGE_PAGES} pages=[...] reads a file up to {MAX_LARGE_URL_BYTES // MB} MB, "
            "so read a large file a page range at a time (count_pdf_page_chars gives its page count)"
        )
    return message


def _httpx_stream(url: str):
    return httpx.stream("GET", url, timeout=30, follow_redirects=True)


def make_load_from_url(ensure_pdf_bytes, stream=_httpx_stream):
    """Upstream's io_utils._load_from_url with the cap read per call (url_cap) instead of its module constant."""

    def _load_from_url(url: str) -> bytes:
        cap = url_cap()
        try:
            with stream(url) as resp:
                resp.raise_for_status()
                chunks: list[bytes] = []
                total = 0
                for chunk in resp.iter_bytes(chunk_size=65536):
                    total += len(chunk)
                    if total > cap:
                        raise ValueError(over_cap_message(cap))
                    chunks.append(chunk)
                data = b"".join(chunks)
        except _HTTP_STATUS_ERROR as exc:
            raise ValueError(f"HTTP error fetching PDF: {exc}") from exc
        except _HTTP_REQUEST_ERROR as exc:
            raise ValueError(f"Network error fetching PDF: {exc}") from exc
        return ensure_pdf_bytes(data, f"URL '{url}'")

    return _load_from_url


def allow_large_for_named_pages(original):
    """Wrap upstream's extract_pdf_document: a call naming 1 to MAX_LARGE_PAGES pages fetches up to MAX_LARGE_URL_BYTES."""

    @functools.wraps(original)
    def extract_pdf_document(**kwargs):
        pages = kwargs.get("pages")
        distinct = set(p for p in pages or [] if isinstance(p, int) and p >= 1)
        if not distinct or len(distinct) > MAX_LARGE_PAGES:
            return original(**kwargs)
        _call.url_bytes = MAX_LARGE_URL_BYTES
        try:
            return original(**kwargs)
        finally:
            del _call.url_bytes

    return extract_pdf_document


def install(io_utils) -> None:
    """Patch upstream's io_utils: load_pdf_bytes looks _load_from_url up there at call time."""
    io_utils._load_from_url = make_load_from_url(io_utils._ensure_pdf_bytes)
