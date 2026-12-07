"""large_pdf.py (FLT-985): a call naming its pages reads a PDF over upstream's 50 MB URL cap.

The case, 2026-12-03 and 2026-12-06: drawing sets of 57 to 243 MB were refused at the fetch ("PDF at URL exceeds 50
MB size limit") by extract_pdf_document and count_pdf_page_chars alike, so no seat could view their pages. Upstream is
stubbed and the download is a fake stream of zero bytes: these tests pin the cap each call fetches under and what a
refusal tells the caller.
"""

import sys
import threading
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import large_pdf  # noqa: E402
import page_counts  # noqa: E402
from bounded_extract import MAX_RENDER_PAGES, bound_page_images  # noqa: E402

MB = 1024 * 1024
CHUNK = 65536


class FakeResponse:
    def __init__(self, size):
        self.size = size
        self.read = 0

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def raise_for_status(self):
        pass

    def iter_bytes(self, chunk_size=CHUNK):
        sent = 0
        while sent < self.size:
            n = min(chunk_size, self.size - sent)
            sent += n
            self.read = sent
            yield b"\0" * n


def _loader(size, served):
    def stream(url):
        served.append(FakeResponse(size))
        return served[-1]

    return large_pdf.make_load_from_url(lambda data, source: data, stream=stream)


def _extract(size, served):
    """An upstream extract_pdf_document stub that fetches through the patched loader, wrapped as auth_app wraps it."""
    load = _loader(size, served)

    def upstream(**kwargs):
        data = load(kwargs["pdf_url"])
        return {"total_pages": 200, "bytes": len(data)}, [], []

    return bound_page_images(large_pdf.allow_large_for_named_pages(upstream))


def test_the_defaults_are_upstreams_cap_and_three_hundred_mb_for_ten_pages():
    assert large_pdf.SMALL_URL_BYTES == 50 * MB
    assert large_pdf.MAX_LARGE_URL_BYTES == 300 * MB
    assert large_pdf.MAX_LARGE_PAGES == 10 == MAX_RENDER_PAGES
    assert large_pdf.url_cap() == 50 * MB


def test_a_154_mb_set_is_read_when_the_call_names_its_pages():
    """MUST_FAIL before FLT-985: upstream refused any file over 50 MB, pages named or not."""
    served = []
    doc, _, _ = _extract(154 * MB, served)(pdf_url="https://example.com/a.pdf", pages=[1, 2, 3])
    assert doc["bytes"] == 154 * MB
    assert large_pdf.url_cap() == 50 * MB  # the cap is the call's, not left behind for the next


def test_a_call_naming_no_pages_keeps_50_mb_and_says_how_to_read_the_file():
    served = []
    with pytest.raises(ValueError) as err:
        _extract(51 * MB, served)(pdf_url="https://example.com/a.pdf")
    msg = str(err.value)
    assert msg.startswith("PDF at URL exceeds 50 MB size limit")
    assert "at most 10 pages=[...]" in msg and "300 MB" in msg
    assert served[0].read <= 50 * MB + CHUNK  # the fetch stops at the cap, it does not download the rest


def test_a_call_naming_more_than_ten_pages_keeps_50_mb():
    served = []
    with pytest.raises(ValueError, match="exceeds 50 MB"):
        _extract(60 * MB, served)(pdf_url="https://example.com/a.pdf", pages=list(range(1, 12)))


def test_a_page_image_call_cut_to_ten_pages_reads_the_large_file():
    """bound_page_images cuts a rendering call to 10 pages before the large-file wrapper sees it."""
    served = []
    doc, _, _ = _extract(100 * MB, served)(pdf_url="https://example.com/a.pdf", pages=list(range(1, 16)),
                                           render_page_images=True)
    assert doc["bytes"] == 100 * MB and doc["truncated"] is True


def test_over_300_mb_is_refused_even_for_named_pages():
    served = []
    with pytest.raises(ValueError) as err:
        _extract(301 * MB, served)(pdf_url="https://example.com/a.pdf", pages=[4])
    assert str(err.value) == "PDF at URL exceeds 300 MB size limit"


def test_the_cap_is_per_thread():
    """A concurrent call in another thread (extract_usage_chart, the bill series) keeps the 50 MB cap."""
    seen = {}

    def upstream(**kwargs):
        t = threading.Thread(target=lambda: seen.setdefault("other", large_pdf.url_cap()))
        t.start()
        t.join()
        seen["own"] = large_pdf.url_cap()
        return {}, [], []

    large_pdf.allow_large_for_named_pages(upstream)(pdf_url="u", pages=[1])
    assert seen == {"own": 300 * MB, "other": 50 * MB}


def test_install_patches_the_loader_upstream_looks_up():
    class IoUtils:
        _MAX_URL_BYTES = 50 * MB

        @staticmethod
        def _ensure_pdf_bytes(data, source):
            return data

        @staticmethod
        def _load_from_url(url):
            raise AssertionError("upstream's loader still in place")

    large_pdf.install(IoUtils)
    assert IoUtils._load_from_url.__module__ == "large_pdf"


def test_count_pdf_page_chars_counts_a_large_set():
    assert page_counts.MAX_PDF_BYTES == 300 * MB
