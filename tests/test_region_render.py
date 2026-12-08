"""render_pdf_region (FLT-985): one region of one page at up to 400 dpi.

The case, 2026-12-07: a 37.9 MB drawing whose vector parking table could not be read at 200 dpi whole-page, since a
36 by 24 inch sheet at 200 dpi is scaled down until its text is lost. PyMuPDF is not installed in CI, so a fake page
records the clip and dpi it is asked for and sizes its pixmap as PyMuPDF does (points times dpi over 72); the
Dockerfile renders a real 36 by 24 inch page with 6 pt text at build time.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import region_render as rr  # noqa: E402

SHEET = (0.0, 0.0, 2592.0, 1728.0)  # 36 by 24 inches, in points
CORNER = [2304.0, 1584.0, 2592.0, 1728.0]  # the bottom-right 4 by 2 inches, where a title block or schedule sits


class Rect:
    def __init__(self, r):
        self.x0, self.y0, self.x1, self.y1 = r


class Pixmap:
    def __init__(self, clip, dpi):
        self.width = round((clip[2] - clip[0]) * dpi / 72)
        self.height = round((clip[3] - clip[1]) * dpi / 72)

    def tobytes(self, kind):
        assert kind == "png"
        return b"\x89PNG fake"


class Page:
    def __init__(self, rect=SHEET):
        self.rect = Rect(rect)
        self.asked = []

    def get_pixmap(self, clip, dpi):
        self.asked.append((tuple(clip), dpi))
        return Pixmap(clip, dpi)


class Doc(list):
    closed = False

    def close(self):
        self.closed = True


class ToolManager:
    def __init__(self):
        self.tools = {}

    def add_tool(self, fn, name, description):
        self.tools[name] = fn


class StubMCP:
    def __init__(self):
        self._tool_manager = ToolManager()


def tool(doc):
    mcp = StubMCP()
    rr.register_region_render(mcp, fetch=lambda url: b"%PDF", opener=lambda data: doc, image=lambda png: ("image", png))
    return mcp._tool_manager.tools[rr.TOOL_NAME]


def test_MUST_FAIL_a_corner_of_a_36_by_24_sheet_renders_at_300_dpi_as_bbox_times_dpi_over_72():
    """Before FLT-985 no tool rendered a region, and a page rendered at no more than 200 dpi."""
    page = Page()
    doc = Doc([page])
    info, img = tool(doc)(pdf_url="https://x.test/a.pdf", page=1, bbox=CORNER, dpi=300)
    assert (info["width_px"], info["height_px"]) == (288 * 300 / 72, 144 * 300 / 72) == (1200, 600)
    assert info["dpi"] == 300 and info["bbox_pt"] == CORNER and "notes" not in info
    assert page.asked == [(tuple(CORNER), 300)]
    assert img == ("image", b"\x89PNG fake") and doc.closed


def test_400_dpi_is_the_cap_and_the_notes_say_so():
    info, _ = tool(Doc([Page()]))(pdf_url="u", page=1, bbox=CORNER, dpi=600)
    assert info["dpi"] == 400 and (info["width_px"], info["height_px"]) == (1600, 800)
    assert "not the 600 requested" in info["notes"][0]


def test_a_whole_sheet_at_400_dpi_is_lowered_to_the_pixel_cap():
    clip, dpi, notes = rr.plan_region(SHEET, list(SHEET), 400)
    assert (2592 * dpi / 72) * (1728 * dpi / 72) <= rr.MAX_REGION_PIXELS
    assert dpi < 400 and "16,000,000 pixels" in notes[0]


def test_a_bbox_past_the_edge_is_clipped_and_said():
    clip, dpi, notes = rr.plan_region(SHEET, [2500, 1700, 2700, 1800], 300)
    assert clip == (2500.0, 1700.0, 2592.0, 1728.0) and "clipped" in notes[0]


@pytest.mark.parametrize("bbox, words", [
    ([10, 10, 5, 20], "is empty"),
    ([3000, 10, 3100, 20], "lies outside the page, which is 2592 by 1728 points"),
    ([1, 2, 3], "[x0, y0, x1, y1]"),
])
def test_a_bad_bbox_is_refused_naming_what_is_wrong(bbox, words):
    with pytest.raises(ValueError) as err:
        tool(Doc([Page()]))(pdf_url="u", page=1, bbox=bbox)
    assert words in str(err.value)


def test_a_page_outside_the_document_is_refused():
    doc = Doc([Page(), Page()])
    with pytest.raises(ValueError, match="page 3 is outside the document's 1 to 2"):
        tool(doc)(pdf_url="u", page=3, bbox=CORNER)
    assert doc.closed


def test_a_png_over_18_mb_is_refused(monkeypatch):
    monkeypatch.setattr(Pixmap, "tobytes", lambda self, kind: b"\0" * (rr.MAX_PNG_BYTES + 1))
    with pytest.raises(ValueError, match="over this tool's 18 MB: ask a smaller bbox or a lower dpi"):
        tool(Doc([Page()]))(pdf_url="u", page=1, bbox=CORNER)
