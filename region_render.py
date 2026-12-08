"""render_pdf_region: one region of one PDF page as a PNG, at up to 400 dpi (FLT-985).

Soapbox's addition, applied by auth_app.py. The case, 2026-12-07: a 37.9 MB two-page drawing whose page 2 is a vector
parking table. Its extracted text is garbled, and extract_pdf_document renders a WHOLE page at no more than 200 dpi
(bounded_extract.py): a 36 by 24 inch sheet is then about 7200 by 4800 pixels, which a model scales down until a dense
schedule cannot be read. So a seat names the region it needs, a bbox in PDF points, and gets that region alone at the
dpi it asks, up to MAX_REGION_DPI: a schedule reads at the size it was drawn.

Bounds, as bounded_extract.py bounds a page render: the dpi is capped at MAX_REGION_DPI (400) and lowered so the region
is at most MAX_REGION_PIXELS (16 million) pixels, and a PNG over MAX_PNG_BYTES (18 MB, upstream's cap on a call's page
images) is refused; each is said in the result's notes or the refusal. The file is fetched under page_counts.fetch_pdf's
cap (large_pdf.MAX_LARGE_URL_BYTES), since one page is rendered whatever the file's size.
"""

from __future__ import annotations

import math
import os

MAX_REGION_DPI = int(os.environ.get("PDF_MAX_REGION_DPI", "400"))
MIN_REGION_DPI = 36
MAX_REGION_PIXELS = int(os.environ.get("PDF_MAX_REGION_PIXELS", str(16_000_000)))
MAX_PNG_BYTES = 18 * 1024 * 1024
MB = 1024 * 1024

TOOL_NAME = "render_pdf_region"
TOOL_DESCRIPTION = (
    "Render one region of one page of a PDF as a PNG, at up to 400 dpi. Use it to read a dense schedule, table or "
    "legend on a drawing sheet that a whole-page image shows too small. pdf_url is an http(s) URL to the file (for "
    "example from get_document_download_url), page is 1-based, bbox is [x0, y0, x1, y1] in PDF points (72 a inch) "
    "from the page's top-left corner, and dpi defaults to 300. The region is clipped to the page; the dpi is lowered "
    "where the region would pass 16 million pixels, and the result's notes say so. Returns the region's size and the "
    "dpi used, then the PNG."
)


def plan_region(page_rect, bbox, dpi) -> tuple[tuple[float, float, float, float], int, list[str]]:
    """The clip (the bbox inside the page), the dpi to render it at, and what was changed, said in notes."""
    px0, py0, px1, py1 = (float(v) for v in page_rect)
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        raise ValueError("bbox is [x0, y0, x1, y1] in PDF points from the page's top-left corner")
    bx0, by0, bx1, by1 = (float(v) for v in bbox)
    if not (bx1 > bx0 and by1 > by0):
        raise ValueError(f"bbox {list(bbox)} is empty: x1 must exceed x0 and y1 exceed y0")
    clip = (max(bx0, px0), max(by0, py0), min(bx1, px1), min(by1, py1))
    if clip[2] <= clip[0] or clip[3] <= clip[1]:
        raise ValueError(f"bbox {list(bbox)} lies outside the page, which is {px1 - px0:g} by {py1 - py0:g} points")
    notes: list[str] = []
    if clip != (bx0, by0, bx1, by1):
        notes.append(f"bbox clipped to the page: {[round(v, 2) for v in clip]}")
    used = int(dpi)
    if used > MAX_REGION_DPI:
        notes.append(f"rendered at {MAX_REGION_DPI} dpi, not the {used} requested: this tool renders at most {MAX_REGION_DPI}")
        used = MAX_REGION_DPI
    if used < MIN_REGION_DPI:
        notes.append(f"rendered at {MIN_REGION_DPI} dpi, not the {used} requested")
        used = MIN_REGION_DPI
    w, h = clip[2] - clip[0], clip[3] - clip[1]
    if (w * used / 72) * (h * used / 72) > MAX_REGION_PIXELS:
        fit = max(MIN_REGION_DPI, math.floor(72 * math.sqrt(MAX_REGION_PIXELS / (w * h))))
        notes.append(f"rendered at {fit} dpi, not {used}: at {used} the region passes {MAX_REGION_PIXELS:,} pixels; "
                     "ask a smaller bbox to read it finer")
        used = fit
    return clip, used, notes


def register_region_render(mcp, fetch=None, opener=None, image=None) -> None:
    """Add render_pdf_region to `mcp`. Called before strict_tool_arguments and run_tools_in_threads, like page_counts."""
    import page_counts

    fetch = fetch or page_counts.fetch_pdf
    opener = opener or page_counts.open_pdf
    if image is None:
        from mcp.server.fastmcp import Image

        def image(png: bytes):
            return Image(data=png, format="png")

    def render_pdf_region(pdf_url: str, page: int, bbox: list[float], dpi: int = 300) -> list:
        doc = opener(fetch(pdf_url))
        try:
            count = len(doc)
            if not 1 <= page <= count:
                raise ValueError(f"page {page} is outside the document's 1 to {count}")
            pg = doc[page - 1]
            r = pg.rect
            clip, used, notes = plan_region((r.x0, r.y0, r.x1, r.y1), bbox, dpi)
            pix = pg.get_pixmap(clip=clip, dpi=used)
            png = pix.tobytes("png")
        finally:
            close = getattr(doc, "close", None)
            if close:
                close()
        if len(png) > MAX_PNG_BYTES:
            raise ValueError(f"the region renders to {len(png) // MB} MB of PNG at {used} dpi, over this tool's "
                             f"{MAX_PNG_BYTES // MB} MB: ask a smaller bbox or a lower dpi")
        info = {"page": page, "page_size_pt": [round(r.x1 - r.x0, 2), round(r.y1 - r.y0, 2)],
                "bbox_pt": [round(v, 2) for v in clip], "dpi": used, "width_px": pix.width, "height_px": pix.height,
                "png_bytes": len(png)}
        if notes:
            info["notes"] = notes
        return [info, image(png)]

    mcp._tool_manager.add_tool(render_pdf_region, name=TOOL_NAME, description=TOOL_DESCRIPTION)
