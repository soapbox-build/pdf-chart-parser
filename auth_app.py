"""Bearer-auth wrapper around the upstream pdf-chart-parser FastMCP app.

Cloud Run deployment requires a static bearer token (MCP_AUTH_TOKEN) on every
request, matching the convention of Soapbox's other MCP servers. The upstream server
has no auth of its own, so this wraps its streamable-http ASGI app with a
middleware that rejects anything without the exact token.

Upstream is AGPL-3.0, so section 13 requires offering this service's source to
everyone who interacts with it over the network. Every response, a refusal
included, carries a `Link: <SOURCE_URL>; rel="source"` header, and GET /source
answers without a token. scripts/pdf-chart-parser-source.py publishes SOURCE_URL.
"""

import hmac
import os

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse

from pdf_chart_parser.server import mcp
from bounded_extract import (
    bound_add_text_layer,
    bound_page_images,
    bound_to_markdown,
    disclose_ocr,
    record_selected_pages,
    run_tools_in_threads,
)
from bill_series import register_bill_series
from large_pdf import allow_large_for_named_pages, install as install_large_pdf
from page_counts import register_page_counts
from region_render import register_region_render
from strict_tool_arguments import strict_tool_arguments

SOURCE_URL = "https://github.com/soapbox-build/pdf-chart-parser"
SOURCE_LINK = f'<{SOURCE_URL}>; rel="source"'

TOKEN = os.environ["MCP_AUTH_TOKEN"]
if len(TOKEN) < 32:
    raise RuntimeError("MCP_AUTH_TOKEN is unset or too short")


class BearerAuth(BaseHTTPMiddleware):
    async def dispatch(self, request, call_next):
        if request.method == "GET" and request.url.path == "/source":
            response = JSONResponse({"source": SOURCE_URL, "license": "AGPL-3.0-or-later"})
        else:
            auth = request.headers.get("authorization", "")
            expected = f"Bearer {TOKEN}"
            if not hmac.compare_digest(auth, expected):
                response = JSONResponse({"error": "unauthorized", "source": SOURCE_URL}, status_code=401)
            else:
                response = await call_next(request)
        response.headers["Link"] = SOURCE_LINK
        return response


# Soapbox's own tool: per-page character counts, no text (page_counts.py). Registered first so
# the two wrappers below apply to it as they do to upstream's tools.
register_page_counts(mcp)
# Soapbox's own tool: one account's bill series from labelled fields, OCR'd where scanned, figures
# and page numbers only (bill_series.py, FLT-841). Registered before the wrappers for the same reason.
register_bill_series(mcp)
# Soapbox's own tool: one region of one page as a PNG at up to 400 dpi, for a schedule a whole-page image shows too
# small (region_render.py, FLT-985). Registered before the wrappers for the same reason.
register_region_render(mcp)

# Upstream registers its tools on the mcp 1.29 SDK's FastMCP, which silently drops an
# argument no signature declares. Refuse it by name instead (see strict_tool_arguments.py);
# scripts/refuse-contract probes every tool for it.
strict_tool_arguments(mcp)

# A slow extraction used to freeze the event loop for every other request, and a vector-dense
# page took minutes in layout analysis. Concurrent extractions ran the instance out of memory, so
# they now run one at a time per instance (see bounded_extract.py for the measurements).
run_tools_in_threads(mcp)
try:
    import pymupdf4llm
    from pdf_chart_parser import document
    from pdf_chart_parser import io_utils
    from pdf_chart_parser import server as upstream_server
except ImportError:  # the unit tests stub the upstream and do not install the PyMuPDF stack
    pymupdf4llm = document = io_utils = upstream_server = None
if pymupdf4llm is not None:
    # server.py imported extract_pdf_document as _extract_pdf_document and looks it up at call time.
    # The large-file wrapper is inside bound_page_images, so it sees the pages a page-image call is cut to (FLT-985).
    upstream_server._extract_pdf_document = bound_page_images(
        allow_large_for_named_pages(upstream_server._extract_pdf_document))
    pymupdf4llm.to_markdown = disclose_ocr(bound_to_markdown(pymupdf4llm.to_markdown))
    # A call naming its pages fetches a file over upstream's 50 MB (large_pdf.py).
    install_large_pdf(io_utils)
    # document.py imported these two by name, so they are patched where it looks them up. The
    # Dockerfile asserts all three patches are in place, so a no-op cannot ship.
    document.doc_needs_ocr = record_selected_pages(document.doc_needs_ocr)
    document.add_text_layer = bound_add_text_layer(document.add_text_layer)

app = mcp.streamable_http_app()
app.add_middleware(BearerAuth)
