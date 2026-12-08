FROM python:3.12-slim

# tesseract and the libGL/glib set are what the upstream `raster` extra
# (opencv-python-headless, pytesseract) needs at runtime. git fetches upstream.
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    tesseract-ocr tesseract-ocr-eng ghostscript qpdf \
    libgl1 libglib2.0-0 libsm6 libxrender1 libxext6 \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir uv==0.8.13

# Every Python dependency comes from the hashed lock, and nothing else.
COPY requirements.lock /tmp/requirements.lock
RUN uv pip install --system --no-cache-dir --require-hashes -r /tmp/requirements.lock

# The parser itself is upstream, AGPL-3.0, at a PINNED commit. This used to be
# `git clone --depth 1` of the default branch, so every rebuild shipped whatever
# upstream had pushed since, and a failed `[raster]` install fell back silently
# to a build without it. Now the commit is fixed, checked, and installed with
# --no-deps so it cannot pull anything the lock does not name.
ARG UPSTREAM_SHA=a07f3be1791be5211531cf99745f57580c5c080b
RUN git init -q /opt/pdf-chart-parser \
    && git -C /opt/pdf-chart-parser fetch -q --depth 1 \
       https://github.com/haoxinm/pdf-chart-parser.git "$UPSTREAM_SHA" \
    && git -C /opt/pdf-chart-parser checkout -q --detach FETCH_HEAD \
    && test "$(git -C /opt/pdf-chart-parser rev-parse HEAD)" = "$UPSTREAM_SHA" \
    && uv pip install --system --no-cache-dir --no-deps /opt/pdf-chart-parser \
    && rm -rf /opt/pdf-chart-parser

# Fail the build, not the first request, if upstream no longer exposes the
# FastMCP app auth_app.py wraps, or the raster path cannot import.
RUN python -c "from pdf_chart_parser.server import mcp; mcp.streamable_http_app(); import cv2, pytesseract, ocrmypdf" \
    && gs --version && qpdf --version && tesseract --version

WORKDIR /app
COPY auth_app.py strict_tool_arguments.py bounded_extract.py page_counts.py bill_series.py large_pdf.py region_render.py /app/

# And that the wrapper, on the real upstream, leaves every tool refusing an undeclared
# argument. The token is a throwaway for the import only; the service's comes from its env.
RUN MCP_AUTH_TOKEN=build-time-import-check-not-a-secret-000 python -c "import auth_app; tools = auth_app.mcp._tool_manager.list_tools(); assert tools and all(t.fn_metadata.arg_model.model_config.get('extra') == 'forbid' for t in tools), tools"

# count_pdf_page_chars (page_counts.py) is registered on the real upstream app, and the real
# PyMuPDF counts a one-page PDF: a blank page is image_only, and nothing but numbers comes back.
RUN MCP_AUTH_TOKEN=build-time-import-check-not-a-secret-000 python -c "import auth_app, pymupdf, page_counts; names = [t.name for t in auth_app.mcp._tool_manager.list_tools()]; assert 'count_pdf_page_chars' in names, names; d = pymupdf.open(); d.new_page(); r = page_counts.page_counts(d); assert r['page_chars'] == {'1': 0} and r['image_only_pages'] == [1], r"

# extract_bill_account_series (bill_series.py, FLT-841) is registered on the real upstream app, and reads a
# labelled bill page off the real PyMuPDF.
RUN MCP_AUTH_TOKEN=build-time-import-check-not-a-secret-000 python -c "import auth_app, pymupdf, bill_series; names = [t.name for t in auth_app.mcp._tool_manager.list_tools()]; assert 'extract_bill_account_series' in names, names; d = pymupdf.open(); p = d.new_page(); p.insert_text((72, 72), 'Account Number: 4417-2290-06'); p.insert_text((72, 90), 'Service Period: 01/03/2026 to 02/01/2026'); p.insert_text((72, 108), 'Total Usage 41,250 kWh'); p.insert_text((72, 126), 'Current Charges 2310.55'); r = bill_series.series_from_pages({1: d[0].get_text('text')}, set(), '4417-2290-06', None); assert r['series'][0]['quantity'] == 41250.0 and r['series'][0]['cost'] == 2310.55, r"

RUN MCP_AUTH_TOKEN=build-time-import-check-not-a-secret-000 python -c "import auth_app, pymupdf4llm; from pdf_chart_parser import document, server; assert all(hasattr(f, '__wrapped__') for f in (pymupdf4llm.to_markdown, document.doc_needs_ocr, document.add_text_layer, server._extract_pdf_document)), 'bounded_extract patches not applied'"

# large_pdf.py (FLT-985) replaced the URL fetch upstream's load_pdf_bytes looks up, and the cap it reads defaults to
# upstream's 50 MB outside a call that names its pages.
RUN MCP_AUTH_TOKEN=build-time-import-check-not-a-secret-000 python -c "import auth_app, large_pdf; from pdf_chart_parser import io_utils; assert io_utils._load_from_url.__module__ == 'large_pdf', io_utils._load_from_url; assert large_pdf.url_cap() == io_utils._MAX_URL_BYTES == large_pdf.SMALL_URL_BYTES"

# render_pdf_region (region_render.py, FLT-985) is registered on the real upstream app, and the real PyMuPDF renders the
# bottom-right 4 by 2 inches of a 36 by 24 inch sheet carrying 6 pt text at 300 dpi as 1200 by 600 pixels, ink included.
RUN MCP_AUTH_TOKEN=build-time-import-check-not-a-secret-000 python -c "import auth_app, pymupdf, region_render; names = [t.name for t in auth_app.mcp._tool_manager.list_tools()]; assert 'render_pdf_region' in names, names; d = pymupdf.open(); p = d.new_page(width=2592, height=1728); p.insert_text((2320, 1620), 'STALL 1 2 3 4 5', fontsize=6); clip, dpi, notes = region_render.plan_region(tuple(p.rect), [2304, 1584, 2592, 1728], 300); pix = p.get_pixmap(clip=clip, dpi=dpi); assert (pix.width, pix.height) == (1200, 600), (pix.width, pix.height); assert min(pix.samples) < 128, 'no ink in the region'"

RUN useradd --system --uid 10001 --no-create-home app
USER 10001

ENV MCP_TRANSPORT=streamable-http \
    HOST=0.0.0.0 \
    PORT=8080

EXPOSE 8080
CMD ["sh", "-c", "uvicorn auth_app:app --host 0.0.0.0 --port ${PORT:-8080}"]
