"""Every file of this server is either published as its AGPL source or named as deploy metadata.

The public source repository is built from a list of this directory's files, not from the
directory itself, so a file added here and left off that list is served by the image but missing
from the source it offers (AGPL-3.0 section 13). FLT-1437: at#3477 added large_pdf.py that way, and
its pre-merge check ran only this directory's tests, so the list's own test never ran. This test
runs here, on every change to the server, and fails such a change before it merges.

In the published source tree there is no list to read (no scripts/ beside it), so it skips there;
the tree is recognised by its SOURCE_REVISION file, so a moved list fails here instead of skipping.
"""

import importlib.util
from pathlib import Path

import pytest

SERVER = Path(__file__).resolve().parent.parent
LISTER = SERVER.parent.parent / "scripts" / "pdf-chart-parser-source.py"


def _lister():
    if (SERVER / "SOURCE_REVISION").exists() and not LISTER.exists():
        pytest.skip("the published source tree: the list that built it is not part of it")
    assert LISTER.exists(), f"{LISTER} is missing: this server's published source is built by it"
    spec = importlib.util.spec_from_file_location("pdf_chart_parser_source", LISTER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_MUST_FAIL_every_file_here_is_published_or_named_metadata():
    assert _lister().unlisted() == []


def test_the_image_copies_nothing_the_source_leaves_out():
    lister = _lister()
    copied = lister.dockerfile_copies()
    assert "large_pdf.py" in copied
    assert [name for name in copied if name.split("/")[0] not in lister.WRAPPER_FILES] == []
