"""extract_bill_account_series (FLT-841): one account's series from labelled fields, every other page named.

MUST FAIL ON MAIN: bill_series.py does not exist. Sophie's ruling, 2026-12-06: labelled fields only; a page that names
the account and cannot be read comes back in unparsed_pages with its page number; no per-utility layout table. PyMuPDF
and OCR are not installed in CI, so the pages are fakes and OCR is a stub, as test_page_counts.py does. Bill text is
synthetic.
"""

import asyncio
import json
import sys
from pathlib import Path

import pytest
from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import bill_series  # noqa: E402
from strict_tool_arguments import strict_tool_arguments  # noqa: E402

SECRET = "PRIVATE-NARRATIVE-never-returned"

SUMMARY = f"""Consolidated statement {SECRET}
Account Number: 9001-0001-11  1 Pier St      Current Charges $1,204.10
Account Number: 4417-2290-06  120 Harbour Road  Current Charges $2,310.55
Account Number: 9001-0001-33  7 Dock Lane    Current Charges $88.00
Amount Due $3,602.65"""

OTHER = """Account Number: 9001-0001-11
Service Period: 01/03/2026 to 02/01/2026
Total Usage 18,200 kWh
Current Charges $1,204.10"""

OURS_JAN = """Account Number: 4417 2290 06   Service address: 120 Harbour Rd
Service Period: 01/03/2026 to 02/01/2026
Total Usage 41,250 kWh
Current Charges $2,310.55
Amount Due $5,000.00
Account Number: 9001-0001-33
Service Period: 01/03/2026 to 02/01/2026
Total Usage 900 kWh
Current Charges $88.00"""

OURS_FEB_OCR = """Account Number: 4417-2290-06
Billing Period Feb 1, 2026 - Mar 3, 2026
Usage: 39,800 kWh
New Charges: $2,201.17"""


class Page:
    def __init__(self, text):
        self.text = text

    def get_text(self, kind):
        assert kind == "text"
        return self.text


class Doc(list):
    def close(self):
        pass


def _server(pages, ocr_texts=None, max_ocr_pages=None, calls=None):
    """A server over fake pages; OCR returns ocr_texts (page -> text) for the scanned ones."""
    def opener(data):
        if data == b"OCR":
            return Doc([Page((ocr_texts or {}).get(i + 1, p)) for i, p in enumerate(pages)])
        return Doc([Page(p) for p in pages])

    def ocr(data, todo):
        if calls is not None:
            calls.append(list(todo))
        return b"OCR"

    mcp = FastMCP("bill-series-test")
    bill_series.register_bill_series(mcp, fetch=lambda url: b"%PDF-fake", opener=opener, ocr=ocr, max_ocr_pages=max_ocr_pages)
    return mcp


def _call(mcp, **args):
    out = asyncio.run(mcp.call_tool("extract_bill_account_series", {"pdf_url": "https://x.test/bills.pdf", **args}))
    if isinstance(out, tuple):
        out = out[1] if isinstance(out[1], dict) else out[0]
    if isinstance(out, dict):
        return out.get("result", out)
    return json.loads(out[0].text)


def test_one_accounts_series_from_a_consolidated_scanned_bill():
    calls = []
    r = _call(_server([SUMMARY, OTHER, OURS_JAN, ""], ocr_texts={4: OURS_FEB_OCR}, calls=calls), account_number="4417-2290-06")
    assert calls == [[4]]
    assert r["series"] == [
        {"period_start": "2026-01-03", "period_end": "2026-02-01", "days": 29, "quantity": 41250.0, "unit": "kWh",
         "cost": 2310.55, "currency_symbol": "$", "pages": [3], "ocr": False,
         "labels": {"period": "Service Period", "usage": "Total Usage", "cost": "Current Charges"}},
        {"period_start": "2026-02-01", "period_end": "2026-03-03", "days": 30, "quantity": 39800.0, "unit": "kWh",
         "cost": 2201.17, "currency_symbol": "$", "pages": [4], "ocr": True,
         "labels": {"period": "Billing Period", "usage": "Usage", "cost": "New Charges"}},
    ]
    # The summary names the account but carries no period or usage for it: unparsed, with its page.
    assert r["unparsed_pages"] == [{"page": 1, "reason": "billing period: missing; usage: missing"}]
    assert r["pages_without_account"] == [2]
    assert r["pages_ocr"] == [4] and r["pages_not_read"] == []
    assert r["totals"] == {"kWh": {"quantity": 81050.0, "cost": 4511.72, "bills": 2}}
    assert SECRET not in json.dumps(r)


def test_amount_due_is_never_read_as_the_cost():
    page = "Account Number: 4417-2290-06\nService Period: 01/03/2026 to 02/01/2026\nTotal Usage 41,250 kWh\nAmount Due $5,000.00"
    r = _call(_server([page]), account_number="4417229006")
    assert r["series"] == []
    assert r["unparsed_pages"] == [{"page": 1, "reason": "current charges: missing"}]


def test_a_field_given_twice_with_different_values_is_unparsed_never_picked():
    page = OURS_JAN.split("Account Number: 9001")[0] + "Total Usage 40,000 kWh\n"
    r = _call(_server([page]), account_number="4417-2290-06")
    assert r["unparsed_pages"] == [{"page": 1, "reason": "usage: given more than once with different values"}]


def test_the_same_period_with_different_figures_is_a_conflict_in_no_series():
    other_cost = OURS_JAN.replace("$2,310.55", "$2,301.55")
    r = _call(_server([OURS_JAN, other_cost]), account_number="4417-2290-06")
    assert r["series"] == []
    assert r["conflicts"][0]["period_start"] == "2026-01-03"
    assert [x["page"] for x in r["conflicts"][0]["readings"]] == [1, 2]
    # Agreeing pages are one bill, both cited.
    r = _call(_server([OURS_JAN, OURS_JAN]), account_number="4417-2290-06")
    assert r["series"][0]["pages"] == [1, 2] and r["conflicts"] == []


def test_the_account_is_found_by_service_address_with_street_abbreviations():
    r = _call(_server([OTHER, OURS_JAN]), service_address="120 Harbour Road")
    assert [b["pages"] for b in r["series"]] == [[2]]
    assert r["series"][0]["cost"] == 2310.55


def test_scanned_pages_past_the_ocr_cap_are_named_not_read():
    calls = []
    r = _call(_server(["", "", OURS_JAN], ocr_texts={1: OURS_FEB_OCR, 2: OTHER}, max_ocr_pages=1, calls=calls),
              account_number="4417-2290-06")
    assert calls == [[1]]
    assert r["pages_not_read"] == [2]
    assert r["pages_read"] == [1, 3]
    assert "call again with pages=[...]" in r["notes"][0]
    assert len(r["series"]) == 2


def test_refusals():
    mcp = _server([OURS_JAN])
    with pytest.raises(ToolError, match="name the account"):
        _call(mcp)
    with pytest.raises(ToolError, match="outside the document's 1 to 1"):
        _call(mcp, account_number="4417-2290-06", pages=[2])
    with pytest.raises(ToolError, match="at least 4 letters or digits"):
        _call(mcp, account_number="12")


def test_the_tool_refuses_an_undeclared_argument_once_wrapped():
    mcp = _server([OURS_JAN])
    strict_tool_arguments(mcp)
    with pytest.raises(ToolError, match="meter"):
        _call(mcp, account_number="4417-2290-06", meter="A")


@pytest.mark.parametrize("text,iso", [("01/03/2026", "2026-01-03"), ("1/3/26", "2026-01-03"), ("2026-01-03", "2026-01-03"),
                                      ("Jan 3, 2026", "2026-01-03"), ("January 3 2026", "2026-01-03"), ("Sept. 9, 2026", "2026-09-09")])
def test_dates(text, iso):
    assert bill_series.parse_date(text).isoformat() == iso
