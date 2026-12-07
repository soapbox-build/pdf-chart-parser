"""extract_bill_account_series: one account's monthly series from utility bill PDFs, scanned or not.

Soapbox's addition, applied by auth_app.py (FLT-841). A utility baseline needs, for ONE account or
meter, each bill's period, quantity, unit and cost, with the page each figure came from. The bills
are often image-only scans (count_pdf_page_chars reports zero characters), and a consolidated bill
can list a dozen locations, the one wanted on a single page. The workflow used to OCR the file with
extract_pdf_document, find the service address by reading every page, and key the figures by hand.

WHAT IT READS (Sophie's ruling, 2026-12-06): LABELLED FIELDS ONLY. On a page that names the account
(by account number, or by service address), the block from that mention to the next account label
is searched for three labels and the value each one introduces:
  - a billing period: "Service Period", "Billing Period", "Service From", "Meter Reading Period" ...,
    followed by two dates;
  - a usage: "Total Usage", "Usage", "Consumption", "Energy Used", "Total kWh" ..., followed by a
    number and a unit (kWh, MWh, therms, CCF, MCF, m3, GJ, gallons, litres);
  - a cost: "Current Charges", "New Charges", "Total Current Charges", "Total Charges This Period"
    ..., followed by an amount. "Amount Due" and "Balance" are never read: they carry arrears.
A page that names the account but lacks a field, or carries a field twice with different values, is
returned in unparsed_pages with its page number and the reason. Nothing is guessed and no layout is
assumed; a per-utility layout is added only for a utility that shows up there on real bills.

Scanned pages are OCR'd with bounded_extract's own OCR (at most MAX_OCR_PAGES a call, each page
under its timeout), and a figure read from an OCR'd page says so. The reply carries figures and page
numbers only, never page text.
"""

from __future__ import annotations

import re
from datetime import date

from page_counts import fetch_pdf, open_pdf

TOOL_NAME = "extract_bill_account_series"
TOOL_DESCRIPTION = (
    "Extract ONE account's (or meter's) monthly series from utility bill PDFs, including image-only scans and "
    "consolidated bills that list many locations: per bill, the period start and end, quantity, unit and cost, "
    "with the page each came from. Name the account by account_number and/or service_address. LABELLED FIELDS "
    "ONLY: on a page naming the account, the block from that mention to the next account label is read for a "
    "billing-period label with two dates, a usage label with a number and unit, and a current-charges label with "
    "an amount (never Amount Due or Balance, which carry arrears). A page naming the account that lacks a field, or "
    "carries one twice with different values, comes back in unparsed_pages with its page number and reason; nothing "
    "is guessed. Scanned pages are OCR'd, at most 12 a call: pages_not_read names the rest, call again with "
    "pages=[...]. Returns figures and page numbers only, never page text. The same period read twice with "
    "different figures is a conflict, listed apart and in no series. pdf_url is an http(s) URL to the file, for "
    "example from get_document_download_url."
)

IMAGE_ONLY_CHARS = 16  # bounded_extract's and upstream's threshold for "no text layer"

_MONTHS = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], start=1)}
_DATE = (
    r"(?:\d{1,2}/\d{1,2}/\d{2,4}"
    r"|\d{4}-\d{2}-\d{2}"
    r"|(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?\s+\d{1,2},?\s+\d{4})"
)
_PERIOD_LABEL = (
    r"(?:service|billing|bill|meter\s+reading|reading)\s+period|service\s+(?:from|dates?)|period\s+of\s+service"
)
_PERIOD = re.compile(
    rf"(?P<label>{_PERIOD_LABEL})\s*:?\s*(?:from\s+)?(?P<start>{_DATE})\s*(?:to|-|–|through|thru)\s*(?P<end>{_DATE})",
    re.I,
)
_UNITS = {
    "kwh": "kWh", "mwh": "MWh", "therms": "therms", "therm": "therms", "ccf": "CCF", "mcf": "MCF",
    "m3": "m3", "m³": "m3", "gj": "GJ", "gallons": "gallons", "gal": "gallons", "litres": "litres",
    "liters": "litres", "l": "litres",
}
_USAGE = re.compile(
    r"(?P<label>total\s+usage|usage|consumption|energy\s+used|kwh\s+used|total\s+kwh|total\s+consumption)"
    r"\s*:?\s*(?P<qty>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)\s*(?P<unit>kwh|mwh|therms?|ccf|mcf|m3|m³|gj|gallons|gal|litres|liters|l)\b",
    re.I,
)
_COST = re.compile(
    r"(?P<label>total\s+current\s+charges|current\s+charges|new\s+charges|total\s+new\s+charges"
    r"|total\s+charges\s+(?:for\s+)?this\s+(?:period|bill)|current\s+(?:month|period)\s+charges)"
    r"\s*:?\s*(?P<cur>[$€£]|CAD|USD)?\s*(?P<amt>-?\d{1,3}(?:,\d{3})+(?:\.\d{2})?|-?\d+(?:\.\d{2})?)",
    re.I,
)
_ACCOUNT_LABEL = re.compile(r"\b(?:account|acct)\b\.?\s*(?:number|no\.?|#)?\s*:?", re.I)
_SUFFIXES = {"street": "st", "avenue": "ave", "road": "rd", "drive": "dr", "boulevard": "blvd", "lane": "ln",
             "court": "ct", "place": "pl", "highway": "hwy", "suite": "ste", "north": "n", "south": "s",
             "east": "e", "west": "w"}


def parse_date(text: str) -> date:
    t = text.strip().lower().replace(",", "")
    m = re.fullmatch(r"(\d{1,2})/(\d{1,2})/(\d{2,4})", t)
    if m:
        y = int(m.group(3))
        return date(y + 2000 if y < 100 else y, int(m.group(1)), int(m.group(2)))
    m = re.fullmatch(r"(\d{4})-(\d{2})-(\d{2})", t)
    if m:
        return date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
    m = re.fullmatch(r"([a-z]+)\.?\s+(\d{1,2})\s+(\d{4})", t)
    if m and m.group(1)[:3] in _MONTHS:
        return date(int(m.group(3)), _MONTHS[m.group(1)[:3]], int(m.group(2)))
    raise ValueError(f"not a date: {text!r}")


def _number(text: str) -> float:
    return float(text.replace(",", ""))


def _account_pattern(account_number: str) -> re.Pattern:
    chars = [c for c in account_number if c.isalnum()]
    if len(chars) < 4:
        raise ValueError("account_number must carry at least 4 letters or digits")
    return re.compile(r"(?<![A-Za-z0-9])" + r"[\s.\-]*".join(re.escape(c) for c in chars) + r"(?![A-Za-z0-9])", re.I)


def _address_tokens(text: str) -> list[str]:
    return [_SUFFIXES.get(w, w) for w in re.findall(r"[a-z0-9]+", text.lower())]


def _address_spans(page: str, address: str) -> list[int]:
    """Start offsets in `page` where the address's tokens appear in order, adjacent."""
    want = _address_tokens(address)
    if len(want) < 2:
        raise ValueError("service_address must carry at least a number and a street name")
    words = [(m.start(), _SUFFIXES.get(m.group(0).lower(), m.group(0).lower())) for m in re.finditer(r"[A-Za-z0-9]+", page)]
    return [words[i][0] for i in range(len(words) - len(want) + 1)
            if [w for _, w in words[i:i + len(want)]] == want]


def _blocks(page: str, account_number: str | None, service_address: str | None) -> list[str]:
    """The text from each mention of the account to the next account label after it (or the page's end)."""
    if account_number:
        starts = [m.start() for m in _account_pattern(account_number).finditer(page)]
        if service_address:
            starts = [s for s in starts if _address_spans(_block_from(page, s), service_address)]
    else:
        starts = _address_spans(page, service_address or "")
    return [_block_from(page, s) for s in starts]


def _block_from(page: str, start: int) -> str:
    # Skip the label the mention itself sits after or inside: the next label at least 1 character on.
    nxt = _ACCOUNT_LABEL.search(page, start + 1)
    return page[start: nxt.start() if nxt else len(page)]


def _one(matches: list[re.Match], key) -> tuple[object | None, str | None, str | None]:
    """The single value the matches agree on: (value, label, refusal reason)."""
    if not matches:
        return None, None, "missing"
    try:
        values = {key(m) for m in matches}
    except ValueError:  # a labelled value that is no real date, e.g. 13/45/2026 from OCR
        return None, None, "a labelled value could not be read"
    if len(values) > 1:
        return None, None, "given more than once with different values"
    return values.pop(), re.sub(r"\s+", " ", matches[0].group("label")).strip(), None


def parse_block(block: str):
    """A bill's labelled fields from one account block: (bill, None) or (None, reason)."""
    period, plabel, pwhy = _one(list(_PERIOD.finditer(block)), lambda m: (parse_date(m.group("start")), parse_date(m.group("end"))))
    usage, ulabel, uwhy = _one(list(_USAGE.finditer(block)), lambda m: (_number(m.group("qty")), _UNITS[m.group("unit").lower()]))
    cost, clabel, cwhy = _one(list(_COST.finditer(block)), lambda m: (_number(m.group("amt")), (m.group("cur") or "").upper() or None))
    why = [f"{name}: {r}" for name, r in (("billing period", pwhy), ("usage", uwhy), ("current charges", cwhy)) if r]
    if why:
        return None, "; ".join(why)
    start, end = period
    if end < start:
        return None, f"billing period: ends {end.isoformat()} before it starts {start.isoformat()}"
    return {
        "period_start": start.isoformat(),
        "period_end": end.isoformat(),
        "days": (end - start).days,
        "quantity": usage[0],
        "unit": usage[1],
        "cost": cost[0],
        "currency_symbol": cost[1],
        "labels": {"period": plabel, "usage": ulabel, "cost": clabel},
    }, None


def series_from_pages(texts: dict[int, str], ocr_pages: set[int], account_number: str | None, service_address: str | None) -> dict:
    """The account's series from page texts keyed by 1-based page number."""
    bills, unparsed, without = [], [], []
    for page in sorted(texts):
        blocks = _blocks(texts[page], account_number, service_address)
        if not blocks:
            without.append(page)
            continue
        parsed = [parse_block(b) for b in blocks]
        good = [b for b, _ in parsed if b is not None]
        distinct = {tuple(sorted((k, str(v)) for k, v in b.items() if k != "labels")) for b in good}
        if len(distinct) > 1:
            unparsed.append({"page": page, "reason": f"the account is named in {len(blocks)} blocks on the page and they give different bills"})
            continue
        if not good:
            unparsed.append({"page": page, "reason": "; ".join(dict.fromkeys(r for _, r in parsed if r))})
            continue
        bills.append({**good[0], "page": page, "ocr": page in ocr_pages})

    # The same period read on two pages (a summary and a detail page): one bill when they agree, a
    # conflict in no series when they do not.
    by_period: dict[tuple[str, str], list[dict]] = {}
    for b in bills:
        by_period.setdefault((b["period_start"], b["period_end"]), []).append(b)
    series, conflicts = [], []
    for (start, end), group in sorted(by_period.items()):
        figures = {(b["quantity"], b["unit"], b["cost"]) for b in group}
        if len(figures) > 1:
            conflicts.append({"period_start": start, "period_end": end,
                              "readings": [{k: b[k] for k in ("page", "quantity", "unit", "cost", "ocr")} for b in group]})
            continue
        first = dict(group[0])
        first["pages"] = [b["page"] for b in group]
        first["ocr"] = any(b["ocr"] for b in group)
        del first["page"]
        series.append(first)
    units = sorted({b["unit"] for b in series})
    return {
        "series": series,
        "conflicts": conflicts,
        "unparsed_pages": unparsed,
        "pages_without_account": without,
        "units": units,
        **({"mixed_units": True} if len(units) > 1 else {}),
        "totals": {u: {"quantity": round(sum(b["quantity"] for b in series if b["unit"] == u), 4),
                       "cost": round(sum(b["cost"] for b in series if b["unit"] == u), 2),
                       "bills": sum(1 for b in series if b["unit"] == u)} for u in units},
        "method": (
            "Labelled fields only: a billing-period label with two dates, a usage label with a number and unit, and a "
            "current-charges label with an amount, read in the block from the account's mention to the next account "
            "label. Amount Due and Balance are never read. A figure from an OCR'd page is marked ocr true and may "
            "carry recognition errors: check it against the bill."
        ),
    }


def _select(page_count: int, pages: list[int] | None) -> list[int]:
    if pages is None:
        return list(range(1, page_count + 1))
    bad = [p for p in pages if p < 1 or p > page_count]
    if bad:
        raise ValueError(f"pages {bad} are outside the document's 1 to {page_count}")
    return list(dict.fromkeys(pages))


def register_bill_series(mcp, fetch=fetch_pdf, opener=open_pdf, ocr=None, max_ocr_pages=None) -> None:
    """Add extract_bill_account_series to `mcp`. Called before strict_tool_arguments and run_tools_in_threads."""
    import bounded_extract

    run_ocr = ocr or bounded_extract._run_ocr
    cap = max_ocr_pages or bounded_extract.MAX_OCR_PAGES

    def extract_bill_account_series(pdf_url: str, account_number: str | None = None,
                                    service_address: str | None = None, pages: list[int] | None = None) -> dict:
        if not account_number and not service_address:
            raise ValueError("name the account: give account_number, service_address or both")
        if account_number:
            _account_pattern(account_number)
        if service_address and len(_address_tokens(service_address)) < 2:
            raise ValueError("service_address must carry at least a number and a street name")
        data = fetch(pdf_url)
        doc = opener(data)
        try:
            selected = _select(len(doc), pages)
            texts = {p: (doc[p - 1].get_text("text") or "") for p in selected}
        finally:
            close = getattr(doc, "close", None)
            if close:
                close()
        scanned = [p for p in selected if len(texts[p].strip()) < IMAGE_ONLY_CHARS]
        todo, not_read = scanned[:cap], scanned[cap:]
        ocr_done: set[int] = set()
        notes = []
        if todo:
            try:
                ocr_doc = opener(run_ocr(data, todo))
                try:
                    for p in todo:
                        texts[p] = ocr_doc[p - 1].get_text("text") or ""
                finally:
                    close = getattr(ocr_doc, "close", None)
                    if close:
                        close()
                ocr_done = set(todo)
            except Exception as exc:  # said, never hidden: the pages stay unread
                not_read = todo + not_read
                notes.append(f"OCR failed or timed out on pages {todo} ({type(exc).__name__}); they were not read")
        for p in not_read:
            texts.pop(p, None)
        out = series_from_pages(texts, ocr_done, account_number, service_address)
        out["pages_read"] = sorted(texts)
        out["pages_ocr"] = sorted(ocr_done)
        out["pages_not_read"] = not_read
        if not_read:
            notes.append(f"{len(not_read)} scanned page(s) were not read: a call OCRs at most {cap}; call again with pages=[...]")
        if notes:
            out["notes"] = notes
        return out

    mcp._tool_manager.add_tool(extract_bill_account_series, name=TOOL_NAME, description=TOOL_DESCRIPTION)
