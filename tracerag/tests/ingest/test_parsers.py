import pytest

from tests.ingest.helpers import make_pdf
from tracerag.ingest.parsers import ParseError, parse

PDF_PAGES = [
    "TraceRAG Report\n1. Introduction\nBody text for intro. Second sentence here.\n1",
    "TraceRAG Report\n2. Method\nChapter two body text. More details provided.\n2",
]

MD = """# Alpha

Intro sentence one. Intro sentence two.

## Sub

Body content here. Another sentence follows.
"""

HTML = "<html><body><h1>Alpha</h1><p>Intro sentence one. Intro sentence two.</p></body></html>"


def test_pdf_strips_headers_footers(tmp_path) -> None:
    p = tmp_path / "sample.pdf"
    p.write_bytes(make_pdf(PDF_PAGES))
    doc = parse(p)
    assert "TraceRAG Report" not in doc.text
    assert "Body text for intro." in doc.text
    assert doc.text.split("\n").count("1") == 0


def test_pdf_sections_and_pages(tmp_path) -> None:
    p = tmp_path / "sample.pdf"
    p.write_bytes(make_pdf(PDF_PAGES))
    doc = parse(p)
    assert [s["title"] for s in doc.meta["sections"]] == ["Introduction", "Method"]
    assert set(doc.meta["pages"]) == {"1", "2"}
    assert doc.meta["pages"]["2"] > 0


def test_md_sections(tmp_path) -> None:
    p = tmp_path / "sample.md"
    p.write_text(MD)
    doc = parse(p)
    assert [(s["title"], s["level"]) for s in doc.meta["sections"]] == [
        ("Alpha", 1),
        ("Sub", 2),
    ]
    sec = doc.meta["sections"][0]
    assert doc.text[sec["start"] : sec["end"]].startswith("# Alpha")


def test_html_sections(tmp_path) -> None:
    p = tmp_path / "sample.html"
    p.write_text(HTML)
    doc = parse(p)
    assert doc.meta["sections"][0]["title"] == "Alpha"


def test_txt_parse(tmp_path) -> None:
    p = tmp_path / "sample.txt"
    p.write_text("Hello   world.\nSecond  line here.")
    doc = parse(p)
    assert "Hello world." in doc.text
    assert "  " not in doc.text.replace("\n\n", "")  # whitespace normalized


def test_parse_error(tmp_path) -> None:
    bad = tmp_path / "bad.pdf"
    bad.write_bytes(b"not a pdf")
    with pytest.raises(ParseError):
        parse(bad)
    with pytest.raises(ParseError):
        parse(tmp_path / "missing.txt")
