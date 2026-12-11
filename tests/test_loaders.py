import docx
import pymupdf
import pytest

from docmind.ingestion.loaders import UnsupportedFileError, load_document


def test_markdown_title_from_heading(tmp_path):
    p = tmp_path / "notes.md"
    p.write_text("# My Notes\n\nSome text.", encoding="utf-8")
    doc = load_document(p)
    assert doc.title == "My Notes"
    assert "Some text." in doc.sections[0].text


def test_pdf_keeps_page_numbers(tmp_path):
    p = tmp_path / "file.pdf"
    pdf = pymupdf.open()
    for text in ["Page one text", "Page two text"]:
        pdf.new_page().insert_text((72, 72), text)
    pdf.save(p)
    doc = load_document(p)
    assert [s.page for s in doc.sections] == [1, 2]
    assert "Page two" in doc.sections[1].text


def test_docx_paragraphs_and_tables(tmp_path):
    p = tmp_path / "file.docx"
    d = docx.Document()
    d.add_paragraph("Hello from Word")
    t = d.add_table(rows=1, cols=2)
    t.cell(0, 0).text, t.cell(0, 1).text = "key", "value"
    d.save(p)
    text = load_document(p).sections[0].text
    assert "Hello from Word" in text and "key | value" in text


def test_unsupported_extension(tmp_path):
    p = tmp_path / "x.exe"
    p.write_bytes(b"MZ")
    with pytest.raises(UnsupportedFileError):
        load_document(p)
