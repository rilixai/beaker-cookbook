"""Representative Word and Excel evidence used by the grader."""

from pathlib import Path

from docx import Document
from openpyxl import Workbook
from openpyxl.styles import PatternFill

from harvey_lab.agent.workspace import extract_text


def test_word_extracts_annotated_redline(tmp_path: Path) -> None:
    document = Document()
    document.sections[0].header.paragraphs[0].text = "Loan agreement"
    paragraph = document.add_paragraph()
    paragraph.add_run("Old maturity").font.strike = True
    replacement = paragraph.add_run("June 30")
    document.add_comment(replacement, text="Confirm against the term sheet.", author="Reviewer")
    path = tmp_path / "redline.docx"
    document.save(path)

    text = extract_text(path)

    assert "Loan agreement" in text
    assert "[strikethrough]Old maturity[/strikethrough]" in text
    assert "[comment:0:start]June 30[comment:0:end]" in text
    assert "[comment:0]\nConfirm against the term sheet." in text


def test_excel_extracts_visual_evidence_and_unevaluated_formula(tmp_path: Path) -> None:
    workbook = Workbook()
    sheet = workbook.active
    sheet["A1"] = "Compliance gap"
    sheet["B1"].fill = PatternFill("solid", fgColor="FFFF0000")
    sheet["C1"] = "=1+1"
    path = tmp_path / "matrix.xlsx"
    workbook.save(path)

    text = extract_text(path)

    assert "Compliance gap" in text
    assert "B1:  [fill:solid foreground:rgb:FFFF0000" in text
    assert "C1: =1+1 [cached value unavailable; formula not evaluated]" in text
