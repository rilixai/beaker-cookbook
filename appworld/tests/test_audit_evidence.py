"""Check the exporter’s state boundaries with small fixture databases."""

import importlib.util
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest


MODULE = importlib.util.spec_from_file_location(
    "audit_visibility", Path(__file__).resolve().parents[1] / ".beaker" / "audit_visibility.py"
)
assert MODULE is not None and MODULE.loader is not None
visibility = importlib.util.module_from_spec(MODULE)
MODULE.loader.exec_module(visibility)


def test_file_export_is_scoped_to_the_owner_and_requested_path() -> None:
    with closing(sqlite3.connect(":memory:")) as db:
        db.row_factory = sqlite3.Row
        db.executescript(
            """
            CREATE TABLE directories (user_id INTEGER, tilde_path TEXT);
            CREATE TABLE files (
                user_id INTEGER, tilde_path TEXT, content TEXT, created_at TEXT, updated_at TEXT
            );
            INSERT INTO directories VALUES (1, '~/bills/'), (2, '~/bills/private/');
            INSERT INTO files VALUES (1, '~/bills/2023.txt', 'Total: 20', '', ''),
                (1, '~/bills/2023.pdf', 'binary:abc...', '', ''),
                (2, '~/bills/2022.txt', 'other user', '', ''),
                (1, '~/bills-old/2023.txt', 'other folder', '', '');
            """
        )
        result = visibility.file_system(db, 1, {"show_file"}, {"instruction": 'Read "~/bills/".'})
    files = result["files"]["rows"]
    assert [record["tilde_path"] for record in files] == ["~/bills/2023.pdf", "~/bills/2023.txt"]
    assert files[0]["content"] == "binary:abc..." and files[0]["content_is_binary_placeholder"]
    assert "exact text returned" in result["files"]["content_note"]
    assert files[1]["content"] == "Total: 20"


def test_omitted_rows_are_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(visibility, "MAX_VIEW_BYTES", 25)
    with closing(sqlite3.connect(":memory:")) as db:
        db.row_factory = sqlite3.Row
        result = visibility.view(db, "SELECT 'fits' AS content UNION ALL SELECT 'cannot also fit'")
    assert result == {"rows": [{"content": "fits"}], "truncated": True}
