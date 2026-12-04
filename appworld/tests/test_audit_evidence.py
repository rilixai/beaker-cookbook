"""Check the starting-state boundaries with small fixture databases."""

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


@pytest.mark.parametrize(
    ("instruction", "root"),
    [('Read "~/bills/".', "~/bills"), ("Read ~/bills.", "~/bills"), ('Read "~/my bills/".', "~/my bills")],
)
def test_file_view_is_scoped_to_the_owner_and_requested_path(instruction: str, root: str) -> None:
    with closing(sqlite3.connect(":memory:")) as db:
        db.row_factory = sqlite3.Row
        db.executescript(
            """
            CREATE TABLE directories (user_id INTEGER, tilde_path TEXT);
            CREATE TABLE files (
                user_id INTEGER, tilde_path TEXT, content TEXT, created_at TEXT, updated_at TEXT
            );
            """
        )
        db.executemany(
            "INSERT INTO files VALUES (?, ?, ?, '', '')",
            [
                (1, f"{root}/2023.txt", "Total: 20"),
                (1, f"{root}/2023.pdf", "binary:abc..."),
                (2, f"{root}/2022.txt", "other user"),
                (1, f"{root}-old/2023.txt", "other folder"),
            ],
        )
        result = visibility.file_system(db, 1, {"show_file"}, {"instruction": instruction})
    files = result["files"]["rows"]
    assert [record["tilde_path"] for record in files] == [f"{root}/2023.pdf", f"{root}/2023.txt"]
    assert files[0]["content"] == "binary:abc..." and files[0]["content_is_binary_placeholder"]
    assert "exact text returned" in result["files"]["content_note"]
    assert files[1]["content"] == "Total: 20"


def test_omitted_rows_are_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(visibility, "MAX_VIEW_BYTES", 25)
    with closing(sqlite3.connect(":memory:")) as db:
        db.row_factory = sqlite3.Row
        result = visibility.view(db, "SELECT 'fits' AS content UNION ALL SELECT 'cannot also fit'")
    assert result == {"rows": [{"content": "fits"}], "truncated": True}
