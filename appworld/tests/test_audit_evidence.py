"""Check the starting-state boundaries with small fixture databases."""

import importlib.util
import json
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


def test_file_view_falls_back_to_user_files_when_instruction_has_no_path() -> None:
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
                (1, "~/receipts/may.txt", "Total: 42"),
                (2, "~/receipts/other.txt", "other user"),
            ],
        )
        result = visibility.file_system(db, 1, {"show_file"}, {"instruction": "Check my receipts."})
    assert result["path_scope"] == ["~"]
    assert [record["tilde_path"] for record in result["files"]["rows"]] == ["~/receipts/may.txt"]


def test_omitted_rows_are_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(visibility, "MAX_VIEW_BYTES", 25)
    with closing(sqlite3.connect(":memory:")) as db:
        db.row_factory = sqlite3.Row
        result = visibility.view(db, "SELECT 'fits' AS content UNION ALL SELECT 'cannot also fit'")
    assert result == {"rows": [{"content": "fits"}], "truncated": True}


def test_case_files_keep_ground_truth_out_of_rollouts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / ".beaker"))
    import appworld_state

    ground = tmp_path / "task" / "ground_truth"
    ground.mkdir(parents=True)
    docs_dir = tmp_path / "api_docs" / "standard"
    docs_dir.mkdir(parents=True)
    (docs_dir / "venmo.json").write_text(
        json.dumps(
            {
                "create_transaction": {
                    "description": "Send money.",
                    "parameters": [
                        {"name": "access_token", "type": "string", "required": True},
                        {"name": "amount", "type": "number", "required": True},
                    ],
                    "response_schemas": {"success": {"transaction_id": 1}},
                }
            }
        )
    )
    (ground / "required_apps.json").write_text("[]")
    (ground / "required_apis.json").write_text('["venmo.create_transaction"]')
    (ground / "private_data.json").write_text('{"grocery_cost": 27, "extra_target": [1, 2]}')
    (ground / "answer.json").write_text(json.dumps("scorer-only answer"))
    (ground / "evaluation.py").write_text("# scorer-only evaluator")
    (ground / "test_data.json").write_text('["hidden check"]')
    (ground / "generator.py").write_text("class Task:\n    def _setup(self):\n        return 'private fixture'\n")
    state = {"data": {"file_system": {"files": {"rows": [{"content_is_binary_placeholder": True}]}}}}
    monkeypatch.setattr(appworld_state, "starting_state", lambda *_: state)
    case_dir = tmp_path / "case-files"

    files, metadata = appworld_state.stage_task_evidence(
        tmp_path, ground.parent, {"datetime": "2024-01-01"}, case_dir, prefix="scenario_1"
    )

    (attachment,) = files
    assert attachment.name == "scenario_1/starting-state.json"
    assert list((case_dir / "scenario_1").iterdir()) == [attachment.path]
    assert json.loads(attachment.path.read_text()) == state
    assert metadata == {
        "official_answer": "scorer-only answer",
        "grader_inputs": {"grocery_cost": 27, "extra_target": [1, 2]},
        "evaluation_code": "# scorer-only evaluator",
        "api_docs": {
            "venmo.create_transaction": {
                "description": "Send money.",
                "parameters": [{"name": "amount", "type": "number", "required": True}],
                "response_success": {"transaction_id": 1},
            }
        },
    }
