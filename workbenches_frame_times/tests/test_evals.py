import json
from pathlib import Path

import pytest

from frame_times.check_runner import run_check
from frame_times.import_evals import convert
from frame_times.workbenches import pinned_policy

SUITE = Path(__file__).resolve().parents[1] / "evals"


def test_import_and_grade_returned_bytes(tmp_path):
    assert convert(SUITE, tmp_path) == {"train": 1, "test": 0}
    row = json.loads((tmp_path / "train.jsonl").read_text())
    assert set(row["input"]) == {"task", "max_minutes"}
    assert set(row["expected"]) == {"check_sha256"}
    with pytest.raises(ValueError, match="differs"):
        pinned_policy(row["id"], {"check_sha256": "wrong"})
    policy = pinned_policy(row["id"], row["expected"])
    root = SUITE / "train" / row["id"]
    assert policy["check"] == (root / "check").read_text()
    name = "frame-times.json"
    correct = (root / "reference" / name).read_bytes()
    graded = run_check(policy, {name: correct})
    assert len(graded.field_scores) == 8
    assert graded.objective == 1
    partial = json.loads(correct)
    partial["baseline"]["p95_ms"] = -1
    assert run_check(policy, {name: json.dumps(partial).encode()}).objective == 7 / 8
    assert run_check(policy, {}).objective == 0


def test_reject_unrepresented_suite_inputs(tmp_path):
    suite = tmp_path / "suite"
    suite.mkdir()
    (suite / "fixture").mkdir()
    with pytest.raises(ValueError, match="Unsupported suite files"):
        convert(suite, tmp_path)


def test_fetch_entire_outbox_from_one_run(monkeypatch):
    import asyncio
    from unittest.mock import AsyncMock, Mock, call

    from frame_times import workbenches

    base = "runs/wb_example/outcome/files"
    files = [{"path": "frame-times.json", "size": 2}, {"path": "plots/a b.bin", "size": 1}]
    listing = AsyncMock(return_value={"files": files})
    fetch = Mock(side_effect=[b"{}", b"\xff"])
    monkeypatch.setattr(workbenches, "api", listing)
    monkeypatch.setattr(workbenches, "request", fetch)
    assert asyncio.run(workbenches.fetch_outbox("wb_example")) == {
        "frame-times.json": b"{}",
        "plots/a b.bin": b"\xff",
    }
    listing.assert_awaited_once_with(base)
    assert fetch.call_args_list == [
        call(base + "/frame-times.json", expected_size=2),
        call(base + "/plots/a%20b.bin", expected_size=1),
    ]
    listing.return_value = {"files": []}
    assert asyncio.run(workbenches.fetch_outbox("wb_example")) == {}
    listing.return_value = {"files": [*files, {"path": "../escape", "size": 0}]}
    with pytest.raises(ValueError, match="Invalid eval file path"):
        asyncio.run(workbenches.fetch_outbox("wb_example"))
    assert fetch.call_count == 2
