"""Build a case-scoped view of the prepared AppWorld starting state."""

from __future__ import annotations

import json
import sqlite3
from contextlib import ExitStack, closing
from pathlib import Path
from typing import Any

from audit_visibility import PROJECTORS, account_id, phone_venmo_links
from beaker import CaseFile


def stage_task_evidence(
    data: Path,
    task: Path,
    specs: dict[str, Any],
    case_dir: Path,
    *,
    prefix: str = "",
) -> tuple[tuple[CaseFile, ...], dict[str, Any]]:
    ground = task / "ground_truth"
    required_apis = set(json.loads((ground / "required_apis.json").read_text()))
    state = starting_state(data, task, specs, required_apis)
    directory = case_dir / prefix
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "starting-state.json"
    path.write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")
    attachment = CaseFile((Path(prefix) / path.name).as_posix(), path)
    # Keep expected values, evaluator code, and API-hinted docs in metadata, outside the files passed to the rollout.
    return (attachment,), grader_metadata(data, ground, required_apis)


def starting_state(data: Path, task: Path, specs: dict[str, Any], required_apis: set[str]) -> dict[str, Any]:
    ground = task / "ground_truth"
    required_apps = set(json.loads((ground / "required_apps.json").read_text()))
    state = {}
    with ExitStack() as stack:
        dbs = {}
        owners = {}
        for app in sorted(required_apps & PROJECTORS.keys()):
            db = stack.enter_context(closing(sqlite3.connect(":memory:")))
            base_path = data / "base_dbs" / f"{app}.db"
            base = stack.enter_context(closing(sqlite3.connect(f"{base_path.as_uri()}?mode=ro", uri=True)))
            base.backup(db)
            with (task / "dbs" / f"{app}.jsonl").open() as changes:
                for line in changes:
                    statement, parameters, many = json.loads(line)
                    if statement.split(maxsplit=1)[0].upper() not in {"INSERT", "UPDATE", "DELETE"}:
                        raise ValueError(f"Unsupported AppWorld database change for {app}")
                    (db.executemany if many else db.execute)(statement, parameters)
            db.execute("PRAGMA query_only = ON")
            db.row_factory = sqlite3.Row
            field = "phone_number" if app == "phone" else "email"
            owner = account_id(db, field, specs["supervisor"][field])
            prefix = f"{app}."
            apis = {api.removeprefix(prefix) for api in required_apis if api.startswith(prefix)}
            view = PROJECTORS[app](db, owner, apis, specs)
            if app == "file_system":
                for file in view.get("files", {}).get("rows", []):
                    file["same_path_and_content_in_base"] = (
                        base.execute(
                            "SELECT 1 FROM files WHERE user_id = ? AND tilde_path = ? AND content = ? LIMIT 1",
                            (owner, file["tilde_path"], file["content"]),
                        ).fetchone()
                        is not None
                    )
            state[app] = {"account_id": owner, **view}
            dbs[app] = db
            owners[app] = owner
        if {"phone", "venmo"} <= dbs.keys():
            state["phone_venmo_links"] = phone_venmo_links(dbs["phone"], dbs["venmo"], owners["phone"])
    return {
        "task_datetime": specs["datetime"],
        "data_version": (data / "version.txt").read_text().strip(),
        "unsupported_apps": sorted(required_apps - PROJECTORS.keys()),
        "data": state,
    }


def _compact_api_docs(data: Path, required_apis: set[str]) -> dict[str, Any]:
    docs_dir = data / "api_docs" / "standard"
    if not docs_dir.is_dir():
        return {}
    by_app: dict[str, list[str]] = {}
    for full_name in sorted(required_apis):
        if "." not in full_name:
            continue
        app, api = full_name.split(".", 1)
        by_app.setdefault(app, []).append(api)
    result: dict[str, Any] = {}
    for app, api_names in by_app.items():
        doc_path = docs_dir / f"{app}.json"
        if not doc_path.is_file():
            continue
        app_docs = json.loads(doc_path.read_text())
        for api in api_names:
            entry = app_docs.get(api)
            if not isinstance(entry, dict):
                continue
            result[f"{app}.{api}"] = {
                "description": entry.get("description"),
                "parameters": [
                    {
                        "name": param.get("name"),
                        "type": param.get("type"),
                        "required": param.get("required"),
                    }
                    for param in entry.get("parameters") or ()
                    if isinstance(param, dict) and param.get("name") != "access_token"
                ],
                "response_success": (entry.get("response_schemas") or {}).get("success"),
            }
    return result


def grader_metadata(data: Path, ground: Path, required_apis: set[str]) -> dict[str, Any]:
    metadata: dict[str, Any] = {"official_answer": json.loads((ground / "answer.json").read_text())}
    private_path = ground / "private_data.json"
    if private_path.is_file():
        private = json.loads(private_path.read_text())
        if private:
            metadata["grader_inputs"] = private
    evaluation_path = ground / "evaluation.py"
    if evaluation_path.is_file():
        metadata["evaluation_code"] = evaluation_path.read_text(encoding="utf-8")
    api_docs = _compact_api_docs(data, required_apis)
    if api_docs:
        metadata["api_docs"] = api_docs
    return metadata
