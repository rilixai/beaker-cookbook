"""Build a case-scoped view of the prepared AppWorld starting state."""

from __future__ import annotations

import json
import sqlite3
from ast import ClassDef, FunctionDef, get_source_segment, parse
from contextlib import ExitStack, closing
from pathlib import Path
from typing import Any

from audit_visibility import PROJECTORS, account_id, phone_venmo_links


def starting_state(data: Path, task: Path, specs: dict[str, Any]) -> dict[str, Any]:
    ground = task / "ground_truth"
    required_apps = set(json.loads((ground / "required_apps.json").read_text()))
    required_apis = json.loads((ground / "required_apis.json").read_text())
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


def file_setup_source(ground: Path, state: dict[str, Any]) -> str:
    files = state["data"].get("file_system", {}).get("files", {}).get("rows", [])
    generator = ground / "generator.py"
    if not any(file["content_is_binary_placeholder"] for file in files) or not generator.is_file():
        return ""
    source = generator.read_text(encoding="utf-8")
    return "\n\n".join(
        segment
        for cls in parse(source).body
        if isinstance(cls, ClassDef)
        for method in cls.body
        if isinstance(method, FunctionDef) and method.name == "_setup"
        if (segment := get_source_segment(source, method))
    )
