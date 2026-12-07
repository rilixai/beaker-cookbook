"""Build a case-scoped view of the prepared AppWorld starting state."""

from __future__ import annotations

import json
import sqlite3
from contextlib import ExitStack, closing
from pathlib import Path
from typing import Any

from audit_visibility import PROJECTORS, account_id, phone_venmo_links
from beaker import CaseFile


GRADER_FIELDS = {
    "spotify.review_song": {"to_add_review_song_ids", "to_update_review_song_ids"},
    "spotify.update_song_review": {"to_add_review_song_ids", "to_update_review_song_ids"},
    "venmo.like_transaction": {
        "recent_transaction_ids",
        "relative_transaction_ids",
        "recent_relative_transaction_ids",
    },
    "venmo.create_transaction": {"grocery_cost", "friend_phone_user_id", "friend_venmo_user_id"},
}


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
    # Keep expected values in metadata, outside the files passed to the rollout.
    return (attachment,), grader_metadata(ground, required_apis)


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


def grader_metadata(ground: Path, required_apis: set[str]) -> dict[str, Any]:
    metadata = {"official_answer": json.loads((ground / "answer.json").read_text())}
    fields = set().union(*(GRADER_FIELDS[api] for api in required_apis & GRADER_FIELDS.keys()))
    if fields:
        private = json.loads((ground / "private_data.json").read_text())
        metadata["grader_inputs"] = {key: private[key] for key in sorted(fields & private.keys())}
    return metadata
