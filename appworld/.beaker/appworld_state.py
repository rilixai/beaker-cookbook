"""Build a case-scoped view of the prepared AppWorld starting state."""

from __future__ import annotations

import json
import sqlite3
from ast import ClassDef, FunctionDef, get_source_segment, parse
from contextlib import ExitStack, closing
from pathlib import Path
from shutil import copyfile
from typing import Any

from audit_visibility import PROJECTORS, account_id, phone_venmo_links
from beaker import CaseFile


# Select source by the task's declared APIs. Only include the named endpoints
# and model hooks that explain their database writes.
ACTION_SOURCE = {
    "spotify.review_song": ("SongReview",),
    "spotify.update_song_review": ("SongReview",),
    "venmo.show_social_feed": (),
    "venmo.like_transaction": ("TransactionLike",),
    "venmo.create_transaction": (),
    "phone.send_text_message": (),
}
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
    apps: Path,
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
    (directory / "starting-state.json").write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")
    copyfile(ground / "evaluation.py", directory / "evaluation.py")
    copyfile(ground / "test_data.json", directory / "test_data.json")
    names = ["starting-state.json", "evaluation.py", "test_data.json"]
    for name, source in (
        ("file-task-setup.py", file_setup_source(ground, state)),
        ("app-actions.py", action_source(apps, required_apis)),
    ):
        if source:
            (directory / name).write_text(source, encoding="utf-8")
            names.append(name)
    files = tuple(CaseFile((Path(prefix) / name).as_posix(), directory / name) for name in names)
    # Keep expected values in metadata, outside the files passed to the rollout.
    return files, grader_metadata(ground, required_apis)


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


def action_source(apps: Path, required_apis: set[str]) -> str:
    excerpts = []
    hooks: dict[str, set[str]] = {}
    for api in sorted(required_apis & ACTION_SOURCE.keys()):
        app, name = api.split(".")
        source = (apps / app / "apis.py").read_text(encoding="utf-8")
        for node in parse(source).body:
            if isinstance(node, FunctionDef) and node.name == name:
                excerpts.append(f"# apps/{app}/apis.py:{node.lineno}\n{get_source_segment(source, node)}")
        hooks.setdefault(app, set()).update(ACTION_SOURCE[api])
    for app, classes in sorted(hooks.items()):
        if not classes:
            continue
        source = (apps / app / "models.py").read_text(encoding="utf-8")
        for cls in parse(source).body:
            if isinstance(cls, ClassDef) and cls.name in classes:
                for node in cls.body:
                    if isinstance(node, FunctionDef) and node.name == "_post_change":
                        excerpts.append(
                            f"# apps/{app}/models.py:{node.lineno} ({cls.name})\n{get_source_segment(source, node)}"
                        )
    return "\n\n".join(excerpts)


def grader_metadata(ground: Path, required_apis: set[str]) -> dict[str, Any]:
    metadata = {"official_answer": json.loads((ground / "answer.json").read_text())}
    fields = set().union(*(GRADER_FIELDS[api] for api in required_apis & GRADER_FIELDS.keys()))
    if fields:
        private = json.loads((ground / "private_data.json").read_text())
        metadata["grader_inputs"] = {key: private[key] for key in sorted(fields & private.keys())}
    return metadata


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
