"""Build a case-scoped view of the prepared AppWorld starting state."""

from __future__ import annotations

import json
import sqlite3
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
            with closing(sqlite3.connect(f"{(data / 'base_dbs' / f'{app}.db').as_uri()}?mode=ro", uri=True)) as base:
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
            state[app] = {"account_id": owner, **PROJECTORS[app](db, owner, apis, specs)}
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
