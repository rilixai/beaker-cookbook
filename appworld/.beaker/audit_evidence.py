"""Package read-only state for selected AppWorld Task Goal Completion audits."""

from __future__ import annotations

import ast
import gzip
import hashlib
import io
import json
import re
import sqlite3
from contextlib import ExitStack, closing
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from appworld_setup import APPS_SHA256, COMMIT
from audit_visibility import PROJECTORS, account_id, phone_venmo_links


DATA_URL = "https://s3.us-west-2.amazonaws.com/appworld.dev/data-0.2.0.bundle"
DATA_SHA256 = "c9299e6cafe92bce4592a3c117c047c973d1554a667c21dd81537e78ab2f532e"
APPS_URL = (
    f"https://media.githubusercontent.com/media/StonyBrookNLP/appworld/{COMMIT}/src/appworld/.source/apps.bundle"
)
DATA_VERSION = "0.2.0"
REPOSITORY = "StonyBrookNLP/appworld"


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def json_bytes(value: Any) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode()


def pinned_bundle(url: str, sha256: str) -> ZipFile:
    import requests
    from appworld.common.constants import PASSWORD, SALT
    from appworld.common.crypto import decrypt_bytes

    response = requests.get(url, timeout=120)
    response.raise_for_status()
    if digest(response.content) != sha256:
        raise ValueError(f"AppWorld bundle checksum mismatch: {url}")
    return ZipFile(io.BytesIO(decrypt_bytes(response.content, PASSWORD, SALT)))


def app_db(bundle: ZipFile, directory: Path, task: str, app: str) -> sqlite3.Connection:
    base_file = directory / f"{app}.db"
    if not base_file.exists():
        base_file.write_bytes(bundle.read(f"data/base_dbs/{app}.db"))
    db = sqlite3.connect(":memory:")
    try:
        with closing(sqlite3.connect(f"{base_file.as_uri()}?mode=ro", uri=True)) as base:
            base.backup(db)
        for line in bundle.read(f"{task}/dbs/{app}.jsonl").splitlines():
            statement, parameters, many = json.loads(line)
            # These are pinned fixture changes. Replay only data statements on the local copy.
            if not re.match(r"^(INSERT|UPDATE|DELETE)\s", statement, re.IGNORECASE):
                raise ValueError(f"Unsupported AppWorld database change for {app}")
            (db.executemany if many else db.execute)(statement, parameters)
        db.commit()
        db.execute("PRAGMA query_only = ON")
        db.row_factory = sqlite3.Row
    except BaseException:
        db.close()
        raise
    return db


def source_excerpt(raw: bytes, path: str, *names: str) -> bytes:
    text = raw.decode()
    lines = text.splitlines()
    tree = ast.parse(text)
    excerpts = [f"# Upstream: {path}\n# File SHA-256: {digest(raw)}"]
    for name in names:
        outer, _, method = name.partition(".")
        node = next(
            (
                n
                for n in tree.body
                if isinstance(n, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == outer
            ),
            None,
        )
        if method and isinstance(node, ast.ClassDef):
            node = next((n for n in node.body if isinstance(n, ast.FunctionDef) and n.name == method), None)
        if node is None:
            excerpts.append(f"# No source excerpt available for {name}")
            continue
        start = min([node.lineno, *(d.lineno for d in node.decorator_list)])
        excerpts.append(f"# Lines {start}-{node.end_lineno}\n" + "\n".join(lines[start - 1 : node.end_lineno]))
    return ("\n\n".join(excerpts) + "\n").encode()


def case_documents(data: ZipFile, apps: ZipFile, cache: Path, task: str, spec: dict[str, Any]) -> dict[str, bytes]:
    ground = f"{task}/ground_truth"
    required_apps = set(json.loads(data.read(f"{ground}/required_apps.json")))
    required_apis = {tuple(api.split(".", 1)) for api in json.loads(data.read(f"{ground}/required_apis.json"))}
    # The upstream lists include setup APIs such as login and account-password lookup.
    # Export state only for supported task apps; never include authentication code or DB records.
    names = sorted(required_apps & PROJECTORS.keys())
    sources = {}
    state: dict[str, Any] = {}
    with ExitStack() as stack:
        dbs = {app: stack.enter_context(closing(app_db(data, cache, task, app))) for app in names}
        owners = {}
        for app, db in dbs.items():
            field = "phone_number" if app == "phone" else "email"
            owners[app] = account_id(db, field, spec["supervisor"][field])
            apis = {api for owner, api in required_apis if owner == app and api != "login"}
            state[app] = {"account_id": owners[app], **PROJECTORS[app](db, owners[app], apis, spec)}
            if apis:
                path = f"apps/{app}/apis.py"
                sources[f"{app}-apis.py"] = source_excerpt(apps.read(path), path, *sorted(apis))
            if app == "file_system" and "content_note" in state[app].get("files", {}):
                # The setup source can explain which files the task creates and which come from base state.
                path = f"{ground}/generator.py"
                if path in data.namelist():
                    raw = data.read(path)
                    setup_methods = [
                        f"{node.name}._setup"
                        for node in ast.parse(raw).body
                        if isinstance(node, ast.ClassDef)
                        and any(isinstance(child, ast.FunctionDef) and child.name == "_setup" for child in node.body)
                    ]
                    if setup_methods:
                        sources["ground_truth--setup.py"] = source_excerpt(raw, path, *setup_methods)
            if ("venmo", "like_transaction") in required_apis and app == "venmo":
                path = "apps/venmo/models.py"
                sources["venmo-models.py"] = source_excerpt(apps.read(path), path, "TransactionLike._post_change")
        if {"phone", "venmo"} <= dbs.keys():
            state["phone_venmo_links"] = phone_venmo_links(dbs["phone"], dbs["venmo"], owners["phone"])
    if "spotify" in names:
        import appworld

        path = "common/evaluation.py"
        sources["answer-comparison.py"] = source_excerpt(
            (Path(appworld.__file__).parent / path).read_bytes(), path, "answer_to_text"
        )
    return {
        "starting-state.json": json_bytes(
            {
                "task_datetime": spec["datetime"],
                "data_version": DATA_VERSION,
                "data_archive_sha256": DATA_SHA256,
                "apps_archive_sha256": APPS_SHA256,
                "unsupported_apps": sorted(required_apps - PROJECTORS.keys()),
                "source": {
                    path: digest(data.read(path))
                    for app in names
                    for path in (f"data/base_dbs/{app}.db", f"{task}/dbs/{app}.jsonl")
                },
                "data": state,
            }
        ),
        **{
            f"ground_truth--{name}": data.read(f"{ground}/{name}")
            for name in ("public_data.json", "private_data.json", "evaluation.py", "answer.json", "test_data.json")
        },
        **sources,
    }


def write_evidence(output: Path, case_id: str, documents: dict[str, bytes]) -> dict[str, str | int]:
    decoded = json_bytes(
        {
            "task_id": case_id,
            "source_commit": COMMIT,
            "documents": {
                name: {
                    "text": content.decode(),
                    "sha256": digest(content),
                    "bytes": len(content),
                    "status": "available",
                }
                for name, content in documents.items()
            },
        }
    )
    payload = gzip.compress(decoded, mtime=0)
    files = io.BytesIO()
    with ZipFile(files, "w", compression=ZIP_DEFLATED) as archive:
        for name, content in documents.items():
            archive.writestr(ZipInfo(name), content, compress_type=ZIP_DEFLATED)
    zipped = files.getvalue()
    sha = digest(payload)
    zip_sha = digest(zipped)
    path = f"review-evidence/{sha}.json.gz"
    archive_path = f"review-evidence/{zip_sha}.zip"
    (output / path).write_bytes(payload)
    (output / archive_path).write_bytes(zipped)
    return {
        "artifact_path": path,
        "sha256": sha,
        "decoded_bytes": len(decoded),
        "source_commit": COMMIT,
        "archive_path": archive_path,
        "archive_sha256": zip_sha,
    }


def export_audit_dataset(output: Path, task_ids: list[str]) -> None:
    if len(set(task_ids)) != len(task_ids) or not task_ids:
        raise ValueError("Select distinct AppWorld task IDs")
    if output.exists():
        raise ValueError("Choose a new output directory")
    with pinned_bundle(DATA_URL, DATA_SHA256) as data, pinned_bundle(APPS_URL, APPS_SHA256) as apps:
        if data.read("data/version.txt").decode().strip() != DATA_VERSION:
            raise ValueError("AppWorld data version does not match the pinned evaluator")
        official = {
            split: data.read(f"data/datasets/{name}.txt").decode().splitlines()
            for split, name in (("train", "train"), ("test", "dev"))
        }
        selected = {case for cases in official.values() for case in cases if case in task_ids}
        if selected != set(task_ids):
            raise ValueError(f"Unknown AppWorld train/dev task IDs: {sorted(set(task_ids) - selected)}")
        with TemporaryDirectory(prefix=".appworld-audit-", dir=output.parent) as temporary:
            cache = Path(temporary)
            staging = cache / "dataset"
            (staging / "review-evidence").mkdir(parents=True)
            evidence = {}
            for split, cases in official.items():
                with (staging / f"{split}.jsonl").open("w") as rows:
                    for case in cases:
                        if case not in selected:
                            continue
                        task = f"data/tasks/{case}"
                        spec = json.loads(data.read(f"{task}/specs.json"))
                        row = {
                            "id": case,
                            "input": {"task_id": case, "instruction": spec["instruction"]},
                            "expected": json.loads(data.read(f"{task}/ground_truth/test_data.json")),
                        }
                        rows.write(json.dumps(row) + "\n")
                        evidence[case] = write_evidence(staging, case, case_documents(data, apps, cache, task, spec))
            (staging / "manifest.json").write_bytes(
                json_bytes(
                    {
                        "source": REPOSITORY,
                        "commit": COMMIT,
                        "metadata": {"review_documents": evidence},
                    }
                )
            )
            staging.rename(output)
