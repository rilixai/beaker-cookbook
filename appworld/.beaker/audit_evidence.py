"""Package read-only state for selected AppWorld Task Goal Completion audits."""

from __future__ import annotations

import ast
import gzip
import hashlib
import io
import json
import re
import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from appworld_setup import APPS_SHA256, COMMIT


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


def records(db: sqlite3.Connection, query: str, *args: Any) -> list[dict[str, Any]]:
    return [dict(row) for row in db.execute(query, args)]


def exactly_one(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if len(rows) != 1:
        raise ValueError(f"Expected one AppWorld record, found {len(rows)}")
    return rows[0]


def spotify_state(db: sqlite3.Connection, email: str) -> dict[str, Any]:
    user = exactly_one(records(db, "SELECT id FROM users WHERE email = ?", email))
    playlists = records(db, "SELECT id, title, is_public FROM playlists WHERE user_id = ? ORDER BY id", user["id"])
    songs = records(
        db,
        """SELECT m.playlist_id, s.id AS song_id, s.title, s.like_count
        FROM playlist_songs m JOIN songs s ON s.id = m.song_id JOIN playlists p ON p.id = m.playlist_id
        WHERE p.user_id = ? ORDER BY s.like_count DESC, m.playlist_id, s.id""",
        user["id"],
    )
    return {"spotify_account_id": user["id"], "playlists": playlists, "playlist_song_membership": songs}


def roommate_state(phone: sqlite3.Connection, venmo: sqlite3.Connection, spec: dict[str, Any]) -> dict[str, Any]:
    owner = spec["supervisor"]
    phone_id = exactly_one(records(phone, "SELECT id FROM users WHERE phone_number = ?", owner["phone_number"]))["id"]
    venmo_id = exactly_one(records(venmo, "SELECT id FROM users WHERE email = ?", owner["email"]))["id"]
    contacts = records(
        phone,
        """SELECT id, first_name, email, relationships FROM contacts WHERE user_id = ?
        AND EXISTS (SELECT 1 FROM json_each(relationships) WHERE value = 'roommate') ORDER BY id""",
        phone_id,
    )
    roommates = []
    for contact in contacts:
        accounts = records(venmo, "SELECT id FROM users WHERE email = ?", contact["email"])
        roommates.append(
            {
                "contact_id": contact["id"],
                "first_name": contact["first_name"],
                "relationship": "roommate",
                "venmo_user_id_matched_by_email": exactly_one(accounts)["id"] if accounts else None,
            }
        )
    # Match show_social_feed: public transactions involving a friend, excluding the caller.
    feed = records(
        venmo,
        """WITH friends AS (SELECT friend_id FROM friendships WHERE user_id = ?1)
        SELECT t.id, t.sender_id, t.receiver_id, t.created_at, t.private, t.like_count,
          EXISTS (SELECT 1 FROM transaction_likes l WHERE l.transaction_id = t.id AND l.user_id = ?1)
            AS already_liked
        FROM transactions t WHERE t.private = 0 AND date(t.created_at) = date(?2)
          AND ((t.sender_id IN friends AND t.receiver_id != ?1)
            OR (t.receiver_id IN friends AND t.sender_id != ?1))
        ORDER BY t.created_at DESC, t.id""",
        venmo_id,
        spec["datetime"],
    )
    return {
        "phone_account_id": phone_id,
        "venmo_account_id": venmo_id,
        "roommate_contacts": roommates,
        "venmo_friends": records(
            venmo, "SELECT friend_id FROM friendships WHERE user_id = ? ORDER BY friend_id", venmo_id
        ),
        "visible_social_feed_transactions_for_task_date": feed,
    }


def grocery_state(
    phone: sqlite3.Connection, venmo: sqlite3.Connection, spec: dict[str, Any], friend: str, amount: int
) -> dict[str, Any]:
    owner = spec["supervisor"]
    phone_id = exactly_one(records(phone, "SELECT id FROM users WHERE phone_number = ?", owner["phone_number"]))["id"]
    contact = exactly_one(
        records(
            phone,
            "SELECT id, first_name, email, phone_number FROM contacts WHERE user_id = ? AND first_name = ?",
            phone_id,
            friend,
        )
    )
    recipient_phone = exactly_one(
        records(phone, "SELECT id FROM users WHERE phone_number = ?", contact["phone_number"])
    )["id"]
    recipient_venmo = exactly_one(records(venmo, "SELECT id FROM users WHERE email = ?", contact["email"]))["id"]
    payer = exactly_one(
        records(
            venmo,
            "SELECT id, venmo_balance >= ? AS sufficient_balance FROM users WHERE email = ?",
            amount,
            owner["email"],
        )
    )
    messages = records(
        phone,
        """SELECT id, sender_id, receiver_id, created_at, message FROM global_text_messages
        WHERE ((sender_id = ? AND receiver_id = ?) OR (sender_id = ? AND receiver_id = ?))
        AND date(created_at) = date(?, '-1 day') ORDER BY created_at, id""",
        phone_id,
        recipient_phone,
        recipient_phone,
        phone_id,
        spec["datetime"],
    )
    return {
        "phone_account_id": phone_id,
        "venmo_account_id": payer["id"],
        "contact_id": contact["id"],
        "contact_first_name": contact["first_name"],
        "phone_user_id_matched_by_phone_number": recipient_phone,
        "venmo_user_id_matched_by_email": recipient_venmo,
        "prior_day_messages": messages,
        "sufficient_venmo_balance": bool(payer["sufficient_balance"]),
    }


def source_excerpt(raw: bytes, path: str, *names: str) -> bytes:
    text = raw.decode()
    lines = text.splitlines()
    tree = ast.parse(text)
    excerpts = [f"# Upstream: {path}\n# File SHA-256: {digest(raw)}"]
    for name in names:
        outer, _, method = name.partition(".")
        node = next(n for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name == outer)
        if method:
            node = next(n for n in node.body if isinstance(n, ast.FunctionDef) and n.name == method)
        start = min([node.lineno, *(d.lineno for d in node.decorator_list)])
        excerpts.append(f"# Lines {start}-{node.end_lineno}\n" + "\n".join(lines[start - 1 : node.end_lineno]))
    return ("\n\n".join(excerpts) + "\n").encode()


def app_excerpt(apps: ZipFile, path: str, *names: str) -> bytes:
    return source_excerpt(apps.read(path), path, *names)


def case_documents(data: ZipFile, apps: ZipFile, cache: Path, task: str, spec: dict[str, Any]) -> dict[str, bytes]:
    ground = f"{task}/ground_truth"
    public = json.loads(data.read(f"{ground}/public_data.json"))
    private = json.loads(data.read(f"{ground}/private_data.json"))
    if not private and public == {"library_name": "playlists", "most_least": "most", "metric_adjective": "liked"}:
        app_names = ("spotify",)
        with closing(app_db(data, cache, task, "spotify")) as db:
            state = spotify_state(db, spec["supervisor"]["email"])
        import appworld

        comparison = "common/evaluation.py"
        package = Path(appworld.__file__).parent
        sources = {
            "spotify-apis.py": app_excerpt(apps, "apps/spotify/apis.py", "show_playlist_library", "show_song"),
            "answer-comparison.py": source_excerpt((package / comparison).read_bytes(), comparison, "answer_to_text"),
        }
    else:
        is_roommate = public == {"relation": "roommate", "yesterday_today": "today"} and private.keys() == {
            "recent_transaction_ids",
            "relative_transaction_ids",
            "recent_relative_transaction_ids",
        }
        is_grocery = public.keys() == {"friend_first_name", "note", "message_text"} and private.keys() == {
            "grocery_cost",
            "friend_phone_user_id",
            "friend_venmo_user_id",
        }
        if not (is_roommate or is_grocery):
            raise ValueError(f"Starting-state export does not support {task.rsplit('/', 1)[-1]}")
        app_names = ("phone", "venmo")
        with (
            closing(app_db(data, cache, task, "phone")) as phone,
            closing(app_db(data, cache, task, "venmo")) as venmo,
        ):
            if is_roommate:
                state = roommate_state(phone, venmo, spec)
                sources = {
                    "phone-apis.py": app_excerpt(apps, "apps/phone/apis.py", "search_contacts"),
                    "venmo-apis.py": app_excerpt(apps, "apps/venmo/apis.py", "show_social_feed", "like_transaction"),
                    "venmo-models.py": app_excerpt(apps, "apps/venmo/models.py", "TransactionLike._post_change"),
                }
            else:
                state = grocery_state(phone, venmo, spec, public["friend_first_name"], private["grocery_cost"])
                sources = {
                    "phone-apis.py": app_excerpt(apps, "apps/phone/apis.py", "search_contacts", "send_text_message"),
                    "venmo-apis.py": app_excerpt(apps, "apps/venmo/apis.py", "create_transaction"),
                }

    return {
        "starting-state.json": json_bytes(
            {
                "task_datetime": spec["datetime"],
                "data_version": DATA_VERSION,
                "data_archive_sha256": DATA_SHA256,
                "apps_archive_sha256": APPS_SHA256,
                "source": {
                    path: digest(data.read(path))
                    for app in app_names
                    for path in (
                        f"data/base_dbs/{app}.db",
                        f"{task}/dbs/{app}.jsonl",
                    )
                },
                "data": state,
            }
        ),
        "ground_truth--public_data.json": data.read(f"{ground}/public_data.json"),
        "ground_truth--private_data.json": data.read(f"{ground}/private_data.json"),
        "ground_truth--evaluation.py": data.read(f"{ground}/evaluation.py"),
        "ground_truth--answer.json": data.read(f"{ground}/answer.json"),
        "ground_truth--test_data.json": data.read(f"{ground}/test_data.json"),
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
