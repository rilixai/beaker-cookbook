"""Export the two tau2 audit cases without running the agent or grader."""

import gzip
import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from tau2.evaluator import evaluator

from tau2_bench import UPSTREAM_COMMIT, benchmark
from tau2_bench.data import Domain, ensure_data, row_for


AUDIT_CASES = ("airline-39", "retail-52")


def _airline_state(database: dict[str, Any]) -> dict[str, Any]:
    reservation_ids = database["users"]["amelia_davis_8890"]["reservations"]
    reservations = [database["reservations"][key] for key in reservation_ids]
    return {
        "reservations": {
            record["reservation_id"]: {
                key: record[key] for key in ("cabin", "created_at", "insurance", "flights", "payment_history")
            }
            for record in reservations
        },
        "flight_status_by_date": {
            f"{segment['flight_number']}:{segment['date']}": database["flights"][segment["flight_number"]]["dates"][
                segment["date"]
            ]["status"]
            for record in reservations
            for segment in record["flights"]
        },
    }


def _retail_state(database: dict[str, Any]) -> dict[str, Any]:
    order = database["orders"]["#W4689314"]
    return {
        "order": {key: order[key] for key in ("order_id", "items", "status")},
        "same_product_catalog": database["products"]["8940227892"],
    }


def _json(value: object) -> bytes:
    return json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False).encode()


def _write_bundle(output: Path, case_id: str, files: dict[str, bytes]) -> dict[str, str | int]:
    decoded = _json(
        {
            "task_id": case_id,
            "source_commit": UPSTREAM_COMMIT,
            "documents": {
                name: {
                    "text": content.decode(),
                    "sha256": hashlib.sha256(content).hexdigest(),
                    "bytes": len(content),
                    "status": "available",
                }
                for name, content in files.items()
            },
        }
    )
    compressed = gzip.compress(decoded, mtime=0)
    buffer = io.BytesIO()
    with ZipFile(buffer, "w") as archive:
        for name, content in files.items():
            archive.writestr(ZipInfo(name), content, compress_type=ZIP_DEFLATED)
    zipped = buffer.getvalue()
    sha = hashlib.sha256(compressed).hexdigest()
    archive_sha = hashlib.sha256(zipped).hexdigest()
    path = f"review-evidence/{sha}.json.gz"
    archive_path = f"review-evidence/{archive_sha}.zip"
    (output / path).write_bytes(compressed)
    (output / archive_path).write_bytes(zipped)
    return {
        "artifact_path": path,
        "sha256": sha,
        "decoded_bytes": len(decoded),
        "source_commit": UPSTREAM_COMMIT,
        "archive_path": archive_path,
        "archive_sha256": archive_sha,
    }


def prepare_audit(output: Path, case_ids: list[str]) -> None:
    if not case_ids or len(set(case_ids)) != len(case_ids) or set(case_ids) - set(AUDIT_CASES):
        raise ValueError("Select distinct tau2 audit cases")
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    upstream = ensure_data() / "tau2/domains"
    grader = Path(evaluator.__file__).resolve().parent
    recipe = Path(__file__).resolve().parent
    with TemporaryDirectory(prefix=".tau2-audit-", dir=output.parent) as temp:
        staging = Path(temp) / "dataset"
        (staging / "review-evidence").mkdir(parents=True)
        entries = {}
        with (staging / "test.jsonl").open("w") as rows:
            for case_id in case_ids:
                domain: Domain = "airline" if case_id == "airline-39" else "retail"
                task_id = case_id.split("-", 1)[1]
                task = benchmark.task(domain, task_id)
                rows.write(row_for(domain, task_id).model_dump_json() + "\n")
                database = json.loads((upstream / domain / "db.json").read_bytes())
                state = _airline_state(database) if domain == "airline" else _retail_state(database)
                component = "evaluator_communicate.py" if domain == "airline" else "evaluator_nl_assertions.py"
                files = {
                    "task.json": _json(task.model_dump(mode="json")),
                    "policy.md": (upstream / domain / "policy.md").read_bytes(),
                    "starting-state.json": _json(state),
                    **{
                        f"grader/{name}": (grader / name).read_bytes()
                        for name in ("evaluator.py", "evaluator_env.py", component)
                    },
                    **{
                        f"grader/{name}": (recipe / name).read_bytes()
                        for name in ("benchmark.py", "database_scoring.py", "scoring.py")
                    },
                }
                entries[case_id] = _write_bundle(staging, case_id, files)
        (staging / "manifest.json").write_bytes(
            _json({"upstream_commit": UPSTREAM_COMMIT, "metadata": {"review_documents": entries}})
        )
        staging.rename(output)
