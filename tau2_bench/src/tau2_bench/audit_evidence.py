"""Attach case-scoped evidence for the two reviewed tau2 tasks."""

import json
from pathlib import Path
from typing import Any

from beaker import CaseFile
from tau2.data_model.tasks import Task
from tau2.evaluator import evaluator

from tau2_bench.data import TaskRef, data_dir


AUDIT_CASES = {("airline", "39"), ("retail", "52")}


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


def stage_audit_evidence(ref: TaskRef, task: Task, destination: Path) -> tuple[CaseFile, ...]:
    domain = data_dir() / "tau2/domains" / ref.domain
    grader = Path(evaluator.__file__).resolve().parent
    recipe = Path(__file__).resolve().parent
    database = json.loads((domain / "db.json").read_bytes())
    if ref.domain == "airline":
        state = _airline_state(database)
        component = "evaluator_communicate.py"
    else:
        state = _retail_state(database)
        component = "evaluator_nl_assertions.py"
    files = {
        "task.json": task.model_dump_json(indent=2).encode(),
        "policy.md": (domain / "policy.md").read_bytes(),
        "starting-state.json": json.dumps(state, indent=2, ensure_ascii=False).encode(),
        **{f"grader/{name}": (grader / name).read_bytes() for name in ("evaluator.py", "evaluator_env.py", component)},
        **{
            f"grader/{name}": (recipe / name).read_bytes()
            for name in ("benchmark.py", "database_scoring.py", "scoring.py")
        },
    }
    attachments = []
    for name, content in files.items():
        path = destination / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        attachments.append(CaseFile(name, path))
    return tuple(attachments)
