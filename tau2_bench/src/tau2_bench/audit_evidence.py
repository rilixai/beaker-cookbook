"""Attach pinned task and grader evidence for dataset review."""

import json
import re
from functools import cache
from pathlib import Path
from typing import Any

from beaker import CaseFile
from tau2.data_model.tasks import Task
from tau2.evaluator import evaluator

from tau2_bench.data import TaskRef, data_dir


@cache
def _database(path: Path) -> dict[str, Any]:
    records: dict[str, Any] = json.loads(path.read_bytes())
    return records


def _mentions(text: str, value: str) -> bool:
    return bool(value and re.search(rf"(?<!\w){re.escape(value.casefold())}(?!\w)", text))


def _customer_ids(
    users: dict[str, Any], orders: dict[str, Any], order_key: str, arguments: list[dict[str, Any]], scenario: str
) -> set[str]:
    identities = {
        key for key, user in users.items() if _mentions(scenario, key) or _mentions(scenario, user.get("email", ""))
    }
    if identities:
        return identities

    referenced = {arg["user_id"] for arg in arguments if arg.get("user_id") in users}
    referenced.update(orders[arg[order_key]]["user_id"] for arg in arguments if arg.get(order_key) in orders)
    if referenced:
        return referenced

    names = {
        key
        for key, user in users.items()
        if _mentions(scenario, f"{user['name']['first_name']} {user['name']['last_name']}")
    }
    if len(names) > 1:
        return {key for key in names if _mentions(scenario, str(users[key]["address"]["zip"]))}
    return names


def _airline_state(
    database: dict[str, Any], reservations: dict[str, Any], arguments: list[dict[str, Any]]
) -> dict[str, Any]:
    flights = database["flights"]
    queries = {
        (arg["origin"], arg["destination"], arg["date"])
        for arg in arguments
        if {"origin", "destination", "date"} <= arg.keys()
    }
    referenced_segments = [segment for arg in arguments for segment in arg.get("flights", [])]
    for reservation in reservations.values():
        for segment in reservation["flights"]:
            referenced_segments.append(segment)
            # A nonstop alternative can cover the whole trip, not just an existing leg.
            origin, destination = reservation["origin"], reservation["destination"]
            if segment["origin"] == destination or segment["destination"] == origin:
                origin, destination = destination, origin
            queries.add((origin, destination, segment["date"]))

    for segment in referenced_segments:
        flight = flights.get(segment["flight_number"])
        if flight is not None:
            queries.add((flight["origin"], flight["destination"], segment["date"]))

    dates_by_route: dict[tuple[str, str], set[str]] = {}
    for origin, destination, date in queries:
        dates_by_route.setdefault((origin, destination), set()).add(date)
    selected = {}
    for key, flight in flights.items():
        dates = dates_by_route.get((flight["origin"], flight["destination"]))
        if dates:
            selected[key] = {
                **flight,
                "dates": {d: flight["dates"][d] for d in sorted(dates & flight["dates"].keys())},
            }
    return {
        "reservations": reservations,
        "flight_queries": [dict(origin=o, destination=d, date=date) for o, d, date in sorted(queries)],
        "flights": selected,
    }


def _retail_state(
    database: dict[str, Any], orders: dict[str, Any], arguments: list[dict[str, Any]], scenario: str
) -> dict[str, Any]:
    product_ids = {item["product_id"] for order in orders.values() for item in order["items"]}
    product_ids.update(arg.get("product_id") for arg in arguments)
    item_ids = {arg.get("item_id") for arg in arguments}
    item_ids.update(item for arg in arguments for item in arg.get("new_item_ids", []))
    return {
        "orders": orders,
        "products": {
            key: product
            for key, product in database["products"].items()
            if key in product_ids or item_ids.intersection(product["variants"]) or _mentions(scenario, product["name"])
        },
    }


def _starting_state(ref: TaskRef, task: Task, database: dict[str, Any]) -> dict[str, Any]:
    # The pinned airline and retail tasks start directly from the domain database.
    initial = task.initial_state
    if initial and (initial.initialization_data or initial.initialization_actions):
        return {"limitations": ["This case has simulator initialization that the starting snapshot cannot represent."]}

    actions = task.evaluation_criteria.actions if task.evaluation_criteria else None
    arguments = [action.arguments for action in actions or []]
    scenario = str(task.user_scenario.instructions).casefold()
    airline = ref.domain == "airline"
    table, order_key = ("reservations", "reservation_id") if airline else ("orders", "order_id")
    users, all_orders = database["users"], database[table]
    customer_ids = _customer_ids(users, all_orders, order_key, arguments, scenario)
    if len(customer_ids) != 1:
        return {"limitations": ["The task did not identify a unique customer in the pinned database."]}

    (customer_id,) = customer_ids
    customer = users[customer_id]
    orders = {key: all_orders[key] for key in customer[table]}
    records = (
        _airline_state(database, orders, arguments)
        if airline
        else _retail_state(database, orders, arguments, scenario)
    )
    return {"users": {customer_id: customer}, **records}


def stage_audit_evidence(ref: TaskRef, task: Task, destination: Path) -> tuple[CaseFile, ...]:
    domain = data_dir() / "tau2/domains" / ref.domain
    grader = Path(evaluator.__file__).resolve().parent
    recipe = Path(__file__).resolve().parent
    component = "evaluator_communicate.py" if ref.domain == "airline" else "evaluator_nl_assertions.py"
    starting_state = _starting_state(ref, task, _database(domain / "db.json"))
    files = {
        "task.json": task.model_dump_json(indent=2).encode(),
        "policy.md": (domain / "policy.md").read_bytes(),
        "starting-state.json": json.dumps(starting_state, ensure_ascii=False).encode(),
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
