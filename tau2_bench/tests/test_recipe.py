"""Offline tests: no paid model calls. Pinned public upstream data is downloaded once and cached."""

from __future__ import annotations

import importlib.util
import json
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import httpx
import httpx2
import openai
import pytest
import tau2.evaluator.evaluator_nl_assertions as upstream_judge
import tau2.user.user_simulator as upstream_user
from beaker import Case, CaseResult, RetryableCaseError
from beaker.tracing import current_trace
from litellm import ServiceUnavailableError
from pydantic import ValidationError
from tau2.data_model.message import AssistantMessage
from tau2.data_model.simulation import (
    CommunicateCheck,
    DBCheck,
    NLAssertionCheck,
    RewardInfo,
    SimulationRun,
    TerminationReason,
)
from tau2.data_model.tasks import RewardType

from tau2_bench import benchmark, data, llm, scoring
from tau2_bench.database_scoring import compare_states
from tau2_bench.user_sim import USER_LLM


ROOT = Path(__file__).resolve().parents[1]
GATEWAY = "https://gateway.test/v1"


@pytest.fixture(scope="module")
def integration() -> ModuleType:
    spec = importlib.util.spec_from_file_location("tau2_integration", ROOT / ".beaker/beaker_integration.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# --- data and splits ---------------------------------------------------------------------------


def synthetic(train: int, test: int) -> tuple[list[str], dict[str, list[str]]]:
    ids = [str(i) for i in range(train + test)]
    return ids, {"train": ids[:train], "test": ids[train:]}


def test_splits_are_deterministic_disjoint_and_hold_out_upstream_test() -> None:
    airline, retail = synthetic(30, 20), synthetic(74, 40)
    task_ids = {"airline": airline[0], "retail": retail[0]}
    official = {"airline": airline[1], "retail": retail[1]}
    splits = data.make_splits(task_ids, official)
    assert splits == data.make_splits(task_ids, official)
    assert {name: len(rows) for name, rows in splits.items()} == {"train": 77, "validation": 27, "test": 60}
    ids = {name: {row.id for row in rows} for name, rows in splits.items()}
    assert not (ids["train"] & ids["validation"] or ids["train"] & ids["test"] or ids["validation"] & ids["test"])
    assert ids["test"] == {f"airline-{i}" for i in official["airline"]["test"]} | {
        f"retail-{i}" for i in official["retail"]["test"]
    }
    assert data.SPLIT_FILES["validation"] == "optimization/test.jsonl"


def test_splits_reject_upstream_files_that_do_not_partition_tasks() -> None:
    ids, official = synthetic(3, 2)
    with pytest.raises(ValueError, match="partition"):
        data.make_splits(
            {"airline": ids, "retail": ids}, {"airline": official, "retail": {"train": ids[:3], "test": ids[2:]}}
        )


def test_prepare_counts_match_manifest(tmp_path: Path) -> None:
    counts = data.prepare(tmp_path)
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["counts"] == counts
    assert manifest["upstream_commit"] == data.UPSTREAM_COMMIT
    assert counts == {
        "train": {"airline": 22, "retail": 55, "total": 77},
        "validation": {"airline": 8, "retail": 19, "total": 27},
        "test": {"airline": 20, "retail": 40, "total": 60},
    }
    for split, path in data.SPLIT_FILES.items():
        assert len(data.load_rows(tmp_path / path)) == counts[split]["total"]


def test_corrupt_download_fails_closed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TAU2_DATA_DIR", str(tmp_path))

    class Corrupt:
        def __enter__(self) -> Corrupt:
            return self

        def __exit__(self, *_: object) -> None:
            return None

        def read(self) -> bytes:
            return b"corrupt"

    monkeypatch.setattr(data, "urlopen", lambda *_args, **_kwargs: Corrupt())
    with pytest.raises(ValueError, match="Checksum mismatch"):
        data.ensure_data()
    assert not any(tmp_path.rglob("*.json"))


async def test_rows_validate_and_unknown_tasks_fail(integration: ModuleType, tmp_path: Path) -> None:
    with pytest.raises(ValidationError):
        data.Row.model_validate({"id": "x", "input": {"domain": "telecom", "task_id": "0"}})
    with pytest.raises(ValidationError):
        data.Row.model_validate({"id": "x", "input": {"domain": "airline", "task_id": "0"}, "expected": {"a": 1}})
    setup = integration.Setup()
    runtime = SimpleNamespace(case_files_dir=lambda case_id: tmp_path / case_id)
    cases = [case async for case in setup.load_cases(data.row_for("airline", "0"), runtime=runtime)]
    assert cases[0].input == {"domain": "airline", "task_id": "0"}
    assert {"task.json", "policy.md", "starting-state.json", "grader/evaluator.py"} <= {
        file.name for file in cases[0].files
    }
    with pytest.raises(KeyError, match="unknown tau2 airline"):
        async for _ in setup.load_cases(data.row_for("airline", "9999"), runtime=runtime):
            pass


@pytest.mark.parametrize(
    ("domain", "task_id", "user_id", "component"),
    [
        ("airline", "39", "amelia_davis_8890", "evaluator_communicate.py"),
        ("airline", "9", "aarav_ahmed_6699", "evaluator_communicate.py"),
        ("retail", "52", "sofia_li_9219", "evaluator_nl_assertions.py"),
        ("retail", "24", "sofia_hernandez_5364", "evaluator_nl_assertions.py"),
    ],
)
async def test_reviewed_cases_attach_pinned_evidence(
    integration: ModuleType, tmp_path: Path, domain: data.Domain, task_id: str, user_id: str, component: str
) -> None:
    row = data.row_for(domain, task_id)
    runtime = SimpleNamespace(case_files_dir=lambda case_id: tmp_path / case_id)
    (case,) = [case async for case in integration.Setup().load_cases(row, runtime=runtime)]
    files = {file.name: file.path for file in case.files}
    assert all(path.is_relative_to(tmp_path / row.id) for path in files.values())
    assert json.loads(files["task.json"].read_bytes()) == benchmark.task(domain, task_id).model_dump(mode="json")
    assert files["policy.md"].read_bytes() == (data.data_dir() / "tau2/domains" / domain / "policy.md").read_bytes()
    source = json.loads((data.data_dir() / "tau2/domains" / domain / "db.json").read_bytes())
    state = json.loads(files["starting-state.json"].read_bytes())
    assert state["users"] == {user_id: source["users"][user_id]}
    table = "reservations" if domain == "airline" else "orders"
    assert state[table] == {key: source[table][key] for key in source["users"][user_id][table]}
    if domain == "airline":
        for reservation in state["reservations"].values():
            for segment in reservation["flights"]:
                key, date = segment["flight_number"], segment["date"]
                assert state["flights"][key]["dates"][date] == source["flights"][key]["dates"][date]
        if task_id == "9":
            # Preserve the direct-route lookup even when the database has no matching flight on that date.
            assert {"origin": "MCO", "destination": "SEA", "date": "2024-05-13"} in state["flight_queries"]
            assert not any(
                flight["origin"] == "MCO" and flight["destination"] == "SEA" and "2024-05-13" in flight["dates"]
                for flight in state["flights"].values()
            )
    else:
        for order in state["orders"].values():
            for item in order["items"]:
                key = item["product_id"]
                assert state["products"][key] == source["products"][key]
    assert all(files[f"grader/{name}"].stat().st_size for name in ("evaluator.py", "database_scoring.py", component))


# --- run_case: the agent follows runtime.model, the simulator never does -----------------------


def completion(model: str, content: str) -> dict[str, Any]:
    return {
        "id": "c",
        "object": "chat.completion",
        "created": 0,
        "model": model,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13},
    }


@pytest.fixture
def stubbed(
    integration: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[dict[str, list[Any]]]:
    """Stub model requests and run inside a candidate directory with its own prompt."""
    seen: dict[str, list[Any]] = {"agent": [], "user": [], "decision": [], "actions": [], "status": [200]}
    (tmp_path / "prompts").mkdir()
    (tmp_path / "prompts/system.md").write_text("Candidate instructions: refuse politely.")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENAI_API_KEY", "offline-test-key")
    monkeypatch.setenv("BEAKER_INFERENCE_BASE_URL", GATEWAY)
    monkeypatch.setenv("BEAKER_INFERENCE_API_KEY", "run-token")
    monkeypatch.setenv("TYPESAFE_API_KEY", "offline-test-key")

    def decide(request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content)
        seen["decision"].append({"url": str(request.url), **body})
        options = body["questions"]["next_action"]["criteria"]
        action = seen["actions"].pop(0) if seen["actions"] else "reply_to_customer"
        return httpx2.Response(
            200,
            json={
                "model": body["model"],
                "usage": {"input_tokens": 10, "output_tokens": 1},
                "answers": {
                    "next_action": {
                        "type": "choice",
                        "choice": action,
                        "confidence": 1,
                        "probabilities": {name: float(name == action) for name in options},
                    }
                },
            },
        )

    real_typesafe = llm.TypeSafeClient
    monkeypatch.setattr(
        llm,
        "TypeSafeClient",
        lambda **kwargs: real_typesafe(transport=httpx2.MockTransport(decide), compression=False, **kwargs),
    )

    def respond(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen["agent"].append({"url": str(request.url), "auth": request.headers["authorization"], **body})
        status = seen["status"][0]
        if status != 200:
            return httpx.Response(status, json={"error": {"message": "stub", "type": "stub"}})
        response = completion(body["model"], "Sorry, I cannot help with that.")
        if body.get("tools"):
            name = body["tools"][0]["function"]["name"]
            response["choices"][0].update(
                finish_reason="tool_calls",
                message={
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "lookup",
                            "type": "function",
                            "function": {"name": name, "arguments": json.dumps({"reservation_id": "fixture"})},
                        }
                    ],
                },
            )
        return httpx.Response(200, json=response)

    real_openai = openai.OpenAI

    def client(**kwargs: Any) -> openai.OpenAI:
        return real_openai(**kwargs, http_client=httpx.Client(transport=httpx.MockTransport(respond)))

    monkeypatch.setattr(integration.openai, "OpenAI", client)
    monkeypatch.setattr(benchmark, "OpenAI", client)

    def user_generate(model: str, messages: list[Any], **kwargs: Any) -> AssistantMessage:
        seen["user"].append({"model": model, **kwargs})
        # Stop once the agent has answered (its turns reach the simulator with roles flipped).
        answered = "Sorry" in (messages[-1].content or "")
        content = "###STOP###" if answered else "Hi, please cancel my reservation."
        return AssistantMessage(role="assistant", content=content, usage={"prompt_tokens": 1, "completion_tokens": 1})

    monkeypatch.setattr(upstream_user, "generate", user_generate)
    yield seen


async def run(integration: ModuleType, model: str | None, task_id: str = "0") -> CaseResult:
    runtime = SimpleNamespace(model=model, trace=current_trace())
    result: CaseResult = await integration.run_case(
        case_input={"domain": "airline", "task_id": task_id}, runtime=runtime
    )
    return result


async def test_agent_follows_runtime_model_and_simulator_stays_pinned(
    integration: ModuleType, stubbed: dict[str, list[Any]]
) -> None:
    result = await run(integration, "openai:gpt-test")
    agent_calls, user_calls = stubbed["agent"], stubbed["user"]
    assert agent_calls and all(call["url"] == f"{GATEWAY}/chat/completions" for call in agent_calls)
    assert {call["model"] for call in agent_calls} == {"openai:gpt-test"}
    assert {call["auth"] for call in agent_calls} == {"Bearer run-token"}
    assert "reasoning_effort" not in agent_calls[0]
    assert "Candidate instructions: refuse politely." in agent_calls[0]["messages"][0]["content"]
    assert {call["model"] for call in user_calls} == {USER_LLM}
    assert result.output["termination_reason"] == "user_stop"  # type: ignore[index, call-overload]

    stubbed["agent"].clear()
    stubbed["user"].clear()
    await run(integration, None)
    assert {call["model"] for call in stubbed["agent"]} == {"gpt-6-luna"}
    assert stubbed["agent"][0]["reasoning_effort"] == "none"
    assert "tools" not in stubbed["agent"][0]
    assert {call["model"] for call in stubbed["user"]} == {USER_LLM}


async def test_native_decision_controls_the_agent_turn(integration: ModuleType, stubbed: dict[str, list[Any]]) -> None:
    stubbed["actions"].append("get_reservation_details")
    result = await run(integration, None)
    decisions, agent = stubbed["decision"], stubbed["agent"]
    assert len(decisions) == len(agent) == 2
    assert {d["url"] for d in decisions} == {"https://api.typesafe.ai/v1/systemone"}
    assert {d["model"] for d in decisions} == {"jev-1.14.0"}
    assert all(d["questions"]["next_action"]["type"] == "choice" for d in decisions)
    assert decisions[0]["state"] == agent[0]["messages"]
    assert [tool["function"]["name"] for tool in agent[0]["tools"]] == ["get_reservation_details"]
    assert agent[0]["tool_choice"] == "required"
    assert agent[1]["messages"][-1]["role"] == "tool"
    assert "tools" not in agent[1]
    assert result.output["termination_reason"] == "user_stop"  # type: ignore[index, call-overload]


async def test_trajectory_is_scored_by_upstream_evaluator(
    integration: ModuleType, stubbed: dict[str, list[Any]]
) -> None:
    # Airline task 0 expects a refusal and no database change: the stub agent passes it.
    result = await run(integration, "openai:gpt-test", "0")
    case = Case(id="airline-0", input={"domain": "airline", "task_id": "0"}, expected={})
    passed = await integration.score_case(case=case, result=result, case_files_dir=Path())
    assert passed.objective == 1.0
    assert dict(passed.field_scores) == {
        "reward": 1.0,
        "benchmark_reward": 1.0,
        "partial_correctness": 1.0,
        "total_correctness": 1.0,
        "combined_correctness": 1.0,
        "db": 1.0,
        "communicate": 1.0,
    }
    # Airline task 3 requires communicating a value; refusing fails that check.
    result = await run(integration, "openai:gpt-test", "3")
    case = Case(id="airline-3", input={"domain": "airline", "task_id": "3"}, expected={})
    failed = await integration.score_case(case=case, result=result, case_files_dir=Path())
    assert failed.objective == 0.0
    communicate = [check for check in failed.checks if check.group == "COMMUNICATE"]
    assert communicate and communicate[0].verdict == "fail" and communicate[0].expected


async def test_provider_outage_retries_and_agent_errors_fail_visibly(
    integration: ModuleType, stubbed: dict[str, list[Any]]
) -> None:
    stubbed["status"][0] = 503
    with pytest.raises(RetryableCaseError):
        await run(integration, "openai:gpt-test")
    stubbed["status"][0] = 400
    result = await run(integration, "openai:gpt-test")
    assert "BadRequestError" in str(result.context["error"])
    case = Case(id="airline-0", input={"domain": "airline", "task_id": "0"}, expected={})
    scored = await integration.score_case(case=case, result=result, case_files_dir=Path())
    assert scored.objective == 0.0
    assert dict(scored.field_scores) == {
        "reward": 0.0,
        "benchmark_reward": 0.0,
        "partial_correctness": 0.0,
        "total_correctness": 0.0,
        "combined_correctness": 0.0,
        "db": 0.0,
        "communicate": 0.0,
    }
    assert scored.checks[0].verdict == "fail" and "BadRequestError" in str(scored.checks[0].message)


async def test_simulator_outage_retries(
    integration: ModuleType, stubbed: dict[str, list[Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    def unavailable(**kwargs: Any) -> AssistantMessage:
        raise ServiceUnavailableError(message="simulator unavailable", llm_provider="openai", model=kwargs["model"])

    monkeypatch.setattr(upstream_user, "generate", unavailable)
    with pytest.raises(RetryableCaseError, match="simulator unavailable"):
        await run(integration, "openai:gpt-test")
    assert not stubbed["agent"]


# --- scoring map -------------------------------------------------------------------------------


def simulation(reason: TerminationReason, task_id: str = "1") -> SimulationRun:
    return SimulationRun(
        id="s",
        task_id=task_id,
        start_time="t",
        end_time="t",
        duration=0.0,
        termination_reason=reason,
        messages=[AssistantMessage(role="assistant", content="Done.")],
    )


@pytest.mark.parametrize("verdicts", ["missing", "duplicate", "unrelated", "complete"])
async def test_retail_requires_one_verdict_per_assertion(
    integration: ModuleType, monkeypatch: pytest.MonkeyPatch, verdicts: str
) -> None:
    # This pinned retail task requires an assertion and no database changes.
    task_id = "24"
    (assertion,) = benchmark.task("retail", task_id).evaluation_criteria.nl_assertions
    matching = {"expectedOutcome": assertion, "metExpectation": True, "reasoning": "Stub verdict."}
    judge_results = {
        "missing": [],
        "duplicate": [matching, matching],
        "unrelated": [{**matching, "expectedOutcome": "Unrelated assertion."}],
        "complete": [matching],
    }[verdicts]
    reply = AssistantMessage(role="assistant", content=json.dumps({"results": judge_results}))

    def judge(*, model: str, reasoning_effort: str, **_: Any) -> AssistantMessage:
        assert model == "openai/responses/gpt-6-luna"
        assert reasoning_effort == "low"
        return reply

    monkeypatch.setattr(upstream_judge, "generate", judge)
    case = Case(id=f"retail-{task_id}", input={"domain": "retail", "task_id": task_id}, expected={})
    recorded = scoring.to_context(simulation(TerminationReason.USER_STOP, task_id))
    result = CaseResult(output=None, output_kind="none", context={"simulation": recorded})
    if verdicts == "complete":
        scored = await integration.score_case(case=case, result=result, case_files_dir=Path())
        assert scored.objective == 1.0
    else:
        with pytest.raises(ValueError, match="one verdict per expected assertion"):
            await integration.score_case(case=case, result=result, case_files_dir=Path())


def test_retail_reward_maps_db_and_nl_assertions() -> None:
    basis = [RewardType.DB, RewardType.NL_ASSERTION]
    reward = RewardInfo(
        reward=0.0,
        db_check=DBCheck(db_match=True, db_reward=1.0),
        nl_assertions=[NLAssertionCheck(nl_assertion="Agent confirms first.", met=False, justification="It did not.")],
        reward_basis=basis,
        reward_breakdown={RewardType.DB: 1.0, RewardType.NL_ASSERTION: 0.0},
    )
    scored = scoring.score(reward, simulation(TerminationReason.USER_STOP), basis)
    assert scored.objective == pytest.approx(0.35)
    assert dict(scored.field_scores) == {
        "reward": 0.0,
        "benchmark_reward": 0.0,
        "partial_correctness": 0.5,
        "total_correctness": 0.0,
        "combined_correctness": 0.35,
        "db": 1.0,
        "nl_assertion": 0.0,
    }
    by_group = {check.group: check for check in scored.checks}
    assert by_group["DB"].verdict == "pass"
    assert by_group["NL_ASSERTION"].verdict == "fail"
    assert by_group["NL_ASSERTION"].message == "It did not."


def test_premature_end_is_a_failed_case_with_zeroed_components() -> None:
    basis = [RewardType.DB, RewardType.COMMUNICATE]
    reward = RewardInfo(reward=0.0, reward_basis=None, info={"note": "Simulation terminated prematurely."})
    scored = scoring.score(reward, simulation(TerminationReason.MAX_STEPS), basis)
    assert scored.objective == 0.0
    assert dict(scored.field_scores) == {
        "reward": 0.0,
        "benchmark_reward": 0.0,
        "partial_correctness": 0.0,
        "total_correctness": 0.0,
        "combined_correctness": 0.0,
        "db": 0.0,
        "communicate": 0.0,
    }
    assert scored.checks[0].verdict == "fail" and scored.checks[0].predicted == "max_steps"


def test_communicate_checks_carry_expected_strings() -> None:
    basis = [RewardType.DB, RewardType.COMMUNICATE]
    reward = RewardInfo(
        reward=1.0,
        db_check=DBCheck(db_match=True, db_reward=1.0),
        communicate_checks=[CommunicateCheck(info="327", met=True, justification="")],
        reward_basis=basis,
        reward_breakdown={RewardType.DB: 1.0, RewardType.COMMUNICATE: 1.0},
    )
    scored = scoring.score(reward, simulation(TerminationReason.AGENT_STOP), basis)
    assert scored.objective == 1.0
    (check,) = [c for c in scored.checks if c.group == "COMMUNICATE"]
    assert check.expected == "327" and check.verdict == "pass"


# --- combined correctness ----------------------------------------------------------------------


def world(**orders: Any) -> dict[str, Any]:
    return {"agent": {"orders": orders}, "user": {}}


@pytest.mark.parametrize("actual,passed", [(["new", "old"], 1), (["new", "new"], 2), ([], 0)])
def test_database_credit_splits_items_without_rewarding_untouched_data(actual: list[str], passed: int) -> None:
    initial = world(order={"items": [{"id": "old"}, {"id": "old"}]}, untouched={"status": "pending"})
    expected = world(order={"items": [{"id": "new"}, {"id": "new"}]}, untouched={"status": "pending"})
    predicted = world(order={"items": [{"id": value} for value in actual]}, untouched={"status": "pending"})
    outcomes = compare_states(initial, expected, predicted)
    assert len(outcomes) == 2
    assert sum(row["passed"] for row in outcomes) == passed


def test_unexpected_changes_are_failures_and_new_records_are_atomic() -> None:
    initial = world(old={"status": "pending", "address": {"city": "A", "zip": "1"}})
    expected = world(old={"status": "pending", "address": {"city": "B", "zip": "2"}}, new={"status": "booked"})
    predicted = world(old={"status": "cancelled", "address": {"city": "B", "zip": "1"}}, new={"status": "booked"})
    outcomes = compare_states(initial, expected, predicted)
    assert len(outcomes) == 3
    assert sum(row["passed"] for row in outcomes) == 1
    assert any(row["message"] == "Unexpected database change." for row in outcomes)


def test_unchanged_database_has_no_free_outcomes() -> None:
    assert (
        compare_states(
            world(order={"status": "pending"}), world(order={"status": "pending"}), world(order={"status": "pending"})
        )
        == []
    )


@pytest.mark.parametrize("reason", [TerminationReason.USER_STOP, TerminationReason.MAX_STEPS])
def test_combined_score_counts_database_outcomes_and_individual_assertions(reason: TerminationReason) -> None:
    basis = [RewardType.DB, RewardType.NL_ASSERTION]
    outcomes = compare_states(
        world(order={"items": [{"id": "old"}, {"id": "old"}]}),
        world(order={"items": [{"id": "new"}, {"id": "new"}]}),
        world(order={"items": [{"id": "new"}, {"id": "old"}]}),
    )
    reward = RewardInfo(
        reward=0.0,
        db_check=DBCheck(db_match=False, db_reward=0.0),
        reward_basis=basis,
        reward_breakdown={RewardType.DB: 0.0, RewardType.NL_ASSERTION: 0.0},
        nl_assertions=[
            NLAssertionCheck(nl_assertion="Confirmed first", met=True, justification="Confirmed"),
            NLAssertionCheck(nl_assertion="Explained amount", met=False, justification="Missing"),
        ],
        info={"database_outcomes": outcomes},
    )
    scored = scoring.score(reward, simulation(reason), basis)
    expected_partial = 0.5 if reason == TerminationReason.USER_STOP else 0.0
    assert scored.field_scores["partial_correctness"] == expected_partial
    assert scored.field_scores["total_correctness"] == 0.0
    assert scored.field_scores["benchmark_reward"] == 0.0
    assert scored.objective == pytest.approx(0.7 * expected_partial)
    assert next(check for check in scored.checks if check.group == "DB").informational


def test_diagnostic_action_matches_do_not_inflate_partial_credit() -> None:
    from tau2.data_model.simulation import ActionCheck
    from tau2.data_model.tasks import Action

    reward = RewardInfo(
        reward=0.0,
        reward_basis=[RewardType.DB],
        db_check=DBCheck(db_match=False, db_reward=0.0),
        action_checks=[
            ActionCheck(
                action=Action(action_id="1", name="lookup", arguments={}), action_match=True, action_reward=1.0
            )
        ],
    )
    scored = scoring.score(reward, simulation(TerminationReason.USER_STOP), [RewardType.DB])
    assert scored.field_scores["partial_correctness"] == 0.0
    assert scored.objective == 0.0


@pytest.mark.parametrize("value", [False, True])
def test_empty_criteria_preserve_upstream_neutral_reward(value: bool) -> None:
    reward = RewardInfo(reward=float(value), reward_basis=[])
    scored = scoring.score(reward, simulation(TerminationReason.USER_STOP), [])
    assert scored.objective == float(value)


@pytest.mark.parametrize("domain", ["airline", "retail"])
def test_database_reference_replay_gives_credit_for_final_state(domain: str) -> None:
    from tau2.data_model.message import ToolCall
    from tau2.registry import registry

    from tau2_bench.database_scoring import database_outcomes

    # Real pinned tasks, environment and replay; no simulator or judge calls.
    operation = "cancel_reservation" if domain == "airline" else "exchange_delivered_order_items"
    selected = next(
        task
        for task in benchmark._tasks(domain).values()
        if any(action.name == operation for action in task.evaluation_criteria.actions or [])
    )
    constructor = registry.get_env_constructor(domain)
    environment = constructor()
    state = selected.initial_state
    history = list(state.message_history or []) if state else []
    environment.set_state(
        initialization_data=state.initialization_data if state else None,
        initialization_actions=state.initialization_actions if state else None,
        message_history=history,
    )
    recorded = simulation(TerminationReason.USER_STOP, selected.id)
    recorded.messages = list(history)
    untouched = database_outcomes(recorded, selected, constructor, {})
    assert untouched and not any(row["passed"] for row in untouched)
    for index, action in enumerate(selected.evaluation_criteria.actions):
        assert action.requestor == "assistant"
        call = ToolCall(id=f"call-{index}", name=action.name, arguments=action.arguments)
        recorded.messages.extend(
            [AssistantMessage(role="assistant", tool_calls=[call]), environment.get_response(call)]
        )
    outcomes = database_outcomes(recorded, selected, constructor, {})
    assert outcomes and all(row["passed"] for row in outcomes)


@pytest.mark.parametrize("task_id", ["64", "105"])
def test_invalid_reference_writes_fall_back_visibly(monkeypatch: pytest.MonkeyPatch, task_id: str) -> None:
    selected = benchmark.task("retail", task_id)
    basis = selected.evaluation_criteria.reward_basis
    reward = RewardInfo(
        reward=0.0,
        reward_basis=basis,
        db_check=DBCheck(db_match=False, db_reward=0.0),
        nl_assertions=[
            NLAssertionCheck(nl_assertion=text, met=False, justification="Stub")
            for text in selected.evaluation_criteria.nl_assertions or []
        ],
    )
    monkeypatch.setattr(benchmark, "evaluate_simulation", lambda **kwargs: reward)
    recorded = simulation(TerminationReason.USER_STOP, task_id)
    scored = scoring.score(benchmark.evaluate(recorded, "retail", task_id), recorded, basis)
    assert scored.objective == 0.0
    assert any(c.group == "REFERENCE" and c.informational and "Reference" in c.message for c in scored.checks)
    assert not next(c for c in scored.checks if c.group == "DB").informational


def test_failed_read_only_reference_does_not_block_database_outcomes() -> None:
    from tau2.registry import registry

    from tau2_bench.database_scoring import database_outcomes

    # This task includes a reference lookup of a missing product. Reads cannot
    # change database correctness and must not prevent scoring the final state.
    selected = benchmark.task("retail", "2")
    outcomes = database_outcomes(
        simulation(TerminationReason.USER_STOP, "2"), selected, registry.get_env_constructor("retail"), {}
    )
    assert isinstance(outcomes, list)
