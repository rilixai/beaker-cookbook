"""Optimize a clinician-facing agent's system prompt on HealthBench Professional."""

from __future__ import annotations

import asyncio
import importlib.util
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from beaker import (
    Case,
    CaseResult,
    CaseScore,
    Check,
    Integration,
    JsonValue,
    RolloutRuntime,
    RunSetup,
    SetupRuntime,
    inference_target,
    repository,
    scoring_inference_target,
)
from openai import AsyncOpenAI
from pydantic import BaseModel

from healthbench_professional.grading import (
    JUDGE_REASONING_EFFORT,
    LENGTH_ADJUSTMENT_CENTER,
    build_grader_prompt,
    length_adjusted_score,
    parse_verdict,
    rubric_score,
)


AGENT_MODEL = "gpt-6-luna"
LOCAL_JUDGE_MODEL = "gpt-5.4"
JUDGE_MAX_ATTEMPTS = 3
PROMPTS_FILE = Path("src/healthbench_professional/prompts.py")


class Message(BaseModel):
    role: str
    content: str


class Conversation(BaseModel):
    messages: list[Message]


class RubricItem(BaseModel):
    criterion_text: str
    points: float


class Expected(BaseModel):
    rubric_items: list[RubricItem]
    use_case: str
    type: str
    difficulty: str
    specialty: str


class Row(Expected):
    id: str
    conversation: Conversation


class Setup(RunSetup[Row]):
    row_model = Row

    async def load_cases(self, row: Row, *, runtime: SetupRuntime) -> AsyncIterator[Case]:
        del runtime
        yield Case(
            id=row.id,
            input=row.conversation.model_dump(),
            expected=row.model_dump(include=set(Expected.model_fields)),
        )


def _candidate_system_prompt() -> str:
    # Candidates run with source_dir as cwd; read the candidate's prompt file, not the installed seed.
    spec = importlib.util.spec_from_file_location("candidate_prompts", Path.cwd() / PROMPTS_FILE)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return str(module.SYSTEM_PROMPT)


async def run_case(*, case_input: JsonValue, runtime: RolloutRuntime[Any]) -> CaseResult:
    messages = Conversation.model_validate(case_input).model_dump()["messages"]
    if runtime.model:
        target = inference_target(runtime)
        client = AsyncOpenAI(base_url=target.base_url, api_key=target.api_key)
        model = target.model
    else:
        client, model = AsyncOpenAI(), AGENT_MODEL
    request = [{"role": "system", "content": _candidate_system_prompt()}, *messages]
    with runtime.trace.model_call(
        operation="chat", provider="openai", model=model, server_address="api.openai.com", input_messages=request
    ) as call:
        async with client:
            # No sampling params: gpt-6-luna rejects them.
            completion = await client.chat.completions.create(model=model, messages=request)  # type: ignore[arg-type]
        response = completion.choices[0].message.content or ""
        call.output(response)
        if completion.usage:
            call.usage(input_tokens=completion.usage.prompt_tokens, output_tokens=completion.usage.completion_tokens)
    return CaseResult(output={"response": response}, output_kind="record")


async def _judge(client: AsyncOpenAI, model: str, prompt: str) -> dict[str, Any]:
    for _ in range(JUDGE_MAX_ATTEMPTS):
        completion = await client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            reasoning_effort=JUDGE_REASONING_EFFORT,
        )
        verdict = parse_verdict(completion.choices[0].message.content or "")
        if verdict is not None:
            return verdict
    raise RuntimeError(f"Judge returned no valid verdict after {JUDGE_MAX_ATTEMPTS} attempts")


async def score_case(*, case: Case, result: CaseResult, case_files_dir: Path) -> CaseScore:
    del case_files_dir
    messages = Conversation.model_validate(case.input).model_dump()["messages"]
    items = Expected.model_validate(case.expected).rubric_items
    response: str = result.output["response"]  # type: ignore[index,call-overload,assignment]

    target = scoring_inference_target()
    if target is None:
        client, judge_model = AsyncOpenAI(), LOCAL_JUDGE_MODEL
    else:
        client, judge_model = AsyncOpenAI(base_url=target.base_url, api_key=target.api_key), target.model
    async with client:
        verdicts = await asyncio.gather(
            *(
                _judge(client, judge_model, build_grader_prompt(messages, response, item.criterion_text, item.points))
                for item in items
            )
        )

    raw = rubric_score([i.points for i in items], [v["criteria_met"] for v in verdicts])
    adjusted = length_adjusted_score(raw, response)
    # Beaker scores live in [0, 1]; the paper clips the mean, we clip each case.
    objective = min(1.0, max(0.0, adjusted))
    checks = tuple(
        Check(
            name=item.criterion_text,
            # A met negative-point criterion is a harm, so it fails.
            verdict="pass" if verdict["criteria_met"] == (item.points > 0) else "fail",
            message=str(verdict.get("explanation", "")),
            description=f"{item.points:+g} points",
        )
        for item, verdict in zip(items, verdicts, strict=True)
    )
    return CaseScore(
        objective=objective,
        field_scores={"length_adjusted": objective, "rubric": min(1.0, max(0.0, raw))},
        checks=(
            *checks,
            Check(
                name="response length",
                verdict="pass" if len(response) <= LENGTH_ADJUSTMENT_CENTER else "fail",
                message=f"{len(response)} characters; length adjustment {adjusted - raw:+.3f}",
                description=f"Length adjustment is centered at {LENGTH_ADJUSTMENT_CENTER:,.0f} characters",
            ),
        ),
    )


integration = Integration(
    targets=repository(paths=(str(PROMPTS_FILE),)),
    run_setup=Setup,
    run_case=run_case,
    score_case=score_case,
)
