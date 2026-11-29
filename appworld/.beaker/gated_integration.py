"""Scenario cases scored with gated partial credit: the harness-adapters experiment's objective.

Same cases, setup and execution as the scenario integration (one case = one scenario's 3 variants); only the score
differs. Per task, reward = 0.8 * gated partial + 0.2 * pass, the same reward the experiment's GRPO arms train on;
the case objective is the mean over the scenario's tasks.

AppWorld labels each requirement `no_op_fail` (a do-nothing agent fails it: the task's targets) or `no_op_pass`
(a do-nothing agent passes it: guardrails such as "no other records changed"). Gated partial = share of targets
passed × share of guardrails passed (1 when a task has none). Doing nothing scores 0, and meeting every target while
breaking every guardrail also scores 0. Pass is AppWorld's task success (every requirement passes).
"""

from __future__ import annotations

from pathlib import Path

from beaker import CaseScore, Integration
from beaker_integration import Setup, run_case
from beaker_integration import integration as scenario_integration
from beaker_integration import score_case as score_scenario


TARGET, GUARDRAIL = "no_op_fail", "no_op_pass"


def gated_partial(passed_labels: list[str | None], labels: list[str]) -> float:
    targets, guardrails = labels.count(TARGET), labels.count(GUARDRAIL)
    if not targets:
        raise ValueError("an AppWorld task without no_op_fail requirements")
    progress = min(passed_labels.count(TARGET), targets) / targets
    kept = min(passed_labels.count(GUARDRAIL), guardrails) / guardrails if guardrails else 1.0
    return progress * kept


async def score_case(*, case, result, case_files_dir: Path) -> CaseScore:
    base = await score_scenario(case=case, result=result, case_files_dir=case_files_dir)  # checks, TGC, SGC
    tasks = result.output["tasks"]
    partials, rewards = [], []
    for task_id in sorted(tasks):
        requirements = case.expected[task_id]
        label_of = {" ".join(r["requirement"].split()): r["label"] for r in requirements}
        passed = [
            entry.get("label") or label_of.get(" ".join(entry["requirement"].split()))
            for entry in tasks[task_id]["passes"]
        ]
        partial = gated_partial(passed, [r["label"] for r in requirements])
        partials.append(partial)
        rewards.append(0.8 * partial + 0.2 * float(bool(tasks[task_id]["success"])))
    objective = sum(rewards) / len(rewards)
    return CaseScore(
        objective=objective,
        field_scores={
            "gated_reward": objective,
            "gated_partial_credit": sum(partials) / len(partials),
            "task_goal_completion": base.field_scores["task_goal_completion"],
            "scenario_goal_completion": base.field_scores["scenario_goal_completion"],
        },
        checks=base.checks,
    )


integration = Integration(
    targets=scenario_integration.targets,
    run_setup=Setup,
    run_case=run_case,
    score_case=score_case,
)
