"""Grade the artifact returned by one Workbenches run. Uses no model calls."""

import math


def expected_summary(samples, budget):
    return {
        "frames": len(samples),
        "over_budget": sum(ms > budget for ms in samples),
        "p95_ms": sorted(samples)[math.ceil(0.95 * len(samples)) - 1],
    }


def grade(case, artifact):
    checks = {
        "schema": artifact.get("schema") == "beaker.frame-times.v1",
        "case_id": artifact.get("case_id") == case["id"],
    }
    for series in ("baseline", "candidate"):
        expected = expected_summary(case[series + "_ms"], case["frame_budget_ms"])
        reported = artifact.get(series)
        for field, value in expected.items():
            actual = reported.get(field) if isinstance(reported, dict) else None
            checks[f"{series}.{field}"] = type(actual) in (int, float) and actual == value
    return {
        "passed": all(checks.values()),
        "score": sum(checks.values()) / len(checks),
        "checks": checks,
    }
