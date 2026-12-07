"""Run a pinned Node-compatible eval check with only its staging directory and result path."""

import json
import math
import os
import subprocess
import sysconfig
import tempfile
from pathlib import Path, PurePosixPath

from beaker import CaseScore


def relative_name(name: str) -> str:
    path = PurePosixPath(name)
    if (
        not path.parts
        or path.is_absolute()
        or ".." in path.parts
        or path.as_posix() != name
        or "\\" in name
    ):
        raise ValueError(f"Invalid eval file path: {name!r}")
    return name


def interpret(exit_code: int, result: Path) -> CaseScore:
    if not result.exists():
        score = float(exit_code == 0)
        return CaseScore(objective=score, field_scores={"check": score})
    if exit_code != 0:
        raise RuntimeError(f"Check wrote verdicts and exited {exit_code}")
    body = json.loads(result.read_bytes())
    if (
        not isinstance(body, dict)
        or set(body) != {"verdicts"}
        or not isinstance(body["verdicts"], list)
    ):
        raise ValueError("Invalid Workbenches result")
    fields: dict[str, float] = {}
    total = weighted = 0.0
    required_count = 0
    for v in body["verdicts"]:
        if not isinstance(v, dict) or set(v) - {"id", "score", "weight", "required", "note"}:
            raise ValueError("Invalid Workbenches verdict")
        name, score, weight, required = (
            v["id"],
            v["score"],
            v.get("weight", 1),
            v.get("required", True),
        )
        if not isinstance(name, str) or not name.strip() or name in fields:
            raise ValueError("Expected unique verdict ids")
        if (
            type(score) not in (int, float)
            or not 0 <= score <= 1
            or type(weight) not in (int, float)
            or not math.isfinite(weight)
            or weight <= 0
        ):
            raise ValueError(f"Invalid score or weight: {name}")
        if not isinstance(required, bool) or (
            "note" in v and (not isinstance(v["note"], str) or len(v["note"]) > 500)
        ):
            raise ValueError(f"Invalid verdict metadata: {name}")
        fields[name] = score
        required_count += int(required)
        weighted += weight * score
        total += weight
    if not required_count:
        raise ValueError("Expected at least one required verdict")
    return CaseScore(objective=weighted / total, field_scores=fields)


def run_check(policy: dict, artifacts: dict[str, bytes]) -> CaseScore:
    deno = Path(sysconfig.get_path("scripts")) / "deno"
    if not deno.is_file():
        from importlib.metadata import distribution

        deno = Path(str(distribution("deno").locate_file("bin/deno")))
    if not deno.is_file():
        raise RuntimeError("Install the pinned deno dependency to execute eval checks")
    with tempfile.TemporaryDirectory(prefix="wb-check-") as tmp:
        root = Path(tmp).resolve()
        workspace, tools = root / "workspace", root / "grading"
        workspace.mkdir()
        tools.mkdir()
        for name, data in artifacts.items():
            file = workspace / relative_name(name)
            file.parent.mkdir(exist_ok=True, parents=True)
            with file.open("xb") as target:
                target.write(data)
        script = tools / "check.mjs"
        script.write_text(policy["check"])
        for name, content in policy["support"].items():
            file = tools / "check-files" / relative_name(name)
            file.parent.mkdir(exist_ok=True, parents=True)
            file.write_text(content)
        result = root / "verdict.json"
        # No network, subprocess, FFI, or inherited credential permissions. The
        # public check stays an ordinary Node executable for native wb eval.
        proc = subprocess.run(
            [
                deno,
                "run",
                "--no-prompt",
                "--no-config",
                "--no-remote",
                "--no-npm",
                f"--allow-read={workspace},{tools}",
                f"--allow-write={result}",
                "--allow-env=WORKBENCH_EVAL_RESULT",
                str(script),
            ],
            check=False,  # Workbenches uses the exit status as a verdict.
            cwd=workspace,
            env={
                "PATH": os.defpath,
                "DENO_DIR": str(root / "cache"),
                "WORKBENCH_EVAL_RESULT": str(result),
            },
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            timeout=policy["timeout_minutes"] * 60,
        )
        return interpret(proc.returncode, result)
