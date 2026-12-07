"""Prototype Workbenches importer for the cookbook's artifact-only JavaScript checks."""

import argparse
import hashlib
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path

import yaml


def support_files(directory: Path) -> dict[str, str]:
    return {
        p.relative_to(directory).as_posix(): p.read_text()
        for p in sorted(directory.rglob("*"))
        if p.is_file()
    }


def check_digest(policy: dict) -> str:
    content = json.dumps(policy, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(content).hexdigest()


def read_case(case: Path, shared: dict[str, str]) -> tuple[dict, dict]:
    if not re.fullmatch(r"[a-z][a-z0-9]*(?:-[a-z0-9]+)*", case.name) or not case.is_dir():
        raise ValueError(f"Invalid case directory: {case}")
    allowed = {"case.yml", "prompt.md", "check", "reference", "check-files"}
    unsupported = {p.name for p in case.iterdir()} - allowed
    if unsupported:
        raise ValueError(f"{case}: unsupported case files: {sorted(unsupported)}")
    config = yaml.safe_load((case / "case.yml").read_text()) if (case / "case.yml").exists() else {}
    if not isinstance(config, dict) or set(config) - {"timeout_minutes"}:
        raise ValueError(f"{case}: this example supports only timeout_minutes")
    minutes = config.get("timeout_minutes", 10)
    if type(minutes) is not int or not 1 <= minutes <= 1440:
        raise ValueError(f"{case}: use a whole timeout between 1 and 1440 minutes")
    check = case / "check"
    if not check.is_file() or not os.access(check, os.X_OK):
        raise ValueError(f"{check} must be executable")
    script = check.read_text()
    if script.splitlines()[:1] != ["#!/usr/bin/env node"]:
        raise ValueError(f"{check}: this prototype runs Node-compatible JavaScript only")
    local = support_files(case / "check-files")
    if shared.keys() & local.keys():
        raise ValueError(f"{case}: conflicting shared and case check-files")
    prompt = (case / "prompt.md").read_text().strip()
    if not prompt:
        raise ValueError(f"{case}: empty prompt")
    policy = {"check": script, "support": shared | local, "timeout_minutes": minutes}
    return {
        "id": case.name,
        "input": {"task": prompt, "max_minutes": minutes},
        "expected": {"check_sha256": check_digest(policy)},
    }, policy


def convert(source: Path, dest: Path) -> dict[str, int]:
    if any(p.is_symlink() for p in [source, *source.rglob("*")]):
        raise ValueError("Eval inputs must be regular files or directories")
    unknown = {p.name for p in source.iterdir()} - {"eval.yml", "train", "holdout", "check-files"}
    if unknown:
        raise ValueError(f"Unsupported suite files: {sorted(unknown)}")
    config = yaml.safe_load((source / "eval.yml").read_text())
    if (
        not isinstance(config, dict)
        or type(config.get("spec")) is not int
        or config["spec"] != 1
        or set(config) - {"spec", "compare"}
        or config.get("compare", False) is not False
    ):
        raise ValueError(
            "Expected a v1 suite without a judge, fixtures, or plain-model comparisons"
        )
    shared = support_files(source / "check-files")
    counts: dict[str, int] = {}
    seen: set[str] = set()
    for wb_split, split in [("train", "train"), ("holdout", "test")]:
        directory = source / wb_split
        cases = (
            [read_case(p, shared)[0] for p in sorted(directory.iterdir())]
            if directory.exists()
            else []
        )
        for case in cases:
            if case["id"] in seen:
                raise ValueError(f"Duplicate case ID: {case['id']}")
            seen.add(case["id"])
        (dest / f"{split}.jsonl").write_text("".join(json.dumps(c) + "\n" for c in cases))
        counts[split] = len(cases)
    if not counts["train"]:
        raise ValueError("Optimization requires a training case")
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Path to the Workbenches evals directory")
    parser.add_argument("--name", required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as directory:
        counts = convert(args.source, Path(directory))
        subprocess.run(
            [
                "beaker",
                "dataset",
                "upload",
                directory,
                "--name",
                args.name,
                "--split",
                f"train={counts['train']}",
                "--split",
                f"test={counts['test']}",
                "--total-count",
                str(sum(counts.values())),
                "--no-promote",
                "--json",
            ],
            check=True,
        )


if __name__ == "__main__":
    main()
