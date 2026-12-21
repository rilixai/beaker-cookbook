"""Download OpenAI's HealthBench Professional eval set and split it deterministically."""

from __future__ import annotations

import hashlib
import json
import urllib.request
from pathlib import Path
from typing import Any


# Pinned revision of the MIT-licensed Hugging Face release (525 rows).
DATA_URL = (
    "https://huggingface.co/datasets/openai/healthbench-professional/resolve/"
    "349962fd46dd02343a0d8a606491baf59154ea1a/healthbench_professional_eval.jsonl"
)
DATA_SHA256 = "d44b08e6e952e04c945e2c406f02533d9e7a989a84e35820ee7efdff20c9e4e2"
# Beaker datasets stay at 128 cases or fewer; the hash order makes this a uniform sample.
TEST_SIZE = 40
TRAIN_SIZE = 88
CASE_FIELDS = ("id", "conversation", "rubric_items", "use_case", "type", "difficulty", "specialty")


def download_rows(cache_path: Path) -> list[dict[str, Any]]:
    """Fetch the JSONL once into ``cache_path``, verify its checksum and return the rows."""
    if not cache_path.exists():
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(DATA_URL) as response:  # noqa: S310 - fixed https URL
            cache_path.write_bytes(response.read())
    payload = cache_path.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    if digest != DATA_SHA256:
        raise ValueError(f"{cache_path} has sha256 {digest}, expected {DATA_SHA256}")
    # Drop the physician reference answer and canary: neither belongs in a case.
    # Split on "\n" only: str.splitlines also breaks on U+2028 inside JSON strings.
    lines = [line for line in payload.decode().split("\n") if line]
    return [{field: row[field] for field in CASE_FIELDS} for row in map(json.loads, lines)]


def split_rows(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """No official split exists: the lowest id hashes are test, the next ``TRAIN_SIZE`` are train."""
    ranked = sorted(rows, key=lambda row: hashlib.sha256(row["id"].encode()).hexdigest())
    return {"train": ranked[TEST_SIZE : TEST_SIZE + TRAIN_SIZE], "test": ranked[:TEST_SIZE]}
