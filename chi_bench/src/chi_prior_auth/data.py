"""Fetch the pinned CHI-Bench prior-auth provider tasks and split them reproducibly."""

from __future__ import annotations

import hashlib
import os
import threading
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from chi_prior_auth import DOMAIN, HF_DATASET, HF_REVISION


TASK_COUNT = 25
TEST_COUNT = 10
SPLIT_SEED = "chi-bench-pa-provider-v1"
_download_lock = threading.Lock()


class TaskRef(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    task_id: str = Field(min_length=1)


class Row(BaseModel):
    """One Beaker case. Expectations stay in the downloaded task; rows only name the task."""

    model_config = ConfigDict(extra="forbid")
    id: str = Field(min_length=1)
    input: TaskRef
    expected: dict[str, object] = Field(default_factory=dict, max_length=0)


def data_root() -> Path:
    default = Path.home() / ".cache" / "chi-bench-recipe" / HF_REVISION[:12]
    return Path(os.environ.get("CHI_BENCH_DATA_DIR") or default)


def ensure_data() -> Path:
    """Download the domain's files at the pinned revision once; return the domain directory."""
    root = data_root()
    domain_dir = root / DOMAIN
    with _download_lock:
        if not (domain_dir / "registry.json").is_file():
            from huggingface_hub import snapshot_download

            snapshot_download(
                HF_DATASET, repo_type="dataset", revision=HF_REVISION, allow_patterns=[f"{DOMAIN}/*"], local_dir=root
            )
    return domain_dir


def task_dir(task_id: str) -> Path:
    path = ensure_data() / "tasks" / task_id
    if not (path / "instruction.md").is_file():
        raise ValueError(f"Unknown CHI-Bench task: {task_id}")
    return path


def task_ids() -> list[str]:
    ids = sorted(path.name for path in (ensure_data() / "tasks").iterdir() if (path / "instruction.md").is_file())
    if len(ids) != TASK_COUNT:
        raise ValueError(f"Expected {TASK_COUNT} {DOMAIN} tasks at {HF_REVISION}, found {len(ids)}")
    return ids


def make_splits(ids: list[str]) -> dict[str, list[Row]]:
    """Order tasks by a seeded hash; the first ``TEST_COUNT`` are test, the rest train."""
    ordered = sorted(ids, key=lambda task_id: hashlib.sha256(f"{SPLIT_SEED}:{task_id}".encode()).hexdigest())
    rows = [Row(id=task_id, input=TaskRef(task_id=task_id)) for task_id in ordered]
    return {"train": rows[TEST_COUNT:], "test": rows[:TEST_COUNT]}
