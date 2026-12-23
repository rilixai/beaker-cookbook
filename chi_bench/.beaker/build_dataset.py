"""Upload the 25 CHI-Bench prior-auth provider tasks as train/test rows, or all as test rows for ``run --eval``.

Usage (from chi_bench/): uv run python .beaker/build_dataset.py --name chi-bench-pa-provider-25 [--all-test]
"""

from __future__ import annotations

import argparse
import subprocess
import tempfile
from pathlib import Path

from chi_prior_auth.data import make_splits, task_ids


MAX_CASES = 128


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--agent", default="chi-bench")
    parser.add_argument("--all-test", action="store_true", help="Score all 25 tasks, as the leaderboard does.")
    args = parser.parse_args()

    splits = make_splits(task_ids())
    if args.all_test:
        splits = {"test": [*splits["train"], *splits["test"]]}
    total = sum(len(rows) for rows in splits.values())
    if total > MAX_CASES:
        raise SystemExit(f"{total} cases is over the {MAX_CASES}-case cap")
    with tempfile.TemporaryDirectory(prefix="beaker-chi-bench-") as temp_dir:
        for split, rows in splits.items():
            (Path(temp_dir) / f"{split}.jsonl").write_text("".join(row.model_dump_json() + "\n" for row in rows))
        subprocess.run(
            [
                "beaker",
                "dataset",
                "upload",
                temp_dir,
                "--name",
                args.name,
                "--total-count",
                str(total),
                *(arg for split, rows in splits.items() for arg in ("--split", f"{split}={len(rows)}")),
                "--agent",
                args.agent,
                "--json",
            ],
            check=True,
        )


if __name__ == "__main__":
    main()
