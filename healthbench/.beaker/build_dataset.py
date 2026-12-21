"""Convert HealthBench's public JSONL into Beaker train/test splits and upload them.

Usage (from healthbench/): uv run python .beaker/build_dataset.py --name healthbench-128
Limits take a stable random sample of each split; together they stay at 128 cases or fewer.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import subprocess
import tempfile
from pathlib import Path

from healthbench.data.dataset import load_records


MAX_CASES = 128


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--subset", default="full", choices=["full", "hard", "consensus"])
    parser.add_argument("--agent", default="healthbench")
    parser.add_argument("--train-limit", type=int, default=88)
    parser.add_argument("--test-limit", type=int, default=40)
    args = parser.parse_args()
    if args.train_limit + args.test_limit > MAX_CASES:
        parser.error(f"--train-limit + --test-limit must be at most {MAX_CASES}")

    splits = {
        "train": load_records(args.subset, "train", limit=args.train_limit),
        "test": load_records(args.subset, "test", limit=args.test_limit),
    }
    with tempfile.TemporaryDirectory(prefix="beaker-healthbench-") as temp_dir:
        for split, records in splits.items():
            with (Path(temp_dir) / f"{split}.jsonl").open("w", encoding="utf-8") as output:
                for record in records:
                    output.write(json.dumps(dataclasses.asdict(record)) + "\n")
        subprocess.run(
            [
                "beaker",
                "dataset",
                "upload",
                temp_dir,
                "--name",
                args.name,
                "--total-count",
                str(sum(len(r) for r in splits.values())),
                *(arg for split, r in splits.items() for arg in ("--split", f"{split}={len(r)}")),
                "--agent",
                args.agent,
                "--json",
            ],
            check=True,
        )


if __name__ == "__main__":
    main()
