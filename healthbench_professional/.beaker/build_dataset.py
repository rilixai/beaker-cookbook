"""Download HealthBench Professional, sample 88 train / 40 test and upload it as a Beaker dataset.

Usage (from healthbench_professional/): uv run python .beaker/build_dataset.py --name healthbench-professional-128
"""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

from healthbench_professional.dataset import download_rows, split_rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--agent", default="healthbench-professional")
    parser.add_argument("--cache", type=Path, default=Path(".cache/healthbench_professional_eval.jsonl"))
    args = parser.parse_args()

    splits = split_rows(download_rows(args.cache))
    with tempfile.TemporaryDirectory(prefix="beaker-hbp-") as temp_dir:
        for split, rows in splits.items():
            (Path(temp_dir) / f"{split}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
        subprocess.run(
            [
                "beaker",
                "dataset",
                "upload",
                temp_dir,
                "--name",
                args.name,
                "--total-count",
                str(sum(len(rows) for rows in splits.values())),
                *(arg for split, rows in splits.items() for arg in ("--split", f"{split}={len(rows)}")),
                "--agent",
                args.agent,
                "--json",
            ],
            check=True,
        )


if __name__ == "__main__":
    main()
