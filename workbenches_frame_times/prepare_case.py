"""Write the single synthetic smoke case to a user-selected dataset directory."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    dest = parser.parse_args().destination
    dest.mkdir(parents=True, exist_ok=True)
    if any((dest / filename).exists() for filename in ("train.jsonl", "test.jsonl")):
        parser.error("Choose a directory without existing dataset splits")
    sample = json.loads(Path(__file__).with_name("sample.json").read_text())
    task = (
        "Use the frame-time reporting instructions in your workbench to return "
        "frame-times.json for these recorded samples. Deliver the file in your outbox.\n"
        + json.dumps(sample)
    )
    row = {"id": sample["id"], "input": task, "expected": sample}
    (dest / "train.jsonl").write_text(json.dumps(row) + "\n")
    (dest / "test.jsonl").touch()


if __name__ == "__main__":
    main()
