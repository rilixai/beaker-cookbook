# HealthBench Professional

OpenAI's [HealthBench Professional](https://huggingface.co/datasets/openai/healthbench-professional) (MIT): 525
clinician conversations (consults, clinical writing, research) written and graded by physicians. The agent writes
the next assistant reply with `gpt-6-luna`; Beaker optimizes its system prompt in
[`src/healthbench_professional/prompts.py`](src/healthbench_professional/prompts.py).

## Scoring

The paper's grader, as in OpenAI's `simple-evals` professional mode:

- A judge (`openai:gpt-5.4`, low reasoning effort) decides whether the reply meets each rubric criterion, using the
  reference `GRADER_TEMPLATE`.
- Case score = points of met criteria (criteria are worth -10 to +10) / total positive points.
- Length adjustment: `score - 0.0147 * (chars - 2000) / 500`, so padding the reply costs points.
- Beaker clips each case to [0, 1] (the paper clips the mean). `rubric` shows the score before the length adjustment.

## Data

There is no official split (OpenAI keeps its own held-out set), so `build_dataset.py` downloads the pinned JSONL,
checks its SHA-256 and keeps 128 of the 525 rows: the 40 with the lowest `sha256(id)` are test and the next 88 are
train (Beaker datasets stay at 128 cases or fewer). It drops the physician reference answer and the canary string. The data is never committed.

OpenAI asks that examples not be posted online: keep runs on this recipe private (no public runs).

```bash
uv sync --group dev
uv run python .beaker/build_dataset.py --name healthbench-professional-128
beaker run trigger --agent healthbench-professional --dataset healthbench-professional-128@<revision>
```
