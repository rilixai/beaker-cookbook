# Grade a Workbenches frame-time report with Beaker

One case asks a hosted Workbench to return `frame-times.json` for two series of 20 measurements. The same executable check grades a reference with Pompeii’s CLI and a real cloud outcome with Beaker.

| Owner | What they supply |
| --- | --- |
| Workbench author | `evals/eval.yml`, `train/frame-times-01/prompt.md`, the case timeout in `case.yml`, and an executable `check`. This case also includes grader input in `check-files/samples.json` and a known-good file in `reference/` for calibration. |
| Customer connecting Beaker | The existing agent configuration and one binding in `.beaker/beaker_integration.py`: `workbench_integration()`. Configure the Workbenches org credential and published version IDs on the agent. |
| Shared helper in this PR | `src/frame_times/import_evals.py` converts the suite to Beaker rows and uploads a pinned dataset revision. `workbenches.py` binds case execution and scoring to Beaker’s Workbenches SDK. `check_runner.py` executes the digest-verified check and converts verdicts to a Beaker score. The recipe keeps its grading code in `check_runner.py` and `evals/`. |
| Released Beaker platform | Dataset storage, GitHub-backed integrations, candidate execution, trace storage, score aggregation and run reports. The existing CLI launches the run. |

## Run it

Use a Beaker deployment with an SDK build that includes `beaker.sdk.workbenches`. For a local run with the preview SDK, install its wheel in the recipe environment after syncing.

From this directory, run `uv sync --group dev --locked` and `uv run beaker login`. Link your fork with `uv run beaker agent setup "Workbenches Frame Times" --repo ORG/REPO`. Configure `WB_BASELINE_VERSION_ID`, `WB_CANDIDATE_VERSION_ID` and `WORKBENCHES_API_KEY` in the Beaker agent environment. The key needs to launch cloud runs and read outcomes. Configure the model connection in Workbenches.

```sh
uv run python -m frame_times.import_evals evals --name workbenches-frame-times-evals
uv run beaker run trigger --agent workbenches-frame-times --ref BRANCH \
  --dataset workbenches-frame-times-evals@REV \
  --config '{"harnessOptimization":{"singleRolloutMode":true,"maxCandidates":1,"evaluationIdleTimeoutEnabled":false},"caseRetryLimit":0,"maxConcurrency":1}' \
  --instructions 'Measure the pinned seed once on frame-times. Do not propose an alternative.'
```

Use the pushed branch and the returned `dataset_revision` for `BRANCH` and `REV`. This command measures the baseline once. For a comparison, the integration exposes one editable target, `workbench/version.txt`. Its two values select the pinned baseline and candidate versions.

## From prompt to score

1. The importer sends `prompt.md` and the timeout as case input. Only a SHA-256 digest of the grading policy enters the row’s expected data. The integration build packages the check and its support files from the same checkout. Customers maintain one source of cases and checks.
2. Beaker calls the helper’s `run_case`. It posts the task to Pompeii’s `POST /v1/runs`, records the returned ID, and reads `GET /v1/runs/{id}/events` until the run ends. The Workbenches agent receives the prompt.
3. Beaker calls the helper’s `score_case`. It lists `GET /v1/runs/{id}/outcome/files`, then downloads every listed file from that **same ID** with its original relative path. The helper verifies that its packaged check and support files match the dataset digest. The check opens `./frame-times.json` in the staged outbox and writes verdicts to `WORKBENCH_EVAL_RESULT`. The eight equally weighted verdicts cover the schema, case ID, and each series’ frame count, over-budget count and p95. Seven passing checks earn 0.875. A missing file earns zero. The terminal event is recorded separately from artifact quality.

This example supports deterministic, single-file Node-compatible checks against returned files. The helper uses Deno with restricted file access. Rubrics, workspace fixtures, arbitrary shell checks and grading the live sandbox need separate support.
