# Grade a Workbenches frame-time report with Beaker

One case asks a hosted Workbench to return `frame-times.json` for two series of 20 measurements. The same executable check grades a reference with Pompeii’s CLI and a real cloud outcome with Beaker.

## Run it with the native Workbenches integration

Use the Beaker preview and CLI build from [Beaker PR #2020](https://github.com/rilixai/beaker-ai/pull/2020). Set `BEAKER_API_BASE_URL` and `BEAKER_API_KEY` for that same deployment. In Workbenches, set up a model connection for the org that will run the tasks.

Use [baseline-instructions.md](baseline-instructions.md) as the instructions in a private copy of the frame-times workbench. The baseline deliberately uses a one-based percentile rank as a zero-based index. With these samples, that skips past the expected result in both series. The same grader should give the baseline 6/8 and a corrected version 8/8.

1. Enroll the workbench once with Beaker `POST /v1/agents`. Send `{"name":"Workbenches Frame Times","integration_kind":"workbench","workbench_id":"<workbench UUID>"}`. The response includes the agent ID and key.
2. Set the owning Workbenches org key in the Beaker agent’s encrypted `WORKBENCHES_API_KEY` environment variable.
3. From this directory, upload the cases and grading scripts, then start a run.

```sh
beaker workbenches upload-evals evals --agent workbenches-frame-times --name frame-times
beaker run trigger --agent workbenches-frame-times --json \
  --config '{"harnessOptimization":{"singleRolloutMode":true,"maxCandidates":1,"evaluationIdleTimeoutEnabled":false},"caseRetryLimit":0,"maxConcurrency":1}' \
  --instructions 'Evaluate the baseline and one edit. Review the p95 array index in instructions.md. Keep the model, task, and timeout fixed.' \
  > triggered.json
```

The CLI imports the prompts as a dataset and uploads the scripts and support files as a private artifact. Beaker pins both and the latest Workbenches version when the run starts. It runs the supplied check on the files from that exact Workbenches run. For this path, the customer supplies `evals/` and a Workbenches org key. The recipe’s Python integration is optional.

### Get the selected version

```sh
run_id=$(jq -er '.id' triggered.json)
beaker run status "$run_id" --agent workbenches-frame-times --watch --json > result.json
jq '.metrics.workbench | {status, selected_version_id, package_url, train_score}' result.json
```

An `improved` result names the winning private version. `no improvement` means Beaker kept the source version. Cleanup can continue after Beaker reports `COMPLETED`. Run the next block after cleanup. Export the owning Workbenches org key as `WORKBENCHES_API_KEY` in your local shell before downloading. If the check still returns `false`, check again after the next sweep.

```sh
beaker run status "$run_id" --agent workbenches-frame-times --json > after-cleanup.json
jq -e '.status == "COMPLETED" and .metrics.workbench.status == "improved"
  and ((.trigger_metadata.workbench_resources // []) | length == 0)' after-cleanup.json &&
  printf 'Authorization: Bearer %s\n' "$WORKBENCHES_API_KEY" |
  curl --fail --silent --show-error --header @- --output winner-package.json \
    "$(jq -er '.metrics.workbench.package_url' after-cleanup.json)"
```

Use the owning Workbenches org key for the download. A successful download confirms the selected version survived cleanup. The download has the temporary candidate name and version and contains runnable files. To adopt it, apply the instruction edit to the original workbench, keep its `evals/`, and publish a new source version.

### Supported evals and trace data

The native integration imports `train/` and `holdout/` prompts with whole-minute timeouts and executable Node-compatible graders with private support files. It grades the returned outbox. Native `wb eval` grades in the live workspace and also supports fixtures, judges, and plain-model comparisons. Supply `evals/` locally for Beaker because the version’s artifact download contains the runnable package. [Workbenches eval format](https://github.com/pompeii-labs/workbenches/blob/v1.11.0/EVALS.md)

Workbenches chooses the provider connection. Beaker records the ordered event payloads and keeps `usage.updated` as raw trace data. Original event timestamps, normalized model costs, and repository diffs are outside this flow.

## Advanced example · Custom Python integration

| Owner | What they supply |
| --- | --- |
| Workbench author | `evals/eval.yml`, `train/frame-times-01/prompt.md`, the case timeout in `case.yml`, and an executable `check`. This case also includes grader input in `check-files/samples.json` and a known-good file in `reference/` for calibration. |
| Customer connecting Beaker | The existing agent configuration and one binding in `.beaker/beaker_integration.py`: `workbench_integration()`. Configure the Workbenches org credential and published version IDs on the agent. |
| Custom Python integration | `src/frame_times/import_evals.py` converts the suite to Beaker rows and uploads a pinned dataset revision. `workbenches.py` binds case execution and scoring to Beaker’s Workbenches SDK. `check_runner.py` executes the digest-verified check and converts verdicts to a Beaker score. The recipe keeps its grading code in `check_runner.py` and `evals/`. |
| Released Beaker platform | Dataset storage, GitHub-backed integrations, candidate execution, trace storage, score aggregation and run reports. The existing CLI launches the run. |

Use a Beaker deployment that includes `beaker.sdk.workbenches`. The recipe locks SDK `0.6.8`. Run `uv sync --group dev --locked`, then install the preview SDK wheel with `uv pip install /path/to/beaker_sdk-0.6.10-py3-none-any.whl`. Use `uv run --no-sync` so `uv` keeps that wheel.

Log in with `uv run --no-sync beaker login` and link your fork with `uv run --no-sync beaker agent setup "Workbenches Frame Times" --repo ORG/REPO`. Configure `WB_BASELINE_VERSION_ID`, `WB_CANDIDATE_VERSION_ID` and `WORKBENCHES_API_KEY` in the Beaker agent environment. The key needs to launch cloud runs and read outcomes. Configure the model connection in Workbenches.

```sh
uv run --no-sync python -m frame_times.import_evals evals --name workbenches-frame-times-evals
uv run --no-sync beaker run trigger --agent workbenches-frame-times --ref BRANCH \
  --dataset workbenches-frame-times-evals@REV \
  --config '{"harnessOptimization":{"singleRolloutMode":true,"maxCandidates":1,"evaluationIdleTimeoutEnabled":false},"caseRetryLimit":0,"maxConcurrency":1}' \
  --instructions 'Measure the pinned seed once on frame-times. Do not propose an alternative.'
```

Use the pushed branch and the returned `dataset_revision` for `BRANCH` and `REV`. This command measures the baseline once. For a comparison, the integration exposes one editable target, `workbench/version.txt`. Its two values select the pinned baseline and candidate versions.

### How the custom integration scores a case

1. The importer sends `prompt.md` and the timeout as case input. Only a SHA-256 digest of the grading policy enters the row’s expected data. The integration build packages the check and its support files from the same checkout. Customers maintain one source of cases and checks.
2. Beaker calls the helper’s `run_case`. It posts the task to Pompeii’s `POST /v1/runs`, records the returned ID, and reads `GET /v1/runs/{id}/events` until the run ends. The Workbenches agent receives the prompt.
3. Beaker calls the helper’s `score_case`. It lists `GET /v1/runs/{id}/outcome/files`, then downloads every listed file from that **same ID** with its original relative path. The helper verifies that its packaged check and support files match the dataset digest. The check opens `./frame-times.json` in the staged outbox and writes verdicts to `WORKBENCH_EVAL_RESULT`. The eight equally weighted verdicts cover the schema, case ID, and each series’ frame count, over-budget count and p95. Seven passing checks earn 0.875. A missing file earns zero. The terminal event is recorded separately from artifact quality.

The custom runner uses Deno with restricted file access and stages the grading script as `.mjs`. Frame-times uses ES modules and works in both paths. Use the native integration for CommonJS checks.
