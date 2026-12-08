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

The CLI imports the prompts as a dataset and uploads the scripts and support files as a private artifact. Beaker pins both and the latest Workbenches version when the run starts. It runs the supplied check on the files from that exact Workbenches run. The customer supplies `evals/` and a Workbenches org key.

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
