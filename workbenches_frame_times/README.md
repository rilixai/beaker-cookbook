# Grade a Workbenches frame-time report with Beaker

One case asks a hosted Workbench to return `frame-times.json` for two series of 20 measurements. The same executable check grades a reference with Pompeii’s CLI and a real cloud outcome with Beaker.

## Run it with the native Workbenches integration

Use the preview SDK and CLI from [Beaker PR #2020](https://github.com/rilixai/beaker-ai/pull/2020). Set `BEAKER_API_BASE_URL` and `BEAKER_API_KEY` for that preview.

Copy the runnable files from `wb-benchmarks/live-ui-perf@0.1.5` into `.workbenches/frame-times`. Keep the file paths and executable flags. Set the manifest name to `frame-times`, replace `instructions.md` with [baseline-instructions.md](baseline-instructions.md), and run `wb push .#frame-times --org YOUR_ORG` from the directory containing `.workbenches`. Configure an OpenRouter connection for the copy's model. The baseline's p95 index error scores **6/8** in replay. The correction scores **8/8**. [Starter package](https://api.workbenches.dev/v1/artifacts/a4c214df-a736-4730-8b0a-e0828a4cc970) · [Publishing guide](https://workbenches.dev/docs/authoring/publishing)

Set `WORKBENCH_ID` to your private copy's `workbench_id` and `WORKBENCHES_API_KEY` to its owning org key. Enroll and configure the agent with the SDK. [Registry lookup](https://workbenches.dev/docs/api/workbenches#resolve-a-name)

```python
import os

from beaker.client import BeakerClient

beaker = BeakerClient(os.environ["BEAKER_API_BASE_URL"], api_key=os.environ["BEAKER_API_KEY"])
agent = beaker.create_workbench_agent(
    name="Workbenches Frame Times",
    workbench_id=os.environ["WORKBENCH_ID"],
    workbenches_api_key=os.environ["WORKBENCHES_API_KEY"],
)
print(agent["key"])
```

From this recipe directory, use the returned agent key to upload the suite and start a run.

```sh
beaker workbenches upload-evals evals --agent workbenches-frame-times --name frame-times
beaker run trigger --agent workbenches-frame-times --json \
  --config '{"harnessOptimization":{"singleRolloutMode":true,"maxCandidates":1,"evaluationIdleTimeoutEnabled":false},"caseRetryLimit":0,"maxConcurrency":1}' \
  --instructions 'Evaluate the baseline and one edit. Review the p95 array index in instructions.md. Keep the model, task, and timeout fixed.' \
  > triggered.json
```

Beaker pins the uploaded evals and the latest Workbench version at launch. Each score uses the files returned by that case's cloud run.

### Get the selected version

```sh
run_id=$(jq -er '.id' triggered.json)
beaker run status "$run_id" --agent workbenches-frame-times --watch --json > result.json
jq '.metrics.workbench | {status, selected_version_id, package_url, train_score}' result.json
```

A `candidate_selected` result names the private version Beaker chose. `no improvement` means Beaker kept the source version. Download a winner with the same Workbenches org key.

```sh
jq -e '.status == "COMPLETED" and .metrics.workbench.status == "candidate_selected"' result.json &&
  printf 'Authorization: Bearer %s\n' "$WORKBENCHES_API_KEY" |
  curl --fail --silent --show-error --header @- --output winner-package.json \
    "$(jq -er '.metrics.workbench.package_url' result.json)"
```

To adopt the winner, download the Beaker change set, apply its instruction edit to the original Workbench, and publish a new source version with its `evals/` intact. [Download and apply the change set](https://github.com/rilixai/beaker-ai/blob/workbenches-runtime/docs/workbenches/README.md#4-review-and-adopt-the-winner) · [Preview cleanup verification](https://github.com/rilixai/beaker-ai/pull/2020#hosted-verification)

This recipe uses a Node-compatible grader against returned outbox files. [Workbenches eval format](https://github.com/pompeii-labs/workbenches/blob/v1.11.0/EVALS.md) · [Beaker integration design](https://app.notion.com/p/4307f5b6b50f81b6ad39c3b4449208e5)
