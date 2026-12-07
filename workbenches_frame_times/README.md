# Compare two Pompeii Workbenches releases with Beaker

This recipe runs one synthetic frame-time case on two published versions of the same Workbench. The agent receives two series of 20 measurements and writes `frame-times.json` to its outbox. For the example change, append one sentence to the baseline instructions and publish a second version:

> After writing the report, reply with its filename and finish the turn.

Beaker can edit one document, `workbench/version.txt`, whose value selects `baseline` or `candidate`. The integration resolves the label to a pinned Workbenches version ID, launches a hosted run, and records its native events. `score_case` fetches the file using that run’s ID. Eight checks cover the schema, case ID, and each series’ frame count, over-budget count and nearest-rank p95. The objective is the fraction passed. A partial outcome can earn full credit. The terminal event stays in the trace, so equal grades can still have different completion behavior. A single case measures this workflow only.

## Run the comparison

From this directory, use `uv sync --group dev --locked` and `uv run beaker login`. Link an agent to your fork with `uv run beaker agent setup "Workbenches Frame Times" --repo ORG/REPO`. Configure `WB_BASELINE_VERSION_ID` and `WB_CANDIDATE_VERSION_ID` on the agent. Make the baseline ID available locally for the smoke check too. Set `WORKBENCHES_API_KEY` with `beaker agent env set WORKBENCHES_API_KEY --value-stdin`. The key needs access to launch runs and read outcomes in the Workbenches org. The model connection belongs in Workbenches.

```sh
case_dir=$(mktemp -d)
uv run python prepare_case.py "$case_dir"
uv run beaker dataset upload "$case_dir" --name workbenches-frame-times --split train=1 --split test=0 --json
uv run beaker run smoke --strict --dataset workbenches-frame-times@REV
uv run beaker run trigger --ref BRANCH --dataset workbenches-frame-times@REV \
  --config '{"harnessOptimization":{"maxCandidates":1}}' \
  --instructions 'Evaluate candidate against baseline by changing only workbench/version.txt from baseline to candidate.'
```

Replace `BRANCH` and `REV` with the pushed branch and uploaded dataset revision. The test split is empty. Use Beaker’s run report to see which candidates were evaluated and which version it selected. A proposal request does not guarantee the optimizer will evaluate a challenger.
