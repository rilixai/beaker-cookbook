# CHI-Bench prior authorization (provider side)

A tool-using prior-authorization agent on [CHI-Bench](https://huggingface.co/datasets/actava/chi-bench)
(χ-Bench, actAVA, `chi-bench-v1.0.0`). It covers the 25 `prior_auth_provider` tasks. In each task the
agent works a provider-side referral in a simulated EHR, payer portal, fax and phone system. It then
submits the request, or records why it should not.

Beaker edits `prompts/system.md`. The simulator, task data and verifier stay fixed.

> **Scores are not comparable to the CHI-Bench leaderboard.** See [Differences from upstream](#differences-from-upstream).

## Run with Beaker

From this directory, with Python 3.12 and uv:

```bash
uv sync --group dev --locked
uv run playwright install chromium-headless-shell   # local runs only; hosted images use Debian's chromium
uv run beaker agent setup chi-bench --integration-id chi-bench
uv run python .beaker/build_dataset.py --name chi-bench-pa-provider-25

# Replace <revision> with the revision returned by upload.
uv run beaker run smoke --integration-id chi-bench --dataset 'chi-bench-pa-provider-25@<revision>'
uv run beaker run trigger --integration-id chi-bench --dataset 'chi-bench-pa-provider-25@<revision>'
```

Rows hold only a task id. Task fixtures are downloaded from the Hugging Face dataset, pinned to commit
`5ce8810` (`prior_auth_provider/` only, about 10 MB). They go to `~/.cache/chi-bench-recipe/<revision>`
(override with `CHI_BENCH_DATA_DIR`). Hosted rollouts fetch the same snapshot on first use, so they
need network access to `huggingface.co`.

| Split | Cases |
|---|---|
| train | 15 |
| test | 10 |

Tasks are split by a SHA-256 hash of the task id with seed `chi-bench-pa-provider-v1`.

## How a case runs

- **Simulator:** upstream's `chi_bench` package, pinned to commit `045efd7` and run in-process. No
  Docker or MCP servers are started. Each case bootstraps a fresh world (SQLite plus generated PDFs) in
  a temp directory. The agent then calls the 30 provider-side MCP tools directly, named
  `<namespace>__<method>`.
- **Agent:** an OpenAI Chat Completions tool loop (`src/chi_prior_auth/agent.py`), capped at 80 turns.
  Without a model choice it runs `gpt-6-luna` at reasoning `none`, which GPT-6 Luna needs for tool
  calling through Chat Completions. It uses `OPENAI_API_KEY` (Beaker's provider proxy in hosted runs).
  A model choice goes through Beaker's inference gateway.
- **Policies:** three `handbook__*` tools list, read and grep the task's own policy files
  (`fixtures/judge/policies/*.md`). The same files are attached to each case as case files.

## Scoring

`score_case` runs upstream's verifier on the exported world state:

- deterministic checks on the case, its status, codes, documents and submission
- rubric checks from upstream's LLM judge, where the task has them

The judge runs on Beaker's scoring model, pinned to `openai:gpt-6-luna`. It uses a small file-tool loop
(`src/chi_prior_auth/judge.py`) that implements upstream's judge-runner interface.

- **Objective:** upstream's `fractional_reward`, the share of applicable checks that pass.
- **Also reported:** `binary_reward` (1 only when every check passes), plus each check with its message.

Upstream writes judge workspaces to a fixed `/tmp/judge_workspace`, so cases are scored one at a time.

## Differences from upstream

- **No handbook.** Upstream's agents get the gated `managed-care-operations-handbook` skill
  (non-commercial, NDA). This recipe does not use it. The agent and judge get only each task's
  public policy files.
- **Judge model.** Upstream uses `claude-opus-4-7` through Claude Code. This recipe uses `gpt-6-luna`
  with a reimplemented tool loop.
- **Harness.** Upstream runs agents as CLI coding agents over MCP. This recipe uses a plain function-calling
  loop.
- **Subset.** Only the 25 `prior_auth_provider` tasks.

## Licensing

- CHI-Bench task data and code are Apache-2.0.
- `src/chi_prior_auth/pdf_assets/` copies upstream's PDF styles and templates unchanged, because the
  installed wheel leaves them out. Upstream's license is included there.
- The handbook is not downloaded, used or redistributed.

## Hosted image

`beaker.yaml` adds Debian's `chromium` and `libatomic1` (needed by Playwright's driver). When a
system `chromium` is on `PATH`, PDFs render with it instead of Playwright's bundled browser.
