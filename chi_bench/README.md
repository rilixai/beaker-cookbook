# CHI-Bench prior authorization (provider side)

A tool-using prior-authorization agent on [CHI-Bench](https://huggingface.co/datasets/actava/chi-bench)
(χ-Bench, actAVA, `chi-bench-v1.0.0`). It covers the 25 `prior_auth_provider` tasks. In each task the
agent works a provider-side referral in a simulated EHR, payer portal, fax and phone system. It then
submits the request, or records why it should not.

Beaker edits the system prompt (`prompts/system.md`) and the agent loop (`src/chi_prior_auth/agent.py`).
The model, simulator, task data and verifier stay fixed.

> **Not a leaderboard submission.** The data, verifier and published metric match upstream;
> the judge model, handbook and harness do not. See [Comparing with the leaderboard](#comparing-with-the-leaderboard).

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
- **Agent:** a tool loop (`src/chi_prior_auth/agent.py`), capped at 80 turns. Without a model choice it
  runs `gpt-6-luna` at reasoning `high` (the leaderboard's setting for GPT-5.6 Luna) through the Responses API, which GPT-6 Luna needs to reason
  between tool calls. It uses `OPENAI_API_KEY` (Beaker's provider proxy in hosted runs). A model choice
  goes through Beaker's inference gateway over Chat Completions (`src/chi_prior_auth/model_session.py`).
- **No answers in reach:** the loop gets the instruction text, the tools and the policy files, not the
  task folder, which also holds the expected results.
- **Policies:** three `handbook__*` tools list, read and grep the task's own policy files
  (`fixtures/judge/policies/*.md`). The same files are attached to each case as case files.

## Scoring

`score_case` runs upstream's verifier on the exported world state:

- deterministic checks on the case, its status, codes, documents and submission
- rubric checks from upstream's LLM judge, where the task has them

The judge runs on Beaker's scoring model, pinned to `openai:gpt-6.1-terra`. It uses a
small file-tool loop (`src/chi_prior_auth/judge.py`) that implements upstream's judge-runner interface.
Local runs without Beaker's gateway judge with the same model through `OPENAI_API_KEY`.

- **Objective:** upstream's `binary_reward`, 1 only when every applicable check passes. Its mean is the
  leaderboard's pass@1.
- **Also reported:** `fractional_reward` (the share of checks that pass), plus each check with the accepted
  and actual values or the judge's explanation. Beaker sees these on training tasks only; the agent never does.

The starting agent can score near 0, which Beaker's baseline check may pause on. To optimize anyway, pass
`--config '{"harnessOptimization":{"baselineHealth":{"mode":"warn_only"}}}'`.

Upstream writes judge workspaces to a fixed `/tmp/judge_workspace`, so cases are scored one at a time.

## Comparing with the leaderboard

The leaderboard publishes `binary_reward` pass@1 per domain, including `prior_auth_provider`.

Same as upstream:

- **Data:** `chi-bench-v1.0.0`. Upstream's data repair scripts only touch payer tasks.
- **Simulator, tools and verifier:** upstream's code at `045efd7`.

Different from upstream:

- **Judge model.** Upstream judges with `claude-opus-4-7` in Claude Code. Set `scorer_model:
  anthropic:claude-opus-4-7` in `.beaker/beaker.yaml` before quoting numbers against the leaderboard.
- **No handbook.** Upstream's agents get the gated `managed-care-operations-handbook` skill
  (non-commercial, NDA). This recipe does not use it. The agent and judge get only each task's
  public policy files.
- **Harness.** A plain function-calling loop. The leaderboard also accepts custom harnesses.
- **Tasks scored.** The leaderboard scores all 25 tasks. A clean before/after claim can only use the
  10 held-out test tasks. To score one agent on all 25, upload with `--all-test` and use `run trigger --eval`;
  after optimizing, say that 15 of those tasks were used for training.

## Results

GPT-6 Luna at reasoning `high`, all 25 tasks, three attempts each, judged by `claude-opus-4-7`. Beaker tuned on the
15 train tasks only. This recipe ships the untuned agent, so a new run starts from "before".

| `binary_reward` | Before | After |
|---|---|---|
| All 25 tasks | 6.7% (5/75) | 34.7% (26/75) |
| 15 train tasks | 5/45 | 22/45 |
| 10 held-out tasks | 0/30 | 4/30 |

On the held-out tasks, the share of checks passed (`fractional_reward`) rose from 37% to 86%. The best stock agent on the
leaderboard scored 36% on the 25 tasks (GPT-5.6 Sol in Codex, checked 2026-12-23).

## Licensing

- CHI-Bench task data and code are Apache-2.0.
- `src/chi_prior_auth/pdf_assets/` copies upstream's PDF styles and templates unchanged, because the
  installed wheel leaves them out. Upstream's license is included there.
- The handbook is not downloaded, used or redistributed.

## Hosted image

`beaker.yaml` adds Debian's `chromium` and `libatomic1` (needed by Playwright's driver). When a
system `chromium` is on `PATH`, PDFs render with it instead of Playwright's bundled browser.
