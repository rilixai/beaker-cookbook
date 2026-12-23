<p align="center">
  <img src="assets/logo.png" width="120" alt="Beaker">
</p>
<h3 align="center">Beaker, the autonomous AI engineer</h3>
<p align="center">
  Beaker autonomously experiments with your AI agents: finding failures,
  testing fixes, and compounding the improvements that work.
</p>
<p align="center">
  <a href="https://app.withbeaker.ai/auth/sign-up?utm_source=cookbook&utm_medium=github&utm_content=header-button">
    <img src="assets/try-for-free.svg" width="280" alt="Try Beaker for free">
  </a>
</p>
<p align="center">
  <a href="https://www.withbeaker.ai/docs/getting-started/getting-started">Tutorial</a> ·
  <a href="https://www.withbeaker.ai/docs">Docs</a> ·
  <a href="https://withbeaker.ai">Website</a> ·
  <a href="https://www.withbeaker.ai/blog/tune-the-agent">Blog</a>
</p>

Every recipe in this cookbook is a real agent on a real benchmark, including legal
research, knowledge work, app control, and enterprise automation.

## Run this cookbook with Beaker

1. Fork this repo.
2. [Sign up for Beaker](https://app.withbeaker.ai/auth/sign-up?utm_source=cookbook&utm_medium=github&utm_content=run-with-beaker-step) and connect your fork.
3. Follow the [tutorial](https://www.withbeaker.ai/docs/getting-started/getting-started).

## Recipes

| Recipe | What it is |
|---|---|
| [`appworld/`](appworld/) | AppWorld: an agent that drives simulated apps by writing code. Built on the OpenAI Agents SDK, scored with TGC/SGC. |
| [`harvey_lab/`](harvey_lab/) | A junior-lawyer agent on Harvey's Legal Agent Benchmark: reads a case folder, writes the deliverables, gets graded criterion by criterion by an LLM judge. |
| [`automationbench/`](automationbench/) | AutomationBench-PI: 800 published tasks with 25 exclusions and a tool-calling agent that can read a `skills/` folder — edit the skills, rerun, watch the score move. |
| [`tau2_bench/`](tau2_bench/) | τ²-bench airline and retail: a customer-service agent in full conversations with a fixed LLM user simulator. Optimize the agent's instructions and loop; scored by τ²-bench's own evaluator. |
| [`jev_banking77/`](jev_banking77/) | BANKING77: native Jev decisions route banking support messages to 77 intents. Optimize instructions and intent descriptions against fixed labels and exact-match scoring. |
| [`alfworld/`](alfworld/) | ALFWorld: a household agent in text games that picks every action with native Jev decisions, one Choice question per step over the admissible commands. Optimize the instructions and agent loop; scored by task success within 50 steps. |
| [`clinc150_router/`](clinc150_router/) | CLINC150: a chat-model router sends virtual-assistant requests to 150 intents or out-of-scope. Optimize the prompts and router code for accuracy and track in-scope accuracy and out-of-scope recall separately. |
| [`chi_bench/`](chi_bench/) | CHI-Bench prior authorization: a provider-side agent works 25 referrals in a simulated EHR and payer portal, with each task's policies in place of the gated handbook. Optimize the system prompt and agent loop for fully completed referrals; scored by CHI-Bench's verifier with a GPT-6.1 Terra judge. |

Each recipe is a standalone uv project with its own README covering setup, commands, and expected scores.

## Stay in the loop

[**Try Beaker for free →**](https://app.withbeaker.ai/auth/sign-up?utm_source=cookbook&utm_medium=github&utm_content=footer-link), then star the repo and follow
[@withbeaker on X](https://x.com/withbeaker) for Beaker news.
