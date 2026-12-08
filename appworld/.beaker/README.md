# AppWorld Beaker notes

Setup, datasets, and objectives are in the [main README](../README.md#beaker-integrations). Internals:

- **Smoke:** strict smoke checks structure and labeled data only; it does not run the agent.
- **Isolation:** each case runs in a fresh subprocess (`appworld_subprocess.py`, `appworld_case_worker.py`) because AppWorld mutates process-global state. Variants in a scenario run sequentially; cases run in parallel. Cancellation kills the worker process group; failures keep a traceback artifact.
- **Setup:** `appworld_setup.py` reuses local data or downloads the pinned assets, verifying checksums.
- **Tracing:** Beaker traces candidate execution, not scoring, and provider errors surface in evaluation runs. Worker traces are imported through the Beaker SDK's capture-adoption interfaces, so after an SDK upgrade recheck trace import as well as results.

### Dataset audit evidence

Use the normal TGC or SGC dataset and integration configuration. Case files
contain only the starting-state snapshot. The evaluator, grading requirements,
private task generator, and source excerpts selected by the task's ground-truth
API list stay out of case files. The official answer, private grading inputs,
task evaluator code, and compact API docs for required APIs stay in case metadata.

The loader uses the data from rollout setup and applies the task's database
changes to in-memory copies. Starting state covers task-user-visible records
for Spotify, Phone, Venmo, Simple Note, and File System. It marks truncated
views, unsupported apps, and binary placeholders. File contents are scoped to
home-relative paths named in the task, falling back to the user's home directory
when no explicit path appears. The evidence identifies files unchanged from the
base snapshot. A binary placeholder remains a placeholder.
