# AppWorld Beaker notes

Setup, datasets, and objectives are in the [main README](../README.md#beaker-integrations). Internals:

- **Smoke:** strict smoke checks structure and labeled data only; it does not run the agent.
- **Isolation:** each case runs in a fresh subprocess (`appworld_subprocess.py`, `appworld_case_worker.py`) because AppWorld mutates process-global state. Variants in a scenario run sequentially; cases run in parallel. Cancellation kills the worker process group; failures keep a traceback artifact.
- **Setup:** `appworld_setup.py` reuses local data or downloads the pinned assets, verifying checksums.
- **Tracing:** Beaker traces candidate execution, not scoring, and provider errors surface in evaluation runs. Worker traces are imported through the Beaker SDK's capture-adoption interfaces, so after an SDK upgrade recheck trace import as well as results.

### Export evidence for selected TGC audits

Run from `appworld/`. Use a new output directory.

```bash
uv run python .beaker/upload_dataset.py --tgc --audit-evidence-dir /tmp/appworld-audit \
  --task-id 82e2fac_1 --task-id 2a163ab_1 --task-id 530b157_1
```

This writes the official train/dev rows and a checksum-pinned `review_documents`
manifest for the dataset audit. The export uses the public AppWorld data bundle and
replays task changes on a local SQLite copy. It includes relevant records and
app code, with no app startup, agent run, or grading. It leaves raw databases and
credentials out of the package.

The exporter chooses evidence from the task's required apps and APIs. It
currently has shared rules for Spotify, Phone, Venmo, Simple Note, and File
System. Each JSON view has row and byte limits. The export marks truncated
views and unsupported apps. It preserves binary placeholders exactly as the
file API returns them and includes task setup source to explain their origin
when available. File content
is scoped to home-relative paths named in the task. Upload the exported
directory as a TGC dataset to use it in a Beaker dataset audit.
