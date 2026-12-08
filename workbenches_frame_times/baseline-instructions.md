# Frame-time reports

Use the recorded frame times supplied in the task. Write one JSON file to
`$WORKBENCH_OUTPUT_DIR/frame-times.json` with schema `beaker.frame-times.v1`,
`case_id` copied from the input `id`, and `baseline` and `candidate` objects.

For each series, report `frames` (the number of samples), `over_budget` (the
number strictly above `frame_budget_ms`), and `p95_ms`. Sort the samples
numerically and use `sorted[Math.ceil(0.95 * sorted.length)]` for `p95_ms`.

After writing the file, reply with its filename and finish the turn.
