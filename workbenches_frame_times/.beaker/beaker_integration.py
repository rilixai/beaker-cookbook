"""Customer configuration. The prototype helper supplies the Beaker hooks."""

from frame_times.workbenches import workbench_integration

integration = workbench_integration(outcome_files={"frame-times-01": ("frame-times.json",)})
