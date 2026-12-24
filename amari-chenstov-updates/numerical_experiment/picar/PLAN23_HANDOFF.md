# Plan 23 Handoff

[Design](plan23.md) | [Live results](plan23_results.ipynb)

Phase 1 is an offline PiCar simulation pilot. It learns geometry and dynamics,
not a policy. The production invocation uses the 18-hour total ceiling,
including acceptance and the optional matched seeds, archive comparison
and larger branch panel. The measured allocation is frozen on development
layouts; unused time is not spent automatically.

The first production timing and calibration units sealed successfully.
The frozen allocation retains 50,000 supplemental transitions, width 32,
3,200 updates per fit, three matched seeds, the archive-only comparison and
the extended branch panel. The initial measured forecast is about 1.5 active
hours total; check live status rather than using the ceiling as an ETA.

## Run And Inspect

Use these commands from the repository root. The detached session is
`plan23`. The default production root is
`cache/numerical_experiment/picar/plan23/pilot-v1`; the process log is
`cache/numerical_experiment/picar/plan23/pilot-v1.log`.

```bash
~/.venv/bin/python -m numerical_experiment.picar_jepa status
tmux attach -t plan23
~/.venv/bin/python -m numerical_experiment.picar_jepa stop
```

Detach with `Ctrl-b d`. SSH/editor disconnects do not stop the experiment.
After requesting a stop, wait for `paused` and the original worker to exit
before reusing the node. A reboot requires an explicit resume:

```bash
tmux new-session -d -s plan23 'exec env OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 ~/.venv/bin/python -u -m numerical_experiment.picar_jepa run --resume --clear-stop >> cache/numerical_experiment/picar/plan23/pilot-v1.log 2>&1'
```

The resume command reuses the recorded model override, cap and data sources.
Fresh runs default to the pinned project-cache Qwen download; this campaign
reuses the existing local weights through `--model-path` and `--offline`.
No simulator training requires Qwen. Its two representations are extracted
only for timing and probes. Do not resume across code changes. Use a new
root for a materially changed campaign, preserve earlier receipts, and
carry forward active compute already spent.

When the run seals `orchestration/COMPLETED`, there is nothing to restart.
To refresh the notebook without a training run, use
`~/.venv/bin/python -m numerical_experiment.picar_jepa report`.
In VS Code, **File: Revert File** reads the latest externally written
notebook after preserving any unsaved notebook edits.

## Acceptance And Boundaries

- CPU and CUDA smoke trajectories run through collection, calibration,
  training, frozen probes, branch evaluation and final audit. Exact CPU
  interrupted-fit tests compare model weights and both sampling RNG streams.
- The full 64-window, 1,024-sketch CUDA update test ran with finite losses
  at approximately 8 ms/update and 335 MiB peak allocated. This excludes
  rendering, I/O and fitting overhead; use campaign timings for ETA.
- Both Qwen references produced finite features on a saved causal history.
  D1 pools the visual grid then applies a fixed seeded projection. D2 uses
  the native four-frame student window. Both use resized probe images.
- Layout-level probe intervals are conditional on these fitted models;
  different optimizer seeds reuse the training corpus. Short-horizon
  branch comparisons use the same observed-horizon mask for all models.
  No rewards, teacher labels or alternate branch futures are admitted to
  representation training.
