# Plan 22 Handoff

Plan 22 is authorized for the simulated PiCar only. The approved ceiling is
28 active hours. See [the plan](plan22.md) for the fixed scope and
[the live notebook](plan22_results.ipynb) for progress and evidence.

## Current: V2 Closed

On 2026-12-23 the final audit passed and the parent campaign sealed
(`orchestration/COMPLETED`). All five paths finished 2,048 intervals;
22.95 active hours were charged. **No resumption is needed.** The
[closeout](plan22.md#closeout-and-limitations) documents weak realized
exploration and poor recovery despite the completed run. The log is
`cache/numerical_experiment/picar/plan22/creativity-v2.log`.

On launch, the verified Fix 12 model path was passed as an explicit
offline override. No fixed personal path belongs in the code or this
handoff.

## Operations (Reference Only)

Run from the project root with the project environment. The default campaign
root is `cache/numerical_experiment/picar/plan22/creativity-v2`. The default
source is the sealed current-context Fix 12 campaign. For a relocated source,
pass `--source-root`. The student starts from the pre-online checkpoint; a
trained Fix 12 trajectory is not a valid input. Preserve all original receipts
and keep the six frozen reward-reference images available.

```bash
~/.venv/bin/python -u -m numerical_experiment.picar_creativity status
tmux attach -t plan22
~/.venv/bin/python -u -m numerical_experiment.picar_creativity stop
~/.venv/bin/python -u -m numerical_experiment.picar_creativity report
```

Detach with `Ctrl-b d`; detaching does not stop the campaign. After a stop,
wait until status is paused and the original worker has exited. Reboot
recovery uses the same campaign and source directories, with:

```bash
tmux new-session -d -s plan22 '~/.venv/bin/python -u -m numerical_experiment.picar_creativity run --offline --resume --clear-stop >> cache/numerical_experiment/picar/plan22/creativity-v2.log 2>&1'
```

An explicit model override is recorded in the new run's configuration and is
recovered on resume. Use `--offline` when reusing installed weights without
network access. An unconfigured fresh run defaults to the pinned project-cache
download. No sibling project's software is imported. Do not relaunch a sealed
campaign. If VS Code shows stale notebook outputs, use **File: Revert File**
after preserving any unsaved notebook edits.

## Implementation And Checks

- Verified the sealed Fix 12 parent and seven named reuse/acceptance assets,
  including all 3,361 uniform initial archive observations and the H1 FD recipe.
- The simulator-only contact implementation preserves collision physics and
  charges one penalty per contact onset. Budget truncation retains its TD
  bootstrap while separately reporting the observed prefix return.
- Numerical, reporting and simulator work used three independent agents.
  The focused acceptance suite passed 62 tests, including a real Bullet
  episode interrupted and resumed at a physical interval boundary.
- Extra step candidates and development branches never enter fresh replay.
  All reporting is artifact-only; temporary policies and new counterfactual
  results remain in the development namespace.
- CUDA smoke sealed all five conditions under
  `cache/numerical_experiment/picar/plan22/smoke-v1/`: each used four physical
  intervals, admitted three non-startup actions and reached the exact budget
  cutoff without a timing fallback. Full-service p95 ranged from .225 to
  .343 seconds. A disposable ten-second branch also completed. These are
  engineering checks, not evidence of learning. Charge a conservative 180
  seconds for separate acceptance including the first cache lookup.
- The first full launch stopped before any pilot interval because the
  campaign factory did not forward its acquisition object. V2 repairs that
  constructor call, changes no scientific settings, and carries 210 seconds
  (smoke plus failed launch). Preserve V1 and its log.
