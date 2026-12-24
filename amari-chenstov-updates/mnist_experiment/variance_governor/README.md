# Plan 20 variance governor

The initial study is complete (2026-12-18). Its final snapshot includes the
supplementary audits. Use `--stage report` to regenerate the artifact-only
notebook; resuming completed learning is unnecessary. A new scientific version
requires a new root, not edits to sealed units.

Run from the repository root with the project Python environment:

```bash
~/.venv/bin/python -u -m mnist_experiment.variance_governor.run
```

Resume after a halt, reboot, or explicit stop:

```bash
~/.venv/bin/python -u -m mnist_experiment.variance_governor.run --resume --clear-stop
```

Read progress, request a cooperative halt, or rebuild the notebook:

```bash
~/.venv/bin/python -m mnist_experiment.variance_governor.run --stage status
~/.venv/bin/python -m mnist_experiment.variance_governor.run --stage stop
~/.venv/bin/python -m mnist_experiment.variance_governor.run --stage report
```

The default report is `mnist_experiment/plan20_results.ipynb`. VS Code's
`File: Revert File` refreshes a stale editor buffer. Do not save an old notebook
buffer over the generated report.

The active default is `variance_governor_v2`, using correlated local-response
forecasts. The original diagonal pilot remains in `variance_governor_v1`, with
its report in `plan20_diagonal_pilot_results.ipynb`. Both share the ten-hour cap.
On this node, verified nominal assets and the unchanged A development parent
can be imported once with `--reuse-root` pointing at the original root.
Ordinary resumption does not need that option.

`--stage pilot` closes after the parent paths and conditional audits;
`--stage calibrate` also completes development selection. The default continues
through fresh comparisons and final reporting. `--max-paths N` bounds one
invocation without changing the scientific configuration. Every resume checks
configuration, source, dataset and artifact identities.

Tiny pipeline acceptance:

```bash
~/.venv/bin/python -m mnist_experiment.variance_governor.run \
  --smoke --device cpu --replicas 1 \
  --root cache/mnist_experiment/plan20/acceptance_cpu_new \
  --notebook cache/mnist_experiment/plan20/acceptance_cpu_new/results.ipynb
```

Use `--smoke-stop-at pretrain`, `mid_solve`, `accepted`, or `eviction` for
deliberate recovery checks; omit that option when resuming. Smoke roots and
superseded implementations share the ten-hour family allowance. They are never
fresh efficacy evidence. A root from different scientific sources needs a new
versioned identity rather than an in-place repair.

Data defaults to this checkout's ignored MNIST cache, downloaded if necessary.
No historical experiment cache or sibling project is required. Shared
initialization is fitted on 3,000 nominal grids, and initial Fisher integration
uses equally weighted reference inputs, before online adaptation starts.

The selector changes the coordinates available to a full local fit, including
replay, EWC, ridge and FD. Both controls keep the same head-rank-one STM chart.
The archive always includes all LTM coordinates and admits observations once,
on eviction. Synthetic calibration targets never enter replay or the archive.

The standalone `mnist_experiment.variance_governor_diagnostics` entry point adds
conditional mean-response and full-gradient diagnostics after campaign
completion. It has a five-minute cap within the same family allowance and
supports `--resume --clear-stop`. It never changes the learning artifacts.

See `../plan20.md` for the mathematical model, comparisons, and interpretation.
