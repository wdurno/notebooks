# Plan 20 Handoff

## Fix 2: Relative Spectral Governance

Execution authorized 2026-12-20. Use the separately versioned
`mnist_experiment.variance_governor_relative.run` entry point and
`cache/mnist_experiment/plan20/fix2_relative_spectral_v1` root. Fix 1 below is
complete, not the active job. Do not change scientific sources after the
production identity is frozen. The budget is ten active hours across Fix 2
versions, separate from the original study and Fix 1.

Detached production session `plan20-fix2` verified on 2026-12-20 (PID 8702
at launch, do not assume this remains the current PID). CUDA is active;
the first F development path has committed accepted fits. The original
and Fix 1 notebook cells are preserved. The CUDA smoke passed, along with
44 focused CPU tests and four interruption/recovery cases. At launch there
is no selected rho or fresh allocation yet. Use status.json rather than
inferring current progress from this note. The initial estimate is 5.75--9.5
active hours; the timing pilot and development survey refine the fresh forecast.

From the checkout root, first verify no active Fix 2 writer or stale session.
The detached launch and the corresponding observer commands are:

```bash
tmux new-session -d -s plan20-fix2 -c "$PWD" 'MPLCONFIGDIR=/tmp/plan20-fix2-mpl ~/.venv/bin/python -u -m mnist_experiment.variance_governor_relative.run >> cache/mnist_experiment/plan20/fix2_relative_spectral_v1.log 2>&1'
tmux attach -t plan20-fix2
~/.venv/bin/python -m mnist_experiment.variance_governor_relative.run --stage status
~/.venv/bin/python -m mnist_experiment.variance_governor_relative.run --stage stop
~/.venv/bin/python -m mnist_experiment.variance_governor_relative.run --stage report
```

Detach with the tmux prefix then `d`, or disconnect SSH. After a reboot or a
clean stop, use the same detached command with `--resume --clear-stop` before
the log redirection, only when no writer owns the root and identity.json
exists. The initial launch must not use `--clear-stop`.
After requesting stop, wait for the process to exit and `timing_lease.json`
to show `running: false` before repurposing the GPU. Keep `--replicas` unchanged
on resume. Do not run a second report writer while the campaign is publishing.
The notebook updates from committed artifacts; in VS Code, `File: Revert File`
refreshes a stale buffer. Status/stop/report do not require CUDA.

## Completed: Fix 1 (2026-12-18)

Nothing remains to execute. All twenty fresh paths in four paired blocks,
final inference and full checks completed. PID 21262 exited and CUDA is idle.
Do not resume or add replicas without a new request. Reporting-only rebuilds
remain allowed; scientific sources and completed units stay frozen.

- Report: `plan20_results.ipynb`, Fix1 section after the original conclusion.
- Root: `cache/mnist_experiment/plan20/fix1_stm_spectral_v4`.
- Log: `cache/mnist_experiment/plan20/fix1_stm_spectral_v4.log`.
- Charge: approximately 6.0 of the new ten-hour allowance, including all
  repair versions, smoke checks, audits, tests and reporting.
- 159 focused tests pass. Recovery and CPU/CUDA smokes passed. Independent
  final checksum validation passed all 70 completed units; source hashes
  match the frozen production manifest. All 25 original cells are preserved.
- Selected: cS=10 alternative, ceiling .0062888703306721834, safety=2,
  cadence=1, exact Gaussian covariance. Selection/allocation preceded fresh data.
- G/F novel budget-risk gain .007288 [.000995, .013581], favorable 4/4;
  G-ridge/F-ridge .006950 [.000734, .013166], favorable 4/4. Nominal paired
  Student intervals, exploratory multi-contrast evidence. Old mean RMS gaps
  are tiny and within the working tolerance, not proof of equivalence.
- Incremental sample matches: G 92.98 versus F 100, G-ridge 95.03 versus
  F-ridge 100. Withhold inverse intervals: 5/2000 and 7/2000 unsupported
  bootstrap draws. Equal-budget compute ratios 1.132 and 1.134.
- Against R, F/G use 53.16/50.66 grids; S point estimates .677/.660.
  Those common-reference inverse intervals are supported, but their
  difference is not an established governance efficiency advantage.
- Critical qualification: G/G-ridge freeze STM on 99.29%/98.90% of fits;
  partial spaces occur on .075%, infeasibility on 99.93% for both. The
  fallback is not ceiling compliance. No static-freeze control was run.

The final notebook was rebuilt with the latest reporter and visually checked.
Mean fit-index dimensions are labeled as means, not actual individual choices.
For a future report-only rebuild, the existing --stage report branch works,
but it omits run-root context for artifact links. Calling report.publish with
the snapshot, notebook and a store-like object exposing root retains links.
Do not edit frozen learning files just to change this presentation plumbing.

### Historical Implementation Notes (Superseded)

The following notes retain the pre-completion implementation history. Their
running/resume instructions are historical, not outstanding work.

User authorized the STM eigenspace/ridge repair at the foot of `plan20.md`.
Implementation is in `variance_governor_stm/`, with an independent ten-hour
family ledger (`fix1_preparation_compute.json` and roots with allocation family
`plan20-fix1`). Original study artifacts below remain completed and read-only.
Do not confuse the original close-out with Fix 1 completion.

Current stage: v4 completed all six ridge parents, ten common-ceiling prefix
screens and four full governed development paths. Fresh assessment is running in tmux
`plan20-fix1` (PID 21262 at launch). All six unchanged parent paths were imported
from v3; exact saved-state calibration and the three conditional audits completed.
Default root now points to v4. CUDA requires
running the Python entry point outside the filesystem
sandbox; readiness passed on RTX 4070. Current focused unit suite: 155 passed. CPU
interruption patterns all passed; both CPU/CUDA campaigns and prefix continuation
passed. Saved-state CUDA all-open/parent accepted-parameter parity is exact.
Current writer root: `cache/mnist_experiment/plan20/fix1_stm_spectral_v4`.
Log: `cache/mnist_experiment/plan20/fix1_stm_spectral_v4.log`.
Entrypoint: `python -m mnist_experiment.variance_governor_stm.run`.
Supports `--resume`, `--clear-stop`, `--stage status|stop|report|pilot|calibrate|all`.
After a pause, verify no active writer, then resume in the venv with
`python -u -m mnist_experiment.variance_governor_stm.run --resume --clear-stop`.
No scientific edits against this running root: source hashes are frozen.
All five conditions target four fresh paired blocks, subject to the timing
allocation sealed before fresh outcomes. The new seed is 2026121821.

The first parent completed under v1. Before any governed outcomes, saved
forecasts showed little joint variance change across STM dimensions. Calibration
now measures actual partial/moderate fractions and uses the single allowed extra
ceiling to maximize genuine moderate restrictions. Version 2 exposed an imported
incomplete-unit metadata collision; v3 keeps that metadata exact and stores its
lineage at the root. Verified completed initialization/F assets and the accepted
partial F-ridge checkpoint were imported from v1. The learner/forecast are
unchanged. Preserve v1/v2; all versions share the ten-hour Fix 1 family ledger.
On subsequent v4 resumes omit `--reuse-root`; provenance is already recorded.

Additional authorized numerical option: exact Gaussian covariance. A read-only
probe (`fix1_exact_covariance_probe.json`, script `variance_governor_stm_probe.py`)
found MC32 variability of 3-4%, versus only .008-.7% changes in total V between
STM frozen/full. `forecast_exact` appends an exact Cov(g) factor contraction;
the original MC function and parent learner are unchanged. The G dispatch and
complete-fit audits use the exact method in v4. Calibration regenerates exact
forecasts from existing saved parent snapshots, with explicit sparse/missing
strata. Reuse validates unchanged parent source text apart from governed-only
forecast dispatch and default-root changes. No parent training is repeated.
Exact unit tests, the tiny CUDA full pipeline and exact all-open CUDA parity
passed. All four original CPU interruption patterns and the new governed exact
arrival-resume comparison passed. Original and exact numerical test paths remain
distinct. Stronger STM ridge cS=10 was selected as the nondefault alternative;
it was slightly worse than incumbent cS=1 on both development replicas. The
notebook warns about that rather than calling the alternative an improvement.
v3 finished all six parents, then its cached old numerical module could not
import the new audit function. No governed production outcomes occurred there.
The source snapshot and all completed parents remain preserved; v4 uses a fresh
process and the import checks described above. No further source edits against
the running scientific root; report-only changes are permitted.

Frozen selection: v=.0062888703306721834, safety=2, c_alt=10, cadence=1,
exact Gaussian covariance. The one complete finalist (both ridge levels, both
development replicas) met the provisional retention tolerance. At 2.71 charged
hours, the runner sealed four fresh five-condition replicas (20 paths) before
opening fresh outcomes. The conservative remaining allocation forecast is
17,226 seconds (4.785 hours). Read status.json for current completed counts.

The reporting subagent finished and was closed. Main reviewed and published
the compact development figure: equal-horizon paired gains, ridge survey,
occupancy and cost per total incoming grid. Prefixes cannot double-count full
paths in occupancy or cost. Scientific files remain frozen. Prior monitor
cells 144 and 161 have exited/been terminated; the experiment continues in tmux.
Two additional reporting-only tests now pass (157 focused tests in total).
The reporter distinguishes completed versus partial fresh evidence and puts
path-weighted frozen/infeasible fractions in the final conclusion. The running
process caches the earlier reporter; rebuild externally at close-out to include
these latest presentation changes. Supply the run root to publish for artifact
links, as the current --stage report branch does not pass it through.

## Original Study Close-Out

Completed 2026-12-18. Nothing remains to execute. The learning campaign and
supplementary audits are sealed; tmux `plan20` has exited and no GPU worker
remains. Preserve all versions. See the final execution record in `plan20.md`.

- Contract: `plan20.md`; ten cumulative active compute hours, rank64+diagonal
  archive, historical blurred grids, 108 head STM coordinates.
- Implementation: `variance_governor/`; historical scientific modules unchanged.
- Real CUDA parent/all-open parity is exact; empty mask preserves parameters.
- 126 Plan 20 unit tests pass, plus 30 earlier inherited capacity tests. All four CPU
  interruption patterns passed; the eviction pattern was rechecked after the
  timing repair. The final CUDA smoke completed all 13 paths and full audit.
- Report: `plan20_results.ipynb`, completed, concise, and artifact-only.
- Default production root: `cache/mnist_experiment/plan20/variance_governor_v2`.
- Log: `cache/mnist_experiment/plan20/variance_governor_v2.log`.
- Status: `cache/mnist_experiment/plan20/variance_governor_v2/status.json`.
- Production scientific sources are frozen. Renderer changes do not alter the
  learning source identity; material scientific changes need a new run root.

Acceptance preserved earlier incomplete/failed smoke versions. The failures
exposed parent timing correction after a shallow checkpoint copy, and incorrect
evaluation-clock adjustment on nominal-only arrivals. Accounting now happens
before the copy, with tests of live/saved/resumed counters. Dense diagnostics
describe the accepted contracted state. Calibration forecasts occur once at
the six specified novel-count events. No production results predate the fixes.

The full-size diagonal audit overpredicted variance by 15--40x. The bounded
correlated probe passed 18 analytical tests and all predeclared GPU criteria:
forecast/actual ratios .9875, .9646, 1.0125 and total forecast times
.415, .113, .077 seconds. Its immutable decision is at
`cache/mnist_experiment/plan20/correlated_probe_v1/units/decision/result.json`.
Version 2 uses the same coordinate ranking and real optimizer, with correlated
H0 responses. Preserve the version-1 A/B paths and incomplete D path; no version-1
fresh paths exist. Its report is `plan20_diagonal_pilot_results.ipynb`.

Version 2 may import verified nominal assets and the unchanged A parent using
`--reuse-root cache/mnist_experiment/plan20/variance_governor_v1` on first launch.
B is recomputed to obtain the corrected variance scale. The importer rebinds
checkpoint envelopes and parent seals, preserves source checksums, and counts
neither source observations nor compute twice. Subsequent resumes omit reuse.
The correlated full CUDA smoke completed thirteen paths and its final checksum
audit; the correlated eviction/resume comparison passed. Three dedicated tests
cover artifact reuse and parent-seal rebinding. The old A parent is imported;
the recomputed B parent exactly reproduces its original predictive trajectory
under the corrected forecasting backend.

Final scope: 14 development paths and 20 fresh paths in four paired
A/B/C/D/Dense blocks. Both C and D selected ceiling .09446107576445228,
safety factor 2, with development retention matching. Allocation was frozen
before fresh outcomes. The main audit verified 56 completed units; the
supplementary audit verified five more. No failed fits or forecast-budget
violations. Family charge: 7.304 hours of the ten-hour cap; about 6.1 GiB.

Primary B/D mean novel budget-risk gain: -.001328, nominal paired 95% CI
[-.004174, .001518], favorable in 1/4 replicas. Equal-budget online cost is
1.069x B. The endpoint inverse has 651/2,000 unsupported bootstrap draws, so
no qualified governor saving is claimed. A/C and the dense control also have
paired risk intervals spanning zero. This is not a reason to add the governor
to STM FD in this task. Tighter development budgets impaired learning.

The existing STM policy still has a strong exploratory endpoint match against
Replay/EWC: 38.43 versus the fixed 100-grid reference budget. The reference's
own crossing is 95.48; governor C's is 94.84. Keep budget-relative f/q/S and
reference self-crossing qualifications together; don't turn a tiny crossing
difference into a minimum-samples claim. B/A is a full-policy comparison,
including a different ridge, not FD-only causation.

Supplementary results are in
`cache/mnist_experiment/plan20/supplementary_diagnostics_v1`, generated by the
standalone `variance_governor_diagnostics.py` in 26.7 GPU wall seconds. They
add vector mean-response gaps, Monte Carlo mean-error floors, full/projected
accepted gradients and LTM/STM movements at the four saved development audit
states. Per-update full residuals and complete age-stratified cohort histories
remain unavailable; true estimator bias is unidentified. The compact summaries
are merged into the derived report snapshot and shown in a collapsed panel.

The final reporter corrects Dense contraction and inclusive compression
accounting, preserves artifact links on report-only rebuilds, exposes completed
path/block counts and replica dispersion, and distinguishes supported point
inverses from qualified budget savings. Scientific training source identity
remained unchanged through reporting-only edits and the clean resume.

No resume is needed. To regenerate the completed notebook without compute:

```bash
~/.venv/bin/python -m mnist_experiment.variance_governor.run --stage report
```

VS Code `File: Revert File` refreshes a stale notebook buffer. The root's
`closeout_summary.json` records final accounting/validation; `report_snapshot.json`
is derived presentation data. Do not alter sealed units, append fresh replicas,
or resume Plan 19 without a new user request.
