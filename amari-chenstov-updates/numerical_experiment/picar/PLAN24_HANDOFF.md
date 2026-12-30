# Plan 24: Operating Notes

See [Plan 24](plan24.md) for the full scientific protocol. The initial
runner implements the simulator-only **nominal development foundation**:
teacher feasibility, sealed demonstration shards, a four-frame camera
student, and a closed-loop evaluation on distinct nominal layout seeds.
This is not a qualified foundation. Room-family diversity, action timing
parity, stress panels and the personalization campaign still need work.
No phase may declare a simulation-to-hardware or statistical efficiency
result from these artifacts.

## Initial Run

The CUDA smoke matched interrupted and uninterrupted artifacts exactly:
same fitted weights, evaluated outcomes and immutable shard; no duplicate
event IDs. The status and notebook recovery tests and teacher physics
tests also passed (41 targeted tests in all). The first failed CUDA smoke
exposed nondeterministic adaptive-pooling backward. The versioned runner
uses fixed spatial pooling and still requires deterministic algorithms.

The detached session **picar-plan24** owns **foundation-v1**. The nominal
privileged teacher pilot cleared 32/32 clean completions (eight per choice)
and automatically proceeded to collection. The camera student is not
qualified by those results. The job will evaluate the fitted student on
admitted shifted-family layouts and publish a clear hold before any
personalization. Review errors by convention and the assessment rejection
counts. If promising, qualify real-time latency and richer room families;
if short, compare into-turn timing, gate clearance, and stop/dwell errors
before increasing demonstration counts.

```bash
tail -f cache/numerical_experiment/picar/plan24/foundation-v1.log
```

## Phase 1C Repair

The sealed `foundation-v1` trajectory is the warm start and historical
record. It scored 154/240 on its held-out nominal development starts.
The current **picar-plan24-repair** session runs
`cache/numerical_experiment/picar/plan24/foundation-repair-v4`.
An initial short admission attempt (`foundation-repair-v1`) was stopped
before student evaluation to fix a command delayed past episode completion.
The v2 run then hit its collection-shard limit before fitting: it collected
210 of 250 required targeted near-stop labels, while all other cells met
their quotas. V3 imports the original 141 collection shards and 32 baseline
assessment units plus the layout manifest under identical seals. It collects
only currently underfilled source/convention cells, with new layout seeds,
and counts v2's elapsed time against the 18-hour ceiling. Budget counts,
teacher triggers, layout law and scoring are unchanged. The v2 files stay
intact.

V3 paused while collecting for 4,000 labels. V4 imports the same 398
collection shards, 160 evaluation units, four completed fits and layout
manifest, all under identical seals, and carries forward the time charge.
The authorized `--complete-budget` option removes the plateau stop:
continue through 16,000 per source unless the development gate sends a fit
to fresh qualification earlier. No other metrics or settings change.

```bash
tail -f cache/numerical_experiment/picar/plan24/foundation-repair-v4.log
python -m numerical_experiment.picar_benchmark.repair status
python -m numerical_experiment.picar_benchmark.repair stop
```

Use the same venv and
`repair run --resume --complete-budget --reuse cache/numerical_experiment/picar/plan24/foundation-repair-v3`
(with `--clear-stop` only for an intentional resume after stop). If the
notebook publisher detects competing edits, find the live sibling in the
run's `notebook-location.json`. Contract hashes pin repair code and the
parent receipt; each curve point evaluates exactly matched counts of new
teacher labels by convention. The student-generated prefix provides context,
not labels. The 128 x 96 view and one-second control cadence are unchanged.
Phase 1C's compute ceiling is 18 active hours. The live notebook displays
the four curves, representative replays and the current gate. Nominal and
delayed instructed qualification do not substitute for generic driving
and incumbent initialization. No owner sign-off is required to continue
when all applicable gates pass.

### Longer Fit Follow-Up And Notebook

V4 completed both data curves and held below the gate. The detached
session **picar-plan24-long-fit** runs `foundation-long-fit-v1` against
the immutable v4 label shards. It verifies the archived fits at 1,200
updates, then scores 2,400, 4,800, and 9,600. No new training data.
Use the project's venv and `long_fit run --resume` with the same paths
on interruption, and add `--clear-stop` only to resume an intentional pause.
The `long_fit stop` command marks a deliberate pause.

```bash
python -m numerical_experiment.picar_benchmark.long_fit status
tail -f cache/numerical_experiment/picar/plan24/foundation-long-fit-v1.log
```

The canonical report is now [plan24_results.ipynb](plan24_results.ipynb).
Rebuild it with `long_fit report`. The older publisher copies stay
untouched. The publisher now retains unchanged sections if the current
replay hasn't reached their evidence yet, and genuine conflicts still
receive a single fallback suffix.

The **picar-plan24-extend** session continues only the targeted arm in
`foundation-targeted-long-fit-v1`. Use `long_fit status --extend-targeted`
or the log `cache/numerical_experiment/picar/plan24/foundation-targeted-long-fit-v1.log`.
To resume, retain `--extend-targeted` on `long_fit run --resume`; for
status, report and stop, also use that flag to select the correct run.
The prior longer-fit directory remains unchanged.

The three right-passage arrival-without-crossing cases at 9,600 updates
reproduced in a read-only CPU replay. During the barrier-slab crossing,
the nominal scoring rectangle overlapped the right gate boundary by
1.062, 0.341 and 1.313 cm (layout seeds 5877698566815797436,
5929622138589062999 and 6719108774948602037). Minimum actual PyBullet
vehicle-to-obstacle/wall distances stayed positive: 1.476, 2.185 and
1.230 cm, respectively. These are tight routes rejected by the
conservative footprint, not physical contacts or missing arrival. Keep
the current qualification rule fixed for this extension.

### Command Timing Audit

The 19,200-update targeted fit passed development and the fresh nominal
panel, but held on the delayed panel. A read-only comparison used the same
frozen fit and the same 100 qualification layouts. With a 100 ms delay,
hold-last kept the preceding command active until the next delivery; the
original neutral-gap arm let it expire at the capture boundary.

| Clean successes | Near | Far | Left | Right | Overall |
|---|---:|---:|---:|---:|---:|
| Nominal | 48/50 | 48/50 | 46/50 | 43/50 | 185/200 |
| Neutral gap | 50/50 | 50/50 | 39/50 | 36/50 | 175/200 |
| Hold last | 44/50 | 44/50 | 47/50 | 42/50 | 177/200 |

The older controller stopped the drive motors after each timed pulse. The
[current PiCar service](../../demo/picar/service.py) defaults to a maximum
500 ms command duration and disarms at expiry; new motion requires explicit
rearming. A fixed 100 ms neutral gap with automatic delivery after every
one-second decision is not a faithful physical schedule. Neither delayed
arm passed the 90% overall requirement. Hold-last restored passage success
but degraded stopping. Do not relax geometry, scoring, or safety limits.
For a future repair, specify the intended command refresh cadence, actual
timing measurements, and expiry/recovery behavior before training over
timing variation and reserving fresh qualification layouts.

Artifacts: `cache/numerical_experiment/picar/plan24/foundation-timing-audit-v1`.
Run or resume the simulator-only diagnostic with
`python -m numerical_experiment.picar_benchmark.timing_audit --resume`.

### Overnight Timing Repair

The detached **picar-plan24-timing** session owns
`foundation-timing-repair-v1`. It verifies the pinned 19,200-update model,
screens the baseline first, then runs the matched head-only/full-student
recipes with 2k, 4k, 8k and 16k timing-aware labels as needed. A weak
development rung does not stop data collection. A nominee advances
directly to fresh qualification; at most two independent banks may
be used. No watch or manual launch is required between these steps.

The simulation models bounded refresh and latched expiry; the PiCar
service and old results are untouched. The fake-driver parity test and
CUDA smoke passed. This is at most eight new active hours including
qualification, still within the cumulative 18-hour Phase 1C limit.
If the gate passes, the runner seals the instructed foundation for
ordinary-cue and incumbent readiness work; it does not declare Phase 2
already tested or transfer to hardware.

```bash
python -m numerical_experiment.picar_benchmark.timing_campaign status
tail -f cache/numerical_experiment/picar/plan24/foundation-timing-repair-v1.log
```

Use `timing_campaign stop` for an explicit pause and
`timing_campaign run --resume --clear-stop` after that pause
(`--resume` alone after a crash). Follow **Timing-Aware Driving**
in [plan24_results.ipynb](plan24_results.ipynb).

### Common-Cue Gate And Bounded Teaching Pilot

The fresh common-cue bank passed: 92/100 clean completions at nominal
timing and 93/100 with jitter, with zero task-selection errors or expired
leases. The timing-qualified student stays frozen. The detached session
`picar-plan24-teach` initializes the incumbent, checks its restored state
and repeats the cue gate, then runs the bounded Phase 2 teaching pilot
only if those checks pass. It does not dispatch Phase 3.

```bash
python -m numerical_experiment.picar_benchmark.teaching_pilot status
python -m numerical_experiment.picar_benchmark.teaching_pilot stop
tail -f cache/numerical_experiment/picar/plan24/foundation-teaching-pilot-v1.log
```

After the worker exits, resume with `teaching_pilot run --resume`, adding
`--clear-stop` only after a deliberate stop. Use the same environment and
the existing run root. The original run stopped at the critic gate; do not
resume that known-failing recipe. Follow **Foundation Readiness: Common Cue**
in [plan24_results.ipynb](plan24_results.ipynb).

### Fresh Critic Confirmation

`foundation-incumbent-confirmation-v1` reads the original 2,400 training
transitions and holds out a fresh, balanced 64-episode panel. Only the
critic initialization target changes, using the executed zero residual
instead of sampled residuals. The Fisher and policy-restore checks are
unchanged, and the runner exits after readiness without starting Phase 2.

```bash
python -m numerical_experiment.picar_benchmark.incumbent_confirmation status
python -m numerical_experiment.picar_benchmark.incumbent_confirmation stop
tail -f cache/numerical_experiment/picar/plan24/foundation-incumbent-confirmation-v1.log
```

After exit, use `incumbent_confirmation run --resume` for an interrupted run
or `run --resume --clear-stop` after an intentional pause. The latest notebook
section is **Phase 1D: Fresh Incumbent Confirmation**.

### Bounded Phase 2 Teaching Pilot

`foundation-teaching-pilot-v2` uses the sealed confirmation and the same
frozen visual policy, without collecting a new initialization dataset or
refitting its critic or Fisher. This is the eight-owner, 504-episode pilot
from Plan 24. The active session is `picar-plan24-phase2`; budget about
10-15 wall-clock minutes at the measured simulator pace. No Phase 3 job
is dispatched, even if all pilot targets pass.

```bash
python -m numerical_experiment.picar_benchmark.phase2_pilot status
python -m numerical_experiment.picar_benchmark.phase2_pilot stop
tail -f cache/numerical_experiment/picar/plan24/foundation-teaching-pilot-v2.log
```

Completed owner blocks are immutable. If interrupted, use
`phase2_pilot run --resume` after the worker has exited. Add `--clear-stop`
only after a deliberate stop. An interrupted owner block restarts from
its original settings and seeds; no completed block is rerun.

### Phase 3 Screen

`picar-plan24-phase3` owns `phase3-screen-v2`. The detached worker verifies
the Phase 1D and Phase 2 receipts, reads the sealed `phase3-screen-v1`
exploratory prior, and collects separate noise-free stopping samples for
E's calibration. It runs a smoke block before the measured five-arm profile.
The simulator prior, smoke and profile are capped at three additional active
hours. The measured profile can release tuning and six fresh matched blocks
only if their full forecast fits within 24 additional active hours and the
Phase 3A notebook gate passes. A hold is not a crash; check its stated cause
before resuming. No Phase 4 work is dispatched.

```bash
python -m numerical_experiment.picar_benchmark.phase3_screen status
python -m numerical_experiment.picar_benchmark.phase3_screen stop
tail -f cache/numerical_experiment/picar/plan24/phase3-screen-v2.log
```

After an interruption, use `phase3_screen run --resume` after the previous
worker exits. Add `--clear-stop` only after intentionally pausing the worker.
Published chunks and their optimizer/replay snapshots are immutable. Follow
**Phase 3: Established Methods** in [plan24_results.ipynb](plan24_results.ipynb).
An admission operation can temporarily show the timing helper's `1C` phase
label; `run_id` and the operation identify it as Phase 3 work.

The full profile is held on A's command-delivery KPI. The separate
`picar-plan24-a-timing` session runs `phase3-a-after-issue-v1`, an
incumbent-only diagnostic feeding fit time into the unchanged lease
schedule after issuance. It cannot restart the full profile or screen.
Use `python -m numerical_experiment.picar_benchmark.phase3_after_issue
status` (or `stop`, `report`, or `run --resume`). Add `--clear-stop` after
an intentional stop. See **Phase 3A: Issue The Command Before Fitting**
in the live notebook.

The A-only timing diagnostic passed. `picar-plan24-phase3` now runs the
five-method reprofile in `phase3-screen-v3` with the timing change on A
only. Use `python -m numerical_experiment.picar_benchmark.phase3_reprofile
status` (or `stop`, `report`, or `run --resume`). The log is
`cache/numerical_experiment/picar/plan24/phase3-screen-v3.log`. All earlier
active time counts against the same profiling and screening caps. The
worker may continue into Phase 3 tuning and the six-block screen only
after the fresh profile passes. It cannot dispatch Phase 4.

The fresh reprofile stopped on E's docking check, not timing. The separate
`picar-plan24-e-dock` session runs `phase3-e-dock-repair-v2` without
refitting or modifying A-D. Use
`python -m numerical_experiment.picar_benchmark.phase3_dock_repair status`
(or `stop`, `report`, or `run --resume`). Its log is
`cache/numerical_experiment/picar/plan24/phase3-e-dock-repair-v2.log`.
Continue after an intentional pause with `--resume --clear-stop`. This
diagnostic has a 30-minute limit and cannot dispatch the Phase 3 screen.

The E-only diagnostic passed. The current `picar-plan24-phase3` session
owns `phase3-screen-v4` and uses the `phase3_e_recheck` module. It reruns E
with A-D's matched receipts unchanged, checks the opposing preference,
then tunes A first. Neither a failed E check nor an A tuning result without
retained lift can dispatch the main screen. Use
`python -m numerical_experiment.picar_benchmark.phase3_e_recheck status`
(also `stop`, `report`, or `run --resume [--clear-stop]`). The log is
`cache/numerical_experiment/picar/plan24/phase3-screen-v4.log`. Phase 4 is
never dispatched from this runner.

### A Learning Audit After The E Gate

`phase3-screen-v4` passed E's matched and opposing checks, then held on
`phase3-a-informativeness`. Both A cadences had zero owner-specific success.
The six-block screen did not start. This was a deliberate KPI hold.

The artifact-only audit found more than weak personalization: both A
histories started with 22/24 generic arrivals and fell to 0/24 after teaching,
before docking interference. Valid corrections, replay/retirement counts,
and FD/EWC activity were present. Timing passed.

**Verified action-label defect.** `Incumbent.act` discards its sampled
seven-dimensional residual after mapping it to motor controls. The rollout
reconstructs a canonical residual from those controls and trains on that
different variable. Equivalent residuals can have different critic values;
the actor likelihood, critic training labels and raw-Gaussian bootstrap
queries therefore do not share a coherent action representation. Preserve
the exact sampled residual through a matching execution receipt. Construct
supervisor residuals explicitly before mapping and execution; never retain
the rejected policy residual for a takeover.

**Separate target concern.** Initialization deliberately used zero-residual
TD, then restored the original sampled backup. On the same 831 saved fresh
validation transitions, the initialized critic's squared Bellman residual
was 0.00013456 under zero-residual TD versus 0.00787-0.00901 under sampled
TD across diagnostic seeds 42-44. This supports an extrapolation concern;
it does not prove the sole cause of online collapse. A candidate comparison
is provenance-repaired A versus the same repair with a deterministic
actor-mean backup. That backup must follow the learned mean, not remain
zero online. It changes the inherited TD convention and needs its own
versioned condition. Keep NLL/Fisher/FD variances fixed for that contrast.

First-chunk teacher actions received almost the same mean AWAC weights as
autonomous actions (about 1.04 versus 1.02-1.03). Reward/temperature
calibration is a further hypothesis, not a demonstrated coding defect.
No training, new rollouts, scientific code changes or screen dispatch were
performed during this audit. Audit the provenance repair first, then use
a bounded A-only development comparison before considering the full screen.

### Authorized A Repair And Conditional Screen

The user accepted the provenance repair and the sampled/actor-mean TD
comparison, with automatic continuation through the Phase 3 screen if
the existing admission and resource gates pass. The new run root is
`phase3-a-repair-v2`; entry point is `phase3_a_repair`. Both A variants
update every four intervals; their variant IDs now distinguish backups,
not cadences. The runner first executes an isolated small acceptance,
then two 2,700-interval histories and, if admitted, the remaining tuning
and six paired blocks. Earlier active time carries forward; Phase 4 is
not dispatched. The notebook receives a dedicated concise repair section.

```bash
python -m numerical_experiment.picar_benchmark.phase3_a_repair status
python -m numerical_experiment.picar_benchmark.phase3_a_repair stop
tail -f cache/numerical_experiment/picar/plan24/phase3-a-repair-v2.log
```

Resume using the project venv and `phase3_a_repair run --resume`; add
`--clear-stop` only after an intentional pause. Launch in the detached
`picar-plan24-phase3` session. The actual running/held/completed state is
in the run's `status.json`, not implied by this handoff paragraph.

The first acceptance (`phase3-a-repair-v1`) held on a 0.31-second first-use
CUDA delay; residual provenance and both numerical paths worked. The
current attempt is `phase3-a-repair-v2`, using the same entry point and
an explicit pre-arm inference warmup on synthetic inputs. It counts no
experience and performs no updates. Use the v2 log filename for this
attempt; earlier active time is carried forward. Timing gates are unchanged.

## Commands

From the checkout, using the project's Python environment:

```bash
python -m numerical_experiment.picar_benchmark smoke --device cpu
python -m numerical_experiment.picar_benchmark smoke --device cuda
python -m numerical_experiment.picar_benchmark status
python -m numerical_experiment.picar_benchmark stop
python -m numerical_experiment.picar_benchmark report
```

The current live notebook is [plan24_results.ipynb](plan24_results.ipynb).
The earlier `PiCar-RL-Live.ipynb` is not the current report.
If VS Code keeps an old copy open, check for unsaved edits before using
**File: Revert File**. The underlying status and event files remain usable
even when the notebook does not refresh.

### Detached Launch And Resume

```bash
tmux new-session -d -s picar-plan24 'python -u -m numerical_experiment.picar_benchmark run'
tmux attach-session -t picar-plan24
```

Use the same Python executable/venv when resuming. To continue after an
intentional stop, launch `run --resume --clear-stop`. After a crash, use
`run --resume`. Only clear a stop when authorized. Do not start a second
worker against the same local root. The default root is
`cache/numerical_experiment/picar/plan24/foundation-v1`. Use `--root` and
`--notebook` together for separate acceptance runs. The runner will not
resume on changed training code, hardware configuration or recipe.

Published unit directories are immutable. A partially collected shard is
rerun from its original seeds; it has not yet been published as experience.
Fit checkpoints record the optimizer and last complete update; minibatch
draws derive from that update rather than a mutable sampler. A hard outage
can miss the time between the last heartbeat and termination. Deliberate
stops persist the final active time. See state, warnings and event IDs
before interpreting partial panels.

### A Correction / Retention Repair (2026-12-29)

The user authorized a small separate A-only development repair and asked
that its hypotheses be preserved outside conversational memory. The
permanent register is **A Correction And Retention Repair** in `plan24.md`:
weak advantage discrimination, dilution of corrections, destruction of
generic competence, and the seven-dimensional residual action chart.
The active six-block panel retains its original configuration and results.
Its one-extra-success admission rule is explicitly acknowledged as too weak.

New entry point: `numerical_experiment.picar_benchmark.a_teaching_repair`.
Default root: `cache/numerical_experiment/picar/plan24/a-teaching-repair-v1`.
Detached session: `picar-plan24-a-teaching`. It queues behind
`picar-plan24-phase3` and does not allocate CUDA or train until that panel
seals all six blocks and releases its writer lock. A pause, STOP file,
crash, or earlier hold does not release the repair for learning. Queue
waiting does not spend the three-hour active allowance. Both runs together
remain within the existing 24-hour Phase 3 allowance.

```bash
~/.venv/bin/python -m numerical_experiment.picar_benchmark.a_teaching_repair status
~/.venv/bin/python -m numerical_experiment.picar_benchmark.a_teaching_repair stop
~/.venv/bin/python -u -m numerical_experiment.picar_benchmark.a_teaching_repair run --resume --wait-for-panel
```

After an explicitly authorized resume from a deliberate stop, add
`--clear-stop`. The repair cannot clear the original panel's STOP file.
If the node was interrupted, resume the original panel first, then queue
this repair again. Inspect `queue.json` while waiting and `status.json`
once active. Log: `cache/numerical_experiment/picar/plan24/a-teaching-repair-v1.log`.

The four conditions are A0 (beta=0, pi=.025), A-C (4,.025), A-R (0,.005),
and A-CR (4,.005). Beta adds precision only for actual executed corrections;
the same corrected conditional likelihood is used by NLL, FD and Fisher.
Pi changes EWC strength, archive mixing and inherited ridge scaling jointly.
No new teacher queries or private reward channel are added. Saved-data
diagnostics use only sealed tune-00 histories; no screen outcome selects
repair hyperparameters. The nominee and A0 then run on two fresh opposing
development owner/layout blocks. Negative diagnostic findings warn and
continue; corrupt artifacts or violated action contracts still stop.

Publication appends a concise A repair section at the bottom of
`plan24_results.ipynb` after the original panel's writer has exited. It
preserves other cells, detects manual edits, and publishes partial sealed
histories as they arrive. Final practical qualification requires 80% generic,
60% retained preference success and 70% docking on both blocks, plus 20
percentage points of lift on the nondefault block and operational checks.
This is development evidence, not a significance claim. No Phase 4 launch
or replacement of the original panel is authorized by this repair.

Implementation files use the `a_teaching_` prefix so they do not change
the original panel's frozen `phase3_*.py` fingerprint. Do not edit those
shared scientific files while either run is active. Unit tests cover
normalized correction likelihood, matching Fisher/FD scaling, exact beta=0
update/RNG equivalence, replay provenance, immutable resume, queue/stop
handling, practical qualification, and notebook preservation.

Launch verified at 2026-12-29 23:51 UTC: the repair was queued as PID 11692
in its separate session, while the original panel PID 8243 continued
screen block 2. Recheck live files rather than assuming these PIDs persist.
All 68 focused new tests passed. A read-only compatibility audit verified
2,085 unique development transitions, 398 corrections, 128 episodes and
both saved head schemas. All 29 files in the panel's scientific fingerprint
remained unchanged. No new repair training had begun at this handoff.

### Latest State: Clean Owner Pause (2026-12-30 00:01 UTC)

The user requested the node for other work. Both workers were stopped
through their CLI stop commands, with no forced termination. Both STOP
files remain in place. The panel reports `paused`; the A repair queue
reports `paused` and has spent zero active repair compute. Both process
IDs (8243 and 11692) have exited, both `tmux` sessions have ended, and
`nvidia-smi --query-compute-apps` showed no remaining compute processes.
Do not restart either worker until the user asks to resume.

Verified durable panel progress:

- Screen block `00`: all five method histories complete and checksummed.
- Screen block `01`: A and D histories complete and checksummed; E was
  teaching when stopped; B and C remain after E in that block.
- E's last sealed teaching checkpoint is
  `p3-screen-01-E-v1-teach-1200/state.pt`, whose summary has `stop=1440`.
  The final heartbeat reached 1,589/2,100 intervals, but that unfinished
  chunk was not sealed. Resume reloads the 1,440-interval checkpoint and
  repeats only the unpublished chunk from its original seeds. Do not treat
  heartbeat progress as additional published experience.
- Blocks `02` through `05` remain. Panel cumulative active ledger:
  9.048063 hours; existing cumulative stage limit: 26.598050 hours.
- All 29 panel scientific-source hashes still match its frozen contract.
  Checksums passed for the seven completed screening histories and E's
  six sealed teaching chunks. Free SSD space was about 356.3 GiB.

On an authorized resume, launch the original panel first from the checkout:

```bash
tmux new-session -d -s picar-plan24-phase3 -c "$PWD" 'env PLAN24_LOG=../phase3-a-repair-v2.log /home/evan/.venv/bin/python -u -m numerical_experiment.picar_benchmark.phase3_a_repair run --resume --clear-stop >> cache/numerical_experiment/picar/plan24/phase3-a-repair-v2.log 2>&1'
```

After its fresh heartbeat confirms `running`, requeue the A-only repair:

```bash
tmux new-session -d -s picar-plan24-a-teaching -c "$PWD" 'env OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PLAN24_LOG=../a-teaching-repair-v1.log /home/evan/.venv/bin/python -u -m numerical_experiment.picar_benchmark.a_teaching_repair run --resume --clear-stop --wait-for-panel >> cache/numerical_experiment/picar/plan24/a-teaching-repair-v1.log 2>&1'
```

The queue waits for the six-block screen to seal and its writer to exit.
An intentional scientific `held` after **all six** blocks is an acceptable
predecessor; a hold before completion, crash, pause or STOP file is not.
The queue itself never clears the original panel's STOP file. No repair
training or diagnostics unit has yet been produced. The implemented repair
and its 68 passing focused tests are ready for that automatic continuation.

### Latest State: Authorized Resume (2026-12-29 19:29 PST)

The user requested resumption. Both deliberate STOP files were cleared
through their respective `run --resume --clear-stop` entry points. The
panel is again in `picar-plan24-phase3` (observed PID 4339); the separate
`picar-plan24-a-teaching` queue is waiting (observed PID 4438). Recheck
live status rather than relying on these process IDs after a restart.

At verification the panel had advanced to 1,899/2,100 teaching intervals
for E in screen block `01`, after loading the sealed 1,440 checkpoint.
CUDA was allocated only by the panel. The repair queue reported zero
active compute and no CUDA allocation. All 29 panel scientific-file
hashes and the last E checkpoint checksum passed. No code, configuration,
or admission targets changed during this resume. The earlier paused
message in the repair log is historical; `queue.json` is current.

Continue the authorized panel and automatic A repair sequence. Keep the
three-hour A repair cap, combined Phase 3 allowance, immutable artifacts,
and Phase 4 hold described above. The live notebook remains
`plan24_results.ipynb`; repair reporting begins after panel completion.

### Latest State: Panel And A Repair Finished (2026-12-30 PST)

Both detached workers have exited and the GPU is free. The six-block
panel sealed `phase3-screen`; its `held` status means no viable reference
for Phase 4, not a crash. The A repair status is `completed`, with a failed
practical useful-reference verdict. No work is running or queued, and no
further training should be launched without an agreed next action.

The original panel root remains `phase3-a-repair-v2`: six complete blocks,
30 verified method histories. Short-budget retained ball success is
A 0.7%, B 0%, C 0%, D 67.4%, E 91.0%. Docking success is A 2.8%, B/C 0%,
D 61.1%, E 88.9%. All methods passed operational checks. E met challenger
targets, but full-budget A retained 4.9% against its initial 48.6%; the
reference gate failed and Phase 4 was not dispatched.

The separate `a-teaching-repair-v1` used 1.884662 active hours; its four
development conditions and two paired fresh checks produced eight complete
verified histories. No condition preserved generic competence. A-CR was
chosen as an explicitly unqualified best bet; its fresh retained success
was 12.5% and 4.2% versus A0's 0% and 0%, with docking zero on both blocks.
All six final repair summary units also passed checksum verification.

Saved-data diagnostics: 398 corrections from 2,085 unique observations.
The later critic preferred 28.6% of corrections to its own mean action;
their mean AWAC weight was 1.0002. Beta=4 would raise their precision share
from 19.0% to 54.0% on those states. A layout-heldout affine fit reduced
latent MSE 40.81 -> 20.11 and normalized motor MSE 0.1571 -> 0.1230, using
313 training and 85 held-out labels. Weighting and stronger retention
failed to convert that partial signal into useful online behavior.

The hypothesis register in `plan24.md` now contains these outcomes.
`plan24_results.ipynb` has the original panel plus the completed A repair
section at the bottom. Avoid presenting this as an isolated STM failure
or as confirmed sample savings for E. Preserve both completed studies.
The original cumulative ledger is 12.367328 hours including preceding
work; Phase 3 including the separate repair totals 11.653941 hours, below
the 24-hour allowance. About 355.7 GiB SSD was free at completion.
