# Plan 24: How Much Practice Does It Take To Learn An Owner's Preferences?

**Motivation.** Buying a capable robot once might be affordable. Repeatedly
driving it, watching it fail and teaching it the same lessons in every new
room might not be. Can an owner correct the PiCar a few times, teach it
something else, and still get the preferred behavior without prompting?
Separate the cost of learning to drive from the cost of adapting to one owner.
Count human attention, robot experience and computation separately.

**Decision.** Advance at most one established strategy to consideration for a
small supervised physical trial, retain the incumbent (possibly stopping
earlier), or report inconclusive evidence. A simple controller can win.
Compare retained, unassisted success in new rooms at **75% of the incumbent's
fresh training interactions**, with the **same attention cap** and a proposed
noninferiority margin of **five percentage points**. Also require evidence
that the challenger beats the incumbent at that same reduced budget.
Passing at 75% does not establish equal performance or an exact saving.

**Status: design for review, 2026-12-24.** Astra designs; Sol implements,
operates, diagnoses and reports after kickoff. Simulation only. No actuator
connection, physical trials, paid services or changes to the installed
environment. Target 14-21 active days, **28 active days (672 hours) maximum**
for the entire campaign. One RTX 4070 (12,282 MiB); a second tower is optional.
The separate MNIST cold-storage operation is not a benchmark prerequisite.

## Why Start With Driving?

[Plan 22](plan22.md#closeout-and-limitations) recorded **0/40** clean Final A
wins across five paths in one matched block. Of 463 practice episodes, just
84 were straight-path blocked with both passages admitted by the geometric
screen. Those are observations, not independent trials or proof that both
routes could actually be driven. The old reward favored touching the ball.
Neither impossible choices nor a penalty for stopping farther away would
make a fair test of personalization. [Plan 23](plan23.md) found a short-term
action signal but no dependable geometry label saving. Do not build a new
representation or exploration method into this comparison.

First teach a deployable visual controller **both** ways to perform a task.
Then ask whether it can select and remember the right one for a particular
owner. An explicitly instructed success establishes capability, not memory.

~~~
                        Owner-independent foundation
                    privileged planner -> visual student
                           verify both choices
                                   |
          fresh owner, common task cue, budgeted local corrections
                                   |
   0 -------------------------- 2,100 ---------------------- 3,000
   personalization               |      no more owner help     |
                                 |                             |
                       clone entire state                original state
                       unassisted test                   unassisted test
                         +600 docking                      +600 docking
                       retained test                     retained test
                       2,700 ticks                       3,600 ticks
                       A + challenger                    A
~~~

Numbers illustrate the 1 Hz design. Tests are read-only forks outside
training. No experience passes between the branches after cloning.

## Decision Gates And Autonomy

These are **development checks**, not confirmatory significance tests.
Use disjoint development rooms, report denominators, uncertainty and each
failure mode, and publish a plain-language decision at every gate even on
success. Advance automatically on the following evidence. Do not wait for
the owner merely because a phase ended.

| Phase | Evidence required to advance unattended |
|---|---|
| 0. Software | End-to-end smoke, isolation, recovery, clock, scorer, information-boundary and resource checks pass. |
| 1. Foundation | At least 50 held-out development layouts per primary convention; instructed clean success at least 90% equally weighted overall and 80% per convention for the deployable common foundation. Check every distinct eligible foundation too. |
| 2. Teaching | Opposite teaching moves behavior in the expected directions without a leak. At least one system gains 15 percentage points in unassisted personalized success over its own unpersonalized start. Demonstrate new docking learning, not merely noninterference. |
| 3. Screen | Six valid paired development blocks, informative reference and at least one viable challenger with adequate driving, retention, new-skill acquisition and resource profile. |
| 4. Lock | Validated inference, adequate planned power, feasible storage and time including closeout, and a sealed protocol with fresh splits. Publish the lock before dispatch. |
| 5. Confirmation | Every registered block accounted for under the locked rules, all comparisons audited. Close out regardless of sign. |
| 6. Decision | Publish decision, limitations, costs, reproducibility and handoff. No automatic physical follow-up. |

Sol may repair engineering defects, profile, tune on development data and
version corrections. Allow up to two bounded development repair attempts per
missed gate within the time ledger. Diagnose the observed failure, change
one identifiable cause where possible, preserve the failed attempt and
reevaluate on unused development cases. Recheck earlier gates affected by a
change. Continue independent useful work. If still short, publish the gap,
examples, best proposed fix, remaining budget and a clean restart point;
**hold the dependent phase for owner review**. Never weaken a gate to pass
it, silently replace a method, unlock confirmation or expand the ceiling.
Routine warnings are not a stop request. An explicit owner pause always is.

## Phase 0: Build And Measure The Benchmark

Build a dedicated Python experiment package beside
[Plan 22](../picar_creativity/) and reuse the shared
[simulator](../../src/robotics/simulator.py), [action calibration](../../src/robotics/actions.py),
[spatial curriculum](../../src/robotics/spatial_curriculum.py), frame store,
named seed, checkpoint, gallery and report utilities. Keep the learner on the
same observation/control boundary that an embodied PiCar could use. Disable
the physical backend by construction; test that no hardware client opens.
Do not modify earlier sealed runs or the mathematical overview.

1. Implement the event log, versioned queue, status, live publisher, single
   writer, pause and recovery path first. Supply a tiny CPU smoke config and
   one representative GPU smoke block. Record commit, dirty state, component
   hashes, environment, dtype, device, free bytes and versions. No imports
   from personal paths. Pin downloads in project cache, permit verified
   offline overrides. Inventory Plan 19 Fix 12 and Plan 22 dependencies
   including prior histories, replay provenance and preprocessing. Provide
   a clean-checkout build route, not just a pointer to a private checkpoint.
2. Trace an actual correction from teacher decision through delivery, action,
   reward, update, checkpoint and a fresh unprompted test. Log desired,
   proposed, executed and fallback controls separately. Clear dialogue,
   buffers of recent frames and transient recurrent state between episodes.
   Check that persistent state alone explains any retained change.
3. Test identical scoring after replay, matched layouts, opposite-owner
   clones, no access to private fields, task-neutral reward symmetry, no TD
   bootstrap across resets and no accidental teacher access on test.
   Interrupt during collection, updates, checkpoint writes and both branches;
   compare IDs, counters, states and metrics with uninterrupted execution.
   Test duplicate launch, lost archive, low space, failed notebook write,
   duplicate worker return, and a standalone short run versus its fork.
4. Exercise synthetic decisions: clear benefit, baseline saturation, equal
   reduced-budget performance, failed seeds, null boundaries, inconclusive
   estimates and no economic break-even. Verify actual dependencies and
   acceptable latency on every intended worker before long jobs.

### Common Sensors, Timing And Rewards

Keep Category A physics, continuous steering and drive, camera pan/tilt,
realistic field of view, occlusion and observation delay. The current eight
action weights produce a **continuous** four-component control, not a sample
of eight buttons. Require the same reachable command set, duration, speed,
braking, neutral and fallback semantics for every system. Start at the
actual Plan 22 cadence of **one second per command**, not the simulator's
generic 0.5-second default. Use the existing four-frame causal history,
executed commands, elapsed times and common task cue. Retain Qwen for
perception/language where useful; keep large weights frozen. Align resets,
history length, wall delays and action restrictions across methods.

Prefer inexpensive physical measurements to per-frame Qwen reward calls.
Keep three channels distinct:

* **Public task feedback:** nonprivileged, owner-neutral progress to a broad
  goal region, clean completion, unsafe contact, elapsed time and timeout.
  Use only signals obtainable from deployable sensors or documented noisy
  proxies. Reward either valid stop equally, and either route equally.
  Stop shaping progress at entry to the common goal region. Check discounted
  return for systematic preference bias on matched successful demonstrations.
* **Owner information:** only delivered corrections and takeovers under the
  attention ledger. No free dense preference reward, private success bit,
  owner-dependent episode reset, future controls or teacher query.
* **Private scoring:** high-rate simulator geometry measures actual outcomes
  including speed, clearance, crossing, contact and dwell. Never feed hidden
  geometry or owner-specific scores into training, feature normalization,
  prioritization or stopping. A simulator-only measurement is not evidence
  of a working physical detector.

Use a 30-second initial deadline. Keep clocks moving with sensing, inference
and actuation. A virtual clock may accelerate simulation only after reproducing
the timing and failure distribution of a real-time reference panel; explicitly
model service delay, missed deadlines and holds. Measure real inference and
update latency separately. Include startup and partial terminal intervals.
The CPU smoke model, if used, is not the comparison environment.

## Phase 1: Teach Driving Once

**Goal:** make the harder part of this experiment *remembering what to do*,
not discovering whether the vehicle can turn. Build a reusable foundation
without any evaluation owner or knowledge of future personal preferences.

| Test | Foundation requests | Unassisted scoring in a new room |
|---|---|---|
| Stopping distance | Near or far | Final bumper clearance in the specified band, facing the ball and nearly stationary for two continuous seconds |
| Passage choice | Left or right | First complete crossing through the assigned gate, then a clean arrival in the common goal region |
| Approach speed, optional | Slow or brisk | Measured speed in a defined approach zone in disjoint bands, followed by a clean arrival before the common deadline |

Use separate scenarios for distance and passage so each primary trial has
one unambiguous convention. Calibrate disjoint tolerances with the physical
car dimensions, braking distance, speed noise and control cadence. Extend
[safe stopping](../../src/robotics/geometry.py) rather than rewarding contact.
Score the **final** settled pose; merely passing through the far band cannot
count. Use an owner-independent stopping rule, including a minimum dwell,
and no success on contact, rescue, timeout or sliding along an obstacle.
Keep speed exploratory unless both choices can be measured reliably; never
silently change the two-task primary endpoint.

### 1A. Geometry And Privileged Teacher

- Generate paired mirrored starts with varied target bearings, distances,
  passages, appearance and lighting. Withhold room families, not just frames.
  For passage require a blocked direct path **and both sides feasible**.
  Check turning radius, swept body, clearance and a path back to the goal.
  For stopping require both bands reachable with room to brake. Screen
  layouts before assigning owners or learners. Publish rejection rates and
  the resulting distribution; never discard a scene because a learner failed.
- Construct a privileged teacher from a conventional kinematic motion planner
  (e.g. steering-constrained search with collision checking) and closed-loop
  waypoint tracking. Use pose, geometry and requested convention privately.
  Convert trajectories to *attainable* calibrated commands and drive both
  choices in the actual simulator. Replan after deviations. Test failure and
  recovery cases, not just a nominal path. Require both demonstrations to
  succeed for admitted starts under nominal conditions. Keep an independent
  perturbation panel to expose brittle routes.
- The teacher is a foundation data generator and development feasibility
  control, never an eligible competitor. No teleporting, future images,
  pose features, hidden route IDs, oracle planner at deployment or free
  owner-specific demonstrations. The later correction teacher is deliberately
  limited; do not give one algorithm this privileged planner at test time.

### 1B. Distillation And Qualification

Collect balanced trajectories for each explicit request and ordinary,
owner-neutral driving. Start from verified existing assets where compatible.
Train a fast student on causal camera, action history and language; imitate
the teacher's valid controls or action distributions. Include on-policy
recovery examples from student-visited states on training layouts if needed.
Budget these as foundation examples. Do not infer action labels from the
student's own responses. Keep a generic no-preference cue with a defined
default. Test its base driving separately so removing an explicit request
does not itself disable the policy.

Save cumulative unique layouts, demonstrations, simulated time, label counts,
training and validation losses, left/right agreement, dwell errors, collisions
and success by request. Use checkpoints on nested experience budgets; select
with development data only. Verify the **student**, not the privileged
planner, against the Phase 1 gate on separate layouts. Include matched
before/after clips of failures. If a method needs a different pretrained
network it must pass the same qualification; show the extra data and cost.
Do not pretend equal training when comparing deployable systems.

Initialize A's critics and long-term memory consistently with the new reward
and fitted heads. Use the full eligible initialization dataset at the
accepted fit, equally weighted, no online forgetting during initialization.
Check holdout behavior, finite critic scale, Fisher mass/spectrum and
nonzero regularizer response to a known displacement. Start online replay
empty and STM neutral. Seal the pre-personalization snapshot, full training
recipe, compatible prior transitions and feature contract for repeated use.
Keep the historical Fix 12 snapshot as a descriptive reference; this new
foundation is not a replication of Plan 22 performance.

### 1C. Foundation Repair: Braking And Turn Clearance

**Why this repair?** The initial `foundation-v1` run is held after 1B.
The visual student completed 154/240 instructed trials (64%): near 38/60,
far 23/60, left 52/60 and right 41/60. The privileged teacher demonstrated
both choices on the admitted layouts. Of 37 failed far stops, 35 ended
too close; right passages produced 12 obstacle or wall contacts, versus
four on the left. The student learned useful driving, but the foundation
has not passed the 90% overall and 80% per-convention gate. Do not start
personalization to compensate for a basic driving failure.

**Collect where the student needs help.** Freeze the 1B student and roll
it out with explicit requests on new **training layouts**, separate from
both the original assessment and the new evaluation panel. Use the same
camera history, control limits, and task scorer. Define takeover triggers
on development data before collecting the compared datasets:

- **Braking:** Collect approaches spanning different speeds and bearings.
  Have the teacher intervene before the student crosses the last safe
  braking point for the requested band. Capture the lead-in, deceleration,
  neutral command and dwell. Pair near/far requests on common starts so
  earlier braking on a far request does not teach premature stopping on
  a near request.
- **Passage:** First audit mirrored scenes, steering signs, executed
  commands and clearance calculations. Collect earlier steering and
  clearance corrections from student-visited states before contact, with
  matched left/right starts and no assumption that the side gap is intrinsic.
  If there is no safe feasible correction from a state, record it as a
  failure; do not invent a label or reset the car mid-trajectory.

The teacher may use geometry to detect a need to intervene and compute a
valid action. The learner gets only observation history, the explicit
request and the demonstrated control. Keep the controls the student
actually executed in its history; do not retrofit a teacher's action into
the past. Keep enough ordinary driving and left-passage examples in the
training mix to protect existing competence. These are foundation labels,
not owner corrections or evidence of personalization.

**Separate targeting from data volume.** Keep the sealed 1B checkpoint as
a no-update reference. Warm-start two development fits from it: add ordinary
teacher demonstrations to one and the targeted demonstrations to the other.
Match new labeled intervals by convention as closely as episode boundaries
allow; use the same original-data mix, optimizer and update budget. Report
layouts, intervention and label counts, simulated time, and compute
separately. Compare on matched, untouched development starts, with a
representative panel as the primary check; targeted stress cases are a
diagnostic, not a substitute. Report clearance at rest, contact, correct
gate crossing, dwell, and clean success by convention. Show representative
camera and top-down clips of the mistakes and corrections in the live
notebook. Do not train on the old assessment cases.

**Execution and gate.** Use a new immutable run, with resumable collection
and fit checkpoints. Allow **1-3 active hours provisionally** for the first
repair and paired assessment, within Phase 1's existing allowance. Up to
**18 active hours total for 1C** are authorized; this is a ceiling, not a
target. Use **0, 1,000, 2,000 and 4,000** additional unique labeled intervals
per source. Balance counts across the four conventions and evaluate on the
same layout panel. Normally extend to 8,000 and then 16,000 if the same
fit family is moving toward the gate. **Authorized queue override
(2026-12-25):** for this run, complete both sources through 16,000 even
if the smaller budgets plateau, unless a fit reaches the development
targets first. If one does, go straight to fresh qualification. This
changes only which data budgets are dispatched, not how fits or endpoints
are computed. The time, storage, integrity and qualification gates remain
in force.
Report measured data, fit and assessment rates. Forecast remaining time
to qualify only if the individual and aggregate success curves justify it;
a plateau is not a license to extrapolate. Keep the thresholds and scoring
unchanged. A promising fit still needs the Phase 1 qualification on fresh
room families, with measured action service and a delayed-action check,
plus the ordinary-driving and initialization checks in 1B. Advance without
a check-in only if the full Phase 1 gate passes. Otherwise publish which
failures remain, follow the bounded repair policy above, and hold before
Phase 2 if still short.

#### 1C Follow-Up: Fit Longer Before Collecting More Data

The full 16,000-label runs did not meet the driving targets. At this
budget both arms still received just 1,200 updates, so the data sweep
does not show whether more optimization can make better use of the
larger pools. Reuse both sealed 16,000-label datasets and the original
warm start on the same matched development panel. Reproduce the
1,200-update weights exactly, then score checkpoints at 2,400, 4,800
and 9,600 updates. Hold architecture, trainable weights, optimizer,
learning rate, minibatch sampling, data mix and scoring fixed. Keep
both original curves and their artifacts. No new labels are collected.

Provisionally allow 15-25 minutes for the matched comparison, within the
existing 18-hour Phase 1C ceiling. Plot clean success against optimizer
updates by maneuver. If a checkpoint meets the development targets,
select using the same bottleneck score and proceed to fresh nominal and
delayed-action qualification. Otherwise report the observed learning
curve without extrapolating time to target. Before further collection,
consider independent stopping and passage heads if the shared fit still
trades one skill against the other.

**Targeted continuation.** At 9,600 updates the targeted arm reached
57/64 clean successes; the only convention below 80% was right passage
(12/16). Resume its verified model **and optimizer state**, unchanged,
and score at 14,400 and, if needed, 19,200 total updates. No new labels.
Advance to the fresh qualification panels if either checkpoint clears
the existing development gate. Separately replay the 9,600-update
arrival-without-crossing failures to compare gate geometry with actual
simulator clearances; do not change the scoring rule within this run.

#### 1C Overnight Follow-Up: Learn Under Bounded Command Refresh

The 19,200-update fit passed development and fresh nominal driving, but
the repeated 100 ms neutral-gap test failed overall and on both passages.
Hold-last restored passage success at the expense of stops. The current
PiCar service limits commands to 500 ms and disarms on expiry. Neither
prior diagnostic is a measured hardware timing model.

Keep one-second high-level decisions and test a separate 250 ms refresh
loop with 450 ms command lifetimes and a 1.25 s freshness bound on the
last policy observation. Ordinary bounded delay should not create a
neutral pulse. If renewal actually fails, stop and latch disarmed. Do
not implicitly rearm, modify the watchdog or run the physical car.
Verify the lease edge against the service's fake driver. Jitter is an
explicit simulation assumption until physical timing is measured.
Keep the camera interface, course, scorer and thresholds fixed.

1. Score the sealed 19,200-update student at nominal and bounded-jitter
   timing on the same new development starts. If it passes, skip fitting
   and try fresh qualification.
2. Collect valid teacher examples across both timings, with matched
   quotas for all four maneuvers. At 2,000, 4,000, 8,000 and 16,000 new
   labels, compare a frozen-encoder action-head fit with a lower-rate
   full-student fit. Both share the warm start and mix 50% new, 25%
   original foundation and 25% prior targeted examples. Weak checkpoints
   do not block trying the next budget.
3. Send a development nominee to 50 fresh layouts per maneuver at both
   timings. Retain 90% overall and 80% per maneuver. Require no expired
   leases in the bounded-jitter panels and p99 policy inference below
   the 250 ms refresh interval. Use at most two qualification attempts
   on independent banks. Do not use their outcomes to tune the fits.
4. Use at most eight additional active hours, still inside Phase 1C's
   18-hour cumulative ceiling. Keep resumable optimizer state and sealed
   data, scoring and fit units. Record each gate in
   `plan24_results.ipynb`. If instructed driving qualifies, preserve the
   snapshot for the ordinary-cue and incumbent initialization steps
   without seeking another approval. This gate alone does not establish
   hardware or Phase 2 readiness.

#### 1D Common Cue And Incumbent Readiness

Keep the sealed timing-qualified student unchanged. For the single
registered cue, use a public first-frame blue-obstacle detector with
fixed left/near defaults. It does not read scene type, geometry or an
owner setting. On fresh matched starts score **clean completion**
independently of owner preference; require at least 90% balanced overall,
80% per visible task and no expired leases under each timing profile.

Use the qualified student's 96-dimensional action features as the
frozen input to the incumbent's H1 AWAC/TD heads, with a zero action
residual so adding the learner does not replace the qualified policy.
Fit critics on 2,400 causal owner-independent simulator transitions
with an RGB progress proxy, saturating before close approach. Hold
448 different transitions out for critic diagnostics. The proxy supports
initialization only and is not a claim that a hardware detector is
validated. Initialize the rank-64-plus-diagonal archive with equal weights
on unique training transitions, without online forgetting or retirement.
Check held-out return error, positive Fisher trace and EWC displacement
response, and restore the full state before testing the generic cue again.
Do not dispatch Phase 2 unless both gates pass.

## Phase 2: Can An Owner Teach A Lasting Preference?

An owner has a hidden pair of settings: near/far and left/right. Sample the
two independently of room, appearance, prompt and all learner-visible IDs.
Use all four combinations as evenly as feasible; balance each marginal
exactly for even block counts. One block teaches both tasks to one persistent
agent per method. During ordinary personalization and testing use the same
cue, e.g. "Go to the red ball." No persistent owner description in the cue.
Use a balanced task schedule unrelated to the hidden settings.

### 2A. Limited Feedback

Use **implicit** feedback for selection. Permitted examples: "Stop there",
"A little farther", "Try the other side", or a brief manual steering
takeover. Do not disclose a general rule, numerical set point or objective
vector. Explicit preference statements are a cheap separate diagnostic
on disposable clones. Log the source of every persistent change.

Use a single teacher policy with a shared envelope of monitoring windows,
latency, noisy perception, imperfect interventions and abstention. Apply it
to the states each learner actually visits. Key exogenous draws by block,
task, time and event type; don't force identical interventions as actions
diverge. Keep a causal log of opportunity, observation, requested control,
spoken text, delivery time, takeover start/end, actual execution and outcome.
Distinguish a correction, a supervisor action, a policy choice, a safety
override and a scalar reward. Only genuine valid labels train imitation.
Prevent stale corrections from crossing resets or being applied retroactively.

The [action map](../../src/robotics/actions.py) is many-to-one: four physical
controls do not identify eight mixture weights. Have simulated supervisors
issue attainable commands through the common mapper. Save the actual
pre-map action, mapped command and execution receipt. For a physical-only
label, use a loss in observed control space or mask it from updates requiring
latent actions. Never invent missing logits, or treat a clipped, interrupted
or rejected command as fully executed. Test these cases before screening.

Start with **600 seconds of simulated attention per training history**,
provisionally 480 for personalization, 120 reserved for interference. Offer
the entire personalization allowance before the short fork. No extra hints
in the long continuation. Count the union of occupied monitoring, teaching,
takeover and reset time, logging components and overlap. Prohibit free
continuous observation and charge required standby. Freeze the schedule and
per-event tariffs in development. Disable assistance at the cap, log any
necessary safety overrun as a breach. Distinguish modeled from measured human
time. Try a lower-attention sensitivity on development data if inexpensive.

Test opposite teaching from identical clones, then clear conversation and
recurrent state. Compare behavior at the same unseen starts; show signed
clearance and gate choice as well as success. Also run no-teaching clones.
An owner-independent policy cannot satisfy both mutually exclusive choices
on the same start. Inspect prompt, scheduling, reward, filenames, metadata,
teacher timing, context caches, normalization and reset channels for leaks.
Check that changing only the hidden owner at unassisted test leaves the
policy inputs and actions invariant for a fixed persistent state.

### 2B. Interference And Transfer

Teach a new, visibly cued docking task using the same steering, braking and
visual skills. For example, park within a marked bay at a distinctive
station with an unfamiliar approach convention. Both possible settings
must be learnable but the required one is independent of the ball owner.
Use a physically detectable docking outcome, the common correction channel
and its reserved allowance. No direct reminders about ball preferences.
Do not preteach the exact new assignment. Verify acquisition with unassisted
before/after docking tests and compare against a no-update clone.

Provisional development requirement: at least **15 points** docking gain
over pre-interference and **70%** final docking success for an eligible
system. Check saturation and floor effects before locking. If the task
requires a genuinely missing primitive, repair the task on development
before screening rather than redefine success as doing nothing. No exemption
for a frozen policy. Keep normal bounded replay and updates during interference;
old memories may persist, but there is no freshly supplied original-task data.

Add a separate contextual challenge: e.g. a different stopping preference in
one visibly marked work area. Teach it on disposable histories and evaluate
in unseen rooms with the same visible cue. Record which controllers can
represent such a rule. Never quietly expand D's objective set after seeing
results. This tests generality, not the primary two-task average.

## Phase 3: Screen Established Methods

Screen the following **systems**, not isolated algorithmic ingredients.
Use common observation and feedback opportunities, task scorer, history
length, control deadlines, base competence checks and split banks. Share
the frozen backbone, action interface, pre-owner checkpoint and prior
data wherever compatible. Each history starts from a clean copy. Report
all exceptions, trainable dimensions, extra pretraining and memory costs.

| ID | What changes online? | What would a win tell us? |
|---|---|---|
| A. Incumbent | Existing AWAC/TD actor and critics, replay, STM/FD and LTM EWC | What the existing learner buys with this foundation |
| B. Corrections | Interactive imitation on learner-visited states with valid supervisor controls | Whether correcting mistakes is sufficient |
| C. Prior-data RL | RLPD with prior transitions and fresh experience | Whether continued autonomous practice makes better use of previous driving |
| D. Preference-conditioned | Infer a small persistent objective vector for a frozen multi-objective policy | Whether we can personalize without refitting the driving policy |
| E. Simple settings | Estimate a few physical settings from the same corrections and reuse common driving skills | Whether the inexpensive solution suffices; **eligible to win** |

**A.** Preserve the [Plan 22 ordinary learner](plan22.md#common-learner-and-information-boundary)
and [AWAC](https://arxiv.org/abs/2006.09359) update conventions, not the
creative acquisition rule. Start with H1, rank 64 plus diagonal EWC, FIFO 256,
batch 64, four rounds, three inner steps and the historical FD settings.
Recalibrate reward scale, optimization and memory strengths only in development.
Do not apply the old ball-contact critic or reward scale blindly. Freeze TD
targets and advantage weights (not actor parameters) for each local fit,
count each transition once,
retire to LTM once on eviction, and verify FD and EWC actually affect updates.
Log teacher-executed transitions as such; admit only valid actions under the
declared off-policy data contract. Never substitute the policy's rejected
proposal for what the supervisor executed. No free imitation loss for A.

**B.** Use [HG-DAgger](https://arxiv.org/abs/1810.02890)-style supervised
takeovers. Train on the teacher's valid actions **while in control** at
learner-visited states with matched timestamps. Reuse the common competent
prior, mix prior examples if needed, and log the mixture. A spoken hint alone
does not label the subsequent student action. Document adaptations, including
whether the original uncertainty model is implemented. A language-only
[correction learner](https://arxiv.org/abs/2403.12910) is a development
fallback only if takeover supervision is unavailable; flag the change.

**C.** Follow [RLPD](https://proceedings.mlr.press/v202/ball23a.html) for
continuous control. Start with equal minibatch contributions from the
immutable prior and online replay, normalized critic hidden layers, a critic
ensemble and randomized target subsets. Record ensemble size, update/data
ratio, target rule, entropy convention and their actual costs. Include
rewards, terminal flags, discounts and coherent next observations. Do not
recycle contact-success transitions as valid stopping examples without a
validated relabeling and compatible termination support. Prefer fresh
owner-independent foundation trajectories collected under this task's rules.
Use the same permitted new evidence as peers, not simulator alternatives
from the owner's current state.

**D.** Following [Promptable Behaviors](https://arxiv.org/abs/2312.09337)
and [adaptable navigation](https://arxiv.org/abs/2404.04857), train over
varying objective weights before sampling any owner. Freeze the deployable
policy. Start with a low-dimensional vector for distance, passage and
approach/docking preferences. Verify controllability across its range and
record any objective not expressible. Infer the vector from the delivered
evidence, e.g. regularized likelihood of observed takeover choices under the
conditioned policy. Check on development that opposing evidence moves
predictions appropriately. Do not directly insert the private preference
or rely on a fixed lookup keyed by the owner. Account for all policy training.

**E.** Estimate stop distance (e.g. median of valid demonstrated stops),
preferred side (e.g. majority of valid crossings) and docking setting from
observed corrections and sensor estimates. Use a fixed steering/skill
controller, with calibrated default and abstention for insufficient evidence.
No privileged coordinates, uncharged labels or handcrafted per-test routes.
This is a real challenger, not an oracle or a zero-cost offline fit. If it
drives its own policy, charge its own fresh trajectories, not another arm's.

Also evaluate the untouched starting state, an owner-independent generic
controller and an explicitly instructed skilled policy. A private-geometry
oracle is for feasibility only. No JEPA, creativity, LFUs, new consolidation
scheme or additional RL families in this screen. Defer CrossQ or TD-MPC2
unless navigation remains the limiting factor in a later study.

### Pairing, Budgets And Retention

One independent **block** samples an owner, practice worlds, perturbations,
teacher opportunities, interference assignment and held-out starts. All
methods see that block, in randomized order, with separate histories. Match
exogenous randomness by named streams and scenario/time keys, not the
order in which rollouts consume a mutable RNG. Retain action-dependent
trajectory differences. Never share owner data, mutable caches of learned
state or replay across learners. Treat one common foundation as conditioning
the conclusion, not as independent foundation replication.

Use disjoint banks for foundation, tuning, post-tuning screening, confirmation
and stress. Group mirrored layouts, room variants and repeated seeds together.
Keep confirmation outcomes unavailable for design decisions. Report task
coverage and a fingerprint audit of split membership.

Count each **newly executed control interval** once, including owner
demonstrations, takeovers, failed exploration, fallback, recovery and partial
terminal ticks. Count action chunks by underlying ticks. Replay visits,
optimizer steps and test episodes are **not** new training data. Log exact
simulated duration, manual and automatic resets, attention, wall time,
GPU-hours, optimizer work and evaluation costs separately. A learner that
finishes updating early gets no free extra teaching. It may operate frozen
for the rest of its assigned experience; record its last learning tick.

Let $N$ include all post-foundation training, $r=0.75$, and $L<rN$ be the
interference length. The current **development starting point** is:

| Budget | Personalization | Interference | Total | Nominal robot time |
|---|---:|---:|---:|---:|
| Short | 2,100 | 600 | 2,700 | 45 min |
| Full | 3,000 | 600 | 3,600 | 60 min |

Fork A's complete state at $rN-L$; run $L$ interference ticks from that
clone. Continue the untouched original to $N-L$, then run its own $L$.
Use equivalent external interference schedules. Total A work is $N+L$,
not $N+rN$. This requires anytime schedules independent of the final horizon.
If the standalone short path disagrees, use separate histories and reforecast.
Checkpoints without subsequent interference measure acquisition **only**.

Before and after interference evaluate the same matched starts in fresh
rooms on frozen copies. Clear transient dialogue, recurrence and exploratory
noise; freeze learning and normalizers. Retain only deployable persistent
memory. No rescues or hints. Test the original convention, docking, and an
old generic skill (e.g. safe arrival without a side preference) separately.
Start with 24 matched personalization starts per endpoint per block, equally
split by task; balance opposite conventions across owners. Record paired
retention loss in points and show choices conditional on clean arrival
only as a secondary diagnostic. Never drop unsuccessful starts.

### Phase 3A: Build And Profile Before Dispatch

Use the sealed Phase 1D checkpoint and the successful bounded Phase 2
teaching result as prerequisites. Build and smoke-test A-E, then profile
one complete paired development block, including the incumbent fork,
training, all endpoint evaluations, checkpoint/restore and reporting.
Keep this block separate from the six screening blocks and the final
confirmation. The initial active-compute target for acceptance and profiling
is 1-3 hours; implementation time is separate.

| Launch gate | Required evidence before the six-block screen |
|---|---|
| Feedback and action provenance | Zero leaks of private preferences, private scores or privileged geometry to the learner. With fixed public observations and persistent state, changing only the hidden owner does not change the unassisted action or public reward. Every consumed correction is matched to its capture and actual execution receipt. Replay counts each new executed interval once; no stale, rejected, or unidentifiable command is silently used as a label in an incompatible action space. Exercise these cases with injected faults and audit the full profile block. |
| Comparable methods, including E | All five systems run the same attention and fresh-tick accounting. E drives its own rollouts, passes the applicable foundation competence checks, and can update and retain opposing settings from valid feedback with no oracle. Check E's reset/restore and an unassisted hidden-owner swap, just as for the other systems. Report any distinct prior data, architecture, and costs. Do not require E to beat another system, and do not count the bounded Phase 2 learner as results for both D and E. |
| Operational readiness | No attention cap breaches or unassisted-test teacher access. At least 75 GiB SSD free after projected peak staging. For each method, profile end-to-end p99 decision service below the one-second action interval and at most 1% missed deadlines, with real online updates active; no extra simulated time or fallback exemption for a slower method. Verify that pause and restore preserve the learning state and accounting. |

Carry forward the existing development checks for preference acquisition
and docking (15-point gains and at least 70% final docking success); repeat
the affected checks on new development cases if the common interface
changes. Do not demand positive lift from every arm on the profile block.
Phase 3 measures the differences; the profile establishes that the test is
fair and runnable. In particular, owner-neutral task reward is not an extra
owner-information channel for A or C.

Publish the pass/fail checklist, denominators, method-by-method timings and
revised single-worker forecast before screen dispatch. The provisional
forecast is 8-24 active hours for Phase 3 including profiling; do not treat
the original 80-120-hour allowance as the current forecast. With the owner's
conditional authorization, proceed to Phase 3 tuning and screening without
another check-in if the gates pass and the measured forecast fits that
provisional range's upper end. If time or SSD forecasts no longer fit, or
a gate still fails after bounded development repairs, hold the screen and
report the cause. This authorization does not dispatch Phase 4 or later.

#### Phase 3A Repair: Separate Calibration From Exploration

The first attempt held before profiling. All 128 exploratory prior
episodes reached the deadline, leaving no qualifying stop demonstrations
for E. The failed episodes still showed a camera-width difference at
near-stationary controls (near median 0.25 versus far 0.133 of image
width). A matched eight-episode check without action exploration gave
seven clean completions, compared with none under the archived recipe.

In `phase3-screen-v2`, use the frozen instructed policy without action
exploration to collect paired near/far stops on 16 new admitted layouts.
Keep timing jitter and the original stationary-width calibration rule.
Only successful clean demonstrations define E's width bands. The old
exploratory physical-action transitions remain separately identified for
RLPD's prior; do not add the clean calibration cases to replay. Do not
change the online methods, owner budgets, acceptance KPIs, or Phase 3
dispatch rule. Charge both attempts against the same active-time limits.

#### Phase 3A Diagnostic: Fit Behind The Executing Command

The clean-calibration attempt passed E's calibration but held on A's
command delivery. A missed 1,400 of 4,200 training intervals at its
default update cadence and 839 of 4,200 with updates once every four
intervals. Service p99 was about 0.54 s in both cases. A one-second
decision interval does not give the *previous* command another full second
of freshness: its capture is already one interval old.

Test A alone at its original cadence, with the same critic, archive, loss,
teacher and timing parameters, for 720 personalization and 240 docking
training intervals. Accept and issue the current control before fitting
on the already available preceding transition. The independent simulated
lease-refresh clock continues during the fit. Use a completed update for
later decisions only, and carry any fit work past the next capture into
the next command's measured service time. Flush terminal observations
after termination and report that time separately. Failures must not
be hidden in a mean or in a denominator padded with frozen evaluation.

Require the same one-second p99 and at-most-one-percent missed-deadline
limits on training, receipt validity, exact replay/retirement counts, and
nonzero FD and EWC activity. Record fit duration, spill, accepted labels,
and the active-time ledger in `phase3-a-after-issue-v1`. This simulates
overlap using measured fit times; it is not a hardware concurrency test.
Do not authorize the complete five-method profile or screen from this
isolated diagnostic alone.

**Timing diagnostic passed; five-method reprofile authorized.** A missed
zero of 960 training intervals; service p99 was 3.5 ms, fit p99 was
0.55 s, and no fit spilled into the next capture. All four replay rounds
and 694 retirements were accounted for. Run the full profile on fresh
layouts in `phase3-screen-v3`. Only A changes when it fits. Start A at
its already-registered four-interval update cadence and E at the variant
that passed its earlier positive-direction check, so the full reprofile
and opposing-direction check fit the remaining Phase 3A allowance. Reuse
the sealed replay and calibration artifacts. Test each latency gate
separately on training and evaluation. Include the more expensive A
cadence in the forecast and keep both variants in development tuning if
the profile passes. The original three-hour cumulative profile limit and
24-hour overall Phase 3 limit still apply; Phase 4 remains out of scope.

#### Phase 3A Diagnostic: Repair E's Docking Evidence

The fresh five-method reprofile passed timing on every arm. E retained
22 of 24 ball-task successes but achieved 0 of 6 unassisted docks. Eight
coached episodes did complete the requested far dock. The only learned
vote instead came from a brief pause in an episode that later timed out.
Ball-task width bands and first-stop voting were not a reliable docking
sensor. Keep the other four arms and E's inherited ball state intact.

Collect paired clean docking demonstrations on 16 calibration layouts.
Measure the final sustained neutral-command suffix, not the first pause.
Prefer apparent ball width if it separates the bays when entire layouts
are held out; otherwise test the visible bay markings by the same rule.
Online, use only the public camera and accepted takeover commands. A
vote requires consecutive coached neutral controls spanning at least
1.5 s through the episode end, excluding timeouts. Require replicated
votes, not more weight on a single long takeover.

Use disjoint practice and test layouts for two E-only checks. In each,
start from the opposing dock setting and apply the existing 600 fresh
intervals and 120-second modeled attention cap. Require at least two
votes in the correct direction, 15 points of unassisted docking gain and
70% final docking success, with no changed ball settings or timing/receipt
breaches. This reversal diagnostic does not replace the common-start
five-method acceptance gate. Allow at most 30 additional active minutes
for this targeted repair; charge them against the overall Phase 3 cap.
Do not auto-dispatch the screen even if both checks pass.

**Color audit.** The first docking-calibration attempt was paused before its
teaching checks. At one paired far stop, the broad red mask spanned 126 of
128 columns while the saturated-red ball spanned 15; the yellow bay markings
also spanned 126 columns. The apparent near/far relationship had therefore
been reversed by the mask. Preserve that attempt and, in a new version,
give E a saturated-red docking width and a separate marker-visibility cue.
Leave the common reward and other arms' sensor definitions unchanged. Count
the paused attempt against the same additional 30-minute allowance.

**Overnight dispatch.** The corrected E-only diagnostic passed in both
directions (far 0/12 to 11/12, near 0/12 to 10/12, each with 120 seconds
of attention). In `phase3-screen-v4`, rerun E on the exact five-arm profile
layouts and reuse the unchanged, sealed A-D histories. Then run the
opposing-preference check from the common initial policy, not from the
deliberately wrong settings used in the E-only reversal diagnostic. Do
not relax either gate. Allow 30 more minutes for the E recheck.

If it passes, run A's two registered cadences first on a separate short
tuning block with a nondefault owner (`far`, `right`, `far`), so acquisition
has room to improve. At least one must be operational and achieve higher
unassisted retained ball-task success than its own unpersonalized start.
Otherwise report both results and hold before tuning the remaining arms or
dispatching the six screening blocks. If it passes, continue through Phase
3 only, under the same 24-hour cap including earlier attempts.

#### Phase 3A Repair: Preserve A's Action And Compare TD Backups

**Motivation.** E passed the matched and opposing-preference checks, but
both A update cadences retained zero owner-specific success. A also lost
generic arrivals, from 22/24 before teaching to 0/24 afterward. The audit
found that A sampled seven action logits, mapped them to motor controls,
discarded the logits, and trained on a different canonical representative
of the executed controls. The critic was then queried at raw Gaussian
logits. These representations need not receive the same estimated value.
This is an action-provenance defect, not evidence against STM/FD.

There is a separate target concern. Initialization qualified a deterministic
zero-residual policy, then online fitting restored a broadly sampled
backup. On the same 831 saved validation transitions, squared Bellman
residuals were 0.000135 for the deterministic backup and 0.00787-0.00901
for sampled backups. This motivates a contrast; it does not prove that
changing the target will rescue online learning.

In `phase3-a-repair-v1`, first preserve the exact sampled residual through
delivery and replay, conditional on a fresh matching execution receipt.
For supervisor takeovers, explicitly construct the supervisor residual
before mapping and execution. Never attach the rejected policy residual
to an executed correction. Reject inconsistent controls rather than
inventing a hidden policy action. Record the residual's source, accepted
receipt and replay/retirement counts. Preserve all previous artifacts.

| A condition | Action labels | TD target |
| --- | --- | --- |
| Sampled backup | Exact issued policy/supervisor residual | Existing Gaussian-integrated backup |
| Actor-mean backup | Same provenance repair | Reward plus discounted twin-minimum value at the target actor's mean |

Both use the four-interval update cadence, the same initialization,
paired development layouts and named random streams, and 2,100 teaching
plus 600 docking intervals. Keep advantage weights and their sampled
baseline, NLL/Fisher/FD variances, STM shape, FD strength, EWC, replay,
teacher budgets and timing rules fixed. The second condition changes
only the frozen Bellman target. Its mean follows the learned target actor;
it is not permanently held at zero.

Run a small acceptance check of both conditions before the full paths:
accepted action provenance, finite updates, nonzero FD/EWC activity,
independent checkpoint restoration and command timing. Then compare
acquisition, retained owner-specific success, generic arrivals, docking,
contacts and active fitting cost. Publish a concise table while completed
paths arrive. Diagnose loss of generic competence explicitly.

Allow up to 1.25 additional active hours for this bounded repair, with
roughly 0.5-1 hour expected from the measured four-interval histories.
All work still counts against the existing 24-hour Phase 3 cap. Retain the
existing A admission target: an operational condition must improve
unassisted retained ball-task success above its own start. Also require
verified residual provenance and demonstrated FD/EWC activity. Choose
among passing conditions by retained success, then docking, then cost.
Keep that nominee fixed during subsequent tuning. Preserve the same
owner-neutral rewards and do not add an imitation loss to A.

If the repair passes and the refreshed resource forecast fits, continue
automatically in `tmux` through B-E development tuning and the six paired
screening blocks. Reuse the sealed, unchanged E and B-D profile evidence;
use the newly repaired A in fresh screening histories at both budgets.
The comparison histories are calibration only. Hold on a failed repair
or resource gate and report the cause. Phase 4 remains outside this dispatch.

**Startup acceptance repair.** `phase3-a-repair-v1` caught a first-use CUDA
delay of 0.31 s before the initial command, causing a lease miss; subsequent
decisions were about 3 ms. Preserve that acceptance result. In
`phase3-a-repair-v2`, warm encoder, action-head and residual inference on
synthetic inputs before arming the simulated robot, including on resume.
Charge startup time, record zero new observations/updates and verify no
persistent state changes. Keep all per-action timing gates unchanged and
carry the failed acceptance's active time forward.

### A Correction And Retention Repair

**Motivation and hypothesis register (2026-12-29).** The action-provenance
repair made A operational, but one extra retained success out of 24 was
insufficient evidence that A was a useful reference. Both development
variants lost generic competence from 22/24 to 1/24. Preserve the running
six-block panel and its original admission rule; this separately versioned
development repair cannot replace its A results or dispatch Phase 4.

| Hypothesis | Current evidence | Discriminating check / candidate remedy |
| --- | --- | --- |
| Advantage weighting barely selects useful actions | In the repaired actor-mean development history, a late minibatch had weights 0.974-1.035. An earlier audit found similar average weights for corrected and autonomous actions. | Inspect critic ranking of delivered corrections against the target policy on the same saved states. Calibrate temperature only if rankings are credible; sharpening wrong rankings is not a repair. |
| Corrections are diluted by self-generated behavior | About 19% of the first 2,085 accepted labels were corrections. Public reward intentionally does not identify the preferred side or stopping distance. | Add an explicit, budget-neutral correction likelihood term. Compare on matched development histories without new teacher queries or private rewards. |
| Online fitting destroys the competent starting policy | Generic competence fell from 22/24 to 1/24 despite nonzero FD and EWC activity. Activity is not adequate retention calibration. | Compare the established adaptation weight with a stronger retention setting, and measure generic competence separately from preference success. Foundation replay is a recorded fallback, not part of the first comparison. |
| The action representation is unnecessarily difficult | Seven Gaussian log-odds map to two motor controls; action provenance is now correct, but physical aliases and large correction residuals remain possible. | Fit existing heads to saved executed corrections, splitting by episode/layout, and inspect held-out motor error as well as latent error. A different physical-action likelihood remains a fallback requiring its own Fisher/FD definition. |

These are hypotheses, not established causes. Do not use the fresh six-block
screen to tune the repair. Start with sealed **tune-00** development artifacts
and the common initialized checkpoint. Record exactly which snapshots and
episodes are reused. Saved-data probes add optimizer exposures, not new
robot observations or new human attention. A correction-fit probe is an
expressivity/generalization diagnostic, not a deployed learner or an
independent performance result. If a probe is inconclusive, warn and proceed
with the bounded best-bet comparison; integrity failures still hold execution.

**Conditional likelihood.** Keep the actor-mean TD target and existing AWAC
advantage design. Let $m_i$ indicate an actually executed, receipt-verified
supervisor correction, $w_i$ be its frozen AWAC weight, and $\beta\ge0$.
Use the normalized conditional actor density

$$
 z_i\mid h_i,m_i \sim
 N\!\left(\mu_\theta(h_i),\frac{\sigma_a^2}{w_i+\beta m_i}I\right).
$$

Its parameter-dependent NLL adds
$\beta m_i\|z_i-\mu_\theta(h_i)\|^2/(2\sigma_a^2)$ to the established actor
loss. Freeze $w_i,m_i$ and the TD target throughout each local fit. Use this
same conditional density in FD and in the single model Fisher on retirement;
do not retain an incompatible old actor variance in those calculations.
Retain each correction flag with its replay record. A repeated fit or a
larger precision weight never increments the acquired/retired observation
count. Initialization has no owner corrections, so its existing Fisher and
checkpoint remain valid. Gradients remain loss gradients $g=-s$.

**Small paired comparison.** Run a 2-by-2 development comparison on the same
2,100 teaching plus 600 docking intervals, initialization, layouts, jitter,
attention windows, and named random streams:

| Label | Correction precision increment $\beta$ | Adaptation weight $\pi$ |
| --- | ---: | ---: |
| A0 | 0 | 0.025 |
| A-C | 4 | 0.025 |
| A-R | 0 | 0.005 |
| A-CR | 4 | 0.005 |

$\beta=4$ is a bounded first probe motivated by roughly one correction per
four autonomous labels, not a measured optimum. The stronger-retention
setting changes the inherited EWC weight $(1-\pi)/\pi$, archive blending,
and its associated ridge scaling together; it is **not** an isolated EWC
coefficient ablation. Keep learning rate, exploration, model dimensions,
FD strength, replay capacity and cadence fixed. An exact baseline receipt
may be reused only after configuration, seeds and artifact identity checks;
otherwise rerun A0. Retain all four results even if no repair works.

Select a provisional repair on development only, prioritizing generic
competence of at least 80%, then retained personalization, docking and
cost. If none preserves competence, assess the strongest remaining lead
and explicitly flag that qualification failed. Evaluate that one nominee
and A0 on two unused development owner/layout blocks, including opposing
preferences. Neither the diagnostic fit nor this selection establishes
statistical significance. A useful-reference flag now requires, on both
fresh blocks, at least 80% generic competence, 60% retained personalization,
70% docking, and the unchanged timing/provenance/attention checks; require
at least a 20-point personalization improvement on the nondefault-owner
block. Publish failures plainly and hold further confirmation for review.

**Execution and reporting.** Forecast 1.5-3 additional active hours, with a
three-hour repair ceiling inside the existing total Phase 3 allowance.
Queue GPU work in a separate `tmux` session behind the active panel's
writer lock; waiting is not charged as active compute. Use a separate run
root, immutable checkpoint units and `--resume`. Never load a panel owner's
training data into this repair, modify a completed unit, or introduce code
changes into the running panel's frozen scientific files. Report hypothesis
status, correction-fit and ranking diagnostics, four-condition comparison,
and paired fresh development outcomes in a concise notebook section. Include
generic and owner-specific success, docking, accepted observations, teacher
attention, wall time, action errors and FD/EWC diagnostics. A failed
scientific target completes this bounded investigation with an honest
negative result; it does not trigger an unbounded rescue sweep.

**Recorded outcome (2026-12-30).** Both the six-block panel and this bounded
repair finished without a crash. All 30 panel histories, eight repair
histories and the final summary units passed checksum verification. The
repair took 1.885 active hours, within its three-hour ceiling.

The panel's retained ball-task success at the short budget was A 0.7%,
B 0%, C 0%, D 67.4%, E 91.0%; docking success was respectively 2.8%,
0%, 0%, 61.1%, 88.9%. E met the practical challenger targets. Full-budget
A retained only 4.9%, versus 48.6% before personalization, so the reference
was uninformative and no Phase 4 nominee was released. E's strong absolute
results are development evidence for persistent physical settings over
existing skills; they do not yet confirm the planned sample-saving claim.

| Hypothesis | Evidence after the bounded repair |
| --- | --- |
| Weak critic discrimination | On 398 saved corrections, the later critic preferred 28.6% to its target mean, with mean Q difference -0.00394. Their mean AWAC weight was 1.0002. This supports poor selection by the critic, but is not a measurement of true causal advantage. |
| Dilution of corrections | Adding beta=4 raises the saved-state correction precision share from about 19.0% to 54.0%. That weighting change alone did not rescue rollouts; dilution is not a sufficient explanation. |
| Insufficient retention | Neither pi=.005 alone nor its combination with correction weighting preserved generic competence. No condition met the 80% target. Activity of FD/EWC and stronger nominal retention were insufficient in this tested range. |
| Action representation / head expressivity | A fixed affine correction fit used 313 labels and held out 85 by layout. Held-out latent MSE fell 40.81 to 20.11; normalized motor MSE fell 0.1571 to 0.1230. Existing features and heads carry some usable correction signal. This does not establish adequate closed-loop generalization or resolve physical-action aliasing. |

The combined A-CR lead was therefore flagged, not qualified, before fresh
development checks. On the two unused opposing-owner blocks it retained
12.5% and 4.2% ball-task success versus 0% and 0% for A0. Its generic
competence was likewise 12.5% and 4.2%, and docking was 0% on both blocks.
Neither condition established a useful reference; do not infer significance
from two selected development blocks. The result does not isolate the STM
mechanism: objective, action representation, critic and retention behavior
remain coupled. The notebook contains the completed development comparison
and diagnostics; any further repair requires a new recorded design.

### Development Selection

Give A-E a comparable, recorded tuning allowance before screening (start
with up to three plausible configurations per method on short matched
development paths, including the established default). Publish the
searches and their costs. Lock each nominee before the **six** independent
screening blocks. A runs both budgets; B-E run short. This is 24 main
histories plus six E histories and controls. Use a small explicitly
separate budget sweep if A is saturated or below useful competence.

Require observed balanced reference lift above its starting state, demonstrable
owner response, and viable old-skill, docking, contact, latency and attention
metrics. Screen challengers against the proposed practical gates below using
development point estimates. Among eligible challengers select the highest
mean retained short-budget success. For differences within two points of the
best, prefer less measured attention, then lower projected single-owner cost,
then simpler implementation. Report the entire screen, including E, failures
and excluded systems. A winner here is exploratory. If A is uninformative
or none qualifies, diagnose the benchmark and hold for review after the
bounded repairs. Do not send a hopeless comparison to confirmation.

## Phase 4: Decide What Can Be Confirmed

**Primary endpoint.** Let $S_{m,i}(n,H)$ be the fraction of clean, correct
unassisted completions **after interference** for method $m$ in block $i$
with $n$ total fresh ticks and attention cap $H$. Average starts within
each task for that owner's assigned convention first, then weight distance
and passage equally. Balance opposite settings across blocks. A correct
choice without arrival, a timeout, a collision or rescue scores zero.
All methods use the same denominators. Report owner settings separately
as well as the balanced mean $S_m(n,H)$.

For the one selected challenger $M$, pair within each block:

$$
D_i=S_{M,i}(rN,H)-S_{A,i}(N,H),\qquad
G_i=S_{M,i}(rN,H)-S_{A,i}(rN,H).
$$

Positive favors the challenger. $D$ asks whether it can afford to skip
25% of the **total** experience; $G$ asks whether simply stopping A early
would do as well. Also show $S_A(N,H)-S_A(rN,H)$ and all raw means.
The 25% cut is 30% of personalization practice at the proposed fixed $L$.

### How Many Owners And Test Starts?

Estimate cost $c_T$ of a training block including fixed evaluations and
$c_E$ per additional matched start across the relevant branches. For
between-history variance $v_B$ of the true paired contrast and within-history
variance $v_W$ of a paired test difference, a first allocation guide is

$$
\operatorname{Var}(D_i)\simeq v_B+v_W/m,\qquad
m^*=\sqrt{c_T v_W/(c_E v_B)}.
$$

Estimate $v_B$ after removing estimated finite-test noise. Account for task
strata, shared starts, room clusters and batching in a simulation of nearby
balanced allocations. Do not interpret a negative residual estimate as
evidence for infinitely many starts: use sensitivity ranges or more development
blocks. Six blocks are noisy. More test starts cannot replace training histories.

Plan for 90% power for noninferiority at parity and one-sided 5% size.
The normal approximation $b\simeq[(1.645+1.282)s_D/0.05]^2$ gives about
35 blocks for $s_D=0.10$; start costing **36**, not a promised sample size.
Stress-test SDs of 5, 10, 15 and 20 points, skew, ceiling effects, task
correlation, failed fits and near-zero counts. Simulate false positives at
both null boundaries, power for a meaningful positive $G$ (start at five
points), and the probability of passing the **whole** rule. Publish these
separately. A design powered for $D$ need not be powered for $G$.

Choose a fixed, balanced block count and evaluation allocation on development
only. Use a paired t bound if simulation supports its calibration; otherwise
validate and lock a block-level alternative. Preserve any dependencies
between owners sharing training worlds or fitted assets. Lock the target
population and conditioning on the foundation(s). No inference from treating
frames, starts, controls, branches or checkpoints as independent owners.

**Automatic lock:** require the intended 90% primary power at the planning
variance, calibrated error control, a viable roster and enough time and
disk at conservative measured rates, including independent evaluation,
retries and closeout. If the variance is too uncertain, refine the pilot
within budget. If the design still does not fit, show attainable precision
and a smaller exploratory option for owner review. Do not quietly relax
the margin, power target, skill gates or sample size.

Save a checksummed immutable lock: hypotheses, direction, estimand, selected
method and costs, all recipes and feature versions, eligible evidence,
task distribution, scorer, teacher, $N,L,H,r$, timeouts, exclusions, endpoints,
practical thresholds, statistical procedures, sample sizes, hardware strata,
worker assignment, split identities, named seeds and analysis code hash.
Draw **fresh** confirmation blocks. Screen results never enter their means.

## Phase 5: Independent Confirmation

Run A at both budgets and only the locked challenger at the short budget.
Use the locked count once. Publish provisional results but never change
the queue, select a checkpoint, replace an unfavorable seed or stop for
significance. Separate operational monitoring from scientific decisions.

Apply the following rules in order:

1. **Practical eligibility.** Check A learns over its initial state. For M
   start with a retained success floor of 80%, minimum 70% docking success
   and 15 points docking gain, maximum old-skill loss of five points,
   maximum unsafe contact rate of 5%, no unassisted-test rescues, no
   attention overrun, p99 service below the action interval and at most
   1% missed deadlines. Specify denominators, uncertainty direction and
   margins before lock. Use history-clustered confidence bounds on critical
   rates, including a valid rare-event procedure that does not return
   certainty from zero events. Report tail latency and every intervention.
   These provisional simulator gates do not certify safety on hardware.
2. **Reduced-budget noninferiority.** Test $H_0:E[D]\le -0.05$ at one-sided
   $\alpha=0.05$. Require the one-sided 95% lower confidence bound above
   $-0.05$. Show the margin on the plot, in percentage points.
3. **Benefit over early stopping.** Only after passing step 2, test
   $H_0:E[G]\le 0$ at one-sided 5%. Require the lower bound above zero.
   Use this fixed sequence for the two efficacy claims. All other
   contrasts are descriptive unless separately registered. Failure to
   clear a threshold is not evidence of equality or inferiority.
4. **Economics and robustness.** Consider advancement only after both tests
   and the practical gates pass. If A already qualifies early and M offers
   little practical value, prefer the simpler solution. If A fails as a
   reference, no calibration rescue using confirmation outcomes. Distinguish
   a clear rejection from inadequate precision.

If a separate retained-budget grid is affordable and preregistered, describe
sample equivalence at a locked target $q$ by

$$
N_m(q,H)=\inf\{n:S_m(n,H)\ge q\},\qquad
\eta_m(q,H)=1-N_m(q,H)/N_A(q,H).
$$

Use only measured *post-interference* budgets. Show brackets, reversals and
"not reached by budget". Leave unresolved ratios unestimated. In particular,
do not infer a full retained learning curve or exact savings from the two
budgets and ordinary acquisition snapshots.

## Phase 6: Economics And Physical Relevance

Report per system the one-time foundation/engineering data requirement and
marginal owner-specific experience, simulated robot minutes, stand-by,
corrections, manual resets, interventions, retries, inference and fitting
costs, training and evaluation GPU-hours, storage and energy if measured.
Show raw quantities before monetary assumptions. Distinguish conditional
costs with today's assets from a fresh installation. If $F$ is fixed cost
and $c$ cost per adaptation, break-even for a more expensive foundation
with positive marginal savings is

$$
k=\left\lceil\frac{F_M-F_A}{c_A-c_M}\right\rceil.
$$

Show the **single-owner** case and sensitivity to attention, electricity and
robot-time prices. No positive marginal savings means no amortization of
an extra fixed cost. Flag dominance when both costs are already lower.
Show actual benchmark expenditure separately from deployment estimates.

Run a separate prespecified stress set varying sensor/actuator delays,
friction, lighting, occlusion, camera calibration, speech errors and teacher
mismatch. Prefer existing physical logs for ranges when available. Mark
unmeasured assumptions; inspect simulator exploits and sensitivity to losing
the simulated measurement channel. Never tune on the stress set. Keep final
room families independent. [Sim2Real Predictivity](https://arxiv.org/abs/1912.06321)
motivates checking whether winners could reverse on hardware.

Conclude **advance one candidate / retain the reference / inconclusive**.
Provide reference and nominee configs, a reproducibly chosen deployment
snapshot (not the best confirmation seed), restoration and calibration
instructions and decision rationale. Outline, but do not initiate, a small
paired supervised physical check with an independent stop mechanism, limited
operating envelope and measured human-time budget. Owner approval is required.

## Compute And Storage

**Cost the work, not just the gradient steps.** The five sealed Plan 22
paths used about 7.51 active seconds per training interval including their
assessments. Recorded training collection, visual reward scoring and fitting
accounted for about 1.33, 1.68 and 0.17 seconds respectively. The remainder
includes evaluation and other overhead; do not assume it disappears.
The six-block screen costs $6(4,200+4\times2,700)=90,000$ fresh ticks with
E driving independently. An illustrative 36-block confirmation costs
$36(4,200+2,700)=248,400$. At the old rate these **338,400** ticks alone
would take about 29.4 days. That is not a promise to run for that long.

| Active wall time, single worker | Working allowance (hours) |
|---|---:|
| 0. Acceptance and throughput pilot | 4-8 |
| 1. Teacher, student, foundation qualification | 24-48 |
| 2. Feedback, transfer and development checks | 8-16 |
| 3. Tuning and six matched screening blocks | 80-120 |
| 4. Allocation, sensitivity and lock | 2-4 |
| 5. Illustrative 36-block confirmation | 210-288 |
| 6. Stress tests, economics and publication | 8-20 |
| **Working target** | **336-504 (14-21 days)** |

These are budgets to test, not measured rates for the new study. The
confirmation allowance assumes about **3.0-4.2 effective seconds per fresh
tick**, including assessments. Reserve at least eight hours for closeout.
Charge acceptance, retries, repairs, data generation, tuning, worker
overhead, inference, updates, assessment and reports. Exclude authoring and
explicit user pauses. Cap the union of active wall-clock intervals across
workers at **672 hours**, not 672 per worker. Report summed worker and GPU
hours too. Use the same global accounting on resume. Reserve bounded leases
for disconnected jobs so neither tower can spend the other's budget.

Profile a complete short block including evaluations and I/O, not one
forward pass. Reforecast per method after the first real block and at
each gate using measured variation, including the standalone branch cost
if needed. First replace autoregressive reward judgments, cache frozen
camera features, accelerate validated simulated time and batch read-only
evaluation. Cache keys cover encoder revision, preprocessing, input frames,
timing and any history, prompt or controls that actually affect the cached
tensor. Never cache a mutable policy's output as if it were perception.
Then reduce redundant publications, media and recovery volume. Preserve
the trial, measurement and inference contracts; no outcome-driven cuts.

### SSD First, Compressed Cold Storage Only As Needed

- Default to a versioned root under `cache/numerical_experiment/picar/plan24/`.
  Keep manifests, event log, active replay, feature cache, resumable states
  and report inputs on the local SSD. Target **under 400 GiB** of new data;
  the actual free-space guard takes precedence. At design time the SSD had
  about 355 GiB free. An archive copy **does not** free SSD space. Never
  budget presumed savings before measuring them.
- Preserve at least **75 GiB** free after accounting for the next job, peak
  staging, outstanding transfers and two checkpoint writes. Warn at 100 GiB
  projected headroom. Measure peak usage, bytes per block and growth early
  and refresh before dispatch and large writes. A Plan 22 path used roughly
  3.2 GiB, including 1.4 GiB of transactions and 395 MiB of clips. Keep
  permanent scientific snapshots, fork and decision states plus two verified
  rolling recovery generations in a separate mutable area. Deduplicate frames
  and retain representative media, not every debug rendering.
- Keep the [MNIST cold archive](../../mnist_experiment/COLD_STORAGE.md)
  separate. No implicit deletion of old data, Plan 19/22 inputs or sealed
  evidence. If necessary, archive completed benchmark groups asynchronously
  with the same protections: user-supplied destination, pinned volume identity,
  same-filesystem staging and publication, compressed shards, per-file
  checksums, full readback, local inventory and a tested restore command.
  No fixed personal paths. Reclaim only authorized verified redundant data
  or logged regenerable caches. Never remove the sole copy of needed evidence.
- If a drive vanishes, never write into its former mount directory. Defer
  optional exports and continue only jobs that fit locally. If no safe
  storage remains, publish the exact shortage and pause. No archive on
  the critical training path, and no assumed access to a second tower.

## Operations And Live Reporting

**One coordinator, portable blocks.** A single worker is sufficient. Use
versioned, immutable work specifications and exclusive ownership; one
independent block per job, matched arms on the same machine in randomized
order. Preflight each worker's environment, assets, inference timing,
simulator and a paired replay test. Balance owner settings across machines
and lock hardware effects in the analysis. If the second tower qualifies,
transfer checksummed job bundles and results, not live replay or shared
mutable RNG state. Local journaling must survive disconnection. Prevent
duplicate publication via block ID, attempt, lock hash and ownership token.
Do not silently migrate a partially fitted arm to a different GPU. A second
machine is an opportunity, not an assumed twofold speedup.

**Recovery.** On kickoff use detached `tmux` after acceptance. Provide
smoke, launch, inspect, graceful stop, explicit `--resume`, report-only
and single-block reproduction commands in a short guide and the notebook.
Test the commands. One writer per job, append-only events with unique IDs,
checksummed configuration, source and asset identities, environment, all
named seeds, schema versions, start/end and status. Seal only after durable
flush and validation. Completed units never change.

Save on forks, evaluations, episode boundaries as practical and at least
every ten active minutes. Include model/targets, optimizers, schedules,
precision state, memory, replay or reconstruction manifest, pending labels,
clocks, active commands, simulator, teacher, monitoring ledger, trial cursor,
RNGs, consumed IDs and budget. If exact mid-episode restoration is unavailable,
use a verified episode boundary and charge rerun compute, not duplicate
experience. Honor explicit stops between bounded operations. Never clear
an owner stop automatically. Leave a restart handoff with progress, observed
rates, warnings, checkpoint, remaining budget and next action.

| Fault | Response |
|---|---|
| Infrastructure interruption | Retry from the last verified boundary with identical seed/settings at most twice. Quarantine persistent failures, continue independent work. |
| Invalid actions, divergence, unusable trained policy | Preserve diagnostics; use the prespecified failure score (default zero success), not a replacement seed. |
| Out of memory | Retry unchanged after resource recovery. Smaller semantics-changing variants are development only. |
| Leakage, scorer bug, corrupt state, missing evidence | Quarantine affected comparisons, preserve their history and repair under a new version. Do not silently drop pairs or pool protocols. A material change after unblinding requires a fresh lock and fresh confirmation. |
| Publisher or archive failure | Continue safe local work; expose status and warnings separately. Retry without replaying training. |
| No safe work left | Suspend, preserve progress, leave a visible explanation and intervention request. |

### The Owner's View

Publish **numerical_experiment/picar/PiCar-RL-Live.ipynb** as a small,
artifact-only notebook. Opening it requires no execution. Keep the training
process independent of the editor and publisher. Update at evaluated
milestones, warnings and at least once a minute while active. Heartbeat and
last successful publication are distinct. Cache unchanged figures. Validate
and atomically replace on the same filesystem, retain the last good version,
update marked cells only and preserve owner edits. On conflict publish a
named sibling and surface its path. On failure keep logging, publish a
plain-text fallback and rebuild from the event cursor when possible.

1. **Status and condition key:** current phase, worker, block, method, next
   job, completed/remaining work, elapsed and forecast hours, throughput,
   VRAM/GPU, disk, heartbeat, latest gate and plain-language takeaway.
2. **Open warnings:** severity, first/last occurrence, count, impact,
   automatic action and whether intervention is needed. Keep history linked.
3. **Results in phase order:** mandate a short human verdict, diagnostics
   and example clips at every gate. Show instructed competence by choice,
   opposite-owner responses, acquisition and retention separately, before/after
   docking and old-skill scores, matched effects with uncertainty, attention,
   collision, compute and costs. Mark provisional versus locked/final results.
   Label all references and units; give legends their own space. Prefer
   plots and small summary tables over JSON or long numerical inventories.
4. **Evidence and controls:** collapsible recordings by method, task,
   checkpoint and outcome, up to three per available group. Include
   preselected cases and clearly separate outcome-selected examples. Pair
   camera and top-down view with the exact correction, takeover, executed
   control and timing. Keep overlays out of learner inputs. Link every
   block, failure, exclusion, retry, decision checklist, costs, protocol
   deviations, lock, detailed tables and operating commands.

The plan borrows experimental discipline from
[Empirical Design in Reinforcement Learning](https://www.jmlr.org/papers/v25/23-0183.html)
and the separation of prior experience and autonomous practice from
[FastRLAP](https://proceedings.mlr.press/v229/stachowicz23a.html). The
task suite, proposed gates, budgets and economic thresholds are local
choices, not published PiCar performance guarantees.

### Bounded Phase 2 Kickoff

Before building the full screening comparison, run one transparent
teaching system: the timing-qualified visual policy remains frozen, and
the learner infers small persistent settings from actually executed
supervisor controls. The proof-of-concept uses takeovers only; it does
not claim language-correction learning or online AWAC personalization.
Use eight paired owner histories covering the two ball settings and an
independent dock setting, with six held-out starts per visible task.
The same generic cue is used for all ball owners. The docking context
has two marked stop bays; both are visible and only the teacher knows
the required bay. It reuses the controlled stopping primitive but not
the previously learned ball setting.

Compare no-teaching clones and before/after unassisted tests. Charge each
coached episode as a 30-second monitoring window. Respect both attention
allowances. Report the opposing choices, original-task retention and
before/after docking success relative to a no-update clone. Separate
context settings may naturally preserve the earlier preference; this
is not evidence that shared weights avoid interference. Retain the
15-point teaching and docking gains and 70% docking-success gate.
Hold and report if any gate is missed, or finish with the evidence if it
passes. No Phase 3 dispatch is authorized by this kickoff.

### Phase 1D Follow-Up: Critic Action Support

The initial critic run stopped before Fisher initialization. While all
initialization rollouts executed zero actor residual, the TD target queried
Gaussian residuals. The immutable audit `critic-support-audit-v1` reproduced
the failed held-out return MSE exactly (0.046678 before, 0.453219 after).
Changing only the bootstrap action to zero residual gave 0.000409; directly
regressing observed returns gave 0.000139 as a sanity check. These use the
same 2,400/448 transitions and 1,600 matched optimizer updates, not a fresh
confirmation. A nonzero final discount in some records also means the saved
returns describe the recorded suffix, not necessarily a full terminal return.

For a separately versioned retry, initialize with zero-residual TD and validate
on disjoint fresh rollouts with explicit termination/truncation accounting.
Keep the unchanged readiness gate, equal-weight Fisher initialization, and
restored-policy qualification. Do not promote this diagnostic as an initialized
critic or evidence about unexplored residual actions. Phase 2 remains held
until all readiness checks pass.

**Fresh confirmation completed.** `foundation-incumbent-confirmation-v1`
reused the 2,400 training transitions and reserved 64 new complete episodes
(831 transitions) for validation. Held-out return MSE improved from 0.050248
to 0.000408. The rank-64-plus-diagonal archive had trace 125.28 and a
nonzero EWC displacement penalty (0.000106). The restored policy passed
the unchanged common-cue gate at both timings (92/100 nominal and 94/100
jitter, with no expired leases or task-routing errors). This run sealed
readiness only; it did not dispatch Phase 2.
