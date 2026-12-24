# Plan 23: Predictive Representations For The PiCar

**Motivation.** Can a robot learn enough about motion from its own inexpensive
camera and control history to need fewer expensive examples of what to do?
Ultimately we want a fast, language-guided physical robot that continues
learning on limited hardware. Qwen still has a place in that system: it can
interpret instructions without having to solve every steering decision.
First establish whether a small visual model learns anything useful about
the car's physical world.

[Plan 22](plan22.md#closeout-and-limitations) ended with no clean Final A wins.
The car spent 43.7% of practice time in unsafe contact. Most decisions after
contact offered no reverse candidate. Creativity rarely changed the chosen
action. Those results neither establish a perceptual deficiency nor give us
a representative sample of recovery maneuvers. They motivate a test that
separates **what the car can see**, **what it predicts a maneuver will do**
and, eventually, **which maneuver it chooses**.

**Status: Phase 1 authorized, 2026-12-23.** All work specified here belongs
to Phase 1. Astra designs; Sol owns implementation and execution. The default active
wall-clock ceiling is **10 hours**. An optional **18 hours total**, not 18
more, buys replication and a data-source comparison if authorized at launch.
Later phases are intentionally open. No robot deployment, RL, planner,
hierarchy, policy distillation or online Qwen control in this pilot.
See the [handoff](PLAN23_HANDOFF.md) for the measured acceptance checks,
selected ceiling, and remote stop and resume commands.

## Phase 1: Can A Small World Model Learn Useful Physics?

**Main question.** At a fixed number of labeled examples, does giving a
predictive model the executed controls during self-supervised training make
navigation-relevant geometry easier to read out on *unfamiliar layouts*?
Can it also distinguish different futures from the *same* starting state?
We want both answers. A low prediction loss alone could just mean the car
learned that the view changes little while stuck.

| ID | Frozen representation for the probes | Purpose |
|---|---|---|
| A | Untrained copy of the small CNN | What do architecture and pixels alone provide? |
| B | Temporal prediction with physical action inputs masked | What does visual history and timing alone teach? |
| C | Action-conditioned temporal prediction | Does knowing the controls improve on B? |
| D1 | Existing frozen Qwen visual tokens, before language mixing | What geometry is available from vision pretraining? |
| D2 | Frozen Fix 12 pre-online student state, including Qwen context and past controls | What can the existing deployed-style interface expose? |

**Primary comparison: C versus B**, paired at the larger data budget.
Compare C at about 10,000 transitions with C at the larger budget to estimate
the value of additional unlabeled experience. A and D1/D2 are reference
points, not equally pretrained competitors. D2 has different inputs and a
distillation history; a D1/D2 difference does not isolate language.

### 1A. Implementation And Acceptance

Build a small experiment package beside `numerical_experiment/picar_creativity/`
and reuse the simulator, control calibration, frame store, snapshot recovery,
seed derivation, model loaders and immutable run utilities. Provide Python
entry points for smoke, run, status, graceful stop, resume and report. Keep
the new work independent of any personal paths. Use the project's pinned
Qwen cache/download or an explicit verified offline override. Do not change
Plan 19/22 producers, sealed data or `mathematical_overview.ipynb`.

**Working model.** Adapt [LeWorldModel, Section 3](https://arxiv.org/html/2603.19312v1#S3)
to a small CNN, not a reproduction of its transformer or planner. Start with
160 x 120 RGB, strided convolutions retaining a small spatial grid before
projection, a 32-dimensional latent and a two-hidden-layer MLP predictor.
Target fewer than two million trainable parameters. Keep camera orientation,
left/right and scale meaningful: no unpaired flips or crops. Use the last
three observations. With $z_t=f_\theta(x_t)$ and $u_i$ the control executed
**between** frame $i$ and frame $i+1$ (index ranges include both endpoints):

$$
\widehat z_{t+1}=g_\phi(z_{t-2:t},u_{t-2:t},\Delta t_{t-2:t}),\qquad
\mathcal L = \operatorname{mean}_{\rm examples}
  \|\widehat z_{t+1}-z_{t+1}\|_2^2
  + \lambda\,\operatorname{SIGReg}(Z).
$$

Use [LeJEPA's SIGReg](https://arxiv.org/abs/2511.08544) on encoded
observations, not predicted states. Match random unit projections to a
standard normal via the projected characteristic-function statistic. Follow
the paper's normalization and quadrature; record the reduction over feature,
batch and time axes. Start at 1,024 projections and $\lambda=0.1$ under
that convention. Average the statistic over time positions, sampling
different episodes within batches where possible. Train both paths jointly,
including the encoded target, without a detached teacher or reconstruction
loss. B receives identical images and elapsed times, with the four control
channels zeroed throughout. No control metadata hidden in its visual input.
This objective is self-supervised, not an assertion of classical likelihood
efficiency. Isotropy neither guarantees physical meaning nor conditions the
entire network Fisher.

**Acceptance:** deterministic CPU smoke through data, fit, probes, branches
and report; verify time/control alignment with known turns and reversals,
no boundary crossing, B insensitive to changed commands, gradients through
both encoder uses, SIGReg against a direct small reference and collapsed
features, geometry labels against hand-checked layouts, paired seeds,
split disjointness, immutable collisions and interrupted versus uninterrupted
resume. Verify CUDA and measure a real batch before full collection.

### 1B. Experience And Splits

1. Inventory the sealed Plan 22 `creativity-v2` **practice** paths only:
   10,240 intervals in 463 episodes but only 94 distinct layout seeds.
   Resolve native RGB frames, timestamps and executed command segments.
   Exclude prior strict tests, diagnostic forks, overlays, rewards, advice
   and policy labels. Verify identity, frame order and coverage; count
   unusable rows. Never splice across resets, missing frames or budget cuts.
2. Target **50,000 additional unlabeled training transitions**, accelerated
   in the same Category A simulator without Qwen, human commands or scoring.
   Vary layouts from open to fully obstructed, starting sides and maneuver
   sequences. Include sustained left/right arcs, straight travel, backing
   away, turn-and-return, and camera movement independent of steering.
   Use bounded scripted controls and short commitments, not optimized
   solutions. Include ordinary failures. Track time stalled, contact,
   separation, steering distribution and actual motion; warn and correct
   poor coverage on development data before freezing the generator.
3. Align controls to frame capture boundaries. Integrate executed pan, tilt,
   steering and signed speed over each interval using segment durations,
   retaining the segments and elapsed time. Flag mixed commands and fallback.
   Do not use requested logits or an action chosen after the target frame.
   For future prediction never supply realized early termination times.
4. Freeze disjoint layout families for self-supervision, development,
   supervised probe fitting, and final evaluation **before** constructing
   windows. All repetitions of a seed, mirrored relatives, trajectories and
   forks from the same underlying layout stay together. Generate new
   development, probe and test layouts independently of Plan 22 and check
   for overlap. Withhold whole episodes, not random frames. Keep the last
   panel sealed from selection. Charge these additional observations
   separately from the 50,000 training target.

**Nested budgets.** The large training set is the usable archive plus the
supplement, about 60,000 intervals. Draw the small set (about 10,000) as a
fixed nested subset of whole episodes, matching the large set's source mix,
difficulty and maneuver frequencies as closely as possible. Publish actual
counts and differences. Cap the small target at the usable archive size
before fitting so an archive-only comparison can use the same budget.
Comparing archive-only with the full mixture would
confound quantity with maneuver coverage. The optional extension tests the
source question separately. Episodes, valid prediction windows, unique
intervals, optimizer exposures and simulated minutes are distinct counters.

### 1C. Resource Pilot And Calibration

Run a small end-to-end timing sample **before committing to bulk generation**.
Include accelerated physics/rendering, frame decoding, GPU fitting, frozen
Qwen feature extraction, probes, branching, publication, storage and resume.
Measure peak VRAM, intervals/s, per-frame latency and projected active hours.
Show the revised forecast and proposed allocations near the notebook top.

Use separate development layouts for short paired B/C trials at latent
widths 16, 32 and 64. Low-diversity scenes may not support a wide Gaussian
embedding; the [LeWM authors flag this limitation](https://arxiv.org/html/2603.19312v1#S6).
Start at 32. Check finite losses, feature variances, covariance spectrum,
effective rank, and action sensitivity on *moving* clips. Permit a bounded
regularization adjustment if variance collapses or regularization dominates.
Use a common stable width and recipe, favoring 32 in a close call. If several
are viable, compare development geometry probes at the same label count,
averaged over B and C, not the size of the C advantage. Disclose all
development labels used. Freeze batch size, optimizer, update count, model,
splits, action library, probe settings and allocation before final assessment.

### 1D. Paired Representation Training

Core: one matched initialization block of B-large, C-large and C-small;
retain its untrained encoder A. Use identical initialization, minibatch
order for B/C-large, projection seeds and optimizer settings unrelated to
the treatment. Give small and large C equal optimizer updates and batch size,
cycling the smaller set more often. Show training and development curves
against updates and distinct experience. Save encoder and predictor together
with preprocessing and controls so a later fast policy can reuse them.

Extract D1 and D2 once on the common probe panel only. For D1 retain spatial
information with fixed coarse spatial pooling. For D2 use the existing
current-context feature path, the ordinary task instruction and no corrective
language, hindsight or future control. Use the same causal three-frame
history where supported; report any required native history, resolution or
preprocessing differences. Reuse a cached vector only on an exact model,
image, timing, instruction and history match. Report extraction cost even
when cached. Missing legacy assets limit D, not the validity of paired B/C.

### 1E. What Can A Small Readout Learn?

Freeze all representations. Use the same nested labeled examples
($32,64,128,256,512,1024$) and independent evaluation layouts for every
method. Spread samples across layouts before taking additional frames.
Use train-only standardization and regularized linear or logistic probes,
with a common, bounded development tuning rule. No gradients into the encoder.
Use the same visual history for A/B/C, without access to future states.
Keep simulator truth in a separate label store, never in model inputs.

| Readout | Metric and interpretation |
|---|---|
| **Is the direct route to the ball blocked?** | **Primary: held-out log loss**; also accuracy and prevalence. Use current footprint-aware path geometry, not the initial layout flag. |
| Ball bearing and distance | Wrapped angular MAE in degrees and distance MAE in metres; separate visible from occluded targets. |
| Barrier clearance | Absolute error in metres from the current vehicle footprint. |
| Recent heading change | Wrapped MAE over the observed history, not absolute world yaw. |
| Unsafe contact within three seconds | Log loss and AUROC on initially free states under the same specified forward maneuver; show event counts. |

Use a balanced spread of open and blocked scenes and report both easy and
fully obstructed layouts. Include a prevalence-only predictor. Distinguish
unobservable geometry from bad predictions; show visibility and class counts.
Use independently scripted probe trajectories, not actions selected by a
tested representation. Fit each probe only on its allotted labels; keep
normalization, selection and test sets separate. Report AUROC as undefined
on a one-class panel.
Report layout-averaged paired differences, not independent-frame intervals.
Summarize the primary learning curve by mean log loss over the six equally
spaced log-label budgets. Show paired layout-bootstrap 95% intervals
conditional on the fits and separate seed results when available.

**Efficiency in plain language:** how many labeled examples does C need to
match B's error at 1,024? Show the first measured crossing sustained through
the last budget, B's own crossing and both curves. Report "not reached" or
"uninformative reference" when appropriate; do not extrapolate. State the
unlabeled experience, simulator time, development labels and compute alongside
any saving. This measures probe-label efficiency, not human demonstrations
saved or evidence of autonomous navigation.

### 1F. Does The Model Know Which Action Caused Which Future?

From a common observed history on each new test layout, restore identical
simulator snapshots and execute distinct feasible alternatives: straight,
left, right and reverse. Include approaches, already-stuck starts and
reacquisition after passing a barrier. Target 64 independent test layouts,
with additional development layouts for engineering. Verify state identity
before forking. Check that alternative executions actually produce different
physical outcomes. These are evaluation-only simulator privileges, never
extra training examples or a claim about embodied experience.

Predict one, three and five seconds ahead using **only** the shared history
and planned controls; feed back predicted embeddings, not future images.
Hold camera motion fixed across competing steering alternatives. For each
horizon report the fraction of pairs where matching the two predicted
embeddings to their actual encoded futures costs less squared distance than
swapping the futures (ties count half). Compare C with permuted branch
commands and B; identical action-blind predictions must score 50%. Use
the same nominal clock for every prediction. At each horizon score only
pairs with both observed futures available, on the same mask for every
model. Show eligible / total pairs and reasons for early ends. Never use a
terminal frame as an invented later observation. Separately report actual
first contacts by type through each horizon for **all** branches, including
early collisions. Average within layout before comparing layouts. Check
against a no-motion predictor; do not compare raw latent errors across
unlike encoders.

Show a few synchronized camera/top-down branches with the starting state,
executed controls, predicted match and measured outcome. These are actual
simulator images, not generated future frames. A model can distinguish
steering yet miss the obstacle: interpret alongside the physical probes.
Conclude separately on perception, action sensitivity and efficiency.

### Optional Extension Within Phase 1

Use additional time **only if authorized**, in this order. Set the scope
from timing, not winners. Keep the core independently reportable.

| Additional active hours | Work | What it buys |
|---|---|---|
| Up to 5 | Two more matched training seeds for B-large, C-large and C-small, aiming for three blocks total | Distinguish a recurring effect from a fortunate initialization; retain seed-level curves. |
| Up to 2 | C-archive at the small budget, paired with C-small, as many complete blocks as fit | Does spending the same experience budget on more varied practice help? |
| Up to 1 | Expand the common fresh maneuver panel toward 128 layouts and close out | More precise contrasts on unseen scenes, particularly reversals and recovery. |

For C-archive match the number of usable unique intervals and training
updates to C-small as closely as episode boundaries allow. Report source
mix, layout diversity and any mismatch. This is a comparison of collection
strategies, not a pure effect of turning. Training seeds reuse the corpus;
they measure optimization variability, not independent robot histories.
If tight, prioritize complete B/C-large pairs, then the source comparison
over extra clips. Do not launch unpaired runs to fill the clock.

### Compute, Recovery And Reporting

These are provisional planning allowances, not measured throughput. Sub-phase
1C begins on a small 1B shard. Authoring and user pauses are excluded;
charge tests, collection, unsuccessful runs, feature extraction, recovery and
publication once in elapsed active wall time.

| Sub-phase | Core hours |
|---|---:|
| 1A Acceptance and recovery checks | 0.25--0.5 |
| 1B Extraction, supplemental practice and separate panels | 0.5--2.0 |
| 1C Timing and development calibration | 0.5--1.25 |
| 1D Training and incumbent features | 1.0--3.75 |
| 1E Frozen probes | 0.25--0.75 |
| 1F Branches, audit and report | 0.5--1.75 |
| **Core** | **3.0--10.0** |
| **Optional extension** | **up to 8.0 more; 18.0 total maximum** |

Protect at least 30 minutes for closeout. Reforecast from actual rates.
If the core is tight, reduce calibration repetitions and media first,
then cap supplemental generation or common training steps uniformly before
freezing comparisons. Preserve two meaningful experience budgets, paired
B/C, independent test layouts and action checks. Publish the change and its
reason. If extra time is authorized, complete the core targets before
extensions. Do not count extra time twice. Leave incomplete work resumable.
Weak results warrant warnings, not an automatic halt. Repair defects under
new versions; isolate invalid or nonfinite work rather than pool it.

- Use versioned immutable units under `cache/numerical_experiment/picar/plan23/`,
  resolved hashes, parent receipts, environment and git identity, named
  seeds, split and frame manifests, scalar tables, checkpoint hashes,
  a persistent time ledger, single writer and atomic completion markers.
  Check free storage and keep large assets out of source control.
- On authorization run in detached `tmux`. Provide `--resume`, graceful stop and
  a handoff with tested commands. Checkpoint collection by episode and
  training by bounded update groups, including optimizer, RNG, sample order,
  projections and counters. Resume at the last verified boundary without
  duplicating exposure or rewriting completed work.
- Publish `numerical_experiment/picar/plan23_results.ipynb` atomically at
  milestones and at least every 15 active minutes. Artifact-only, concise
  and chronological. Lead with the question, condition key, progress,
  charged and forecast hours, data coverage and warnings. Then show
  representation health, physical learning curves, branch comparisons
  and conclusions. Label units, reference lines, sample counts and partial
  panels. Keep example clips collapsible and machine inventories external.
  Record material corrections and limitations, including any simulator-only
  advantages. No silent training, downloads or repairs from the notebook.

### Deferred Repair: Check for Representation Collapse Before Scaling Up

**Why revisit this?** In `pilot-v1`, the action-conditioned model matched
three-second futures better than chance in all three fits, but saved labels
on the blocked-route test in only one. Both large models finished with mean
feature variance around $2 \times 10^{-9}$ (target 1). SIGReg was about 13.077,
the value for a constant zero encoder at this batch size and quadrature.
Effective rank missed the problem: uniformly shrinking every eigenvalue
leaves normalized spectral weights unchanged. A standardized probe can still
read small differences. Neither good rank nor low prediction error rules out
near collapse. This is a diagnosis of the fits, not yet an explanation of the cause.

**If we return, start with a small development-only repair, not more data or
a hierarchy.** Preserve the sealed pilot. Give the repair its own version.

1. Reuse the saved training windows and development layouts. Test the actual
   loss on zero, slightly perturbed and unit Gaussian embeddings. Verify the
   SIGReg reference, projection normalization, batch factor, reduction axes
   and gradients in full precision before comparing mixed precision.
2. On matched minibatches compare the original objective to prediction error
   averaged rather than summed over latent coordinates. At width 32 this
   changes the relative weight of the two terms by a factor of 32. Measure
   each term's encoder gradient and check for shrinkage from initialization
   through the first updates. Treat loss scaling as a hypothesis, not a known bug.
3. Plot absolute per-coordinate variance (mean and spread, log scale), SIGReg
   against the constant and Gaussian references, and effective rank together.
   Set development acceptance bands from the reference checks before choosing
   a fit. Require sustained variation across held-out scenes as well as rank;
   do not select a near-constant encoder for its small prediction error.
4. Only then repeat the paired action-blind and action-conditioned comparison
   with the same label budgets, untrained CNN and frozen Qwen references.
   Ask separately whether the three-second signal persists and whether
   geometry improves over the untrained CNN. Use the original test layouts
   only for comparison with the pilot; reserve fresh layouts for confirmation.

This is a follow-up proposal only. No repair or further training was run at closeout.
