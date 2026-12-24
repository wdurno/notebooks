# Implementation Plan 22: Creativity Mode For The Simulated PiCar

**Motivation.** Can a robot use relatively cheap practice to need less expensive
human attention? A useful outcome would be a robot that receives a few good
corrections, spends the rest of the session experimenting on its own, and can
then navigate without help. The immediate question is narrower: **with the
same amount of experience and the same access to advice, does choosing actions
for what they could teach improve subsequent unassisted navigation?**

[Plan 19, Fix 12](plan19.md#18-authorized-current-context-runtime-repair-2026-12-07)
repaired action delivery. The refitted student agreed with the teacher on
about 82%, 85% and 95% of validation left, right and straight commands,
respectively. Yet at the fresh endpoints, **every one of the six R/O/F
trajectories scored 0/8 on Final A**, where a straight route is blocked.
These are paired layouts, not 48 independent learning runs. Imitating a
teacher, executing its commands on time and learning to navigate are different
achievements. Under the old rules, a collision also ended the very attempt
in which the robot could have learned to recover.

[Plan 21](../../mnist_experiment/plan21.md) changed how a network represented
given observations. None of its alternatives reached the incumbent's final
novel loss on the mean curve within the observed sample budget. Here we change
**which observations the agent seeks**. A trial turn beside a barrier might
resolve a future choice between passing to the left and passing to the right.
Another view of an unfamiliar but irrelevant texture might resolve nothing.

**Status: closed, 2026-12-23.** No demonstrated Final A advantage;
the exploration comparison is inconclusive. See the
[results and limitations](#closeout-and-limitations) and
[results notebook](plan22_results.ipynb). The original design follows.

This is a simulation
pilot, not a physical robot deployment. Astra
specifies the design; Sol owns implementation, verification, calibration,
execution and close-out after authorization. Keep this provisional theory
here, not in `mathematical_overview.ipynb`. Do not modify sealed prior runs.

| Commitment | Plan |
|---|---|
| Task | Continuously changing Category A only; recovery during practice, strict unassisted tests |
| Start | Same sealed Fix 12 current-context **pre-online** initialization, restored independently |
| Scale | One matched block of five learners, **2,048 fresh training intervals each**, 10,240 total |
| Cost | Approximately **22--27 active hours**, **28-hour hard ceiling** including pilots and recovery |
| Report | `numerical_experiment/picar/plan22_results.ipynb`, live and artifact-only |
| Execution | Detached `tmux`, graceful stop, reboot-safe `--resume`, separate report-only command |

## Experiment At A Glance

All five agents already know the ordinary task instruction. "No coaching"
means no additional corrective language during online practice, not learning
from scratch. All five learn from their own task rewards. None receives a
teacher's action label, a branch outcome or an exploration bonus in its loss.

| ID | Practice rule | Corrective guidance | Question |
|---|---|---|---|
| R | Ordinary stochastic AWAC actor | None | What does more independent practice buy by itself? |
| V | Favor actions reducing uncertainty in future return differences | None | Does local contrast-directed design help? |
| C | Favor actions whose evidence could improve future choices | None | Does the value of changing a decision matter? |
| HR | Same ordinary exploration as R | Limited | What does a little coaching buy? |
| HC | Same creativity rule as C | Same limited availability as HR | Does coaching make directed practice more useful? |

**R here names an acquisition rule, not Plan 19's no-STM architecture.** All
rows have the same STM, FD, replay and EWC. Creativity changes behavior during
practice only. In every test, turn off hints, creativity and ordinary sampling
noise, clear transient instruction/history state and deploy the same ordinary
student rule.

| Paired comparison (first minus second) | Interpretation for higher-is-better outcomes |
|---|---|
| C - R, HC - HR | Primary: value of creativity without and with limited coaching |
| V - R, C - V | Value of precision alone; additional value of decision relevance at calibrated exploration strength |
| HR - R, HC - C | Value of access to the coach under each acquisition rule |
| (HC - HR) - (C - R) | Descriptive interaction: does coaching change the advantage of creativity? |

Also show C versus HR as a practical comparison at equal practice budget.
**Standard coaching H and privileged replay P are deferred**, not silently
represented by HR or R. This pilot cannot establish equivalence to a full
coaching session, the cost of replacing a human, or a population-level winner.

## Practice And Evaluation

### One Curriculum, Two Independent Schedules

Let $n$ count completed, fresh physical training intervals. A nominal interval
is one second, so 2,048 intervals are about 34 minutes of simulated practice
before accounting for partial intervals. Report actual simulated seconds,
accepted decisions, eligible transitions, replay visits and compute separately.
Count failed attempts, startup and fallback intervals in the physical budget.
Never manufacture a policy action for a fallback. Evaluation, development
branches, optimization exposures and replays do not advance $n$.

```text
fresh intervals    0          256         512                  1536       2048
                   |-----------|-----------|---------------------|----------|
game               |       Initial A       | gradually more      | Final A  |
                   |  diverse open/blocked | routes blocked      | blocked  |
HR/HC advice       |    50%    | -> 12.5%  |       -> 0%         |    0%    |
V/C/HC tilt        |         100%          |       -> 25%        | -> 0%    |
unassisted tests   *           *           *          *          *          *
                                                     1024
```

Interpolate each arrow from its left value to its right value with
$S(x)=6x^5-15x^4+10x^3$ on the normalized segment, clamped outside $[0,1]$.
The tilt row is a fraction of the calibrated **log-odds adjustment**, not
the probability of taking a random action. R and HR have zero tilt throughout.
R, V and C have zero advice throughout.

- **Layout:** sample the existing diverse spatial Initial-A law through 512,
  then use $d(n)=S((n-512)/1024)$ to deform it into the genuinely blocking
  Final-A law. Hold that law after 1,536. Sample once per reset at the current
  difficulty; never move the obstacle underneath the vehicle. Preserve varied
  target bearings, feasible passages, textures and steering. No Category B.
  Verify the emitted difficulty, straight-path obstruction and route diversity
  empirically. Do not inherit the older coupled difficulty/advice clock.
- **Advice:** use the accepted timely geometric coach, at most one fresh
  corrective message per eligible action. Use the same gate draw for HR and HC
  at the same acquisition index, independent of episode resets, layout and
  exploration. Gate from the causal decision clock, not reward arrival.
  For the interval starting at $n$, evaluate the advice curve at $n+1/2$;
  this makes the expected counts below exact if every interval is eligible.
  Do not make up missed opportunities later. A gate opening is permission
  to advise, not proof that a message reached the student. The coach can
  abstain and the states can differ. Record opportunities, proposals,
  deliveries, actual exposure, execution and response separately. No
  adherence reward.
- **Why start at 50%?** Early errors can leave the learner with very few
  useful examples of steering. On average half the early decisions have no new
  hint. The unassisted test at 256, just before advice tapers, probes what
  persisted. Keep exploration active after advice ends so difficult layouts
  receive practice too. End with ordinary deployment preferences.

| Interval indices | Coaching availability in HR and HC | Expected open gates if all eligible |
|---|---|---:|
| 0--255 | Constant 50% | 128 |
| 256--511 | Smoothly from 50% to 12.5% | 80 |
| 512--1,535 | Smoothly from 12.5% to zero | 64 |
| 1,536--2,047 | None | 0 |
| **Total** | **13.3% on average** | **272** |

### Recoverable Practice, Strict Tests

| Event | All training conditions | Held-out tests |
|---|---|---|
| Blue barrier or wall contact | Immediate penalty, remain in the same world and allow recovery | First unsafe contact ends the attempt as a failure |
| Red ball contact | Success reward; close this return and restart on a fresh layout | Success only before unsafe contact and within deadline |
| Timeout | End and reset; do not allow endless stalled episodes | Failure at the Fix 12 deadline |
| Controller failure or rescue | Log reason, consumed time and intervention; never label an imposed action as chosen | No credit for a rescued success |

Start with the existing 20-second deadline for both. Confirm in development
that a recoverable contact leaves time for backing out and approaching again.
If necessary, lengthen the **training-only** timeout uniformly before sealing;
keep the original strict test. No scripted navigation rescue in the main
comparison. Use the timeout to recover from a jam. Unsafe contact takes
precedence on simultaneous target/unsafe contact; no collision-assisted win.
Keep collision physics active; do not tunnel through or teleport past a wall.

Use Fix 12's frozen six-example visual width evaluator, elapsed-time discounts
and signed-square encoding. In raw task units the visual contribution is
$\Delta t(0.01q^2-0.04)$ for width score $q\in[0,10]$; add $+100$ for success,
$-25$ for an unsafe contact onset and $-1$ for timeout. Encode once by dividing
by 10 for learning. Detect contact at physics resolution, charge one onset per
contiguous contact, rearm only after verified separation, and preserve events
between observations. Add distinct event contributions separately. No repeated
penalty per physics tick. Log time in contact and repeated impacts. Check for
profitable wall pushing, parking near the ball or deliberately timing out.
Do not tune rewards by condition. Report clean practice wins separately from
wins after a recovery.

A penalty alone is **not terminal**: preserve the next state and bootstrap
through it. Success or actual task timeout ends the return; never bootstrap
into a different layout. Clear transient state on reset, retain the learner.
Keep the worker clock moving during inference and enforce the action deadline.
These contact rules are for simulation only.

## Common Learner And Information Boundary

Use [Fix 12's completed handoff](PLAN19_HANDOFF.md) and the sealed parent
`cache/numerical_experiment/picar/phase3/current-context-fix12-v1/`.
Verify manifests, selected epoch, feature and action contracts, fitted critics,
initial Fisher, archive coordinates and recovery-state hashes before reuse.
Start from the **common pre-online** state, not a winning endpoint. Restore
the current-context representation fitted on 3,361 training histories
(751 separate validation histories, selected epoch 13). Never redistill,
recalibrate FD or silently replace the initialization in this budget.

Use the Fix 12 **F recipe, shape H1**, for all five conditions as the common
FD-enabled design, not as a claim it won the earlier study:

- Frozen quantized Qwen, direct spatial vision, one current multimodal context
  over the four-frame history and the frozen S128 student LSTM. Preserve its
  zero-start window, executed-control history, causal language and timing.
  No new transformer tuning or persistent recurrent memory.
- Tune only the actor and two critics. Keep 4,193 LTM parameters and 455
  rank-one STM parameters across the heads, FD coefficient 12.142951965332031,
  FD step .01, rank-64-plus-diagonal LTM EWC, ridge .1 and $\pi=.025$.
- Preserve FIFO capacity 256, batches of 64, four replay rounds, three inner
  steps, learning rate .001, target interpolation .05, temperature 1,
  log-weight bound 5, four integration draws, action and critic working
  variances 16, and **behavior** logit noise SD 2. Verify against the sealed
  recipe rather than generic class defaults.
- Use the unchanged locally frozen AWAC/TD likelihood, target update,
  age weights, optimizer and retirement rules. Commit each eligible record to
  EWC once on eviction, never on every visit. No LFU, governor, representation
  penalty, exploration reward or extra training targets. Keep EWC separate
  from local acquisition uncertainty.

Freeze the ordinary deployment instruction and public observation interface.
Simulator geometry may drive the environment, safety checks, coach and
diagnostics. Do not give the acquisition model privileged pose, path,
barrier side, outcomes, correct action labels or test states. A coach's text
is the only additional policy input in HR/HC. Reuse local project modules,
not sibling checkouts. Provide a configurable parent root and verify the
pinned model revision (project-cache download by default, explicit offline
path optional). Document the required prior asset manifest and reproduction
route. Missing assets are not permission to restart Plan 19.

## Mathematical Contract

### One Critic Observation, Two Predictions

The [existing likelihood](../picar_head_awac/likelihood.py) fits one conditional
return mean and additionally penalizes critic disagreement. Let $s$ denote
the causal student features, $u$ the seven-dimensional action in logit
coordinates, and $\beta$ the critic parameters. Write

$$
\bar Q_\beta=\tfrac12(Q_{1,\beta}+Q_{2,\beta}),\qquad
D_\beta=\tfrac12|Q_{1,\beta}-Q_{2,\beta}|,\qquad
Q^-_\beta=\bar Q_\beta-D_\beta.
$$

The target critic uses $Q^-=\min(Q_1,Q_2)$. At a fixed reference, the actor's
unclipped advantage weights obey

$$
\log\frac{w(s,a)}{w(s,b)}
=\frac{Q^-(s,a)-Q^-(s,b)}{\tau}.
$$

The same state baseline cancels. Precision in this contrast is relevant to
**relative actor training weights**. It is not the actor's Fisher information,
a guarantee the actor will change, or a claim about weights after clipping.
A sampled action is not a demonstration of its own optimality. Environmental
feedback enters the critic; later target updates and replay can change actor
preferences. Check that chain rather than assuming it.

For acquisition, take the current **target** critics as the common anchor
$\beta_t$. Locally hold disagreement fixed:

$$
\widetilde Q_t(s,u;\beta)=\bar Q_\beta(s,u)-D_{\beta_t}(s,u).
$$

This gives exactly $Q^-_{\beta_t}$ at the anchor and uses the derivative of
the average for design. It does **not** differentiate the true minimum.
Recompute disagreement at each new anchor; never freeze it in the learner.
Audit near-ties, changes of the lower critic and sensitivity of rankings to
this approximation on development states.

### Local Contrast Precision

At the anchor, freeze the nonlinear features $h_1(s,u),h_2(s,u)\in\mathbb R^{12}$
entering the two scalar outputs. In effective affine output coordinates use

$$
x_t(s,u)=\begin{bmatrix}1\\h_1(s,u)/2\\h_2(s,u)/2\end{bmatrix}
\in\mathbb R^{25}.
$$

The intercept coordinate is the mean of the two biases. Absorb each head's
effective LTM and STM weights for this calculation only. The prediction is
affine in these coordinates, nonlinear in state and action. The 25 coordinates
are not a claim of full rank. State-action interaction matters: concatenating
state and control in an additive linear return model would give the same
action preference in every scene.

Form a dense, regularized **working** precision from distinct eligible,
already admitted replay transitions in the current coordinates:

$$
\Lambda_t=\Lambda_0+\sum_{i\in\mathcal R_t}
\frac{x_t(s_i,u_i)x_t(s_i,u_i)^T}{\sigma_i^2},
\qquad P_t=\Lambda_t^{-1}.
$$

Start with $\sigma_i^2=16$ in encoded critic units. $\Lambda_0$ is a positive
design prior, not EWC. Start with $\Lambda_0=I/16$ in the stated coordinates;
check its leverage and sensitivity on development data. Count no duplicate
visit, second critic, pending unscored decision or hypothetical branch as fresh
evidence. Rebuild from the live buffer whenever its contents or the anchor
change. Use float64 symmetric Cholesky solves, not explicit inversion. Check
empty-buffer behavior, finite values, conditioning, residuals and any added
jitter. Do not charge a numerical repair as new evidence.

Use the target network for predictive means, **not** a second fitted policy.
Replay is adaptive and dependent, TD labels are bootstrapped, the target
network lags, and EWC retains knowledge beyond the buffer. $P_t$ describes
local design under a working noise model, not the exact sampling covariance
of that network. The variance calculation below is exact for the frozen
linear Gaussian reference; its predictive value here is an empirical question.

Construct a small fixed bank of public, unassisted development histories with
pairs $(s_j,a_j,b_j)$ and nonnegative weights $w_j$ summing to one. Cover both
sides of the obstacle, approach, passage, recovery and reacquisition. Include
turn versus straight and reverse versus continuing where meaningful. Check
that different logits produce different feasible controls. Balance situation
classes and sides; do not choose contrasts on observed success. Store histories
or frozen features and candidate actions, not branch labels. Refresh the two
critics' hidden features at the current anchor. Keep separate audit histories.

For each bank decision define

$$
m_j=Q^-_{\beta_t}(s_j,a_j)-Q^-_{\beta_t}(s_j,b_j),\qquad
c_j=x_t(s_j,a_j)-x_t(s_j,b_j),\qquad v_j=c_j^TP_tc_j .
$$

A new scalar observation at candidate $x=x_t(s,u)$ would reduce the local
variance of contrast $j$ by

$$
\Delta v_j(u)=\frac{(c_j^TP_tx)^2}{\sigma_u^2+x^TP_tx}.
$$

**V** scores $S_V(u)=\sum_j w_j\Delta v_j(u)$. This is greedy weighted
contrast-variance reduction inspired by locally $c$-optimal design, not an
exact solution of an unrestricted Elfving design problem.

**C and HC** ask whether the evidence could change a useful choice.
In the reference model the updated mean gap before observing the outcome
is $m_j+\delta_j Z$, with $\delta_j=\sqrt{\Delta v_j(u)}$ and standard normal
$Z$. With $\varphi,\Phi$ the standard normal density and CDF,

$$
K_j(u)=\mathbb E[(m_j+\delta_j Z)_+]-(m_j)_+
=\delta_j\varphi(|m_j|/\delta_j)-|m_j|\Phi(-|m_j|/\delta_j),
\qquad S_C(u)=\sum_j w_j K_j(u).
$$

Use zero at $\delta_j=0$ and stable tail arithmetic. Check
$0\le\Delta v_j\le v_j$ and $K_j\ge0$ before correcting roundoff. For a single
fixed gap, $K_j$ is monotone in $\delta_j$; **several distinct contrasts are
essential**. Report effective contrast diversity, candidate rank correlation
and how often V and C favor different maneuvers. A low score can also mean
poor features or inadequate candidate coverage, not mastery.

### Sampling Without Changing The Learner

The [learner](../picar_head_awac/learner.py) samples seven noisy logits,
appends a zero reference logit, then maps eight softmax weights to **one**
[continuous control](../../src/robotics/actions.py). Do not sample one of
eight command names or average proposed turns together.

At each eligible decision draw a common-size set of $M$ candidate logit
vectors from the ordinary Gaussian behavior law $q_0$ using one student
forward pass. Start with $M=16$. Batch the cheap head evaluations. Use the
same allowed-control checks and candidate mechanism in every condition.
Let $b_i$ be the baseline probability of selecting proposal $i$ (uniform for
i.i.d. allowed proposals). For $X=V,C$ use

$$
k_{Xi}=\min(1,\max(0,S_X(u_i)/s_X)),\qquad
p_{Xi}(n)=
\frac{b_i\exp\{a(n)\eta_X k_{Xi}\}}
     {\sum_l b_l\exp\{a(n)\eta_X k_{Xl}\}} .
$$

Here $a(n)$ is the scheduled tilt fraction, $s_X>0$ a fixed development
scale, and $\eta_X$ a calibrated log-odds cap. Select **one entire vector**;
the finite-proposal rule is not an exact continuous tilted density. When
disabled or scores tie, recover the ordinary law and the paired baseline
draw. One method is to reserve the usual draw at a uniformly randomized
index and couple categorical selection by the same uniform variate. Keep
extra proposal randomness separate from the actor, replay and target RNGs.

Record candidate IDs, scores, allowed mask, probabilities, selected index,
logits, requested and executed controls, command receipt, expiry and latency.
The log probability conditional on the proposal set is **not** the marginal
behavior log density. No PPO ratio, no gradient through selection and no
bonus in the critic target. AWAC learns from actually executed policy
decisions using the existing admission rules. Ordinary deployment uses the
actor mean, not a random proposal. Replan every second; the short commitments
in the diagnostic below are not ten-second open-loop control in practice.

## Execution Phases

### Phase 0: Implementation And Acceptance

Implement separately under `numerical_experiment/picar_creativity/`, with
small versioned configurations and tests. Reuse the existing simulator,
action delivery, features, [learner](../picar_stm_shape/learner.py), coaching,
scoring and storage code where compatible. Version changed task semantics;
legacy campaigns must still reproduce their own rules. Do not patch a frozen
campaign to make it run this one.

Before expensive work, verify:

1. Effective output features reproduce both anchored means and affine
   perturbations. Check anchored minimum, equal critics, swapped critics,
   tied intercepts, log-weight contrast before clipping, and measured clipping.
2. Rank-one forecasts agree with direct augmented solves, including repeated
   collinear observations and an unobserved contrast. Compare the Gaussian
   knowledge gradient against numerical integration or seeded Monte Carlo.
   Test ties, near-zero scores, large gaps, multiple nonparallel contrasts,
   invariance to swapping a pair and absence of double-counting on replay.
3. Test candidate coupling at zero tilt, equal scores, masks, odds bounds,
   finite-set KL, immutable score inputs and independent RNG streams. Verify
   that opposite-turn candidates are not blended into a straight drive.
4. Test the curriculum boundaries, gate counts and continuity; recover by
   reversing after wall and barrier contact. Verify short, sustained, repeated
   and simultaneous contacts, timeout, retargeting, reward accounting,
   fallback gaps, TD boundaries and no reward leakage across resets.
5. Tiny CPU smoke study through all five paths with a deterministic stub,
   then actual CUDA acceptance with frozen assets and scored camera images.
   Inject interruptions during a branch, action receipt, scoring, replay fit,
   eviction and report refresh. Compare recovered IDs, counters, learner,
   archive and summaries with uninterrupted execution. Never conflate
   deterministic numerical replay with identical real-time scheduling.

### Phase 1: Resource Pilot And Calibration

Use disjoint development seeds. Profile ordinary and tilted action delivery
on easy, blocked and recovery cases, including live Qwen, coach, reward
scoring, populated replay, storage, evaluation and plotting. Confirm the
one-second cadence remains viable. Retain Fix 12's engineering tests: aim
for service p95 at most .8 s, allow up to .95 s with p99 below 1 s and
non-startup fallback at most 1% on the readiness panel. Exercise the live
watchdog, including repeated misses. Reuse identical encodings across
proposals; do not freeze the car while thinking. Repair invalid timing or
stale commands before interpreting a behavioral comparison.

Publish timings, forecast, storage headroom and example trajectories
immediately. Use development replay snapshots spanning cold and populated
buffers, varied scene classes and guidance states. Use **no final evaluation
layouts** for the bank, scoring calibration, simulator tuning or recovery tests.

**Match the opportunity to explore.** On identical cached proposal sets
and anchors at full tilt, set each $s_X$ from the pooled positive score
distribution (start at its 95th percentile). Do not normalize by the best
score at each decision. Start at a maximum log-odds shift of $\log 4$,
corresponding to the original $p=.5,B=16$ example. For each method compute

$$
D_X(\eta)=\operatorname{mean}_{\text{development decisions}}
\sum_i p_{Xi}\log(p_{Xi}/b_i).
$$

Use the largest common attainable mean divergence up to .05 nats within
that cap, solving for each strength by bisection. Reuse C's settings for HC.
These are pilot settings, not theoretical optima. Check score ties,
saturation, effective proposal count, realized steering, reverse and motion
diversity, plus KL by stage. Equal conditional divergence need not mean equal
physical exploration. At low signal inspect prior dominance, scale, redundant
actions and bank coverage. Permit one bounded development-only correction
and report before/after. If a rule is still effectively constant, do not
switch off the other rule to obtain a vacuous match: retain the best valid
bounded settings, flag unmatched exposure or a degenerate contrast, and
continue. No outcome-based selection of a tilt on fresh trajectories.

### Phase 2: Does The Score Predict Useful Evidence?

This is a **development-only feasibility assessment**. A simulator can try
several paths from exactly the same instant; an embodied robot cannot.
Neither alternative transitions nor their labels may enter a main learner,
its EWC, its replay, its decision bank or a demonstration cache.

- Begin with **24** development situations covering both sides and a range of
  approach, passage, collision recovery and ball reacquisition problems.
  Extend to 36 only within the phase allowance. Include early and populated
  information states. Separate bank construction, calibration and audit seeds.
- Restore the same physical state, clock, pending commands, camera and
  language history, reference weights, replay, optimizer and RNG for each
  alternative. Validate a repeated ordinary branch. Score **before** seeing
  outcomes. Compare 3--5 distinct feasible candidates, including ordinary
  and score-favored draws. Deduplicate coincident choices and show ties.
- First vary one command, then use a common frozen feedback policy with
  paired exogenous randomness. On a subset also test a coherent 2--3
  interval maneuver, rechecking feasibility each interval. Observe up to
  ten simulated seconds or a true terminal event. Use a fixed horizon within
  each comparison. A local unjam or a clean passage is useful evidence even
  without a win. Distinguish observed discounted reward from any explicitly
  bootstrapped follow-on estimate. A diagnostic cutoff is not a failure.
- **Measure information, not just immediate reward.** On disposable copies
  compare a single eligible new TD observation per candidate from the same
  prior state. Run the same learner updates, including target interpolation
  and a fixed subsequent replay opportunity, for each candidate. Hold the
  background replay IDs and numerical draws fixed where applicable. Do not
  count several correlated return windows as independent evidence.
- On separate reusable development probes estimate action gaps by paired
  continuations under the same frozen policy. Compare predicted variance
  reduction with change in squared gap error, and predicted knowledge gain
  with improvement in the return of the preferred action. Report separately
  whether the **actor** moved toward the better action: compare its relative
  log densities for the probe actions under a fixed diagnostic variance and
  inspect its actual unassisted mean controls. Validate a subset closed-loop.
  Report the horizon, noise and coverage of these rollout references; they
  are not true optimal values. Do not use the fitted critic as its own judge.

Show ordinary versus preferred branches side by side, score versus realized
improvement, ranking agreement, critic swaps and adverse examples. Compare
fixed-disagreement rankings with a diagnostic that recomputes the minimum
after local perturbations. Label a failed prediction honestly; weak results
are evidence, not a reason to halt. Seal calibration, bank, source identities,
layout panels, learner recipe, scoring, numerical tolerances and phase budget
before the fresh block. Reset all development state.

### Phase 3: Five Embodied Learning Paths

Run one matched block serially on the same node. Predeclare order before
opening results; prioritize R, C, V, HR, HC for partial recovery. Restore the
identical initialization, empty online replay, neutral STM, targets, moments,
archive, instruction ledger and clocks independently. Verify initial
predictions and initial archive identity. Share named exogenous seeds for
layout sequences, coaching gates and proposals; separate streams for
resets, numerical draws, probes, replay, selection and evaluation. Pair by
acquisition or attempt index as appropriate, not by pretending different
policies visit identical states. Report differences in realized difficulty,
attempt lengths, exposure and recoveries.

**One path means one path.** Score proposed controls without stepping their
futures. Execute one, learn only from the resulting history and never fork,
rewind a mistake, inject a coach control, or select a more favorable start.
Recovery from software interruption restores committed work, not an extra
chance at the game. Preserve commands, actual actuator histories, all scored
frames, pending rewards and original transition IDs. Keep training and
evaluation simulator state separate.

**Observation checkpoints:** $n=0,256,512,1024,1536,2048$. Keep the existing
episode-ready labeling and ordered fitting. At an interior boundary save the
most recent causally available fitted policy at or before $n$, even if an
attempt is open. Evaluate that snapshot separately; never include a later
outcome in the 256 check. Record the physical count, latest fitted prefix,
accepted decisions and pending rows. Do not force an easier reset at a
checkpoint. At 2,048 stop collecting. Close any open prefix as an explicit
budget truncation, score only observed intervals, preserve the nonterminal
TD discount with the actual last observation, and finish eligible fits.
Do not issue another command, invent a timeout, learn from a future layout
or use a truncated Monte Carlo return as a complete target. A real terminal
event at the boundary still takes precedence.

**Unassisted panels:** evaluate both Initial A and Final A at every checkpoint.
Use eight new starts per difficulty at baseline and endpoint, the same first
four at intermediate checks. Share the baseline once only after proof of
identity. Pair all layouts across conditions and time. Use the common four
for longitudinal plots and all eight for paired endpoint tables. Keep
the original task deadline, failure rules, visual scoring and discounting.
No learner or acquisition updates, no new hints or residual coaching context,
no carryover between tests. Check hashes and training RNG before and after.
Save test rewards and behavior, not only training scores.

### Phase 4: Interpret The Pilot

**Lead with capability.** For each condition and both difficulties report
unassisted clean red-ball contacts out of starts, raw discounted task return
and their paired changes from initialization. A better shaped return alone
does not establish mastery. To understand a possible zero-success floor,
also report:

- **Clean passage:** fraction of initially blocked starts on which the whole
  vehicle clears the far side of the barrier without prior unsafe contact.
  Use a frozen footprint/plane rule and disclose blocked denominators.
- Failure modes: first contact type, timeout, clean closest approach, actual
  steering bouts, reversals, stalled time and action-delivery failures.
  During practice also show recovery after first contact, time to separation,
  clean versus recovered wins and number of resets. Show visual, contact
  and success reward components separately.
- Training and held-out task return, actor/critic loss components, TD residual,
  clipping, critic disagreement, archive health and replay utilization.
  Own-target losses are diagnostics, not a common navigation score.
- Gate opportunities, delivered and seen hints, effective coaching windows,
  time following corrections, and behavior after prompts disappear. A scheduled
  opportunity is not a delivered instruction or a minute of human work.

**Learning per observation.** Plot the same four-layout average unassisted
return and clean passage against fresh intervals. Report the trapezoidal
area divided by 2,048 for each common-panel curve, endpoint differences and
Initial-A retention. Also plot against simulated practice minutes and report
active compute separately. For an exploratory sample-equivalence reading,
use R's common-panel final return for C and V, and HR's for HC. Only if the
reference improved over its own start, report the earliest observed checkpoint
meeting that level and retaining it through the endpoint; otherwise label the
benchmark uninformative. Show the reference's own crossing alongside it.
No interpolation, extrapolated savings or forced crossing. Require comparable
clean performance and disclose retention differences before interpreting a
saving. Do not compare practice returns under recoverable contacts directly
with strict evaluation returns.

**Inference:** display paired per-layout outcomes, changes and denominators.
Any uncertainty over layouts is conditional on these particular fitted
policies. There is **one** learning history per condition. No population-level
significance test, no inference treating frames, replay visits, paired
branches, starts or successive checkpoints as independent trained agents.
Separate a promising observation, evidence for a mechanism and evidence for
economic substitution. A tie at zero successes is not substitution.

## Human-Readable Live Notebook

Publish `numerical_experiment/picar/plan22_results.ipynb` from the first
pilot onward. Follow the concise chronological style of Plan 21. The notebook
reads validated artifacts only: no training, model loading, rollouts, reward
scoring, downloads, heavy matrix work or implicit repairs.

1. **At the top:** motivation, last refresh, phase and condition, completed
   work/total, current acquisition and fit counts, charged/remaining hours,
   revised forecast and warnings. Immediately show the five-condition key,
   primary contrasts, training versus test rules and a plotted curriculum
   with difficulty, advice and creativity on labeled scales.
2. Resource measurements and the branching diagnostic first, including
   candidate diversity, matched exploration KL and predicted versus observed
   changes. Show the difference between an informative trial and a good
   immediate action with a concrete example.
3. Live outcome curves and compact paired tables, including the 256 check,
   training versus unassisted behavior and old-skill retention. Use distinct
   colors and line styles, shared legends, labeled reference lines and exact
   denominators. Define terms near the chart; no JSON, giant inventories or
   placeholder panels. Label partial data explicitly.
4. **Recordings:** short synchronized camera/top-down clips. Show current
   difficulty, exact guidance or its absence, chosen versus ordinary proposed
   control, actual control, score and tilt, contacts, recovery and outcome.
   Distinguish startup/fallback from instructions. Provide side-by-side
   development branches and a collapsible Markdown gallery organized by
   practice/test, condition, difficulty and outcome, up to three examples per
   available leaf. Include preselected early, middle and late practice clips,
   genuine turns and coached corrections, not only outcome-selected wins.
5. End with a candid answer to each comparison, limitations and any material
   repairs. Link large diagnostics separately. Publish atomically at phase
   changes, checkpoints and at least every 15 active minutes during long work.
   Use bounded incremental summaries, not repeated full archive scans.

## Wall-Clock Budget And Autonomy

The twelve sealed Fix 12 paths took 2.14--2.44 active hours each (mean 2.25)
for roughly 1,024 intervals plus evaluation. Allowing for the fixed panels,
the historical estimate is about 5.37 active seconds per additional interval.
It is not a measurement of Plan 22. Longer attempts, Qwen scoring, extra
panels, contact handling, candidate ranking and recordings can change cost.

| Phase | Active hours |
|---|---:|
| 0. Mathematical, simulator and recovery acceptance | 0.5--1.0 |
| 1. Resource pilot and calibration | 0.75--1.25 |
| 2. Counterfactual development assessment | 1.25--2.25 |
| 3. Five paths with scored evaluations | 19.0--21.5 |
| 4. Audit, analysis, final report | 0.5--1.0 |
| **Expected total** | **22--27** |
| **Hard ceiling including failed attempts and recovery** | **28** |

Use a persistent active wall-clock ledger, charging CPU/GPU tests, pilots,
failed versions, reruns, reporting and recovery once in elapsed time. Exclude
authoring and user pauses. Protect the last hour for audit, publication and
orderly shutdown. Forecast training, evaluation, rendering, scoring and disk
separately after the pilot and after each path. Check free space and projected
growth before admission, maintain a free-space reserve and disclose any
external artifact root. Never hard-code a personal path.

After execution authorization, Sol may proceed through all phases without
review gates. Optimize I/O and batching, trim optional clips or diagnostic
repetitions first, and use the lower end of the branch allocation when needed.
Before fresh work only, if necessary reduce the common longitudinal panel
from four to three starts per difficulty **uniformly**, retaining eight at
both endpoints and all checkpoints. Record the allocation and reason before
seeing outcomes. Preserve the five conditions, 2,048-interval target, coaching
schedule, observation boundary and test rules. If the block cannot fit,
report the forecast and leave valid work resumable rather than exceed the
cap or claim a partial comparison is complete.

Weak scores, poor calibration, a zero-win curve or unfavorable results merit
warnings and interpretation, not automatic stops. Repair engineering or
mathematical defects under a new version, test and document the impact in
the notebook. Never pool incompatible results. Stop affected work for invalid
pairing, leakage, nonfinite predictions, corrupted state or unsustainable
action delivery if a valid repair cannot be made within budget.

## Remote Execution And Recovery

- Implement a versioned CLI and smoke config. After authorization run in
  detached `tmux` session `plan22` using the project virtual environment.
  Verify CUDA, sole writer, durable log, first checkpoint and autonomous
  phase transitions. Publish tested start, attach, status, graceful stop,
  `--resume` and report-only commands in `numerical_experiment/picar/PLAN22_HANDOFF.md`.
  A disconnected editor must not own the job; a reboot still needs resume.
- Store versioned units under `cache/numerical_experiment/picar/plan22/`.
  Record resolved config, stable hashes, source and parent identities,
  git revision/dirty state, schema versions, environment/device/dtype, clocks,
  condition, replica, independently named seeds and completion status.
  Separate development, frozen decisions, fresh data, media and audit.
- Use temporary writes, checksums, flush and atomic publication. Keep a
  previous verified recovery point, append-only acquisition IDs and a single
  writer lock. A `COMPLETED` unit is immutable. On resume validate identities,
  seals and the latest journal; do not overwrite a completed path, replay a
  hint, charge a contact twice, duplicate evidence or retire a row twice.
- Save simulator event log and clocks, collision state, controller receipts
  and in-flight work, causal context, hint ledger, selection seeds and
  proposals, scored-frame cursor, replay and pending labels, model/targets,
  optimizer, EWC, STM, admission/eviction IDs, evaluation cursor, budget and
  all RNG states. Rebuild design precision deterministically from verified
  records. Poll stop requests between bounded operations. On pause or
  completion leave current ownership, last verified checkpoint, remaining
  budget, next action and any known limitations in the handoff.

## What Remains Deferred

**Embodiment is the dividing line.** An agent may retain demonstrations
actually collected on a robot. The cost of obtaining and storing them still
matters. A permanent library containing alternative futures generated from
the same simulator states grants access a single embodied robot does not have.
That version of P is a feasibility benchmark only. Before claiming practical
savings, return to a single path, charge demonstrations, human monitoring,
resets, interventions and standby explicitly, and evaluate a standard
coaching reference H. No such library is accessible to the five agents.

A later comparison should consider FastRLAP-style prior-data replay, a
conventional directed-exploration baseline and selective requests for help,
with fresh matched blocks if the pilot warrants them. No new Plan 19 fix,
hardware trials or additional research plan is authorized here.

## Research Connections

- [Pukelsheim, On c-Optimal Design Measures](https://www.math.uni-augsburg.de/htdocs/emeriti/pukelsheim/1981a.pdf)
  and [Dette et al., Optimal Designs for a Class of Nonlinear Regression Models](https://arxiv.org/abs/math/0503677):
  the contrast-precision motivation and its local nonlinear setting.
- [Xu, Honda and Sugiyama, LinGapE](https://proceedings.mlr.press/v84/xu18d.html):
  a measurement can clarify the gap between two other alternatives.
- [Frazier, Powell and Dayanik, correlated knowledge gradient](https://people.orie.cornell.edu/pfrazier/pub/CorrelatedKG.pdf)
  and [Ding et al., selection with covariates](https://arxiv.org/abs/1906.05098):
  value future choices, not raw novelty. Their guarantees do not transfer
  automatically to changing neural critics.
- [Nair et al., AWAC](https://arxiv.org/abs/2006.09359) and
  [Optimistic Actor-Critic](https://papers.neurips.cc/paper_files/paper/2019/hash/a34bacf839b923770b2c360eefa26748-Abstract.html):
  distinguish the learner from the off-policy exploration rule.
- [FastRLAP](https://proceedings.mlr.press/v229/stachowicz23a.html),
  [RLPD](https://proceedings.mlr.press/v202/ball23a.html) and
  [PVP4Real](https://metadriverse.github.io/pvp4real/): practical alternatives
  involving demonstrations, autonomous recovery or direct intervention.
  [Mirchandani et al.](https://arxiv.org/abs/2411.01813) motivate measuring
  the price of human help rather than assuming autonomy wins.

## Closeout And Limitations

**Decision: close this pilot without another learning run.** The sealed
`creativity-v2` campaign passed its final audit: five paths, 10,240 fresh
intervals and 22.95 active hours. At the endpoint **every condition scored
0/8 clean wins on Final A**. Even the agents that cleared the barrier then
hit a wall. C won two obstructed Initial A layouts versus none for R, but
that lead did not transfer to Final A. There was one matched learning block,
not five replications of a treatment. We cannot infer sample savings, coaching
substitution or equivalence of the methods.

### How Much Did Creativity Change Practice?

The notebook's 0.0213 nats is the **development** mean proposal KL, not
the strength delivered during learning. A post-run audit of the saved
practice decisions found:

| Rule | Mean KL, first 512 intervals (nats) | Changed selections / accepted decisions, full path |
|---|---:|---:|
| C | 0.000784 | 24 / 1,955 |
| V | 0.000158 | 9 / 1,955 |
| HC | 0.000489 | 10 / 1,954 |

Average the recorded conditional KL over decisions before the scheduled
fade. Count a change when `chosen` differs from `ordinary` in the same
interval's `timing.creativity` record: same policy state, 16 candidates and
uniform draw. This is a local comparison, not a replay of how an independent
ordinary learner would have evolved. The fixed score scales gave very little
separation as replay filled. The scheduled fade alone cannot explain it.

The development branches also gave little support for the scoring model.
Predicted precision gains agreed with the observed ordering of squared gap
error improvements in 70/144 within-situation comparisons. The measured
preferred-action return gain was zero for all 96 candidate updates, so
the decision-gain ranking could not be assessed. These are dependent probes,
not independent trials or proof that a better calibrated score would work.

### Which Maneuvers Were Available?

- In 3,714 of 4,664 decisions immediately following an interval with unsafe
  contact, **none of the 16 candidates commanded reverse**. This pools all
  five paths and maps each proposal through the actual control calibration.
  A more decisive selector cannot pick an absent maneuver.
- The car spent 43.7% of simulated practice time in unsafe contact. Of 407
  episodes with unsafe contact, eight separated and subsequently cleared
  the barrier for the first time; none recovered to win. All 42 practice
  wins came from episodes starting before interval 1,024.
- Across the 40 strict Final A endpoint attempts, 25 never commanded even
  one degree of steering outside startup/fallback. Passing the barrier alone
  was not evidence of deliberate navigation.

**Next question.** Can a small action-conditioned visual representation
distinguish the consequences of alternative maneuvers on unfamiliar layouts?
The failed navigation does not identify a representation defect. The 463
practice episodes share only 94 layout seeds; keep repeated seeds together
in any offline split and reserve new layouts for testing. Do not treat stale
contact frames as independent recovery examples. If revisiting creativity,
first verify physically distinct proposals, short coherent maneuvers and
realized selection strength with populated replay. Report all three during
development and learning, not just calibration. Preserve this run unchanged.
