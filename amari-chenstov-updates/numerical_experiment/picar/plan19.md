# Implementation Plan 19: Sample-Efficient Continual PiCar Learning

**Motivation:** find practical ways to keep learning when new experience,
replay memory, GPU memory, and update time are scarce. The MNIST studies,
especially Plan 15, motivate an STM/LTM architecture that can save new samples
without requiring indefinite replay. Robotics is the next test of that idea:
does it help a language-conditioned controller adapt to continuous changes
while retaining a useful earlier capability? Statistical efficiency and
computational efficiency are both objectives. A smaller training loss, a
better Fisher estimate, or a more attractive theoretical interpretation is
not sufficient evidence of practical success.

**Status:** Phase 0 bounded implementation acceptance passed on 2026-11-09:
280 tests, paired CPU smoke/recovery, and actual quantized-Qwen CUDA checks.
Phase 1 diagnostics and two Fix 1 passes are recorded. Native/split parity,
revised instruction contrasts, and short cooperative timing pilots pass;
navigation and reward readiness remain unresolved. **Phase 1 Fix 2** is now
implemented and its bounded diagnostics are complete. Generated rewards are
valid but coarse; ported Qwen reached the ball in 3/6 unobstructed trials and
the obstacle task achieved 0/12 across two interfaces. Both real-time student
pilots had zero non-startup fallbacks. These are readiness checks, not learning
results. The versioned task/reward revision leaves earlier artifacts intact.
Phases 2--5 and physical robot motion have not started. Revised conditional
whole-study forecasts are 21.4--30.8 h nominal, or 11.6--17.2 h at the smaller
permitted size. Task readiness is not yet established; neither forecast is
authorization to proceed. See the Phase 1 execution
record and `PLAN19_HANDOFF.md` for findings and recovery notes. The theory below is
provisional and belongs here until
experiments establish its value. Do not modify
[`mathematical_overview.ipynb`](../../mathematical_overview.ipynb).

**Latest check-in:** Phase 1 Fix 3 completed on 2026-11-11. The corrected
`fix3-v2` campaign transferred an approach skill and completed two student
pilots, but neither improved on the hard fixed layouts. The earlier saturated
reward interface remains preserved. Full STM comparison readiness is unmet;
later phases and physical motion remain pending. See the Fix 3 execution record.

**Report:** `numerical_experiment/picar/plan19_results.ipynb`, created during
implementation. Follow the concise, visual reporting style of Plan 13:
progress near the top, phases in chronological order, and a conclusion at the
bottom. The notebook reads artifacts only.

**Planning update (2026-11-14):** Phase 3 Fix 1 is complete. The new
[Phase 3 Fix 2](#phase-3-fix-2-curvature-aware-updates-and-solver-cost-2026-11-14)
below proposes a bounded comparison of centered proximal updates and a lagged
EWC anchor, including one versus three optimizer steps and measured compute
cost. It is drafted for review, not launched. The earlier status paragraphs
and execution records remain historical; Phase 4 remains deferred.

**Planning update (2026-11-17):** Fix 2 is complete. The new
[Phase 3 Fix 3](#phase-3-fix-3-six-example-visual-rewards-and-reward-scale-pilot-2026-11-17)
proposes a six-example frozen-Qwen evaluator and a bounded comparison of linear
and signed-quadratic rewards. It preserves the repaired optimizer, rebuilds
reward-compatible initialization from saved stationary demonstrations, and requires
held-out reward recording. This is a draft for review, not execution approval;
Phase 4 and physical motion remain deferred.

**Execution update (2026-11-17):** Fix 3 is authorized with a 12-hour additional
active-compute limit. Implementation/recovery acceptance passed 287 tests;
the actual frozen-Qwen input/response parity check passed. The new campaign
is re-scoring 659 unique stationary images before reward-compatible fitting.
The canonical notebook contains current Fix 3 progress and preserves prior
history. See the Fix 3 execution recipe and `PLAN19_HANDOFF.md` for restart.

**User-requested pause (2026-11-17):** Fix 3 is now cleanly stopped and the GPU
is released. One linear pilot is sealed; its paired signed-square pilot is
checkpointed at 544 captured transitions. Both initializers, initial panels,
and readiness checks are complete. The twelve-hour ledger is at 5.200 h.
Do not resume until requested; the detailed pause record and restart command
are below and in `PLAN19_HANDOFF.md`. Earlier status entries are historical.

**Resumption update (2026-11-17):** the user requested continuation. Recovery
checks pass. A separate operational wrapper pins the exact original theory
snapshot, because the user added STM theory to the live notebook while paused.
It preserves that update, records both document versions, and leaves numerical
sources, run identity and settings unchanged. See the Fix 3 resumption record.

**Fix 3 closeout (2026-11-17):** all four pilots are sealed and the GPU is
released. Charged runner compute is 7.9385 h of the authorized twelve hours.
Neither reward recipe established B success; final A success averaged 22.5%
linear and 20% signed square, versus 25% initially. The notebook and detailed
execution closeout below preserve the negative result and its qualifications.
Phase 4 remains deferred; unused budget is not automatic authorization.

**New draft (2026-11-19):** [Phase 3 Fix 4](#phase-3-fix-4-staged-a-to-b-learning-and-predictive-loss-2026-11-19)
repairs the mismatched curriculum clocks, provides substantially more learning
experience, restores the FD-versus-control comparison with linear rewards,
and requires held-out NLL. Its matching transition diagram is also in the
notebook. This is for review only; no Fix 4 compute is authorized.

**Execution authorization (2026-11-19):** the user approved Phase 3 Fix 4 and
its **28 additional active-hour ceiling**. Implementation, bounded acceptance,
resource/retention calibration and both paired development seeds are now
authorized. This supersedes the draft-only status above and within the
original amendment; it does not authorize Phase 4 or physical robot motion.
The 2,048-interval schedule remains provisional until the resource pilot.

**Operating model:** Phase 0 uses Astra 6 Extra High for the numerical slice
and Sol 6.1 Extra High for the surrounding implementation, integration, and
operational tests. Prefer Sol as the coordinator, with bounded Astra
assignments rather than Astra supervising every engineering step. Sol then
profiles, calibrates, runs, repairs, and closes out the experiment. Explicit
sub-agent model selection avoids requiring the user to switch models between
assignments. Record material mathematical or experimental changes explicitly.

**Resources:** aim for 20 cumulative active wall-clock compute hours, but
reforecast after profiling rather than promising an unmeasured VLM runtime.
The current planning range is 15--33 hours, excluding implementation labor.
An extension requires approval; the user's willingness to revisit the budget
is not an unlimited allocation. Use an external archive root supplied as an
argument, with a bounded local working set. See the resource table below.

## Research Question And Boundaries

At comparable retention and with the same model capacity and replay resources,
does age-dependent STM finite-difference KL regularization reduce the new
robot experience needed to acquire a changed task? What additional compute,
latency, and memory does that saving require?

Start with one task, one smooth outward-and-return drift schedule, and two
training conditions. Do not combine this first robotics study with LFUs,
adaptive $\pi$, multiple curvature estimators, or a large architecture search.
They remain possible later extensions, not prerequisites for useful results.

| Condition | Replay and diagonal LTM EWC | Trainable LTM and STM banks | STM FD-KL |
|---|---|---|---|
| Replay/EWC control | Yes | Yes | $\lambda_{\mathrm{FD}}=0$ |
| STM FD | Yes | Identical capacity | Development-calibrated positive strength |

The control has the same extra parameters as STM FD. It is not a smaller
LTM-only network. A frozen initial student is an evaluation reference; Qwen
and a scripted geometric controller provide readiness diagnostics, not extra
full-budget training arms. Report neither as an equal-cost learning control.

Internal precedents are [Plan 15](../../mnist_experiment/plan15.md) for the
STM comparison and sample-efficiency analysis,
[Plan 18](../../mnist_experiment/plan18.md) for memory-block interpretation,
and [Plan 13](../../mnist_experiment/plan13.md) for readable reporting.
Their effect sizes are motivation, not forecasts for this changed task.

Development-only retention calibration is mandatory. Preserve a failed
calibration as an informative trade-off, but do not turn it into a claim of
sample savings at equal retention. A useful negative or qualified result is
preferable to an apparently strong result with an uncontrolled old-task gap.

### Provenance And Deliberate Changes

This plan uses the supplied *PiCar continual-learning handoff* as design input,
not as executable instructions. Its ZIP SHA-256 is
`980eb641d10a0187690609ee96c6674b18f24c2f4def5ccbb0b141a650fbe46a`.
The inspected `kl-projection` checkout was at commit
`b0bdccae09ebb60ddabbf30fa63c87da20007150`.

The discussion supersedes several original handoff choices:

- Use continuous texture and steering-response changes, not an abrupt A/B switch.
- Preserve the eight-action to four-control weighted mapping, including camera controls.
- Let Qwen collect the initial demonstrations; distill once, then let the LSTM controller learn online.
- Give the LSTM an actually language-conditioned transformer feature, not only a visual/action prefix.
- Restrict transformer adaptation to top-$L$ blocks; profile actual activation memory.
- Replace the legacy composite actor/critic objective with the explicit likelihood below.
- Maintain simulator and physical backends under one interface, including robot-side safety software.
- Run physics independently of inference and optimization; account for delayed commands.

This is a new robotics specification. It does not revive the retired synthetic
Gaussian auxiliary-score experiment. The conditional Gaussian below models
action coordinates in a specified likelihood; it does not assume arbitrary
auxiliary scores are Gaussian.

## Theory: A Likelihood-Based RL Update

### What This Construction Claims

The goal is an actor/critic data loss that **is** a normalized conditional
negative log likelihood, not a claim that an arbitrary RL loss eventually
becomes one after enough optimization. Advantage-weighted regression provides
the algorithmic starting point: use returns to weight regression onto
experienced actions. Control-as-inference and maximum-a-posteriori policy
optimization provide related probabilistic perspectives. The particular joint
model and derivations below are this plan's construction, not a theorem
attributed to those papers. [AWR][awr] [Control as inference][inference]
[MPO][mpo]

There are three distinct statements to keep separate:

1. The proposed data objective is exactly a likelihood objective for a stated working model.
2. Its action update has a local policy-improvement interpretation under additional assumptions.
3. Classical likelihood efficiency requires still stronger local modeling, dependence, and identifiability assumptions.

Statement 1 does not establish statements 2 or 3 automatically. In particular,
more data does not make a misspecified working model correct. EWC, ridge, and
STM penalties are explicit additions to the data NLL, not hidden likelihood
terms or components of reported predictive NLL.

### Observations, Actions, And Returns

Let $h$ be the recorded information available before an action: camera history,
timestamped language events, executed action history, recurrent context,
elapsed time, and remaining task time. It excludes future rewards and
privileged simulator state. A trainable feature extractor may encode $h$;
the raw history is the conditioning observation, not a frozen learned feature.

Represent the eight action probabilities with seven identifiable logits:

$$
z\in\mathbb R^7,\qquad q(z)=\operatorname{softmax}(z_1,\ldots,z_7,0),
\qquad u(z)=\sum_{i=1}^8 q_i(z)v_i\in\mathbb R^4.
$$

Here $v_i$ is the calibrated primitive control vector for pan, tilt, steering,
and drive. The backend executes $u(z)$, not a sampled categorical primitive.
During training, exploration samples $Z\sim N(\mu_\Theta(h),\Gamma)$ before
this deterministic mapping. $\Gamma$ is fixed after development. Record the
actual sampled $z$, requested vector, executed vector, and behavior density.
Deterministic evaluation uses $z=\mu_\Theta(h)$. Safety intervention is part of
the recorded environment response, not a reason to relabel a requested action
as though it had never occurred.

Seven logits remove the softmax common-offset ambiguity, but the map into
four physical controls is still many-to-one. Retaining the actual sampled
logits makes the declared likelihood well-defined; it does not make all
logit changes physically meaningful. Report control-space changes and the
local sensitivity of the mapping alongside logit-space KL. Treat wasted
regularization in physically redundant directions as a possible limitation,
not evidence of useful retention.

Use observed finite-horizon returns, initially without bootstrapped targets.
Discretize the known bounded return range into $K$ bins with representatives
$g_j$ and observed label $J=j$. The return head predicts
$c_\Theta(j\mid h)$, with value $\sum_j g_j c_\Theta(j\mid h)$.
Categorical return distributions have a distributional-RL precedent; this plan
does not silently inherit C51's Bellman projection or control algorithm.
[Distributional RL][distributional]

Start with $K=21$; check $K=41$ on development artifacts. Derive the range from
the actual reward and horizon, not empirical extrema that silently clip new
returns. Quantization error in a return is at most half a bin width when the
range is respected. Refining bins reduces that error, not critic estimation
error or all RL approximation error.

Record a lagged baseline $b(h)$ at action time, before its outcome is known.
For fixed temperature $\tau>0$, define

$$
w_j(h)=\exp\!\left(\frac{g_j-b(h)}{\tau}\right)>0.
$$

Baseline values, bin edges, temperature, and the positive-definite action
scale $\Sigma_A$ are fixed conditioning data for a likelihood fit. They are
not differentiated through. Do not recompute historical baselines or retired
weights after a model update. A numerical log-weight cap is permissible only
as an explicit, frozen development choice; report its hit rate and qualify
the policy-gradient approximation below if clipping is active.

### One Normalized Joint Model

With $d_z=7$, use

$$
p_\Theta(j,z\mid h)
=c_\Theta(j\mid h)\,
\mathcal N\!\left(z;\mu_\Theta(h),\frac{\Sigma_A}{w_j(h)}\right).
$$

It integrates to one because each conditional Gaussian integrates to one and
$\sum_j c_\Theta(j\mid h)=1$. Its negative log likelihood is

$$
\begin{aligned}
\ell_\Theta(h,j,z)
&=-\log c_\Theta(j\mid h)
+\frac{w_j(h)}2
(z-\mu_\Theta(h))^T\Sigma_A^{-1}(z-\mu_\Theta(h))
+k(h,j),\\
k(h,j)
&=\frac{d_z}2\log(2\pi)+\frac12\log\det\Sigma_A
-\frac{d_z}2\log w_j(h).
\end{aligned}
$$

Thus the actor's weighted quadratic and the critic's categorical cross-entropy
are exactly one joint NLL up to a parameter-independent term. No arbitrary
trainable actor/critic weight is added outside this model. $\Sigma_A$ provides
a declared, development-calibrated relative scale. Shared actor/critic
features do not invalidate normalization.

Interpretation: conditional on an observed history, higher-return actions are
modeled as more concentrated around a preferred command. This is a statistical
factorization, not a causal claim that a future return generated an action.
The joint model is also **not** the Gaussian exploration distribution. They
serve different purposes and need separate names and metadata.

The single-center action model can be inadequate for genuinely multimodal
choices, such as passing an obstacle on either side. Include recent chosen
direction and executed history in $h$, inspect averaged-command failures, and
retain this limitation. Do not introduce a mixture policy mid-confirmation
without a new likelihood, KL implementation, and versioned comparison.

### Why The Actor Step Can Improve Return

For an unrestricted conditional mean and frozen weights, population weighted
regression gives

$$
\mu_{\mathrm{new}}(h)=
\frac{\mathbb E[w(J,h)Z\mid h]}{\mathbb E[w(J,h)\mid h]}.
$$

Suppose data at this history were generated by Gaussian exploration
$Z\sim N(\mu,\Gamma)$, continuation behavior is held fixed, return is bounded,
and weights are not clipped. Expanding in $1/\tau$ gives

$$
\mu_{\mathrm{new}}-\mu
=\frac{\operatorname{Cov}(Z,g_J\mid h)}{\tau}
+O(\tau^{-2}).
$$

For $\mathcal J_h(\mu)=\mathbb E[g_J\mid h,Z\sim N(\mu,\Gamma)]$, the
Gaussian likelihood-ratio identity gives

$$
\operatorname{Cov}(Z,g_J\mid h)=\Gamma\nabla_\mu\mathcal J_h(\mu).
$$

Consequently the leading displacement is a positive-definite preconditioned
ascent direction, with local leading improvement proportional to
$\nabla\mathcal J_h^T\Gamma\nabla\mathcal J_h/\tau$ when a smooth local
expansion applies. This argument concerns the binned return; fine bins
approximate the original bounded return. The baseline cancels from the
conditional weighted mean when it is an action-independent constant at $h$.

This is a local argument for the weighted-regression mechanism, not a global
RL convergence guarantee. Parameter sharing, finite samples, stale behavior
mixtures in replay, finite temperatures, safety saturation, regularization,
and incomplete optimization can all change the result. Log the behavior
version and action coverage. In particular, fitting returns from old policies
does not create a certified current-policy critic for unobserved actions.

The Gaussian-behavior calculation and the working-model correctness
assumption are separate idealizations; do not claim the collected joint data
must simultaneously satisfy both exactly.

### The Single Fisher And A Cheap Exact Predictive KL

Use scores $s=\nabla_\Theta\log p_\Theta$ and loss gradients
$g=\nabla_\Theta\ell=-s$. The intended Fisher remains the model-induced
quantity $\mathcal I(\Theta)=\mathbb E_\Theta[ss^T]$. At a fixed recorded
conditioning history, write its integrand $F_h$ as

$$
F_h(\Theta)=
\sum_j c_j\,\nabla\log c_j\nabla\log c_j^T
+\overline w_\Theta(h)\,J_\mu^T\Sigma_A^{-1}J_\mu,
\qquad
\overline w_\Theta(h)=\sum_j c_jw_j.
$$

The actor score has zero conditional mean at each $j$, so its cross terms
with the categorical score vanish under the model, including when their
parameters overlap. LTM and STM Fisher blocks are coordinate blocks of this
one matrix, not different Fisher estimands. History sampling approximates the
conditioning average. Changes in visitation, behavior, or a weight recipe
are not derivatives with respect to $\Theta$ at fixed history.

For two parameter values sharing the same conditioning design,

$$
\operatorname{KL}(p_\Theta\Vert p_{\Theta'})
=\operatorname{KL}(c_\Theta\Vert c_{\Theta'})
+\frac{\overline w_\Theta(h)}2
\|\mu_\Theta(h)-\mu_{\Theta'}(h)\|_{\Sigma_A^{-1}}^2.
$$

This is exact for the declared joint model. It needs neither a dense Fisher
matrix nor action samples. The reverse KL uses the other categorical
distribution and its corresponding $\overline w$. Use this formula for STM
finite differences, and test it against numerical/model-sampling references
on a tiny network before using the VLM.

For the eviction Fisher diagonal, a small model can sum output-Jacobian
contributions exactly. Production may use model-sampled per-record scores:
sample $j$ from $c_\Theta$, then $z$ from its conditional Gaussian, detach both
synthetic labels, and differentiate their log likelihood. Average squared
per-record scores, never the square of a batch-mean score. Compare one, two,
and four model-label draws in a bounded pilot. Use the same estimator in
both conditions. Do not replace the Fisher by squared gradients of the
regularized training objective or by an unlabeled empirical-Fisher shortcut.

No full eigendecomposition, parameter Hessian, or dense Fisher is required.
If an implementation still needs one, stop and reconcile that change with
these formulas before running it.

### Statistical Scope, Dependence, And Sample Counting

The likelihood framing permits classical local reasoning when the working
model is locally adequate, the relevant directions are identifiable,
conditional scores are suitably centered, moments exist, dependence is
controlled, and optimization approximates the intended solution. EWC and
STM penalties then define a regularized likelihood problem; they do not
magically preserve unregularized MLE efficiency.

LoRA factor gauges and redundant physical effects can make parameter Fisher
matrices singular. Fix the factor scaling convention, avoid inverse-Fisher
claims on the full raw parameterization, and evaluate functional predictions.
Do not claim a LAN approximation merely because external drift is smooth;
measure changes in predictive distributions and update adequacy.

An individual transition is a legitimate observation even when adjacent
transitions are dependent, just as observations in a time-series likelihood
remain observations. It is not automatically an independent observation.
Keep these counts separate:

- **New experience:** unique acquired transitions, counted once.
- **Replay exposure:** repeated uses of those transitions in optimization.
- **Sequence context:** supporting frames/actions needed to interpret a transition.
- **Independent uncertainty units:** fresh paired learning replicas, not replay draws or video frames.

Report return/score autocorrelation and an explicitly diagnostic correlation
length if estimable. Do not advertise an iid effective sample size obtained
by counting replay draws. Formal inference uses paired replica outcomes;
episode dependence remains inside each replica.

A sandwich covariance is not part of the initial implementation. Normalized
likelihoods do not remove misspecification, but adding a difficult covariance
estimator is not required for the primary applied comparison. State the
model-based Fisher interpretation and use replica-level uncertainty. Revisit
robust covariance only if a specific calibration failure makes it useful.

## STM, LTM, And Retirement

### Parameterization

For each selected transformer linear map, use parallel additive adapters:

$$
W_{\mathrm{eff}}=W_0+s_LB_LA_L+s_SB_SA_S.
$$

$W_0$ is frozen and quantized where supported. The LTM and STM factors are
separate trainable banks. This is not LoRA recursively applied to another
adapter. Keep factor scales, initialization conventions, placement, and
parameter ordering fixed after development. Do not merge, rebalance, or reset
adapters in the middle of a trajectory.

The small LSTM's dense recurrent and readout parameters are LTM. Add STM
low-rank contributions to declared gate/projection/readout matrices, with
tests against the equivalent dense effective matrices. The initial candidate
is rank-one STM and rank-four LTM transformer adapters; profile alternatives
as described below. Both conditions have every declared trainable coordinate.

All ordinary likelihood gradients from replay may update both banks. EWC
protects only LTM. STM FD gradients may update every parameter on which that
penalty actually depends, including LTM; do not detach LTM merely because
the finite-difference displacement is in STM coordinates.

Two parallel low-rank banks can represent more than the LTM bank alone. This
is controlled by the matched-capacity comparison, not denied by terminology.
Lower STM sensitivity is a diagnostic, not proof that information has moved
into a uniquely identifiable LTM representation. [LoRA][lora]

### Objective And Age-Dependent FD

At an optimization event, let $B$ contain newly labeled, not previously fitted
transitions and $R$ the eligible replay sample. Do not include a record in both
roles in that event. Use equal weights on their mean NLLs when both exist;
use the available mean when only one exists. Sleep uses the replay mean.
Record these cases explicitly because returns arrive after actions.

With LTM anchor $a_t$, archived diagonal $D_t$, and fixed adaptation weight
$\pi_0$, set $\omega=(1-\pi_0)/\pi_0$ and optimize

$$
\mathcal L_t(\Theta)=\mathcal L_{\mathrm{data},t}
+\frac{\omega}{2}(\Theta_L-a_t)^TD_t(\Theta_L-a_t)
+\mathcal R_t(\Theta)+\lambda_{\mathrm{FD}}\mathcal C_t(\Theta).
$$

Use the existing scale-normalized ridge convention explicitly:
$s_t=\operatorname{tr}(D_t)/d_L$, $\kappa_t=c_r\max(s_t,s_{\min})$, and

$$
\mathcal R_t=\frac{\omega\kappa_t}{2}
\left(\|\Theta_L-a_t\|^2+
\|\Theta_S-\Theta_{S,t}^{\mathrm{preupdate}}\|^2\right).
$$

Record the numerical floor $s_{\min}$ separately from statistical ridge.
Freeze the pre-update anchor across all optimizer iterations of that event.
No implicit AdamW decay may duplicate this penalty. Ridge and all objective
weights are visible in the recipe and notebook settings.

For replay item $i$, let $a_i\in[0,1]$ be its clipped age since arrival divided
by replay capacity, measured in newly acquired transitions. Let $E_Sv$ embed
a probe into STM coordinates, with $\mathbb E[vv^T]=I_{d_S}$. Define

$$
\Theta^\pm=\Theta\pm\frac{\epsilon}{2}E_Sv,
\qquad
\Phi_i(\Theta,v)=
\frac{\operatorname{KL}(p_{\Theta^+}\Vert p_{\Theta^-})+
\operatorname{KL}(p_{\Theta^-}\Vert p_{\Theta^+})}{\epsilon^2},
$$

$$
\mathcal C_t=\frac{1}{|R|d_S}\sum_{i\in R}a_i^2
\frac1P\sum_{p=1}^P\Phi_i(\Theta,v_p).
$$

The histories and weight recipes are the same at both endpoints. For smooth
models, the probe expectation approaches
$\operatorname{tr}(F_{h_i,SS})/d_S$ as $\epsilon\to0$. This is sensitivity in
the declared fixed adapter coordinates, not a gauge-invariant count of stored
observations. Use functional STM perturbation and prediction diagnostics too.
Freeze probes within an optimizer event; draw them from a named RNG stream.
Validate half/double step sizes, quantization resolution, and both-endpoint
autograd. Do not silently substitute directional KL or a detached endpoint.

### What Enters EWC

An online observation enters the LTM archive **once, on retirement from
eligible replay**, after its return label and last permitted replay use.
Neither repeated replay, reward completion, nor sleep creates a second
admission. Initialization has a separate ledger distinguishing observations
already retired from those still in the initial buffer.

Start with direct diagonal EMA, not LFU transport. With $e$ newly retired
items and nominal arrival unit $m_0=1$ transition,

$$
\eta_e=1-(1-\pi_0)^{e/m_0},\qquad
D_{t+1}=(1-\eta_e)D_t+\eta_e\widehat F_{LL,\mathrm{evicted}},
\qquad a_{t+1}=\Theta_L^{\mathrm{accepted}}.
$$

Do not recenter or update the archive if $e=0$. Store the resolved aggregation
rule when several retirements occur together. Evaluate their Fisher at the
accepted parameter value and their frozen conditioning recipes. This is an
online-EWC approximation, not the exact old-data likelihood Hessian or an
exact sufficient statistic. The fixed starting choice is $\pi_0=.025$;
development may choose a common alternative, never an adaptive rule in this
study. [EWC][ewc]

Keep the original parameter-learning process distinct from maintenance of
the Fisher summary. This plan explicitly omits LFUs; it does not implement
only part of $C+R$ and call it a full LFU.

## Shared Robot Interface And Deployment

### Small Interface Below The Learner

Define backend-neutral observation, command, and receipt schemas. Implement
the same contract for a simulator and a physical PiCar client. Required fields
include schema version, run/session ID, monotone command sequence ID, capture
and receipt timestamps, observation ID, bounded four-control vector, command
duration/expiry, executed controls, and safety status. Simulation-only reset
and privileged diagnostic state belong in a separate administrative interface.

Use explicit units and semantics. Camera absolute angles versus increments,
steering angle versus normalized command, drive speed versus drive duration,
and neutral values must not depend on the backend. The old controller's
nonzero-steering/zero-drive side effect must not silently move the new robot.
Resolve it in a calibrated mapping and version the intentional behavior change.
Do not assume zero is a safe neutral value for an absolute camera servo.

Preserve the existing eight primitives and probability-weighted mapping from
`src/picar_kl/actions.py`; port it with a golden mapping test, then apply one
explicit physical-unit calibration. Applying a mixture and sampling a
primitive are different experiments. Validate forward, reverse, stop, camera,
and steering combinations, including opposing actions that cancel.

The legacy normalized vectors, before physical-unit calibration, are:

| Primitive | Pan | Tilt | Steering | Drive |
|---|---:|---:|---:|---:|
| `drive-left` | 0 | 0 | -1 | 1 |
| `drive-right` | 0 | 0 | 1 | 1 |
| `drive-forward` | 0 | 0 | 0 | 1 |
| `drive-backward` | 0 | 0 | 0 | -1 |
| `look-left` | 1 | 0 | 0 | 0 |
| `look-right` | -1 | 0 | 0 | 0 |
| `look-up` | 0 | 1 | 0 | 0 |
| `look-forward` | 0 | 0 | 0 | 0 |

The last primitive provides a nominal neutral command; hardware watchdog
stopping bypasses the learned distribution entirely. This table does not
establish servo signs or prove that a weighted neutral camera value has the
correct physical meaning. Measure those properties in the interface audit.

The learner never imports a simulator-specific pose or controller. Future
physical demos should replace the backend and calibration, not rewrite the
learning algorithm. Match latency, camera geometry, action saturation, steering
response, braking, and frame timing using user-supplied measurements when
available. Until then, label the simulator parameters as unvalidated defaults.

### Raspberry Pi Responsibilities

Maintain a lightweight robot-side service under `demo/picar/`, with its own
minimal dependency set and deployment instructions. Torch, Qwen, training,
and artifact analysis stay off the Pi. Port appropriate parts of
`src/picar_kl/robot/server.py` and the existing hardware controller after
checking license/provenance; do not import the external checkout at runtime.

The Pi must enforce bounds, command expiry, local watchdog stopping, and
session/sequence deduplication. Retrying an acknowledged command must not
repeat its motion. Reconnection stays disarmed until explicitly armed; a
new session cannot replay stale queued commands. Use authenticated,
non-public control endpoints and POST for state-changing requests, with
bounded payloads and timeouts. Do not expose an unauthenticated motor service.

Physical calibration or motor operation always requires a separate explicit
user action. Automated tests use a fake driver. A verbal task instruction is
not the emergency-stop mechanism; the local watchdog and operator stop remain
independent of model inference. No downloaded model or simulator setup script
may trigger physical motion.

### Existing Code To Reuse Carefully

| Source in `kl-projection` | Useful starting point | Required correction or check |
|---|---|---|
| `src/picar_kl/actions.py` | Eight primitives and weighted four-vector | Unit-calibrated backend semantics |
| `src/picar_kl/models/vlm_head.py` | Transformer conditioning head | Use language-attending features in the live path |
| `src/picar_kl/models/phase2.py` | Student construction | Current prefix head is not the required language path |
| `src/picar_kl/models/lstm_policy.py` | Small recurrent policy | Explicit recurrent-state and model-version handling |
| `src/picar_kl/context/state.py` | Language/action history | Executed actions and instruction completion, not repeated commands |
| `src/picar_kl/reward/prompts.py`, `reward/scoring.py` | Explicit graded visual reward and generated numeric JSON | Reproduce RGB scoring before adapting the rubric; completion-token probability is a different quantity |
| `src/picar_kl/context/messages.py`, `vlm/control.py` | System/user roles, operator corrections, action/status messages | Port causal semantics into this repository; preserve the executed weighted control |
| `src/picar_kl/io/observation_store.py` | Per-frame storage and metadata | Checksums, deduplication, bounded caches, archive eligibility |
| `src/picar_kl/legacy/robot_demo/src/model/replay_buffer.py` | Transition replay semantics | Replace bulky tuple duplication and unbounded serialization |
| `src/picar_kl/legacy/robot_demo/src/model/backbones.py` | Quantized Qwen loading | Top-$L$ restriction and verified gradient boundary |
| `src/picar_kl/robot/server.py` | Lightweight injectable service | Watchdog, session/sequence protocol, authentication |

Reuse coherent code, not hidden assumptions from the legacy composite RL loss.
Record copied-file provenance and licenses. Do not restructure historical
MNIST implementations just to make their names generic.

## Model, Language, And Timing

### Shared Backbone, Separated Roles

Begin with the existing Qwen2.5-VL-3B-Instruct family, pinning an exact model
revision, processor, tokenizer, quantization setup, and software environment.
One frozen quantized backbone is shared across teacher/evaluator and learner
roles. Explicit role-specific adapters and heads isolate the frozen
teacher/reward semantics from online learning. No implicit switch may leave
learner adapters active during reward scoring. [Qwen model card][qwen]

**Reproducibility amendment (2026-11-09):** the explicit model-loading command
downloads the pinned revision into this project's ignored model cache by
default, then reuses it. `--model-path` optionally points to an existing model;
it is not required for a fresh clone. `--offline` must fail clearly on missing
assets instead of downloading or silently changing models. No import or
reporting operation downloads a model. Software dependencies must be installed
from declared packages or provided by this repository, never imported from a
sibling checkout or personal absolute path.

Freeze the vision tower and lower transformer blocks. Restrict trainable LoRA
to the top $L$ selected transformer blocks and explicitly listed heads.
Profile $L\in\{1,2,4\}$ sequentially, not as a factorial search. PEFT supports
layer selection, but configuration alone is not proof of a short backward
graph. Verify `requires_grad`, saved tensors, and peak allocated/reserved
memory. Run the frozen prefix without autograd and detach its outputs only
where all trainable dependencies are truly above that boundary. Do not
accidentally freeze a trainable language or vision projection. [QLoRA][qlora]
[PEFT layer selection][peft] [PyTorch autograd][autograd]

Training the top blocks still costs forward passes through the frozen prefix.
Measure actual image-token and text-context lengths after preprocessing.
Caches are valid only for identical inputs, prefix weights, processor settings,
and relevant positional/context information; a frozen backbone does not make
arbitrary history features reusable. Separate teacher/evaluator KV caches
from learner caches and invalidate trainable-role caches on publication.

The LSTM receives visual/action history plus a conditioning vector from a
transformer computation that actually attended the current language context.
No generated motor-control text is needed after distillation. Language events
remain in context alongside their subsequent executed actions and elapsed
time, so "turn right" can become a completed action rather than a perpetual
fresh command. Bound and version context truncation; do not silently discard
an unfinished instruction. A new instruction or materially changed history
can require a new feature computation, whose cost must be counted.

Test identical visual histories with contrasting instructions, and test the
same instruction before and after its requested action has been completed.
Log feature age, context contents, and command changes. Neither a class named
"conditioning head" nor a transformer hidden state alone proves correct
language wiring.

### Online Scheduling And Sleep

Use separate physics/capture, inference, and learning workers with bounded
queues. Control inference has GPU priority; training starts only in available
windows, publishes parameters atomically, and never modifies a model during
an in-flight inference. Serialize role execution on the shared GPU unless
profiling demonstrates safe overlap. Reward scoring can be deferred, but its
backlog and eventual compute are charged.

Physics continues while inference or training runs. At each nominal control
deadline, use the newest valid command or the declared safe fallback; discard
expired commands. Do not accelerate catch-up steps to hide a stalled policy.
Log capture-to-command latency, inference time, update time, batch size,
missed deadlines, fallback actions, and model age. The default simulator runs
at real-time speed; accelerated development diagnostics are labeled separately.

Learning occurs between action decisions when capacity permits, not by
freezing a moving world. If real-time operation is infeasible, first reduce
trainable layers, context, resolution, or update work through the common
profiling policy. A slower control period is allowed during development only
after checking task controllability and recording the change for both arms.

Use periodic stationary "sleep" intervals for larger replay batches and more
optimizer work. Default eligible data is the current replay buffer only.
Freeze the sleep schedule before confirmation, initially one interval per
approximately 400 new transitions at a safe episode boundary. Count sleep
compute and time unavailable for interaction separately. Sleep and test
episodes do not advance the scripted training drift clock, by explicit
experimental design; this is not a claim that natural drift stops while a
physical robot charges. During a declared sleep interval the controller is
stopped, not pretending to meet active-task deadlines.

Reusing already retired observations during sleep is a required future,
default-off option. **Implementation status:** `LearningConfig.validate`
currently rejects `retired_archive_replay=True`; this option has not yet been
implemented. Finish its explicit evidence-accounting protocol before claiming
support. Enabling it is a separately versioned experimental
condition, requiring an explicit accounting rule for repeated evidence and
archived EWC; it is not an autonomous performance rescue in the primary pair.
The later Phase 1 Fix 2, item 5, now assigns implementation and acceptance of
that default-off option; this paragraph records its pre-Fix-2 status.

## Simulator And Continuous Drift

### Task And Geometry

**Revision notice:** the specification below defines the original
`safe-stop-v1` task used by the completed readiness artifacts. The pending
Phase 1 Fix 2 proposes `ball-contact-v1` for future acquisition:
target contact is success; obstacle/wall contact is failure. Its diagnostic
ladder and precedence rules are specified there. Do not relabel earlier
collisions as successes or silently combine task versions. The obstacle,
action interface and continuous drift remain part of the proposed full task.

Use PyBullet for dynamics and Gymnasium-compatible episode conventions,
rather than a hand-written kinematic game engine. The robot must navigate
around an obstacle, approach a target, and stop at an acceptable distance.
Keep graphics and sensors simple enough to run alongside the VLM. [PyBullet][bullet]

The following are engineering defaults from the handoff, not measurements of
the physical PiCar:

| Item | Initial value |
|---|---|
| Arena | $3.6\times2.4$ m; walls 0.35 m high |
| Vehicle footprint / wheelbase | $0.32\times0.18$ m / 0.20 m |
| Nominal start | $(0.5,0)$ m, facing the target |
| Obstacle | Center $(1.575,0)$ m; $0.25\times0.50\times0.09$ m |
| Target | Radius 0.10 m; center $(2.9,0,0.10)$ m |
| Camera | Relative position $(0.06,0,0.18)$ m; pitch $-8^\circ$ |
| Camera geometry | Horizontal FOV $90^\circ$; 4:3 aspect ratio |
| Render / candidate learner image | $448\times336$ / $160\times120$ or $224\times168$ |
| Forward / reverse speed limit | 0.20 / 0.10 m/s |
| Steering bound | $\pm25^\circ$ before drift calibration |
| Physics step / nominal control interval | $1/240$ s / 0.5 s |
| Episode deadline | 20 physical seconds |

Derive vertical FOV from horizontal FOV and aspect ratio rather than setting
both to $90^\circ$. Simulate bounded camera pan/tilt because the accepted
action mapping includes them. A fixed-camera diagnostic must explicitly mask
the same controls in all compared methods; do not quietly remove the camera
channels from only the simulator.

Start-position jitter is initially $x\in[0.4,0.6]$ m,
$y\in[-0.15,0.15]$ m, and yaw within $\pm10^\circ$; target lateral jitter
is $\pm0.2$ m and obstacle lateral jitter $\pm0.15$ m. Include mirrored layouts.
Check both passages against vehicle turning radius and camera visibility.
Reject impossible resets using a method-independent rule fixed before fresh
evaluation. The privileged scripted controller is a feasibility diagnostic,
not an unreported source of primary demonstrations.

Success requires front-bumper clearance to the target in $[0.25,0.45]$ m,
heading error at most $15^\circ$, speed at most 0.02 m/s, and one continuous
second satisfying these conditions without contact. Define geometric surfaces
precisely in tests. Collision takes precedence over success; a valid success
at the final allowed physics tick precedes deadline failure. Record failure
type, clearance, heading, and completion time as well as the binary result.

The learner and Qwen teacher see RGB, language, their available history, and
timing. They do not see world pose, target coordinates, steering gain, drift
index, or a top-down map. Privileged geometry is allowed for terminal labels,
feasibility checks, and reporting, with that hybrid supervision stated plainly.

### Smooth Outward-And-Return Change

Let $\alpha\in[0,1]$ blend A and B. Start with an A floor texture and steering
gain 1; B uses a visibly different floor texture and steering gain 0.65.
Interpolate texture intensities and use gain $1-0.35\alpha$. Preserve geometry
and feasibility. Do not add more drift variables until these two have passed
the acquisition/readiness checks.

For normalized ramp progress $r\in[0,1]$, use
$q(r)=10r^3-15r^4+6r^5$. The training exposure schedule is:

| Fraction of training exposure | Regime |
|---|---|
| 0--10% | Stable A |
| 10--45% | Smooth A-to-B ramp |
| 45--55% | Stable B |
| 55--90% | Smooth B-to-A ramp |
| 90--100% | Stable A |

Interpolate within physics steps; do not jump to a new texture/gain at each
episode reset. Pilot at least 200 new transitions per ramp and several
episodes, then inspect predictive change per observation and tracking lag.
Continuity alone does not certify that change is slow enough for a local
statistical approximation. Conversely, a visible texture change alone does
not establish a learning challenge.

Use the same exogenous drift schedule at matched training exposure counts.
Within each nominal acquisition interval, interpolate its fractional progress
using physical time. Count captured intervals even when inference misses its
deadline and a fallback command executes. Pauses, sleep, resets, and held-out
evaluation are explicitly outside this training exposure clock. Log physical
time, simulator time, wall time, and acquisition count separately.

### Reward And Return Labels

**Revision notice:** the equations immediately below describe the retained
`potential-v1` reward used in earlier implementation/diagnostics. The pending
Phase 1 Fix 2 defines `dense-visual-v1` for new runs, together with
revised return bounds and a bin-resolution audit. Changing only the evaluator
prompt would not implement that amendment. No scientific learning results
have yet been produced under either reward version.

A frozen evaluator scores a potential $\Phi(h)\in[0,1]$ from a short RGB
history with timestamps and a fixed prompt. It must not read privileged state
or future frames. Cache each endpoint potential once per model/prompt/history
version and reuse it consistently in neighboring rewards.

Use a time-consistent discount
$\gamma_t=\gamma_0^{\Delta t_t/\Delta t_0}$, with initial $\gamma_0=.99$ and
$\Delta t_0=0.5$ s. The proposed reward is

$$
r_t=\gamma_t\Phi(h_{t+1})-\Phi(h_t)
-.02\,\Delta t_t/\Delta t_0+r_t^{\mathrm{terminal}},
$$

with terminal bonuses $+10$ for success, $-5$ for collision, and $-1$ for
deadline failure. Set terminal potential to zero. The actual elapsed-time
discount and step cost are deliberate refinements of a fixed-step handoff
reward; freeze them for all methods. Derive conservative return bounds from
these quantities and the finite horizon. Record each component separately.

Potential-based shaping has a policy-invariance rationale under its stated
conditions. In this complete-return formulation it also telescopes:

$$
G_t^{\mathrm{shaped}}=G_t^{\mathrm{base}}-\Phi(h_t)
$$

when the terminal potential is zero and the same discount products are used.
Therefore do not promise that VLM shaping automatically solves sparse-return
credit assignment here. It offers diagnostics and a possible later
bootstrapping ingredient; complete-return AWR can cancel its conditional
baseline effect. Test this identity rather than presenting shaped reward as
extra independent supervision. [Potential shaping][shaping]

The deadline is a real finite-horizon task ending, with remaining time exposed
to the controller. Infrastructure interruptions are not deadline failures,
collisions, or zero returns. A partial interrupted episode must resume
correctly or remain explicitly incomplete. Distinguish termination from
truncation in both stored data and return calculation. [Time limits][time]

The evaluator's outputs must satisfy a strict finite numeric schema. Retry
invalid scoring offline before finalizing labels; never turn parser failure
into reward zero or selectively discard bad-task outcomes. Report failures,
label delay, queued work, and scoring cost. This remains a hybrid simulator
reward, not demonstrated VLM-only reward learning on a physical robot.

## Initial Collection, Replay, And Storage

### Qwen Collection And One-Time Distillation

Collect A-domain experience with Qwen controlling the robot and no online
parameter learning. Use timestamped natural-language task instructions and
coaching, including recovery, stopping, and completion cases. Autonomous
runs use a fixed, visible-history-based coaching script; user participation
is optional and never a dependency for finishing the simulator study.
Human-assisted data, if added, is tagged and shared across conditions.

For the pending Fix 2 revision, bind this collection to the newly admitted
task/reward/coaching identities. Reuse neither a historical completion-score
dataset nor a legacy critic merely because its dimensions match. Publish
assisted and unassisted readiness separately. The new dense visual rewards
must survive return discretization before fitting the shared initial model.

Start with 300--600 transitions and a provisional ceiling of 1,200 before
reforecasting. Store the teacher's eight-action distribution and its actually
executed weighted control. Specify a fixed validated extraction method from
the teacher output. If only hard commands are available, label them as hard
demonstrations; do not fabricate calibrated teacher probabilities.

Teacher distributions can contain exact zeros, which have no finite reference
logits. Before teacher execution, apply a declared small probability floor
and renormalization, record both distributions, and compute
$z_i=\log(q_i/q_8)$ from the executed distribution. Use this same distribution
for the distillation target and the requested weighted control. Calibrate
the floor's physical effect, especially on stopping, and freeze it before
collection. Do not smooth only after execution and then pretend those logits
generated the observation. A smoothed hard instruction remains an engineered
demonstration target, not an estimate of teacher uncertainty.

Initialize the student with
$\operatorname{KL}(q_{\mathrm{teacher}}\Vert q_{\mathrm{student}})$ on
eligible recorded histories. This is the one-time KL projection. Then perform
a bounded A-only fit of the declared joint return/action likelihood so the
online critic and score model are initialized before building EWC. Distillation
and the joint likelihood are different objectives; record their stages rather
than mixing their gradients into an undocumented Fisher. Freeze a common
initialized checkpoint, return-bin design, and initial replay/archive ledger.
[Knowledge distillation][distillation]

After this point the LSTM emits all ordinary motor actions. Qwen remains the
shared contextual backbone and frozen evaluator, not a continuing stream of
teacher action labels. New learning uses observed experience and the stated
RL likelihood. Progress & Compress is a useful knowledge-consolidation
precedent, but this plan does not copy its repeated distillation schedule.
[Progress & Compress][progress]

Use one shared bootstrap asset for feasibility unless profiling supports
independent initializations. Fresh replicas then measure uncertainty
**conditional on that common bootstrap**, not across independently pretrained
teachers. Count bootstrap data and compute separately and also show end-to-end
totals; online savings must not conceal a large startup cost.

### Transition Store And Recurrent Context

Store each frame once with content/checksum references. A transition record
contains current/next frame IDs, timestamps, instruction/context IDs, requested
logits and action distribution, requested/executed controls, receipts, reward
components, return/bin, lagged baseline, behavior/model version, and terminal
or interruption flags. Keep return-label readiness separate from acquisition.

Finite-horizon returns become available at episode end. Maintain a bounded
pending episode store in addition to the replay buffer; count it against
working memory. Schedule fitting of newly labeled transitions without
pretending they are new acquisitions at label-completion time. Every new
transition gets a fixed optimization allowance; delayed labels do not create
an unlimited burst of updates that pauses physics.

Sample individual training transitions with a short reconstructible history,
not whole episodes as the sampling unit. History frames and actions still
occupy storage and may overlap strongly. Count their bytes and references in
the replay budget. Do not retrieve retired observations for free recurrent
burn-in. Resolve boundary context explicitly: initially use a fixed context
length, masked at real episode starts, and a declared policy for context
whose predecessors have left eligibility.

Prefer reconstructing recurrent state under current weights over treating an
old stored hidden state as current. Parameter updates can make hidden states
stale; recurrent replay literature documents this practical issue. On actor
publication, rebuild live state from the bounded retained history, or publish
only at a safe episode boundary if the rebuild cannot meet deadlines.
Checkpoint this policy and all required context. [Recurrent replay][r2d2]

Start with FIFO capacity $C=128$ transitions and replay batch 4. Profile
capacities 64/128/256 and batches 1/4/8 only to establish a feasible common
envelope, not to start another buffer-allocation study. A context dependency
that extends effective retention must be disclosed and bounded. Keep archival
raw data physically available for audit but logically ineligible for training
after retirement.

### External Archive And Quotas

Use a configurable `--archive-root` for large immutable raw data, video,
completed checkpoints, and manifests. Keep the active working set, indexes,
and bounded decode caches on the primary disk. Never publish a user-specific
mount path in source, configs, or example commands.

Proposed initial quotas are 100 GB local working artifacts and 1 TB external
artifacts, subject to actual free-space checks and the user's archive contents.
The presence of an 8 TB drive is not permission to consume all free space.
Keep at least the greater of 20 GB or 10% of available allocation as reserve;
reforecast bytes per transition, model checkpoint, and video in Phase 1.
Include temporary files, failed runs, and archive copies in admission checks.

Prioritize compact transitions, reproducibility metadata, and learner states
over dense full-time video. Reconstruct or selectively render video from
recorded simulator states/actions where validated; raw camera samples needed
by replay remain exact. Store the frozen backbone once by revision/checksum;
do not duplicate its billions of parameters in every trajectory checkpoint.

If the external drive disappears, stop admitting new work, preserve a bounded
local checkpoint, and report the reason. Do not silently spill terabytes onto
the primary disk. Verify checksums before pruning a copied local artifact.
Never move or delete code as part of archive management.

## Applied Metrics And Statistical Efficiency

### Primary Story

Report **new-task capability, old-task retention, samples, and compute together**.
Use held-out reset/layout panels that never enter training, replay, EWC,
reward calibration, or hyperparameter selection after the development split.
Frozen A and B panels hold the environment fixed across checkpoints; a
current-regime panel is useful diagnostically but cannot substitute for them.

All success/collision metrics carry the admitted task version. Under the
proposed `ball-contact-v1`, target contact is successful acquisition, while
wall/obstacle contact is an unsafe collision. Do not use the old aggregate
contact-as-failure statistic or pool it with `safe-stop-v1` outcomes. Show
visual reward separately from this held-out operational capability.

Let $p_m^B(n)$ be B-panel task success after $n$ unique new transitions under
method $m$, and $F_m^B(n)=1-p_m^B(n)$. Define budget-averaged failure

$$
A_m^B(N)=\frac1N\int_0^N F_m^B(n)\,dn,
$$

using the declared interpolation between measured checkpoints. The primary
paired effect is $A_{\mathrm{control}}^B-A_{\mathrm{FD}}^B$: positive means
better new-task performance across the same experience budgets. This does
not require fitting a linear learning curve. Show actual checkpoints and
uncertainty, not only a smoothed area statistic.

For A retention, use
$H_m^A(n)=F_m^A(n)-F_{\mathrm{initial}}^A$ and report both budget average and
endpoint, plus the FD-minus-control gap. Also report collision rate, task
completion time, final clearance/heading error, and instruction-following
checks. Continuous geometric diagnostics explain near misses but do not
replace the operational success definition after seeing results.

Fresh B tests assess genuinely new performance. A tests assess retained
capability after its supporting training records have aged out of replay.
Additionally, a small fixed retired-cohort panel may report predictive NLL and
STM perturbation sensitivity, clearly separated from live task success and
never used for optimization. Fisher trace is a mechanism diagnostic, not a
claim that an observation resides in one parameter bank.

### Samples Saved And The S Statistic

Use the outward ramp and B hold, ending at 55% of exposure, for sample
equivalence. A whole outward-and-return cycle need not have monotone learning
curves, so do not fit one line through it or claim a global sample multiplier.

The proposed capability target is 70% B success; development may select one
other reachable target before fresh runs, with the reason recorded. Define
the primary target crossing as the first of two consecutive measured
checkpoints meeting the target and the declared A-retention ceiling. Show
attainment fractions and interval/censoring information. If the panel is too
small to estimate crossings usefully, report budget-averaged performance and
label sample equivalence unavailable rather than manufacture precision.

For supported interpolated mean-curve crossings $n_m(q)$ at the same capability
and acceptable retention, report

$$
f(q)=1-\frac{n_{\mathrm{FD}}(q)}{n_{\mathrm{control}}(q)},\qquad
c(q)=\frac{T_{\mathrm{FD}}(n_{\mathrm{FD}}(q))}
{T_{\mathrm{control}}(n_{\mathrm{control}}(q))},\qquad
S(q)=\frac{f(q)}{c(q)}.
$$

**Elevator pitch:** $f$ is the fraction of new experience saved. $S$ divides
that saving by the compute multiplier needed to reach the same capability.
For example, saving half the experience at twice the compute gives $S=.25$.
Neither $S$ nor a fitted crossing is itself a probability of success.

$T$ includes operational inference, learning, reward labeling, Fisher
maintenance, and sleep through the crossing. Report learner-only compute too,
but do not substitute it for operational cost without changing the label.
The complete study ledger additionally includes initialization, held-out tests,
profiling, failures, and reporting. Show online-only and bootstrap-inclusive
sample costs separately. Different cost definitions must not masquerade as
directly comparable historical $S$ scores.

Interpolate only within observed brackets. No extrapolation to targets never
reached, no automatic linear fit, and no silent exclusion of bootstrap draws
that fail to cross. Display the supported-draw fraction and censoring. A plot
of both success curves with a horizontal target and horizontal sample-saving
arrow is the main explanation; a compact table supplies uncertainty and cost.

### Pairing And Uncertainty

Use six fresh paired replicas as the initial target. Each pair shares the
bootstrap checkpoint, exogenous reset panel, drift, sensor-noise stream,
coaching policy, and named exploration random variates where meaningful.
Different actions necessarily produce different trajectories; do not claim
identical experienced states or rewards. Evaluation uses common held-out
layouts and sensor noise, with no parameter updates.

Compute paired mean effects and 95% intervals across complete replicas.
Use whole-pair bootstrap resampling for nonlinear sample-equivalence
summaries, retaining failed-crossing information. Six replicas are a modest
uncertainty sample; treat mechanism and multiple secondary comparisons as
exploratory. Do not use individual transitions, evaluation frames, or replay
draws as independent replicas. Report all planned pairs, including poor runs.

No significance-driven stopping. Operational pauses and budget cutoffs are
allowed, with progress and incomplete-pair counts visible. A retention-gap
interval containing zero does not establish equality; show its width against
the declared practical tolerance.

## Experimental Phases

### Phase 0: Model-Split Implementation And Acceptance

**Purpose:** leave Sol a tested, executable experiment, not a collection of
mathematical sketches that require the user to switch models while away.
Reserve Astra's effort for translating the mathematical contract into correct
numerical software; delegate the substantial surrounding engineering to Sol.

Implement the simulator, shared protocol, lightweight Pi service with fake
hardware tests, top-$L$ model/adapter wiring, one-time distillation path,
joint likelihood, exact KL, diagonal Fisher, retirement ledger, delayed
returns, replay/context storage, scheduler, reporting, and resume mechanics.
Keep modules small and reuse established project artifact/seeding utilities
where appropriate. Document numerical conventions next to the implementation.

#### Model Routing And Ownership

Use these explicit agent settings, verified against the delegation interface
when this amendment was written on 2026-11-09:

| Requested model | Model identifier | Reasoning effort |
|---|---|---|
| Astra 6 Extra High | `gpt-6-astra` | `xhigh` |
| Sol 6.1 Extra High | `gpt-6.1-sol` | `xhigh` |

Set both fields on delegated assignments; do not rely on parent defaults or
substitute an older Sol model. These settings choose sub-agents, not the model
of an already-running parent conversation. Prefer a Sol parent for routine
coordination; if the parent is Astra, still delegate the engineering work and
avoid duplicative supervisory analysis. If an explicitly requested model is
unavailable at execution time, report that limitation rather than silently
substituting a different model or reasoning effort.

Official [model identifiers][openai-models] and
[model-selection guidance][openai-selection] are supporting references;
availability of these overrides in the actual delegation tool is the
operational check. This amendment changes work allocation, not experimental
scope, numerical definitions, or the evidence required for acceptance.

| Sub-phase | Owner | Deliverable and boundary |
|---|---|---|
| 0A: Numerical contracts | Astra 6 Extra High | Typed numerical inputs/outputs, detach/freeze rules, state-transition ordering, and tiny reference fixtures for integration |
| 0B: Numerical implementation | Astra 6 Extra High | Joint NLL, exact KL, diagonal Fisher, STM FD, EWC/ridge objective, return/weight calculations, and mathematical unit tests |
| 0C: Model and language plumbing | Sol 6.1 Extra High | Quantized loading, top-$L$ adapters, role isolation, recurrent model, context/cache lifecycle, and one-time distillation wiring |
| 0D: Simulator and robot interface | Sol 6.1 Extra High | Shared protocol, dynamics/rendering, drift, terminal events, Pi service, fake hardware, safety and timing tests |
| 0E: Data and execution reliability | Sol 6.1 Extra High | Transition/context store, pending labels, eviction transactions, checkpoints, resume, quotas, scheduling, and CLI |
| 0F: Reporting and visualization | Sol 6.1 Extra High | Artifact-only summaries, progress, notebook, synchronized video, and statistical-analysis implementation against fixed definitions |
| 0G: Integration and acceptance | Sol 6.1 Extra High; bounded Astra numerical review | End-to-end smoke/recovery tests, real-model resource admission, numerical-boundary audit, and execution handoff |

#### Phase 0A: Astra Numerical Contracts

Before consumers implement their numerical calls, specify tensor shapes,
coordinate ordering, batch reduction, dtype, RNG ownership, and all fixed
conditioning inputs. Cover the seven-logit action representation, categorical
return bins, baseline/weight freezing, model-sampled detached score labels,
LTM/STM masks, FD probe scaling, and numerical versus statistical ridge.

Define the pure numerical interfaces separately from simulator, storage, and
scheduler effects. For example, return construction consumes recorded reward,
discount, and termination arrays; it does not inspect the simulator. The
EWC kernel consumes accepted parameters and a declared eviction batch; it
does not decide whether that batch has already been committed. The caller
must satisfy a documented transaction order and eligibility contract.

Provide tiny deterministic fixtures for NLL/KL, return telescoping, Fisher
diagonal, FD gradients, EWC admission/no-admission, and the definitions of
budget-averaged failure and $f,c,S$. These establish expected behavior without
requiring Sol to rederive the theory. Keep this contract concise and versioned;
do not create a second prose copy of this entire plan.

**Exit:** stable callable contracts and fixtures sufficient for independent
implementation. Reuse the same Astra numerical agent for 0B where practical.

#### Phase 0B: Astra Numerical Implementation

Implement and test the math-bearing slice: normalized joint likelihood and
its constants, exact directed/symmetric KL, model-induced Fisher diagonal,
per-record score sampling, FD perturbations and gradients, age weighting,
ridge/EWC scaling, eviction EMA, and the weighted actor/critic objective.
Include discount-product returns, return binning, frozen advantage weights,
and teacher logit conversion where they determine the likelihood inputs.

Use tiny models and float64 references to establish identities, then exercise
the intended accumulation dtypes. Specify how an effective model is evaluated
at perturbed adapter coordinates without detaching trainable dependencies.
The production Qwen loader, queues, archive implementation, notebook layout,
and Pi service belong to Sol, not this assignment.

**Exit:** tested numerical functions and a small objective/gradient reference
that Sol can run through the production adapter wrapper. Numerical acceptance
must include failure cases, not merely agreement at one benign parameter value.

#### Phase 0C: Sol Model And Language Plumbing

Implement the actual Qwen loading/quantization, explicit top-$L$ selection,
parallel adapters, role isolation, LSTM and conditioning path, recurrent-state
reconstruction, and cache invalidation. Wire one-time distillation and online
objective calls to the accepted numerical interfaces. Use separate source
files and tests from the Astra kernels; do not recreate their formulas inside
the training loop.

Test trainable-parameter inventories, adapter effective weights, language
conditioning, completed-instruction handling, role-specific gradients, and
the frozen-prefix backward boundary. Compare objective values and gradients
through the production wrapper against Astra's tiny-model fixtures. Unexpected
gradient routing is a numerical-boundary defect to resolve explicitly, not
an excuse to detach a costly branch.

#### Phase 0D: Sol Simulator And Robot Interface

Implement the backend-neutral protocol, primitive mapping, unit calibration,
simulator, continuous drift, camera/rendering, terminal-event logic, and
lightweight Pi service. Add watchdog, deduplication, authentication, timing,
and fake-driver tests. This work can begin alongside 0A/0B because it need not
wait for the numerical kernels.

Expose recorded reward components and elapsed-time inputs; call the numerical
return function instead of independently redefining discounting or episode
termination. Keep privileged evaluation state out of learner observations.
No physical robot connection or motor actuation is part of acceptance.

#### Phase 0E: Sol Data And Execution Reliability

Implement compact storage, replay/context eligibility, pending-return queues,
the exactly-once eviction ledger, durable simulator recovery, atomic model
publication, resource accounting, external-drive handling, and standalone
resume/status/report/stop commands. Call the accepted EWC kernel inside the
transaction contract; do not change its estimator to simplify persistence.

Test forced interruptions around every scientific commit boundary, including
the distinction between a repeated computation and a repeated admission of
evidence. Integrate control-priority GPU scheduling and bounded work queues.
This remains substantive engineering requiring tests, even though it does
not need Astra to author it.

#### Phase 0F: Sol Reporting And Visualization

Implement the concise notebook, live progress summaries, artifact readers,
held-out metric aggregation, paired intervals, sample-crossing/censoring
analysis, and synchronized egocentric/top-down video. Use fixed schemas and
synthetic fixtures while real trajectories are unavailable.

Follow the metric definitions in this plan and 0A fixtures. Do not introduce
different denominators, independent-frame uncertainty, or silent failed-crossing
exclusions. Keep the numerical estimation rules distinct from presentation
code so a targeted review does not require re-reading plotting machinery.

#### Phase 0G: Sol Integration And Focused Astra Review

Sol integrates the components, runs the acceptance suite, fixes routine
integration defects, and produces the handoff. Astra performs one bounded
review of the math-bearing integration: real adapter-coordinate gradients,
frozen likelihood inputs, FD normalization, Fisher score sampling, and the
eviction/update order. Include a compact check of the $f,c,S$ aggregation
against reference cases. Give Astra the relevant diff, fixtures, and test
results, not a request to reimplement the whole application.

Numerical defects return to the numerical owner with a reproducible failing
case. Sol owns repair of protocol, storage, CLI, renderer, and ordinary model
wiring defects. The numerical gate must pass before scientific runs, but
there is no requirement for Astra to supervise simulator profiling or each
later experimental batch. Sol retains the autonomous repair authority stated
below; material scientific changes still require versioning and disclosure.

#### Delegation And Token Discipline

Use bounded assignments with disjoint write sets, relevant plan sections,
specific acceptance commands, and an explicit output contract. By default,
start workers with a scoped brief rather than copying the entire conversation;
pass broader context only when it is genuinely needed. Each worker should
return changed paths, test results, unresolved limitations, and a short
integration note, not a second narrative plan.

Keep at most one Astra numerical worker active by default. Keep the number of
Sol workers modest, initially two, and reuse them for related sequential
assignments. Work packages are ownership units, not a requirement to spawn
seven agents. After 0A, model and data consumers can use the shared contracts
while 0B and the independent simulator work proceed. Reporting can start from
sealed artifact schemas and synthetic examples. Reserve shared-schema edits
for the coordinator to avoid conflicting patches.

Do not ask every worker to review the whole repository, duplicate a worker's
implementation in the parent, or run two independent full acceptance suites
without a concrete reason. The coordinator should do useful non-overlapping
work while delegates run, integrate each finished patch once, and close idle
workers. Serialize resource-heavy GPU checks; CPU coding/test concurrency
must also respect the node's current availability.

Record requested model/effort, task ownership, retries, and reported token or
credit usage where the harness exposes it. Mark unavailable usage as unknown;
do not infer exact billing from output length. This split targets lower
expensive-model usage, not a guaranteed reduction in total tokens: extra
handoffs and Extra High reasoning still have costs. Preserve the explicitly
requested reasoning levels unless the user changes them. No numerical
accuracy or recovery test is dropped merely to save tokens.

#### Common Acceptance And Handoff

Required fast tests, implemented by the corresponding owners above, include:

- Joint likelihood normalization and parameter-independent terms; fixed versus trainable weight misuse.
- Exact KL against a small reference; symmetric FD convergence and gradients through both endpoints.
- Joint Fisher formula versus per-record model-score sampling; detached synthetic labels and $g=-s$ signs.
- A toy weighted-mean update and its large-temperature Gaussian policy-gradient expansion.
- Adapter placement, parameter counts, role isolation, quantized forward checks, and LSTM effective matrices.
- Language reaches actions; completed commands are not reissued as new instructions; no future/privileged leakage.
- Action mapping, physical units, duration, watchdog, expired/repeated commands, and reconnect disarming.
- FOV, feasible resets, continuous gain/texture drift, terminal precedence, and potential telescoping.
- Delayed labels, episode interruption, retirement exactly once, and no archive admission on replay/sleep alone.
- Recurrent context eligibility, stale-cache invalidation, and pending-store bounds.
- Forced interruption/resume at action, label, update, retirement, and publication boundaries.
- Storage quota and external-drive loss; atomic completion; artifact-only reporting.

Provide a tiny CPU smoke configuration with a small deterministic encoder and
fake teacher/evaluator. It tests the pipeline, not Qwen capability. Add a
bounded CUDA smoke using the actual model only after resource admission;
model download and its storage/time are recorded, never hidden in a notebook.
Tests must never connect to a physical motor service by default.

Supply a standalone stage runner, status/report/stop commands, a pinned
environment manifest, and `PLAN19_HANDOFF.md` with exact next commands,
completed checks, open limitations, and budget counters. Validate in the
user's existing virtual environment; do not silently upgrade it underneath
other running studies. If dependencies conflict, propose an isolated robotics
environment and record its relationship to the main environment.

**Exit:** CPU acceptance, tested checkpoint recovery, working report skeleton,
and a reproducible profiling entry point. Do not declare simulator research
success because the smoke run produces a positive reward.

#### Phase 0 Execution Record

The immutable acceptance bundle is
`cache/numerical_experiment/picar/phase0/acceptance-v3` (280 tests passed;
no failures, errors, or skips). A fixed-seed synchronized scene preview was
also inspected. The notebook is pre-rendered from scalar artifacts and
does not require a model or training to open.

The initial CUDA diagnostic exposed FD step-size sensitivity. Before any
scientific runs, the adapted top transformer suffix and final norm were moved
to FP32 computation over still-quantized frozen weights, and small-output KL
arithmetic was stabilized. The frozen lower prefix remains BF16. A corrected
half/base/double probe gave penalty ratio 1.0472 and gradient cosines above
.9999, with gradients reaching both LTM and STM. Earlier diagnostics remain
available rather than being overwritten. The final acceptance bundle repeated
the corrected check against its fixed source snapshot.

The small probe reserved about 6.7 GiB on the 12 GB GPU. It used one image and
one history step, not the candidate context-8/batch-4 workload. Those larger
resource and real-time control settings remain uncalibrated. The standalone
smoke runner rejects production configuration; it is not a route for silently
substituting accelerated clocks or fake teacher/evaluator roles into science.

Other acceptance repairs covered independent paired optimizer/RNG state,
zero-age indexing, exact observation-ID recovery, and immutable nested-run
boundaries. A separate clocked physics worker and bounded control session keep
acquisition progressing under delayed inference/updates. Fallback intervals
are tagged, not invented as Gaussian policy labels. See the handoff for the
remaining stage-integration and physical-readiness boundaries.

### Phase 1: Sol Physical Readiness And Resource Calibration

**Purpose:** establish that this is a controllable task and a feasible online
system before spending the remaining budget on learning curves.

Run the scripted feasibility controller, camera/mapping audit, frozen reward
sanity panel, Qwen latency probe, and end-to-end control/update profiler.
Measure actual GPU free memory; reserve headroom rather than filling all VRAM.
Use available physical measurements if supplied. Missing physical calibration
does not block simulated learning, but it blocks strong sim-to-real claims.

Stage the profile rather than crossing every knob:

1. Fix a usable sensor/token/context configuration and a safe control period.
2. Test top-$L$ choices 1, 2, then 4 only if headroom permits.
3. Test LSTM widths 64/128, LTM ranks 4/8, and STM rank 1; rank 2 is optional if clearly feasible.
4. Measure online batches 1/4/8 and context lengths 8/16 at the shortlisted model.
5. Compare one/two/four eviction score draws and one/two FD probes on a bounded batch.

Prefer the smallest model that preserves task competence and language
conditioning. A top-zero-block frozen-feature fallback may establish a
diagnostic baseline, but cannot silently replace the agreed top-$L$ experiment.
If recurrent LoRA is numerically problematic, fix and test it or propose a
clearly versioned placement change for both conditions.

Publish VRAM, forward/backward/FD/Fisher times, teacher/reward throughput,
deadline misses, bytes per transition, projected checkpoint cost, and the
20-hour resource admission forecast. Include evaluation and sleep in the
forecast. Inspect egocentric/top-down clips before accepting simulator geometry.

**Exit:** common feasible model and timing recipe, documented uncalibrated
physical assumptions, and measured cost ranges. If no feasible configuration
exists, preserve diagnostics and request a concrete scope/resource decision;
do not silently turn the experiment into offline imitation.

#### Phase 1 Execution Record (2026-11-09)

The diagnostic campaign `cache/numerical_experiment/picar/phase1/resource-v2`
finished and stopped for the requested resource check-in. Nine staged CUDA
probes, the scene audit, frozen-role checks, and an independent-clock pilot
are sealed as separate immutable units. The main campaign took 6.1 minutes
of active execution; earlier diagnostics, implementation, and tests are
additional. No Phase 2--5 learning or physical robot motion occurred.
**The profiling work is finished, but task/online-readiness exit gates have
not passed.**

The memory shortlist is top-$L=1$, LSTM width 64, LTM/STM ranks 4/1,
history 8, replay batch 1, one FD probe and one eviction score draw. Inputs
are 160x120 RGB with a 19,200-pixel processor limit. It reserved 7.11 GiB
on the 12 GB card, leaving 3.85 GiB after initial non-PyTorch use. Top-$L=2$,
batch 4, and context 16 ran out of memory; top-4 and batch-8 were consequently
skipped. Width 128, rank 8, two FD probes and two/four Fisher draws were
measured successfully, but did not justify enlarging the resource shortlist.
This is not yet a competence-selected model.

| Operation, selected shortlist | Median seconds |
|---|---:|
| Cold action inference, history 8 | 0.790 |
| Control fit: one new plus one replay transition | 1.714 |
| FD fit: same new/replay allocation | 1.980 |
| One retired-transition Fisher, history 8 | 0.866 |
| Frozen teacher / evaluator | 0.172 / 0.169 |
| Durable checkpoint transaction, 8.22 MB learner state | 0.056 |

Fits include their own NLL/FD work; do not add the isolated backward probes
to these fit timings. Every event begins with a cold encoder cache and the
new/replay inputs differ. An exact, bounded CPU cache reuses only frozen
prefix activations within an event: adapted suffixes and FD endpoints remain
differentiated. Frozen roles now encode only the final independent RGB row,
whose recorded text/action context is unchanged; previously computed earlier
role rows were discarded. CPU output/gradient equivalence tests cover both
optimizations. The initial uncached diagnostic remains in `resource-v1`.
The smoke FD coefficient is not a selected scientific penalty strength.

| Readiness check | Finding |
|---|---|
| Privileged scripted controller, actual calibrated action mixtures | 10/10 A/B/mirrored layouts succeeded; valid stopped hold |
| Camera/control mapping | Passed; synchronized ego/top-down clips inspected |
| Frozen Qwen teacher | 0/2 A and 0/2 B diagnostic rollouts succeeded; all collided |
| Frozen completion potential | Did not order success above far failure; collision panels scored highest |
| Independent-clock pilot | Physics continued through two ~2.1 s updates, but 6/17 non-startup control intervals used safe fallback at a 1.25 s period |
| Physical PiCar measurements | Not supplied; no hardware validation claimed |

Four teacher rollouts are a readiness warning, not a precise success-rate
estimate or proof that Qwen cannot learn/control this task. Likewise, the
two-update pilot does not admit continuous one-update-per-acquisition
operation. Resolve teacher/reward extraction and the action/update scheduling
envelope before collecting scientific bootstrap data. A safe fallback is
tagged as such, never relabeled as a valid sampled Gaussian policy action.

| Conditional whole-study scope | Bootstrap | Development | Fresh pairs | Closeout | Total, including recorded early work |
|---|---:|---:|---:|---:|---:|
| Nominal: 6 pairs, 2,400 new transitions/arm | 0.6--0.9 h | 5.8--9.3 h | 32.1--44.5 h | 0.25--0.75 h | **38.9--55.7 h** |
| Smaller permitted size: 4 pairs, 1,200/arm | 0.6--0.9 h | 5.8--9.3 h | 12.1--16.8 h | 0.25--0.75 h | **19.0--28.0 h** |

These are engineering allowances, not confidence intervals or authorization
to exceed 20 hours. They include shared 600-transition bootstrap, 8--12 short
development trajectories, seven held-out checkpoints/72 evaluation episodes
per arm, sleep and checkpoint I/O. They assume one optimizer event and one
eviction Fisher per new transition; larger sleep batches, teacher rescue and
additional solver steps need remeasurement. Full-history Fisher timing is
conservative when FIFO eviction masks already-retired context. Physics and
GPU time overlap rather than being counted twice. No affordable sound
whole-study configuration is yet guaranteed.

Storage is another admission issue: raw training frames/records project to
13.5 GB nominal or 4.7 GB smaller, but retaining every full transaction
snapshot projects to **1.55 TB / 393 GB** respectively, before development,
videos and failed attempts. The nominal policy exceeds the proposed 1 TB
archive quota; either exceeds the 100 GB local quota. Before learning, use a
bounded recovery-checkpoint policy with append-only event records and an
explicit archive root. Do not silently consume the external drive or prune
completed artifacts. The Phase 1 artifacts themselves occupy about 95 MB.

#### Phase 1 Fix 1: Grounded Roles And Feasible Online Execution

**Motivation:** the initial resource campaign exposed readiness defects, not
an STM learning result. Scripted control succeeded on 10/10 layouts, but Qwen
teacher rollouts all collided, the completion potential ranked collisions
above success, and whole-update model exclusion caused 6/17 non-startup
intervals to fall back. Repair the interface and execution envelope before
spending the scientific learning budget. Preserve every original artifact.

**Scope and autonomy:** Sol implements and runs a separately versioned,
resumable readiness pass under `cache/numerical_experiment/picar/phase1/`.
No Phase 2--5 learning or physical actuation is authorized by this repair.
Aim for at most three additional active compute hours, including failed
attempts, with engineering time reported separately. Start with small stored
development panels, permit two bounded role rescue attempts, and stop with
clear diagnostics if useful task competence is still absent. Do not turn
weak teacher behavior into an apparent negative STM result. Update the
concise results notebook after each completed diagnostic unit.

1. **Audit the model interface before tuning it.** Compare native Qwen
   forward/generation with the split encoder on identical RGB/text inputs,
   accounting explicitly for the FP32 adapted suffix. Check selected-token
   logits, precision, preprocessing, positional masks, and batch isolation.
   Record unconstrained descriptions, total probability on permitted answers,
   and mirrored-image/contrasting-instruction responses. Restricted digit
   softmax is an unvalidated decision interface, not calibrated uncertainty.
   Native generation and multi-image input are supported reference routes,
   not assumptions about task competence. [Qwen interface][qwen]
2. **Ground the teacher and visual potential.** State each primitive's real
   drive/steering/camera effect and the units/order of recorded controls.
   Explicitly name the neutral command's stopping effect rather than only
   calling it "look-forward." Compare the retained legacy interface against
   clearer constrained answers, a short timestamped RGB sequence and a
   modestly higher frozen-role resolution. Keep privileged state, panel IDs,
   desired labels and future frames out of model inputs. Preserve the
   probability-weighted control map. If hard generated choices are softened
   for execution/distillation, apply the probability floor before execution
   and label them `hard_engineered`, never calibrated soft probabilities.
   Describe visible completion/progress explicitly and test its ranking on
   separate layouts; monocular images cannot certify exact physical distance.
   Select using development only, then audit a fresh A readiness panel of
   20 layouts and report B behavior separately. Existing 70% teacher guidance
   remains a readiness guide, not a significance claim. No teacher or reward
   fitting may consume the future scientific confirmation panel.
3. **Make scheduling genuinely inference-priority.** Drop expired work before
   expensive inference. Permit cooperative yields only at graph-safe boundaries
   where no functional parameter override remains installed and actor-visible
   parameters have not changed. Serialize GPU work; do not claim thread-level
   overlap removes its cost. Inference may read the last published parameters
   while gradients are being accumulated, but publication/optimizer mutation
   remains atomic, with exactly one publication per accepted event. Preserve
   actor exploration RNG consumption if a yielded update rolls back. Test
   gradient equivalence, failures, competing writers, expiry and recovery.
   Profile cold action latency, maximum uninterruptible work, fallback rate,
   update throughput and bounded deferred-label work. Recheck scripted
   controllability before selecting a slower common control period or shorter
   context. Do not pause physics, fabricate policy actions, or silently move
   all learning to episode boundaries to pass a deadline test.
4. **Bound persistence rather than repeatedly copying history.** Offer a
   separately versioned checkpoint/journal policy with current/previous
   recovery state, explicit milestones and compact append-only evidence and
   transaction records. Validate atomic publication, halt recovery, idempotent
   retirement/event handling and quota accounting before using it. No old
   completed artifact may be rewritten or pruned. Keep legacy storage readable
   and default behavior explicit. Archive roots remain arguments; no personal
   paths or external source-tree imports enter project code.

The simulator's terminal success/collision/deadline labels are distinct from
the VLM shaping potential. Because complete-return shaping telescopes as
derived above, a no-shaping variant is a legitimate **explicitly versioned
fallback for review**, not permission to silently replace the primary reward.
Likewise, a between-episode-only update variant must be proposed and labeled,
not passed off as successful between-action online execution. Implementing
diagnostic alternatives does not select them for the later learning study.

**Deliverables:** tested repair code and `--resume` entry point; immutable
native/custom audits, role panels/rollouts and real-time scheduling diagnostics;
before/after readiness summary and progress in `plan19_results.ipynb`; amended
resource/storage forecast only after a feasible common recipe is identified.
Keep failed attempts visible. Report unresolved gates without inventing a
competent teacher or an affordable full study. The mathematical likelihood,
diagonal eviction-only EWC, STM FD objective and
`mathematical_overview.ipynb` remain unchanged.

**Implementation refinements:** preserve the initial Fix 1 revision, including
its failed role tests. The follow-up revision keeps the original grounded
prompt available (`prompt_version=1`) and explicitly appends current active
instructions in version 2, without reactivating completed instructions or
repeating a competing default mission. An optional cadence-aware braking
rule retimes only the privileged feasibility controller: cap approach speed
by the distance to the stopping neighborhood divided by the control period.
It changes neither robot dynamics nor learner controls and supplies no
primary demonstrations. History-4 scheduling alternatives remain common-model
development candidates, not an automatically selected scientific condition.
Compare shorter periods with controllability before accepting long deadlines
that happen to eliminate missed inference. Both repair revisions count toward
the same three-hour compute allowance.

**Fix 1 execution record (2026-11-09):** implementation and bounded diagnostics
are complete in immutable `phase1/fix1-v1` and `phase1/fix1-v2` campaigns.
The two campaigns consumed 9.8 recorded active compute minutes, excluding
implementation/unit-test time. Neither starts Phase 2--5. The newer campaign
contains a checksummed source bundle and operational recovery notes; original
failures remain archived and are not pooled with its revised role interface.

| Repair check | Observed result |
|---|---|
| Native versus split Qwen, matched precision | Exact hidden-state agreement on all four diagnostic scenes |
| Restricted answer validity | About 99.8% vocabulary mass on the permitted digits; rare-token normalization was not the failure |
| Live language wiring, revised interface | Stop, left and right contrasts pass for both revised restricted and generated interfaces; original grounded prompt remains available |
| Context-4 cooperative timing, periods 0.75 / 1.0 / 1.25 s | 0/20, 0/15 and 0/13 non-startup fallbacks, respectively; two diagnostic optimizer events per pilot |
| Context-4 atomic comparison, same periods | 4/24, 2/17 and 0/12 fallbacks; denominators differ because these are closed-loop timing pilots, not a paired task-effect estimate |
| Cadence-aware scripted feasibility | 10/10 layouts at 0.75 s and 1.0 s; 8/10 at 1.25 s |
| Revised teachers, closed-loop development | Both interfaces still failed their two A and two B rollouts; 20-layout fresh validation was therefore not attempted |
| Visual completion potential | Still failed the success-versus-far/collision ordering check |
| Storage and recovery | Opt-in `journal-v1` passes crash/idempotency/legacy compatibility tests and is used by repair runs; existing completed data is untouched |

Context 4 with a 1.0 s control period is a promising **burst-timing candidate**,
not a selected complete learning recipe. Two optimizer events do not prove
sustained one-update-per-observation throughput, deferred-label capacity, or
student competence. No favorable runtime revision is claimed until those
questions and teacher readiness are settled. Current blockers are teacher
navigation skill and visual reward quality, not native/split forward parity
or the basic verbal instruction connection. A different bootstrap/control
strategy or explicit reward fallback requires the subsequent scope discussion.

A Tk GUI backend abort interrupted the second pass. Headless Agg rendering
was enabled, completed units were verified/skipped with `--resume`, and the
incomplete short timing pilot was retried. No scientific settings changed for
that recovery. This operational event is also recorded in the notebook and
the source-bundle artifact.

#### Phase 1 Fix 2: Restore Dense Visual Rewards And The Robot Workflow

**Status and motivation (2026-11-09):** drafted by Astra for review; Sol
implements and executes after authorization. This is a separate amendment
following the completed **Phase 1 Fix 1**, not a replacement of that work.
The initial, unexecuted draft was nested under Fix 1; the user corrected its
name to Fix 2 and requested explicit inclusion of the related corrections.
Keep Fix 1's specification, execution record and artifacts intact. Future
material revisions should append a numbered amendment and an execution
record, with only status/index pointers maintained in earlier sections.
The user reports
successful frozen, quantized Qwen guidance and graded red-ball rewards on the
physical robot. Inspection found three departures in this implementation:
binary completion-token scoring replaced explicit numeric visual progress;
potential differences replaced accumulated visual reward; and readiness
required obstacle avoidance plus precise stopping from the outset. The
failed diagnostics therefore do not establish that Qwen cannot provide the
intended teacher or reward. Reproduce the simpler behavior before making that
claim or studying STM efficacy.

The earlier project's `src/picar_kl/reward/prompts.py` and `reward/scoring.py`
provide the implementation reference: generated `{"reward": number}` in
[0,10], with zero for an absent ball and graded values as it approaches.
The checked-in prompt peaks at a large, fully visible ball and penalizes an
overfilled image; it does **not** explicitly reward contact. The user's live
experience may have used another configuration. Record this distinction;
describe the contact task below as a proposed revision matching the user's
stated intent, not an exact recovery of an identified old run. Copy necessary
code/prompts with provenance into this repository; another checkout is never
a runtime dependency or required installation asset.

**Scope:** repair and verify the common acquisition/reward system, implement
the missing default-off retired-sleep option and physical/speech interfaces,
then stop for the resource check-in. Physical interface acceptance uses
injected drivers and recorded inputs. Do not launch Phases 2--5, enable retired
replay in the primary experiment, or operate the physical robot.
Retain the shared quantized backbone, top-$L$ adaptation, additive STM/LTM,
eight-action weighted mapping, one-time distillation, normalized joint NLL,
diagonal eviction-only EWC and symmetric STM FD-KL. New task/reward semantics
receive new identities; historical artifacts remain readable and immutable.
The following instructions supersede the earlier Fix 1 binary-potential
readiness criterion and task/reward defaults for the new revision only.

| Correction | Fix 2 implementation and acceptance |
|---|---|
| Graded visual rewards and return resolution | Items 1 and 3: generated scores, accumulated rewards, bounds, bins and weight diagnostics |
| Target contact versus unsafe collision | Item 2: explicit task version, event precedence and separate reported outcomes |
| Instructions, corrections and completed-action history | Items 2 and 6: causal conversational context, timestamped text/speech events and replay/resume tests |
| Public time remaining | Item 2: explicit countdown in actor/teacher inputs, context identity and reconstruction |
| Retired-data replay during sleep | Item 5: functioning default-off option with an explicit evidence-accounting rule |
| Real Pi actuator/camera and live speech interfaces | Item 6: project-local implementations, declared optional dependencies and no-hardware acceptance tests |

All six are deliverables, not observations left in an audit table. Actual
physical calibration/operation and scientific use of retired replay remain
separate follow-on work. The implementation status below is not a claim that
these features already exist.

**1. Reproduce and diagnose the role interfaces.**

Port the earlier system/user message separation, numeric JSON reward prompt,
and named-action JSON generation before adding new abstractions. Preserve
raw generated text, parse outcome, prompt hash, preprocessing, input tokens,
model revision and latency. Reject nonfinite/out-of-range or malformed
scores; bounded retries are recorded and never fabricate reward zero.
Compare the exact old score rubric with one clearly versioned task-aligned
rubric. Ordinary generated action choices remain `hard_engineered` after
the declared probability floor, applied before execution/distillation.
Keep the probability-weighted control vector, including camera channels.

Use existing RGB artifacts first, then a compact development panel with
four layouts and six visible situations per layout: absent target, far,
intermediate, close, partly occluded, and excessively cropped/too close.
Include mirrored views and A/B textures. Construct a disjoint four-layout
validation panel before selecting the interface. Privileged geometry may
construct/audit these panels but cannot enter model prompts, file captions,
features or reward values. Do not give Qwen the intended order or state name.
The exact legacy rubric may decrease at excessive proximity; test that
separately from the valid approach interval.

Show a small contact sheet with raw scores and an approach-distance versus
score plot. Require finite valid output, a useful absent/present separation,
and mostly correct far-to-near ordering within matched views. Use 80% correct
strict order on clearly separated approach pairs as an engineering guide;
report ties and the denominator, and inspect failures rather than treating
this small panel as a significance test. Do not require every success image
to outscore every collision image: visible proximity and physical safety are
different components. A car close to an obstacle may still see a close ball.
The separate terminal penalty handles that event. Compare the new score with
the archived completion probability without treating their scales as equal.

**2. Give navigation a diagnostic ladder and a coherent task definition.**

The proposed new full task, `ball-contact-v1`, keeps the existing arena,
obstacle, camera/controls and continuous texture/steering drift. Target
contact ends the episode successfully and stops the drive; wall or obstacle
contact is failure and takes precedence if simultaneous. Floor/wheel support
contact is not a terminal event. Retain the 20-second deadline and +10/-5/-1
success/collision/deadline bonuses. Do not impose the old clearance band,
heading tolerance or one-second stopped hold on target-contact success.
Retain `safe-stop-v1` and its tests for old runs and optional diagnostic
comparison. Report target contact and unsafe contact as separate events.
The future real backend needs an explicitly validated contact observation
(sensor or operator annotation); RGB alone is not assumed to certify it.
This remains a hybrid simulator reward, with Qwen supplying dense visual
scores and simulator contacts supplying terminal events.

Run at most six development layouts at each of two stages: unobstructed
ball approach, then the full obstacle task. Keep tasks/denominators separate.
Test the direct port first; allow one targeted correction informed by the
failure clips, such as clearer action semantics, history or image resolution.
Avoid an open-ended prompt search. Passing the unobstructed stage alone
does not admit the full task. If it alone works, finish with an explicit
recommendation to simplify the later experiment; do not silently collect
primary bootstrap data on an easier task.

Use the earlier conversational context pattern as well as the visual input.
The current `phase1_roles._batch` always supplies one fixed instruction:
replace that assumption in the new runner with an explicit, timestamped
instruction/history argument. Test a new instruction, a correction after
executed actions, and a completed instruction that must not restart.
Retain short prior robot status messages as fallible history, not new ground
truth. Include previous available visual scores if the ported interface uses
them, respecting their actual availability timestamps. No future reward or
terminal result may appear in pre-action context. A visible-history-based
coaching policy is allowed, fixed in development and reported separately from
unassisted teacher performance. It may not read simulator pose or an oracle
controller. Human coaching remains optional and explicitly tagged.

Expose episode time remaining explicitly to the actor/teacher context:
`models.render_context` currently supplies timestamps but no deadline field.
Version the context schema and include this known task clock in cache keys,
replay reconstruction and resume tests. It is public task information, not
future outcome leakage. Preserve the finite-horizon likelihood assumptions.

If the full task becomes usable, freeze the selected interface/coaching
recipe and run the existing 20-layout fresh A readiness check; report B
diagnostics separately. Preserve the 70% teacher guide and every failure.
Coaching-assisted success must be named as such, and no fresh-panel feedback
may tune that recipe. Inspect synchronized ego/top-down clips at both stages.

**3. Restore reward density through the entire return pipeline.**

Let the frozen, RGB-only evaluator generate $v(h)\in[0,10]$. For the new
`dense-visual-v1` reward, propose

$$
r_t=\beta\frac{\Delta t_t}{T_{\max}}\frac{v(h_{t+1})}{10}
     -c\frac{\Delta t_t}{\Delta t_0}+b_t,
\qquad
\gamma_t=\gamma_0^{\Delta t_t/\Delta t_0},
$$

with $T_{\max}=20$ s, $\Delta t_0=0.5$ s, $\gamma_0=.99$,
$\beta=2$, $c=.02$, and the terminal bonus $b_t$ specified above. This
normalizes the visual reward into at most two undiscounted units over a full
episode, leaving successful completion substantially more valuable. It is
an explicit scale choice for the new task, not a claim that the earlier robot
used these weights. Actual elapsed time, including a partial final interval,
sets the exposure weight. The undiscounted visual reward budget depends on
elapsed time, not picture count. Keep control cadence common across methods;
this weighting does not assert identical trajectories or exactly identical
discretized discounted returns after changing cadence. Do not multiply
terminal bonuses by elapsed time or zero the visual score solely because an
episode terminates.

Keep cached evaluator outputs frozen per RGB/history/prompt/model identity.
Use recorded post-action observations only, without future frames. Deferred
scoring/labeling does not invent new acquisitions. The visual score is now a
stage reward, not $\gamma_t\Phi_{t+1}-\Phi_t$. Thus it remains in the complete
return instead of telescoping to a starting-state offset. Potential-based
policy invariance does not apply to this deliberate objective revision.
Both learning conditions must use the same revised reward. [Original
potential-based shaping rationale][shaping]

Positive progress rewards can encourage lingering. Before admission, test
scripted reward sequences for immediate success, delayed success while
maximizing visual score, visible-ball loitering until deadline, disappearance,
and collision. With the proposed scales, prolonged maximum visibility must
not beat timely success. These are reward-arithmetic audits, not primary
demonstrations. Report actual teacher behavior as well: a bounded reward
does not guarantee that the learned policy optimizes it well. If a scale
correction is necessary, freeze it from these common development diagnostics,
record the reason, recompute bounds, and do not tune it separately by method.

Derive bounds before any new initial likelihood fit. For these defaults,
conservative bounds are

$$
-5-cT_{\max}/\Delta t_0\leq G_t\leq10+\beta,
\quad\text{so use an enclosing range }[-6,12].
$$

The existing `LearningConfig` range [-8,11] must not be inherited by accident.
Keep out-of-range returns as errors, never silent clipping. Start the new
recipe with 41 bins and inspect 81, then at most 161 only if needed; this is
a bounded resolution check, not a treatment factorial. On recorded or
constructed paired sequences with the same terminal outcome/time and visibly
different approach histories, report raw return differences, bin ties and
the resulting advantage-weight differences. Ensure useful graded differences
survive discretization before declaring reward density restored. Also report
the log-weight error bound (half the maximum bin width divided by $\tau$),
weight concentration and any cap hits. If no affordable resolution preserves
the signal, report the issue rather than change the likelihood family.

The categorical-return/Gaussian-action likelihood, score definition, Fisher
and exact joint KL formulas remain valid with this new fixed label recipe.
However, bins, baseline scale, temperature and critic initialization must
match the new reward. Version all of them together; rebuild the shared
bootstrap/initial Fisher when Phase 2 is later authorized. No old return
labels, critic states or EWC summaries are silently reused across versions.
The raw observations may be explicitly re-scored into separate derived
artifacts with parent checksums, never edited in place.

**4. Implement narrowly, verify the chain, and reforecast.**

| Component | Sol implementation instruction |
|---|---|
| `role_repair.py`, `teacher.py` | New generated numeric scorer and versioned conversational teacher; preserve old role implementations |
| `src/robotics/geometry.py`, `simulator.py` | Explicit task version; distinguish target versus unsafe contact, terminal precedence and exact resume |
| `models.py`, role history builders | Actual causal instruction/status history and public time remaining; cache/replay identity includes both |
| `src/continual/picar_math.py`, `NUMERICAL_CONTRACT.md` | Add a separate dense-reward helper and documented contract; retain `shaped_rewards` and its historical telescoping tests |
| `config.py`, return-label orchestration, `learner.py` | Reward/task versions, derived bounds/bins and scale provenance; audit label-to-weight-to-gradient behavior |
| `phase1_fix*.py`, schema/reporting | New resume-safe campaign identity and explicit raw score, stage reward, terminal reward and return fields |

Add focused tests for strict numeric parsing, frozen evaluator isolation,
causal language/deadline handling, contact types, reward bounds, partial
intervals, no terminal-bonus duplication, bin/weight resolution, and exact
recovery before/after label commits. Keep the normalized-NLL, KL, both-bank
FD gradient and eviction-only tests passing. Compare teacher/evaluator native
and custom routes only where changed preprocessing or generation warrants
it; do not rerun every completed resource sweep. Never modify
`mathematical_overview.ipynb`.

Profile generation cost again: the earlier ~0.17-second restricted-token
role timings do not forecast full JSON generation. Run a short multi-episode
independent-clock diagnostic that includes actual frozen reward calls,
completed-return labeling, bounded learner updates and eviction work for
both loss settings. It is a pipeline/timing test, not a learning comparison.
Use the cooperative scheduler and measure queue growth/drain, fallback
fraction, maximum uninterruptible work, update batch size and publication
age. Do not claim sustained service from another two-update burst or hide
deferred scoring/retirement after the timed window. If work exceeds the
online window, use the declared bounded update/sleep schedule and report its
actual service rate; do not silently freeze physics or label offline updates
as between-action learning.

Use new immutable units (suggested family `phase1/fix2-v1`), explicit
`--resume`, journal checkpoints and a source snapshot. Store task, rubric,
reward and coaching versions in the identity and reject incompatible resume.
Reuse original RGB data read-only; use new layout seeds for validation.
Refresh the notebook from artifacts as units finish, with a short explanation
of why prior results did not test the intended dense reward. Show only a
contact sheet, score plot, staged success table, timing/backlog summary and
concise conclusion; link raw traces instead of adding a wall of numbers.
Do not edit old numerical outputs or present planned corrections as results.

**5. Complete the optional retired-data sleep path.**

Implement `retired_archive_replay` as a working, explicitly versioned,
default-off capability instead of an unconditional configuration rejection.
The main Replay/EWC-versus-STM comparison continues to use eligible replay
only, and its resolved configuration must reject accidental activation.
This repair validates the option with tiny CPU fixtures, not an additional
scientific treatment or performance rescue.

Use a declared `supplemental-rehearsal-v1` protocol: during a stopped sleep
interval, replay a bounded sample of archived, fully labeled transitions
with their original frozen likelihood designs and reconstructible histories.
Reject incompatible task, reward, model or label-design versions instead of
mixing archived observations from a different experiment.
Combine eligible and archived items in one replay batch mean, with a fixed
configured archived fraction and the same total batch/step budget. Defaults
for an explicitly enabled test are archived fraction 0.25 and age 1 for
archived items' STM penalty; neither is selected for scientific efficacy.
Report the realized source counts when a source has insufficient eligible
records. Never replace missing archived data with fabricated observations
or silently expand replay eligibility during ordinary online updates.

These observations already contributed to EWC. Retain the existing EWC
term, explicitly describing the extra likelihood exposure as supplemental
rehearsal, not an independent new observation or an exact disjoint-data
likelihood decomposition. Do not attempt to subtract a sample from an
aggregate diagonal EMA without attribution information. Archived replays
must not increment new-data/sample counts, drift exposure, retirement counts
or EWC admissions, and must not recenter the archive or compute a second
retirement Fisher. A later scientific study of this option must account for
the deliberate repeated use of information; the default primary experiment
does not incur it.

Fetch archived context through an explicit permission/eligibility path.
Charge frame/context bytes, read/decode time and optimizer work; retain only
a bounded cache. Preserve checksums, labels, baselines and retirement IDs.
Unavailable archive storage pauses the requested operation with a recorded
reason. Persist source-sampling RNG, planned batch IDs and optimizer commit
receipts so resume neither resamples committed work nor repeats admissions.
Test default-off behavior, enabled selection, exact counts/EWC invariance,
archive failures, bounded context access and halt/resume around sleep commits.
Update CLI/configuration documentation and remove the blanket rejection only
once these tests pass.

**6. Complete the transferable robot and speech interfaces in software.**

Provide a project-local physical driver implementing the existing
`demo/picar/service.py` `Driver` contract (`apply`, `stop`, `capture_rgb`).
Port the minimal actuator/camera functionality from the earlier project,
recording provenance and any third-party license requirements. Its legacy
`robot/legacy_car_env/car.py` performs setup, camera opening and servo writes
at import: do not copy those side effects. Load hardware dependencies lazily
and perform initialization only in an explicit physical-service launch.
Keep fake-driver launch as the default for automated acceptance. Implement
hardware-specific SI-to-servo/speed conversion through explicit calibration
configuration; do not present guessed calibration constants as measurements.
Camera conversion, resolution, timestamps, failed reads and shutdown must
follow the same backend contract used by simulation.

Keep the Pi's dependencies lightweight and declared separately; Qwen, Torch,
learning and speech-model inference remain server-side. Document how a fresh
clone installs the optional hardware dependencies without another checkout.
Preserve service authentication, session/sequence deduplication, expiry,
watchdog stopping and explicit arming. Write injected wheel/servo/camera
tests covering signs, units, saturation, stop, capture failures, reconnect
and shutdown. Do not import real hardware modules or connect to the robot
during acceptance. Deliver an installation/calibration procedure for the
later operator session and label physical behavior as unvalidated until then.

Wire a common timestamped instruction-event interface from typed input and
optional server-side speech transcription into the same history used by
teacher, learner and replay. Reuse the earlier speech/stream design with
project-local code and declared optional dependencies. Support recorded
audio/transcripts for unattended tests; model assets download to this
project's cache unless an explicit reuse path is supplied. User microphone
input remains optional for completing simulated experiments. Speech inference
must not block capture, control deadlines or the watchdog; include its cost
if enabled in a later operational run.

Store event IDs, utterance timestamps and the time a transcript became
available. An utterance cannot influence actions before its text was available.
Corrected, superseded and completed instructions retain causal provenance;
resume must not inject the same speech event twice. Test typed/transcribed
equivalence, delayed transcription, interruption/correction, completion,
duplicate delivery and replay reconstruction. A transcript/status interface
may support robot replies, but ordinary student motor actions continue to
come directly from the LSTM; do not reintroduce per-action language generation
after the one-time distillation. No microphone, speaker or robot access is
needed for these acceptance tests.

**Deliverables and time accounting:** include all six work items in the
handoff and notebook progress summary. Mark software acceptance separately
from physical validation, and mark default-off feature support separately
from a scientifically executed treatment. Sol should finish the no-hardware
interface tests even if navigation remains weak, preserving useful engineering
results without claiming experiment readiness.

| Work | Additional active wall-clock estimate |
|---|---:|
| Interface reproduction, RGB score panels and reward arithmetic | 0.1--0.3 h |
| Staged teacher diagnostics and conditional fresh readiness | 0.3--0.8 h |
| Return resolution, real-time pipeline and recovery checks | 0.3--0.8 h |
| Retired-sleep and physical/speech interface acceptance, no hardware | 0.1--0.3 h |
| Notebook, artifact audit and revised study forecast | 0.1--0.2 h |
| **Total** | **0.9--2.4 h** |

Allow roughly 4--9 hours of Sol implementation/debugging separately, revised
from 2--5 hours to include items 5 and 6. These are planning estimates. Keep
Fix 2's charges separate from the completed Fix 1 ledger while counting both
against the existing three-hour repair envelope and overall study ledger.
Fix 1 consumed 9.8 recorded minutes; renaming the new work does not reset the
allowance or grant a fresh three hours per attempt. Show both phase totals
and cumulative charges on resume. Report a measured reforecast if needed.
Report the existing 39--56 / 19--28-hour study forecasts as superseded
conditional estimates until the revised path is measured. Finish with a
measured full-study proposal and remaining concerns, not automatic Phase 2.

**Alignment audit and assigned corrections:**

| User requirement | Current finding | Required disposition |
|---|---|---|
| Graded Qwen rewards for visible approach | Binary completion score plus telescoping shaping differed materially | Repair here, including return resolution and scales |
| Reproduce useful initial Qwen control | Fixed-instruction tests omitted the planned coaching/conversation path; full stopping task was harder than simple approach | Repair and report staged, assisted/unassisted competence separately |
| Contact as strong success evidence | Old task treats target contact as failure; checked-in old prompt itself does not specify contact | Proposed explicit `ball-contact-v1` revision above; preserve old task and label hybrid terminal supervision |
| Language-conditioned LSTM, one initial distillation | Architecture/stage plan is aligned; conversational rollout integration is incomplete | Finish causal history here; complete distillation/student readiness in Phase 2 |
| Small top-$L$ STM/LTM and eviction-only diagonal EWC | Implemented architecture/numerical path matches the intended design | Preserve; the readiness failures do not motivate changing STM mathematics |
| Online updates plus recharge/sleep work | Cooperative machinery exists, but sustained load remains unmeasured | Measure here; carry the admitted service/sleep schedule into later runners |
| Optional retired-data use during sleep | Config currently rejects it despite earlier prose claiming implementation | Fix 2 item 5 implements and CPU-tests the default-off supplemental-rehearsal protocol; primary scientific runs keep it off |
| Maintained real Pi deployment | Shared client/service and fake-driver tests exist; actual actuator/camera adapter and live speech bridge are not delivered | Fix 2 item 6 implements both interfaces and no-hardware tests; real calibration/actuation follows separately |
| Reproducibility, storage, reader-facing progress | Project-local model defaults and bounded journals are aligned | Preserve; use externally supplied archive paths and include all deferred work in forecasts |

No additional architecture redesign is indicated by this audit. The primary
repairs concern what the robot is asked to do, what is rewarded, how that
reward reaches the likelihood, and which planned interfaces are actually
connected in the acquisition loop.

**Fix 2 execution record (2026-11-09):** all six implementation work items
are delivered. The completed corrected campaign is
`cache/numerical_experiment/picar/phase1/fix2-v2`; its software acceptance
passed **637 tests**. The first attempt, `fix2-v1`, is retained with a stop
request and immutable completed units. Its parser rejected otherwise valid
JSON in a single Markdown fence. Version 2 accepts bare JSON or one exact
JSON fence, retaining strict keys, types and score ranges. Its timing replay
also masks retired recurrent predecessors. These changes have new source
identities and exact-source snapshots; neither attempt was overwritten.

| Deliverable | Executed result and remaining qualification |
|---|---|
| Dense visual rewards and contact semantics | Valid generated 0--10 scores; contact-aligned rubric correctly ordered 5/12 development and 8/12 held-out approach pairs, below the 80% guide. Absence/close separation passes, but far/intermediate ties remain common. Historical reward/task versions are unchanged. |
| Staged teacher navigation and causal context | Ported interface reached the ball in 3/6 unobstructed episodes; longer grounded interface achieved 0/6. Full obstacle task achieved 0/12 across both interfaces. Rollouts used accelerated physics for diagnosis, not real-time teacher admission. |
| Return likelihood and resolution | Constructed return/actor-gradient checks pass with 41 bins; no evidence in those checks requires 81 or 161. All scored returns use the revised bounded dense-reward definition. |
| Multi-episode real-time pipeline | Each loss completed three episodes, 44 updates (28 online, 16 stopped drain/sleep), 36 retirements, and 0/44 non-startup fallbacks. Peak label backlog was 17; it drained to zero. These paired untrained pilots are timing acceptance, not evidence of task competence or uninterrupted one-update-per-observation service. |
| Optional retired-data sleep | Implemented and CPU-tested, including exact crash recovery, immutable archive identity and explicit supplemental-rehearsal accounting. Default off; not used by either timing pilot or admitted as a primary treatment. |
| Maintained Pi and speech interfaces | Actual calibrated actuator/camera adapter, causal instruction ledger and bounded speech bridge delivered and tested through injected hardware/recorded inputs. Real servo calibration, speech-model inference, microphone use and physical motion remain unvalidated. |

Fresh 20-layout teacher validation was **not admitted** because the
development full-task readiness guide failed. All failed/partial results
remain in the notebook, including preselected ego/top-down videos. The
longer prompt performed worse than the ported interface; this repair does
not establish that the frozen Qwen model cannot navigate under other
interfaces. Numeric rewards now provide a coarse approach signal, but do
not yet reproduce the desired smoothly graded reward density.

**Measured resource check-in:** version 2 charged 17.9 active minutes; both
Fix 2 attempts charged 21.3 minutes. Including Fix 1, cumulative repairs
charged **31.1 minutes**, within the existing three-hour repair envelope.
The paired pipeline wall times were 84.5 s (control) and 84.2 s (FD), with
median fit wall times near 0.60 s. These include cooperative scheduling
waits and are not a controlled claim that FD is cheaper than the control.
The timing recipe uses context 4, capacity 8, new/replay batches 1/1 and a
one-second physical control period. A durable checkpoint transaction took
0.057 s median; its 4.76 MB initial learner state does not include populated
optimizer moments.

Conditional whole-study forecasts, including earlier acceptance/profiling
and all repair charges, are **21.4--30.8 h** for six pairs at 2,400 new
transitions/arm, or **11.6--17.2 h** for four pairs at 1,200/arm. The sealed
forecast originally charged repairs but omitted 10.6 minutes of earlier
acceptance/profiling; reporting adds that time explicitly without changing
the sealed artifact. These serialized operation estimates include measured
cooperative waits, so they are conservative, but do not establish readiness
or select a production replay/service recipe. Bootstrap/teacher rescue may
change costs. **Execution stops here for the task/resource check-in; no
Phase 2--5, physical actuation or STM efficacy experiment was started.**

**Closeout integrity:** verified all 60 completed Fix 2 units and all three
checksummed source archives without changing completion markers. Completed
campaign resume verified/skipped in under one second without importing Torch.
The final notebook's eight code cells execute artifact-only; 24 focused
reporting tests pass after the reporting-only readability changes. Four
preselected videos decode with the recorded frame counts and visible motion.
Fix 1's section and `mathematical_overview.ipynb` retain their prior hashes.

**Follow-up recognition diagnostic (2026-11-10, user requested):** frozen
Qwen answered six independent questions on four saved initial frames (seeds
601/611, with/without the obstacle) and one ball-absent control. All 30 raw
answers and input/model provenance are sealed separately under
`cache/numerical_experiment/picar/diagnostics/visual-questions-v1`; active
compute was 89.3 seconds. No control prompt or prior answer primed a query.
The open-ended question spontaneously identified the red sphere in all four
positive images. Direct ball/sphere questions correctly rejected the absent
control, but the two distance questions invented a sphere position there.
Obstructed views were often described as a ball "on top of" the block, and
distance replies used unsupported units/coordinates. This argues against
basic recognition failing solely because of the synthetic appearance on
these images; it does not establish reliable depth, navigation or use of
vision under the control prompt. No existing run, task or readiness guide
was changed, and no later learning phase was started.

#### Phase 1 Fix 3: Centering Rewards And A Gradual Navigation Curriculum

**Motivation and status (2026-11-11):** implemented and executed; see the
versioned diagnostic and execution records below for readiness limitations.
Fix 2 produced useful straight
approaches (3/6 unobstructed successes with the ported teacher), but no
obstacle-task successes. Its follow-up recognition diagnostic identified the
red sphere in every positive image while exposing unreliable spatial and
distance descriptions. These findings motivate giving the **trainable policy**
an easier starting distribution and a gradually increasing need to navigate.
They do not establish that recognition is universally reliable or that the
frozen teacher can acquire spatial skills from additional rewards.

Qwen's demonstrator and evaluator remain frozen. Qwen supplies initial
experience, followed by one-time student distillation; the student then learns
from its own experience through the existing joint-likelihood update. The
purpose of this amendment is to make that progression viable, not require
the demonstrator to solve the eventual difficult task before learning starts.
Preserve Fixes 1 and 2, their prompts, execution records and artifacts.

**Scope and precedence:** version the common visual reward, navigation prompt
and reset distribution. Keep `ball-contact-v1`, the eight-action weighted
control mapping, top-$L$ architecture, STM/LTM parameterization and eviction-only
diagonal EWC. For this revision, the curriculum and easier-task bootstrap
below supersede Fix 2's requirement that frozen Qwen first pass full-obstacle
readiness, and the original requirement to keep obstacle geometry fixed.
The later Phase 2 skill/readiness checks apply to the admitted **initial easy
distribution**, not the final obstacle distribution. Difficult-task competence
is something the student is intended to learn. No claim of STM efficacy or
full Phase 2--5 execution follows from this repair alone.

**1. Add a small, auditable centering reward.**

Keep proximity and terminal success dominant. Use one frozen-Qwen evaluation
of each post-action image to obtain visible-ball status $V\in\{0,1\}$,
proximity $p\in[0,10]$, and horizontal centering $c\in[0,1]$. The centering
rubric should award 1 for roughly central placement and decrease smoothly
toward 0 near the image edges; it must not penalize ordinary small offsets.
Keep the semantic rubric short, with the strict output schema specified
separately. Preserve raw responses and validate every component. These are
visual judgments, not calibrated probabilities or geometric measurements.

Use the recorded camera pan $\phi$, available through the shared robot
interface, to discount centering obtained by looking sideways:

$$
w(\phi)=\max\!\left(0,1-\frac{|\phi|}{10^\circ}\right),
\qquad
v=V\min\{10,\;p+\eta w(\phi)c\},\qquad \eta=0.5.
$$

Use consistent angle units in code. This is at most half a point of bonus on
the existing 0--10 visual scale; camera pan alone must not earn the full
bonus. It is a practical mitigation, not a proof against every reward exploit.
Qwen receives RGB for its scores, not simulator target position, distance,
pose or the intended panel label. Pan affects only the transparent arithmetic
above, and must be measured/recorded rather than inferred from a requested
command when the backend can lag. Missing pan is a diagnostic failure, not
an assumed forward view. Store proximity and awarded centering separately.

Feed $v$ into Fix 2's elapsed-time-weighted `dense-visual-v1` formula under a
new reward identity. Keep terminal bonuses, time cost and visual budget
unchanged. The total centering addition is at most 0.1 undiscounted return
units over a 20-second episode with those defaults; the enclosing return
range remains [-6,12]. Near-contact crops retain their proximity reward even
when centering is uncertain. A detour may temporarily lose the small bonus;
there is no rule requiring the ball to remain centered during avoidance.

Construct matched development images at comparable apparent ball size with
central, moderately offset and edge positions. Include left/right mirrors,
absent balls, close crops, obstacle detours and camera-pan-only contrasts.
Show raw component scores and final rewards. Test that proximity ordering
survives, absence gives zero, and central placement usually improves the score
when proximity is matched. Validate the selected rubric on disjoint images;
report ties and failures. Allow one targeted rubric repair, not a broad
prompt search. Check that reward differences survive return binning and
produce different likelihood weights, using Fix 2's bounded resolution audit
if necessary. A requested bonus that disappears in scoring or discretization
is not an implemented learning signal.

**2. Give the teacher concise, consistent guidance.**

Add the following semantic instruction to the versioned navigation prompt:

> When the route is clear, steer toward the red ball and straighten as it
> becomes centered. Prefer keeping it roughly centered while approaching.
> When an obstacle blocks the route, go around it; temporarily moving the
> ball away from the image center is acceptable.

Retain the necessary action/output contract and causal instruction ledger.
Supply the task guidance at every decision, as the existing interface does.
Do not add verbose reasoning requests or require a reasoning transcript.
Prompt revisions may change frozen-Qwen behavior, but reward feedback does
not train its weights. After initial collection and one-time distillation,
ordinary control belongs to the trainable student; neither teacher actions
nor repeated distillation silently re-enter online learning.

**3. Narrow barrier placement gradually while preserving feasible routes.**

Keep the barrier's size and longitudinal coordinate fixed. At each reset,
let $y_{\mathrm{path}}$ be the lateral coordinate of the start-to-target line
at the barrier's longitudinal coordinate. Sample lateral placement from

$$
Y\mid n,\text{layout}\sim
\operatorname{TruncNormal}\!\left(
 y_{\mathrm{path}},\sigma(n)^2;\;y_{\min},y_{\max}\right),
$$

where the physical bounds are fixed across curriculum progress. Use a smooth
scale schedule, for example

$$
\log\sigma(n)=(1-q(r))\log\sigma_{\mathrm{easy}}
                 +q(r)\log\sigma_{\mathrm{hard}},
\qquad q(r)=10r^3-15r^4+6r^5,
$$

with clipped progress $r$ between a declared ramp start and end, and strictly
positive endpoint scales. This implements the agreed broad-to-concentrated
placement idea with fixed support, avoiding moving uniform endpoints. It
does not itself prove LAN or establish that the chosen rate is sufficiently
slow. Start development with an easy hold for the first 10% of online
exposure, a ramp over 10--80%, and a final hard hold. Use at least the existing
200-transition ramp minimum and several episodes; lengthen within the budget
if the observed change concentrates into only a few resets.

Calibrate scales and bounds through cheap geometry draws before VLM rollouts.
Aim provisionally for 40--60% of early layouts to have a clear direct approach
and at least 90% of late layouts to obstruct it. These are distribution-design
guides, not promised success rates. Determine blockage using the vehicle's
finite footprint and a declared clearance margin, not a point-like ray.
Inspect the resulting density and blockage curves; report achievable rates
instead of silently changing the arena, target or barrier dimensions.

Replace the old screen requiring wide passages on **both** sides. Admit
side-offset barriers when at least one route remains feasible, accounting
for turning radius, start/target access, walls and both endpoint steering
gains. Keep this screen independent of policy and curriculum progress.
Screening changes the realized placement distribution: log rejections and
measure blockage on accepted layouts. Check representative paths with the
scripted controller as a geometry diagnostic; do not use its controls as
primary demonstrations. Preserve the old screen for historical run versions.

Placement stays fixed within an episode. Curriculum progress uses cumulative
captured training control intervals, including executed fallbacks, and is
sampled at reset; pauses, sleep and evaluation do not advance it. Do not
advance difficulty on success or slow it for one method after confirmation.
Pair the schedule and named reset RNG streams across methods. Policies can
finish episodes at different exposures, so log actual reset exposures and
realized layouts rather than claiming identical state trajectories.

During initial teacher collection and distillation, hold difficulty at the
easy endpoint and texture/gain at A. For later online trajectories, retain
the existing smooth A-to-B-to-A texture/gain path and add this gradual barrier
curriculum. Label these axes separately: returning texture/gain to A does
**not** restore the initial placement distribution while barriers remain hard.
Report initial-task retention on the fixed easy-A panel, never on that altered
end-of-training distribution. No full factorial drift study is required.

**4. Verify a learning opportunity, then stop for the check-in.**

After unit/CPU acceptance, execute a small ordered diagnostic rather than
requiring zero-shot obstacle mastery:

1. Compare the historical and revised teacher prompts on the same six easy
   development layouts. Preserve successes and failures, action diversity,
   steering corrections and representative clips. Treat the old prompt as a
   bounded diagnostic comparator, not another full learning arm.
2. Collect at most 300 easy-distribution teacher transitions for a diagnostic
   bootstrap and perform one-time student distillation plus the initial
   likelihood fit. Record all experience and costs; do not select only
   successful episodes. Keep failed demonstrations distinguishable for review.
3. Run a bounded Replay/EWC student trainability pilot from that shared
   initialization, with two development seeds and at most 320 new transitions
   per seed. Use the gradual curriculum and declared exploration. Compare
   pre/post checkpoints on the same held-out diagnostic layouts against the
   frozen initialized student. This probes the common learner and does not
   test an FD effect. Shorten optional evaluation before shortening the ramp
   below its minimum; report an incomplete pilot if the remaining budget cannot
   support it.

The earlier 70% teacher/60% student easy-task guides remain provisional
readiness information, not a demand that the teacher already solve the hard
task. Examine task success, collisions, heading/approach progress and action
coverage before interpreting a small binary panel. At most one common
development repair of curriculum rate or the existing exploration/optimizer
settings is allowed, with a new version and recorded rationale. There is no
requirement for statistically significant pilot learning, nor an automatic
rejection of the idea after a noisy short run. A stationary policy or a lost
reward signal should receive an explicit diagnosis before full-budget runs.

Preselect fixed evaluation panels for clear approaches, partial obstruction
and reliably blocked approaches, including mirrored layouts and small target
offsets. Freeze their layouts and reward rubric across checkpoints. Use
disjoint development and later confirmation seeds; evaluated transitions
never enter replay, distillation, EWC or the exposure clock. Keep the initial
easy-A retention panel and hard-B acquisition panel explicit in later phase
calibration. Training success alone mixes learning with changing difficulty.
After any development repair, both later methods receive the same sealed
curriculum, reward, bootstrap, evaluation and service schedule.

**5. Reporting, recovery and resource acceptance.**

Add a concise, chronological **Phase 1 Fix 3** notebook section with the
motivation above, one settings table and the following reader-facing results:

- Placement density at early/middle/late exposure, with direct-path blockage
  probability and the texture/gain schedule clearly distinguished.
- A small reward contact sheet showing proximity, centering and total score,
  including a camera-pan contrast.
- Fixed-panel success/collision rates before and after the student pilot,
  with counts and separate difficulty levels; one representative synchronized
  ego/top-down clip before and after learning on a preselected common layout.
- Progress near the notebook top: completed/pending units, active compute,
  remaining estimate, and a short readiness conclusion with unresolved issues.

Use a new configuration-driven Fix 3 entry point and immutable campaign root
under `cache/numerical_experiment/picar/phase1/`. Preserve old loaders and
completed artifacts. Implement `--resume` before GPU execution, including
placement RNG, exposure/reset state, evaluator cache identity, replay and
retirement ledgers, learner/optimizer state and interrupted-episode handling.
Never turn an interrupted episode into a failure reward. Test reward bounds,
camera-pan discount, collision precedence, distribution/screen invariants,
evaluation isolation and stop/resume equivalence. Record new prompt, reward,
curriculum and source identities. Rescored historical RGB belongs in derived
artifacts with parent hashes; historical returns or Fisher assets cannot be
silently reused under changed labels. Default-off retired-data rehearsal
and the physical robot remain outside this repair.

| Work | Provisional active wall-clock compute |
|---|---:|
| Geometry, focused acceptance and reporting | 0.10--0.20 h |
| Frozen reward/prompt panels and teacher rollouts | 0.15--0.40 h |
| Small bootstrap, student pilot and fixed evaluations | 0.55--1.40 h |
| **Fix 3 total** | **0.80--2.00 h** |

These are estimates, excluding implementation labor, not a fresh allowance.
Charge all attempts to the existing three-hour cumulative repair envelope
and the overall 20-hour study ledger, including Fixes 1/2 and the 89.3-second
recognition diagnostic. Reforecast after the first measured units; preserve
partial results and report any needed extension before exceeding the cap.
At closeout, state what an easy bootstrap can supply, what the student has
actually learned, the admitted difficulty/reward settings and updated costs
for Phases 2--5. Execution of this amendment ends at that check-in; subsequent
full learning and physical operation require their own authorization.

**Fix 3 implementation/diagnostic note (2026-11-11):** the first attempt,
`fix3-v1`, passed 704 software tests and the geometry audit, but the new
combined visual-component prompt assigned proximity 10 to almost all
visible balls. Saturation then erased the centering addition. Preserve those
completed panels and the interrupted teacher diagnostic; no student was
trained in that attempt. The permitted targeted rubric repair is versioned
as `fix3-v2`: restore Fix 2's exact contact/proximity prompt and request the
ball's horizontal image coordinate in a separate frozen RGB-only query.
Map that coordinate to the declared central-quarter plateau and linear edge
taper, then apply the unchanged measured-pan discount and half-point bonus.
This replaces the proposed single combined query with two short queries for
visible images (one for absence), with their separate identities and charged
costs. It adds no simulator geometry to the evaluator and trains neither
frozen role. Use new validation image seeds after the development-only repair.
Do not launch another prompt search if this revision remains imperfect;
report the observed reward limitations and their effect on the pilot.

**Fix 3 execution record (2026-11-11):** `fix3-v2/orchestration/COMPLETED`
seals the corrected campaign and its 23 child units. Actual software acceptance
passed **705 tests**; final reporting checks separately cover artifact-only
execution, completed-attempt selection and fixed-layout identity. The stopped
`fix3-v1` attempt, its saturated scores and exact source archive remain intact.

| Component | Observed result |
|---|---|
| Curriculum geometry | 58.2% of 512 accepted early layouts had a clear direct path; all late layouts blocked that path. A privileged pursuit diagnostic reached contact in 12/12 checked level/gain cases; none of its controls entered training. |
| Corrected frozen rewards | Strict approach ordering was 4/6 in development and 4/6 on new validation layouts. Centering ordering was 4/6 and 2/6 respectively. Absence scored zero, but proximity remained coarse and off-axis errors persisted. The desired smooth reward density is not established. |
| Teacher prompt comparison | Both prompts succeeded in 3/6 easy-distribution diagnostic trials. Every command in those trials was forward. The declared tie-break selected the centering-guided prompt. |
| Shared bootstrap | 292 captured intervals across 44 episodes, 247 executed teacher-action examples, 16 successful episodes. All 247 teacher actions were forward. One-time distillation's first/last recorded pre-update KL was 1.957/0.00412; an initial joint-NLL pass followed. |
| Initial evidence split | 239 examples entered diagonal EWC; eight remained in FIFO replay. No observation was used in both sets. |
| Exploration calibration | The default logit SD .1 produced negligible control variation. The smallest grid candidate meeting the declared speed/steering-variation guide was 4.0; both pilots used it. This is a common calibration, not an optimality claim. |
| Student pilots | Seed 193701 captured 305 new intervals; seed 193702 captured 300. Each completed 255 updates during acquisition and 21 during the final stopped drain, with no pending updates at completion. Ordinary non-startup misses were 2/278 and 1/277. |
| Recovery and integrity | A real CUDA halt at distillation step 95 recovered parameters, KL Adam tensors and named RNG states exactly. Audit verified 32 completed units across both attempts, 1,898 frame blobs, 203 media files and two source archives without changing completion markers. Six videos decode with nonblank, moving imagery. Completed resume skips without importing Torch. |

Both pilots began from the identical saved bootstrap and used the same fixed
evaluation layouts, with independent training streams:

| Student seed | Easy A: before to after | Middle A: before to after | Hard B: before to after |
|---|---|---|---|
| 193701 | 2/2 to 2/2 | 2/2 to 2/2 | 0/2 to 0/2 |
| 193702 | 2/2 to 2/2 | 2/2 to 2/2 | 0/2 to 0/2 |

These are descriptive counts on two preselected layouts per level, not
independent population accuracy estimates or evidence of significance. The
clear easy panel is not a representative validation of the entire broad
initial reset distribution. The bootstrap supplied useful approach behavior,
but the pilots did **not** demonstrate acquisition of the changed obstacle
task. Final fixed-panel policies still gave the forward action 89.8--98.5%
mean probability. Forward-only demonstrations and coarse visual rewards are
evidence-driven candidates for investigation; this combined pilot does not
isolate their causal contributions. Numerical updates and exploration did
occur. No further prompt search, blind parameter sweep or full STM comparison
was launched. The next gate is demonstrating changed-task learning by the
common learner, before allocating confirmation compute to the STM treatment.

**Resource check-in:** the corrected campaign charged **80.5 active minutes**;
including the stopped first attempt, recorded Fix 3 compute was **84.9 minutes**.
The bootstrap's own accumulated timing is 33.2 minutes across invocations;
its final invocation alone is not its total cost. The two complete pilots took
17.2 and 17.6 minutes including evaluation. Cumulative recorded repairs and
recognition diagnostics were 117.5 minutes. Reserve a further conservative
five minutes for development checks, the separate GPU restoration check and
closeout audits outside the campaign ledger: about **122.5 minutes** of repairs,
within the existing three-hour cap. Including the earlier 10.6 minutes of
acceptance/profiling, conservative study compute so far is about 2.22 hours.
Implementation labor is separate. Local Fix 3 artifacts remain below 1 GB;
external offloading was unnecessary.

The pilots measured about 2.95 wall seconds per captured training interval
after subtracting fixed evaluation work. As a conditional throughput
extrapolation, using that Replay/EWC cost for both arm slots gives:

| Possible later allocation | Acquisition, labeling, updates and retirement only |
|---|---:|
| Four pairs, 1,200 new observations per arm | About 7.9 h |
| Six pairs, 2,400 new observations per arm | About 23.6 h |

These are **not total-study forecasts**: FD overhead in this revised setting,
further bootstrap/development, held-out evaluation and final analysis are
additional. The nominal allocation cannot fit the 20-hour target at this
throughput. The smaller allocation may be feasible, but neither is admitted
while changed-task acquisition remains unproven. Costs will need another
profile if the reward, initialization or curriculum changes. Lightweight
closeout evidence is under `fix3-v2/review/`; the notebook includes the
before/after plot, reward contact sheet, paired clips and concise conclusion.

### Phase 2: Sol Bootstrap And Student Readiness

**Purpose:** give the continual learner a real initial capability to retain.

Collect Qwen-controlled A data, perform one-time distillation, fit the initial
joint model, and construct the nonoverlapping initial replay/archive split.
Audit held-out A performance and language responsiveness. Provisional readiness
guides are at least 70% teacher success and 60% student success on a 20-layout
development panel, with the student within 15 percentage points of the teacher.
These are engineering guides, not hypotheses to test for significance.

Allow two bounded rescue attempts using clearer observation history,
demonstration coverage, or a common optimizer/model configuration. Do not
inject privileged geometric actions into the primary Qwen dataset as an
unreported shortcut. If Qwen cannot demonstrate a useful capability, report
that blocker instead of measuring "retention" of an unlearned task.

Confirm the initial controller is meaningfully worse at B and that an
unregularized or lightly regularized development learner can improve there.
Differences of roughly 10 percentage points provide a useful first guide,
not a mandatory post hoc condition for selecting a favorable STM environment.
Use continuous terminal errors to distinguish a binary-metric ceiling from
no adaptation requirement. Freeze common initialization and data provenance.

**Exit:** useful A skill, plausible B learning opportunity, valid initial
likelihood/Fisher assets, and a revised fresh-run forecast.

#### Phase 2 Execution Recipe (2026-11-12)

**Motivation:** move from Fix 3's small execution diagnostic to a bounded
assessment of the initial student and its ability to acquire navigation.
Do not require frozen Qwen to solve the hard task, and do not begin Phase 3
or confirmation automatically. The user authorized Phase 2 and its check-in.

Reuse the completed compatible Fix 3 bootstrap first: 292 captured intervals,
247 teacher-action examples, one completed KL stage and initial likelihood
fit, 239 retired examples and eight eligible replay entries. Verify the
completion seal, model/likelihood compatibility and disjoint evidence ledger.
Reusing that asset adds neither new teacher data nor another distillation.
A fresh checkout without an explicit bootstrap source instead collects up to
600 easy-A intervals and builds its own one-time initialization.

The common starting recipe remains top-L 1, context 4, hidden width 64,
LTM/STM ranks 4/1, replay capacity 8, new/replay batches 1/1, 161 return bins,
adaptation weight .025, ridge coefficient .1, Adam learning rate .001,
exploration logit SD 4, and FD strength zero. Reward and contact semantics
are the corrected Fix 3 versions. Online physics/control cadence is 1 s;
teacher collection uses 2 s. Record service misses and charged stopped work.

Evaluate the initial student and frozen teacher on easy-A seeds
192501--192520, and the student on hard-B seeds 192501--192510. Retain the
whole initial mixture and report clear/blocked strata, rather than selecting
only clear layouts to meet the provisional 70%/60% guides. The same exact
initial-checkpoint evaluations may be referenced across candidate runs;
evaluate new initializations separately. Check language conditioning without
fitting. Record preselected learned-student videos on both easy and hard
panels so they cannot be confused with privileged scripted feasibility clips.

Run two baseline development trajectories, seeds 192101/192102, up to 640
captured intervals each. Stretch both the texture/gain path and barrier
curriculum to that duration; do not replay the 320-interval drift twice.
If neither shows a ten-percentage-point hard-panel success increase, allow
at most two sequential, explicitly versioned rescue recipes: first remove
statistical ridge while keeping the other common settings; then, if needed
and affordable, collect a new bootstrap with teacher probability floor .01
instead of .001 and repeat that no-ridge pilot. Apply the new floor **before**
execution; never resmooth historical actions and pretend they were executed.
The second rescue initializes a fresh model and performs its one-time KL,
not repeated distillation during online learning. Keep both successful and
unsuccessful candidates. The ten-point trigger is an operational guide, not
a significance declaration or permission to choose confirmation outcomes.

Allocate at most **five active compute hours** to this phase, inside the
20-hour cumulative study target; stop optional rescue work when insufficient
time remains. All elapsed experiment work, labeling, tests, checkpoints,
evaluation and failed attempts count. Implementation labor is separate.
Seal the resolved recipe, named seeds and source snapshot; use immutable
child runs, `--resume`, checkpointed signals/STOP files and rolling notebook
updates. Publish a revised forecast with FD cost explicitly unmeasured until
profiled. End at the Phase 2 readiness/resource check-in, even if learning is
only partial or remains absent.

#### Phase 2 Conditioning Diagnostic And Targeted Rescue (2026-11-12)

The broader initial assessment found 7/20 easy-A successes (7/11 clear,
0/9 blocked) and 0/10 hard-B successes. Frozen Qwen also achieved 7/20 easy-A
successes. Thus initial approach competence is present but limited; neither
controller meets the original overall readiness guides. These are retained
results, not grounds for silently removing blocked layouts.

The language audit exposed a more specific conditioning issue: instructions
change the encoded Qwen features substantially, but action logits change by
less than about $5\times10^{-7}$ on the retained histories. An artifact-only
reconstruction of the 64-dimensional projection found absolute preactivation
median 11.59, all 32 instruction/history probes' coordinates at
$|\tanh(z)|>.99$, and a median local tanh derivative of zero in float32.
This is a plausible loss-of-sensitivity mechanism, not an isolated causal
proof or a result about STM FD. Preserve the complete diagnostic artifacts.

Finish the two already planned 640-interval baseline pilots. Supersede the
**unexecuted** ridge/floor rescue recipes with at most two targeted common
model-configuration rescues, recording a new source/configuration family:

1. Per-timestep, parameter-free RMS-normalize the Qwen feature vector before
   concatenating the original SI-unit controls and elapsed time. Use
   $v/\sqrt{\operatorname{mean}(v^2)+10^{-6}}$, differentiating through the
   denominator. Do not modify teacher/evaluator role features.
2. If needed and affordable, additionally RMS-normalize the projected
   64-dimensional vector before its tanh. This prevents the entire projected
   vector from having large magnitude simultaneously. Keep parameter counts,
   ridge .1, adaptation weight .025, probability floor .001 and other common
   settings unchanged so this is a conditioning intervention, not another
   hyperparameter factorial.

Use fresh deterministic model weights and empty Adam/Fisher/anchor ledgers.
Reconstruct the original 247 causal demonstration histories and executed
targets from sealed frames, contexts, probabilities, logits and return
records. Verify their hashes and mappings. Reuse the unchanged frozen-reward
labels, not old model-dependent Fisher assets. Each candidate gets its own
one-time KL, initial likelihood fit and newly computed Fisher/replay split.
This is independent initialization from a common demonstration dataset, not
online rehearsal of retired data or repeated distillation within a trajectory.
Count the original acquisitions once and expose repeated initialization compute.

Both rescues use the same development seed and 20/10-layout panels, with
640 new online intervals and explicit language/sensitivity diagnostics.
Training and inference must use identical normalization, without changing
the joint-likelihood objective or adding trainable parameters. Validate
functional gradients and the exact recurrent forward path before GPU work.

All Phase 2 versions share the **same five-hour cap**, including the original
baseline campaign. Concurrent CPU diagnostics are covered by its running
wall-clock ledger rather than charged again as overlapping full intervals.
Seal the original campaign as superseded only after both baseline results
are durable; completed children remain unchanged. End at the readiness and
resource check-in. No Phase 3 or confirmatory FD comparison is authorized.

#### Phase 2 Execution Record (2026-11-12)

The phase is complete and stopped at its check-in. All results are retained;
the original ridge/floor rescue proposals were not run. Fixed-layout outcomes
were unchanged in all four bounded development trajectories:

| Student configuration | New captured intervals | Easy-A before / after | Hard-B before / after |
|---|---:|---|---|
| Original baseline, seed 192101 | 620 | 7/20 / 7/20 | 0/10 / 0/10 |
| Original baseline, seed 192102 | 619 | 7/20 / 7/20 | 0/10 / 0/10 |
| Feature RMS, seed 192101 | 635 | 7/20 / 7/20 | 0/10 / 0/10 |
| Feature and projection RMS, seed 192101 | 623 | 7/20 / 7/20 | 0/10 / 0/10 |

The original frozen teacher also achieved 7/20 easy-A successes, comprising
7/11 clear and 0/9 blocked layouts. These panels are descriptive; repeated
layout evaluations are not independent training trajectories. Captures include
startup/fallback intervals, not an assertion that every capture is fitted.

Feature RMS alone left all tested initialization projection coordinates
saturated. Additional projection RMS reduced that fraction to zero, with
median local tanh slope .462 and maximum instruction-dependent logit change
.051, versus approximately $4.77\times10^{-7}$ in the original student.
Thus the measured sensitivity bottleneck is repairable, but repairing it did
not improve navigation success in these pilots. This is not an STM result,
proof of correct instruction following, or proof that saturation alone caused
the earlier failures. Common-controller learning remains unresolved; the
phase's operational hard-panel improvement guide was not met.

The two versions jointly charged **3.41 active campaign hours**, including
the recorded validation allowance. A separately sealed closeout review adds
a conservative five-minute allowance for final tests, notebook rendering and
artifact verification: **3.50 h total**, below the shared five-hour limit. The
conservative cumulative study charge is about **5.76 h**, leaving **14.24 h**
of the 20 h target. Measured processing was 2.92 s/captured interval. The
revised conditional forecasts are:

| Scope | Processing with hypothetical FD cost multiplier 1--2 | Evaluation at pilot panel size |
|---|---:|---:|
| Four pairs, 1,200 intervals per condition | 7.8--11.7 h | 1.41 h |
| Six pairs, 2,400 intervals per condition | 23.4--35.1 h | 2.12 h |

FD overhead remains unmeasured; development, extra evaluation and closeout
are additional. These forecasts do not authorize a larger study. The next
decision should address why the common learner has not acquired obstacle
navigation, rather than interpret an FD comparison without that prerequisite.
All trajectories have zero pending updates; both orchestration records and
their scientific source archives are sealed. The notebook includes the
historical baseline table, normalization diagnostics and paired outcome plots.
No Phase 3, FD efficacy trial, physical actuation or theory-primer edit occurred.
Closeout verified 23 existing completion seals, all ten notebook code cells
without Torch, completed-resume immutability and unchanged scientific sources.
The 124 focused Phase 2 tests and 51 final reporting tests passed. The extra
allowance is recorded separately rather than changing the completed forecast.

### Phase 3: Sol Bounded Development And Retention Matching

**Purpose:** calibrate both methods fairly, not assume that MNIST strengths,
ridge scales, or solve budgets transfer to a VLM policy.

Use two development replica seeds disjoint from confirmation. Start with
$\pi_0=.025$, a common short optimizer budget, no implicit weight decay,
and the profiled replay configuration. Tune a common learning-rate/solve
setting before treatment-specific regularization. If the common adaptation
weight is plainly unsuitable, a bounded shared check at .01 and .05 is
allowed and recorded. Do not tune it independently to favor an arm.

Use the task, reward formula and bin resolution admitted by the latest
versioned Phase 1 repair. Recheck return bounds and weight concentration on
the actual Phase 2 bootstrap; old smoke scales are not selected hyperparameters.
Calibrate the common RL scales before comparing FD strengths. Set the initial
temperature from a robust spread of bootstrap returns/advantages, then check
half/base/double temperature only if weight concentration or absent learning
warrants it. Inspect normalized weight concentration and saturation; a
weight-based effective count is a weighting diagnostic, not an iid sample
count. Initialize $\Sigma_A$ from stabilized bootstrap action residual scales
or a documented common isotropic scale, and freeze it after development.
Select exploration $\Gamma$ by observed control variation and safe task
coverage, not logit variance alone: a saturated softmax can make sizeable
logit noise physically ineffective. These are bounded, sequential common
calibrations, not additional treatment-specific factorials. Record all values
and preserve their normalizing terms in likelihood checks.

First obtain a strong Replay/EWC recipe. Explore a small ridge bracket,
initially $c_r\in\{.03,.1,.3\}$; extend to 0 or 1 only if a boundary is clearly
limiting. Then shortlist positive FD strengths using initial penalty-to-data
gradient ratios around .01, .1, and 1, followed by actual trajectories. These
ratios initialize a search, not evidence that the resulting penalties have
equal effects. Validate $\epsilon$ before changing strength.

Use held-out A and B development panels to plot acquisition versus retention
and cost. First require the control to remain within a provisional 10-point
A failure increase from initialization. Match FD's average and endpoint A
failure to the selected control within a provisional five-percentage-point
tolerance, while selecting for B performance. These tolerances must be checked
against panel resolution and uncertainty before being sealed. Repeated panels
improve measurement, not the number of independent learning replicas.

If no matched pair exists, report the frontier and keep the best informative
comparison with its retention qualification; do not erase it or silently
relax tolerances after fresh evaluation. Allow at most two documented
development repair rounds inside the allotted budget. Sol may correct
numerical defects and poor common settings without waiting for the user.

Before confirmation, seal model/role revisions, both recipes, drift duration,
return design, temperature/action scales, context/replay rules, sleep,
evaluation panels, target capability, inference convention, seeds, and analysis.
Decide trajectory length and replica count from measured costs before looking
at fresh outcomes. The starting target is 2,400 unique transitions per arm;
1,200--3,600 is the permitted pre-confirmation sizing bracket, subject to the
ramp-duration and readiness requirements.

**Exit:** a sealed comparison, retention status, capability target, and
resource forecast. Publish the selected and rejected development candidates
in compact artifact-backed form.

#### Phase 3 Execution Recipe (2026-11-12)

**Motivation:** Phase 2 repaired a saturated visual-to-LSTM projection without
improving navigation. Its 247 demonstrations all used the same forward
command, leaving steering to online exploration. Phase 3 therefore diagnoses
and calibrates common optimization, reward weighting and physical exploration
before attributing any result to FD. Keep the Phase 2 architecture with feature
and projection RMS; no new trainable parameters, prompts, task geometry or
reward formula are introduced.

Two implementation corrections are local to a new versioned development
runner: permit positive FD (the historical readiness runner rejected it),
and make the configured optimizer steps and learning rate effective after
initial Adam-state restoration. Preserve Adam moments, independent seeds,
atomic updates and exactly-once retirement. Earlier numerical code and
completed artifacts remain unchanged.

Use development seeds 193101/193102, disjoint from proposed confirmation
seeds 194101--194104. Fixed panels use easy-A seeds 193501--193520 and hard-B
193501--193510, including blocked layouts. Evaluate before training, at the
first drained complete episode boundary after half the 640-interval budget,
and at the end. Record the actual midpoint exposure; do not assume it was
exactly 320. Identical initial parameters may reference the same sealed
initial panel, with an explicit initial-asset identity, rather than repeatedly
charging identical evaluations. Later panels are evaluated separately.

Common calibration is bounded and sequential:

1. Use the recorded bootstrap interdecile spread divided by 2.5631 as a robust
   temperature scale, then inspect half/base/double. Prefer the smallest with
   normalized weight effective fraction at least .25, maximum weight share
   at most .1 and float32-safe log weights. These are weighting diagnostics,
   not iid sample counts. Retain the documented isotropic unit action variance:
   constant teacher logits cannot identify a useful empirical action covariance.
2. Reconstruct the same original demonstrations and build a fresh common
   one-time initialization and Fisher for the selected likelihood. Do not
   transplant the Phase 2 Fisher across a changed temperature. No new teacher
   data or online rehearsal of retired observations is implied.
3. On reversible scratch copies of the initialization, compare common
   learning-rate/step settings (.0003,1), (.001,1), (.001,2), (.003,1),
   (.003,2), (.001,4). Choose a finite, positive retained-data NLL reduction
   per step with symmetric working-model KL at most .25. This is a numerical
   calibration, not evidence of task learning. Restore parameters, Adam and
   named RNGs after every probe.
4. Inspect Gaussian logit noise SD 2/4/6/8 through the calibrated physical
   mapping. Prefer the smallest giving at least 20% forward-and-steering
   commands, at least 50% forward coverage, and no more than 30% large-pan
   commands on retained histories. If none meets all guides, retain the best
   steering-minus-pan coverage score. Hypothetical draws are not new data.

Start actual common-control trajectories with ridge .1, .03 and .3 on the
first development seed. Keep the entire 640-interval ramp rather than speed
it up for screening. If acquisition remains absent, one shared plasticity/
solve repair may check adaptation weight .05 and two/four optimizer steps.
Select the control before its second-seed replication; do not switch to a
luckier unreplicated candidate afterward.

Validate FD on the actual normalized model with common probes and
half/base/double epsilon. Require penalty max/min at most 1.25, gradient-norm
max/min at most 1.5 and adjacent gradient cosine at least .95. At most two
adjacent numerical brackets may be checked if necessary. Initial FD strengths
target penalty/data gradient ratios .01/.1/1; these do not assert equal
downstream effects. Measure actual update costs with restored-state scratch
fits, then start actual FD development at the middle ratio. If retention is
unmatched and time permits, try the appropriate adjacent strength. Common
plasticity and FD-strength repairs together are limited to two rounds.

Attempt both development seeds for the selected control and FD recipe, with
dynamic cost admission and **six active compute hours maximum**, including
validation, I/O, scoring, reporting and a five-minute closeout allowance.
The prior conservative study charge is 5.76 h; this phase does not authorize
Phase 4 or a whole-study extension. Record candidates omitted by budget rather
than invent outcomes. A numerical FD check is useful even if common task
learning remains unresolved, but cannot establish FD efficacy or readiness.

Select using mean/endpoint old-capability loss and hard-B acquisition. Match
FD's average and endpoint A loss to the selected control within five points;
20 A layouts give only five-point endpoint resolution, not proof of retention
equivalence. Keep unmatched frontiers and negative results. Seal a comparison
only to the extent supported by completed development replicas; do not claim
sample savings or automatically start fresh runs. Publish a revised forecast
using measured FD trajectory costs where available and explicitly identify
unmeasured extra confirmation panels.

#### Phase 3 Retention-Directed Repair Amendment (2026-11-12)

The first calibrated ridge-.1 trajectory lost easy-A capability from 5/20
to 0/20 and gained no hard-B success. Its final controls showed a strong
right-turn bias across layouts, rather than successful obstacle navigation.
The original proposed repair increased adaptation weight and optimizer steps;
that direction is not well motivated when forgetting already exceeds the
ten-point retention guide. Preserve that proposal and its implementation as
history, but do not execute it mechanically in this observed regime.

Finish all three already admitted ridge candidates. If any establishes the
operational hard-task gain at acceptable retention, continue the original
development schedule unchanged. Otherwise allow a separately versioned
supervisor to replace the **unexecuted** common plasticity repair with a
retention-directed shared configuration: learning rate .0003, one optimizer
step and adaptation weight .01, using the best original control's ridge.
Keep temperature, action variance, exploration, architecture, reward, replay
and drift fixed. These are already allowed common calibration choices, not
FD-specific tuning or a new likelihood family.

The replacement may reuse the sealed Phase 3 initialization and Fisher:
their model parameters and likelihood design are unchanged. No KL stage,
teacher acquisition or online replay of retired data is repeated. Seal the
old orchestration only after all three control results and the stopped
writer's budget checkpoint are durable. Preserve its source archive and
every completed/partial unit. Reference historical controls explicitly,
without charging them again or combining different recipes as one condition.

Evaluate the gentler candidate on the first development seed, then select
between it and the original controls using the same acquisition/retention
rules. Attempt the selected control's second seed and the selected FD
comparison on both seeds as the remaining budget permits. A matched original
control may remain preferable; the amendment does not presume the repair
works. Retain all negative results. The gentler common repair counts as one
of the maximum two development repair rounds; any earlier partially executed
plasticity repair also consumes a round. At most one adjacent FD-strength
repair remains, and only if the total limit permits it.

Both orchestration versions share the **same six-hour Phase 3 ceiling** and
the same prior study ledger. Supervisor waiting overlaps the original run
and is not charged twice. Report the versioned handover, cumulative charge
and budget omissions in the notebook. The original scientific source files
remain frozen; the new supervisor is a separate module. No Phase 4 or
physical operation is authorized by this amendment.

**Refinement before executing the repair:** further artifact review found
zero successful training episodes among the first candidate's 43 episodes.
Its median joint data NLL was 165.54, versus EWC .00769 and ridge .0000234.
These objective magnitudes are not gradient ratios or a causal diagnosis,
but the SD-8 behavior noise has variance 64 while the working action scale
was only 1. This motivates calibrating relative likelihood scales as well
as reducing update aggression. A Phase 2 SD-4 trajectory had three successes
in 53 episodes, under other different settings; that comparison is a lead,
not an isolated exploration effect.

The authoritative unexecuted repair recipe therefore supersedes the simpler
retention-only proposal above: **learning rate .001, one optimizer step,
adaptation weight .01, exploration SD 4, action variance 16**, and the best
original control's ridge. Retain temperature 2.8375266913896, architecture,
reward, stream and replay. Matching the unit-weight action scale to the
known Gaussian behavior variance is a documented scale choice, not proof that
the joint working model is correctly specified.

Unlike the earlier retention-only proposal, this changes the likelihood
design. Build a fresh independent common initialization, one-time KL/NLL fit
and Fisher from the same 247 original demonstrations; **do not reuse the old
Fisher or copy its initial evaluations**. No new teacher data are acquired.
If development ultimately selects an original control rather than the new
recipe, its FD comparison must use that original control's own compatible
initialization, likelihood and panels. All preparation and trajectories still
share the same six-hour cap. Neither preliminary repair proposal was executed.

#### Phase 3 Interruption Record (2026-11-12)

At the user's request, both tmux workers stopped gracefully at 21:56 UTC.
The ridge-.1 and ridge-.03 controls are complete (627/625 captures): easy-A
success fell from 5/20 to 0/20 in both, and hard-B success stayed 0/10.
The ridge-.3 candidate is saved at 330/640 intervals during midpoint
evaluation. Its missing endpoint is not a failure result. The tested
conditional supervisor stopped while waiting; no repair or FD trajectory
has begun and no source handover has occurred.

The durable Phase 3 charge is 2.405 h, cumulative study charge 8.161 h;
roughly 3.595 h of this phase's shared ceiling remains. Idle pause time is
excluded. Seven completed seals and both active journal chains/recovery
snapshots passed read-only integrity checks. All frozen scientific sources
and the mathematical overview are unchanged. Detailed restart commands and
the exact partial unit are recorded in `PLAN19_HANDOFF.md`. Phase 4 remains
unauthorized.

#### Phase 3 Execution Record (2026-11-12)

The resumed campaign completed and stopped at its development check-in.
All original artifacts and the separately versioned retention repair remain
immutable; no original scientific source or theory-primer content changed.

| Candidate | Development seed | Easy A, initial to final | Hard B, initial to final | Average A loss (percentage points) |
|---|---:|---:|---:|---:|
| Replay/EWC, ridge .1 | 193101 | 5/20 to 0/20 | 0/10 to 0/10 | 18.3 |
| Replay/EWC, ridge .03 | 193101 | 5/20 to 0/20 | 0/10 to 0/10 | 18.3 |
| Replay/EWC, ridge .3 | 193101 | 5/20 to 2/20 | 0/10 to 0/10 | 16.1 |
| Gentler variance-16 repair | 193101 | 5/20 to 2/20 | 0/10 to 0/10 | 3.5 |
| Replay/EWC, ridge .3 | 193102 | 5/20 to 0/20 | 0/10 to 0/10 | 18.5 |

Average A loss is initial success minus the exposure-weighted trapezoidal
mean success over three checkpoints, not an average of independent replicas.
The gentle repair retained all five initial easy successes at midpoint, but
did not improve endpoint acquisition or retention. The recorded conservative
selection rule therefore kept original ridge .3 for replication. Its mean
endpoint A deterioration was 20 points, exceeding the ten-point guide;
common hard-task learning remains unresolved. This is not a negative FD result.

FD passed the half/base/double numerical checks with epsilon .01 selected.
Initial gradient ratios .01/.1/1 gave strengths .8177/8.1773/81.7725.
Scratch two-step fits measured .2653 s control versus .3799 s FD (1.43x),
excluding full-trajectory scoring, checkpointing and evaluation. The first
FD trajectory was not admitted: its 69.8-minute estimate, even before the
safety margin, exceeded 63.8 minutes remaining excluding closeout. No FD
trajectory, retention-matched efficacy comparison or sample-savings estimate
was produced. Missing experiments are omissions, not failures.

Phase 3 charged 4.964 active hours including its five-minute closeout
allowance, inside the shared six-hour ceiling. Cumulative study charge is
10.719 h, leaving 9.281 h against the 20-hour target. Control processing
measured 3.12 s/captured interval. Whole-trajectory FD overhead is unmeasured;
the preserved forecast's evaluation-only rows are not total fresh-study times.
No confirmation scope is admitted on the strength of these results.

All 19 completion seals, 72 frozen scientific sources and unchanged theory
hash verified. Completed resume made no seal changes and imported no Torch.
All 11 notebook code cells executed without Torch; 53 final reporting tests
and 79 supervisor runtime acceptance tests passed. Both supervisor trajectories
finished with no pending updates. The GPU is free; Phase 4 remains unauthorized.

#### Phase 3 Fix 1: Stationary Initialization And Bulk Fisher (2026-11-13)

**Motivation:** the preceding development did not establish a suitable starting
point for the continual-learning experiment. It reused only 247 usable teacher
histories, performed one distillation pass and one joint-NLL pass, and supplied
no fixed-dataset convergence curves. Both LTM and STM could acquire the initial
skill, although EWC protects only LTM. Most importantly, the initial Fisher
used the online $\pi=.025$ retirement EMA: 239 retirements concentrated weight
as though there were about 79 equally weighted terms. That is a weighting
diagnostic, not an iid effective sample size. Neither numerical finiteness nor
frozen-Qwen pretraining establishes an adequately fitted controller or a
calibrated initial Fisher for this likelihood.

Repair initialization before drawing conclusions about the common learner or
FD. The local information-compression argument in the mathematical overview
motivates a well-fitted anchor and an accurate initial information estimate;
it does not promise that more data alone cures poor coverage, misspecification,
or incomplete optimization. This repair must distinguish those possibilities
with plots, rather than simply acquire a much larger dataset.

**Scope and precedence:** this is a new, separately versioned initialization
and development campaign, not a mutation of the completed Phase 2/3 runs or
the earlier retention-directed repair. Preserve their code identities,
configuration, checkpoints, outcomes and completion seals. This subsection
supersedes their initialization procedure and remaining resource assumptions
for the new campaign only. Do not edit `mathematical_overview.ipynb`.
Writing this amendment does not launch it. Once separately authorized, Sol
may implement and execute the bounded repair without further user review at
each internal checkpoint. Phase 4 and physical robot operation remain deferred.

**Resource decision:** the user has relaxed the original whole-plan 20-hour
target. Budget **8--10 additional active compute hours**, with a **ten-hour
ceiling for this repair**, not ten hours remaining across all of Plan 19.
Keep the historical cumulative ledger and charge new work separately. Further
data collection or a larger study can be proposed after inspecting this repair;
neither adequate convergence nor a successful FD comparison is guaranteed.

##### 1. Freeze And Audit The Initial Sampling Regime

Collect only at the initial A point: fixed initial textures, steering response,
barrier-placement distribution, instruction/coaching protocol, reward, control
cadence and horizon. Vary independently seeded layouts and episodes according
to that fixed distribution; do not advance either curriculum/drift clock as
the initialization dataset grows. No online learning occurs during collection.
This is conditional regression on recorded histories, not a claim that adjacent
transitions or overlapping recurrent contexts are marginally independent.

Keep the frozen Qwen demonstrator/evaluator and the admitted task/reward
revision. Audit initial images, action/control diversity, ball bearing and
distance coverage, return bins, success/collision/timeout fractions, and chosen
routes. The previous demonstrations were all forward commands: collecting
more copies of that behavior is not evidence of useful navigation coverage.
Do not filter away failures or select episodes by their eventual returns.
If collection needs a prompt/coaching correction, record a new protocol and
dataset version before using it; do not silently pool incompatible designs.

Start with a small, nested data ladder, approximately 256, 512 and 1,024 usable
training histories, rounded to complete episodes. These are checkpoints for
inspection, not assumed sufficient sample sizes or mandatory acquisitions.
Use measured learning curves and remaining time to choose whether another
doubling is worthwhile. Historical demonstrations may be referenced only when
their complete protocol and records match; count their original acquisitions
once, and charge any new processing. Report transitions, usable histories,
episodes, optimization exposures and model-score draws separately.

Assign whole episodes to training or a fixed validation pool using a named
split seed; aim for approximately 20% validation episodes with enough episodes
for a meaningful diagnostic. No history/context may cross that split.
Validation outcomes never enter fitting, Fisher construction, replay or EWC.
They guide development, so they are not fresh confirmatory evidence. Keep
capability evaluation layouts separately identified and disjoint from collection.

##### 2. Fit A Common LTM-Resident Initialization

Retain the admitted quantized backbone, feature/projection normalization,
top-$L$ adapter placement, ranks, LSTM and heads. Train LTM adapters and dense
LSTM/readout parameters; hold STM at a neutral effective contribution throughout
initial fitting. Initialize LoRA factors normally with random $A_S$ and zero
$B_S$, rather than zeroing both factors and preventing later learning. Check
that STM tensors remain unchanged and that the published parameter-bank
partition is complete. Both online methods will start from the same asset.

Use this ordering:

1. **One initial distillation stage:** fit recorded teacher action distributions
   using multiple offline KL passes, not one pass by definition. Evaluate KL
   on the same training/validation histories at fixed checkpoints. Repeated
   passes are optimization of existing data, not new observations. No new
   teacher-action supervision resumes after online learning begins.
2. **Joint-likelihood fitting:** fit the declared return/action NLL on all
   initialization training records, with frozen recorded baselines, return
   bins, temperature and action covariance. Use no EWC, ridge, STM FD penalty,
   or adaptation weight during this stage. The intrinsic advantage-dependent
   weights inside the normalized likelihood remain; equal treatment of
   records does not mean removing those likelihood terms. Fit the LSTM before
   constructing EWC. Keep distillation and NLL stages and optimizers explicit.
3. **Adequacy review:** plot fixed-set train/validation joint NLL, its actor
   and critic components, teacher KL, and gradient/update diagnostics versus
   optimization exposure. Show multiple passes and whether a modest additional
   solve still reduces the same objective. Record the checkpoint-selection
   and plateau rules before the main fitting run; retain the entire curve,
   not a first-example/last-example comparison. Choose the accepted checkpoint
   using the declared likelihood/validation rule, not a lucky navigation trial.

Separate optimization from data adequacy: first study repeated fitting on a
fixed dataset; then compare fitted checkpoints at larger nested dataset sizes.
For data-size comparisons use the same raw initialization and fitting rules,
or clearly label warm-started extensions and account for their extra exposure.
Changing likelihood scales requires a newly identified fit and Fisher; do not
transplant an estimate across a changed likelihood. Small development-only
learning-rate/solve corrections are allowed, with recorded reasons and costs;
this is not a new architecture or broad hyperparameter search.

Plot easy-A capability at the distillation and accepted NLL checkpoints, with
preselected egocentric/top-down clips. Inspect whether NLL fitting destroys
the distilled approach skill. Retain negative outcomes and distinguish
unresolved optimization, overfitting, deficient demonstrations and a working-
likelihood limitation. Initial competence means the initial A task, not solving
the final hard B task in advance. Finite loss and a visually flat curve alone
do not prove a global MLE, identifiability or classical likelihood efficiency.

##### 3. Build An Equal-Weight Initial Fisher At The Accepted Anchor

Freeze the complete fitted model at $\widehat\Theta_0$, keeping STM neutral.
For $N$ initialization training histories and $M$ model-label draws per history,
estimate the LTM diagonal of the single declared model Fisher as

$$
\widehat d_0=
\frac1N\sum_{i=1}^N\frac1M\sum_{m=1}^M
s_L(h_i,J_{im},Z_{im};\widehat\Theta_0)^{\odot2},
\qquad
(J_{im},Z_{im})\sim p_{\widehat\Theta_0}(\cdot\mid h_i).
$$

Here $s_L$ is the LTM block of the log-likelihood score, and $\odot2$ means
coordinatewise squaring. Draw the return label from the fitted categorical
head, then the action from its conditional Gaussian; detach synthetic labels
before differentiation. Evaluate every contribution at the same accepted
anchor and fixed conditioning recipe. Do not use teacher-label gradient outer
products, regularized-loss gradients, or the square of a batch-mean score.

**No $\pi$, decay, online retirement EMA or numerical ridge enters this bulk
average.** All training histories have weight $1/N$. Store named model-label
seeds and resumable per-history sums/counts. Repeated label draws reduce
Monte Carlo error; they do not increase the number of observed histories.

Keep normalization explicit:

$$
D_0=\operatorname{diag}(\widehat d_0),\qquad
\Lambda_0=N D_0,\qquad a_0=\widehat\Theta_{L,0}.
$$

$D_0$ is the average per-observation Fisher approximation; $\Lambda_0$ is
its accumulated-information counterpart for a summed initialization likelihood.
Neither is an additional Fisher estimand. Record $N$ and both conventions.
The existing mean-NLL online objective uses $\omega D_t$, so initialize its
archive with $D_0$, not $N D_0$ followed by another multiplier for sample count.
Test the sum-versus-mean conversion explicitly. This preserves equal initial
weights without silently changing the subsequent adaptation-weight convention.

Diagnose Fisher stability against both history count and model-label budget.
Use nested draw counts such as 1, 2 and 4, plus independently seeded estimates
on a fixed diagnostic subset. Plot trace and relative diagonal disagreement,
with absolute errors where a near-zero denominator makes relative error
misleading. Separate history-sampling variability, Monte Carlo variability
and a genuine likelihood/modeling limitation. Choose any operational tolerance
before the full estimate and publish it; do not hide instability with a floor.

Check local quadratic behavior along a few scaled actual LTM update directions,
using fixed held-out A histories and the exact predictive KL already available.
Compare observed NLL change after subtracting its first-order term with the
diagonal quadratic, and show the exact-KL curvature reference separately.
The diagonal is an approximation to the full Fisher; observed-data Hessian
agreement needs modeling/fit assumptions. A persistent diagonal/full discrepancy
is not automatically Monte Carlo error. Do not require false exact agreement,
materialize a dense Fisher, or present these checks as proof of LAN.

##### 4. Seal Initialization, Then Reattempt Bounded Development

Summarize **all training records** into the bulk EWC asset and mark them
archived exactly once; start online replay empty. Validation stays excluded.
Do not retain a tail of the same records in replay or later admit them to EWC
again. Store their IDs, conditioning/protocol identity, count, anchor, diagonal,
parameter ordering and fit/Fisher diagnostics in the sealed asset. Diagnostic
access to retained initialization files is not permission for online replay.

Only now enable STM learning and online $\pi$-weighted retirement updates,
and start the continuous curriculum/drift clocks from their initial point.
Publish the common optimizer-state policy; copy the same parameters, Fisher,
anchors and compatible optimizer state to both methods, with fresh, named
online RNG streams. No initial KL optimizer state may leak into only one method.

Reuse the preceding development principles, not their selected numeric answers.
Recheck common update/exploration behavior and FD half/base/double numerical
resolution at the repaired anchor. Prefer a narrow, sequential common-control
calibration, then an FD strength near the middle initial gradient-ratio guide;
do not blindly repeat the entire discarded ridge screen. Attempt two paired
development seeds for Replay/EWC and FD, initially using the measured
640-interval pilot scope and the same slow curriculum. Keep initialization,
architecture, likelihood, replay resources and non-treatment settings matched.
Share layout/exogenous RNG schedules where possible; policy-dependent visited
histories need not be identical. Use separate seeds from later confirmation.

Retain the existing initial/midpoint/final A/B panels and development-only
mean/endpoint retention comparisons, evaluated relative to this new common
initialization. Report acquisition and retention jointly, including unmatched
frontiers. A numerical FD pass alone is not efficacy evidence; a missing run
is not a negative result. Do not tune on confirmation seeds, claim fresh
significance or sample savings from this bounded development, or start Phase 4.

##### Implementation, Recovery And Reader-Facing Diagnostics

Implement a separately versioned entry point/configuration with `--resume`.
Keep the frozen historical scientific implementations recoverable; do not
reopen their sealed orchestration or remove their STOP files. Use the existing
project-local model download default and optional explicit reuse path.

Replace per-example offline full checkpoints with short transactional blocks,
initially targeting at most 30--60 seconds of unsaved numerical work, plus
mandatory stage/data-size boundaries. Save parameters, Adam state, data order
and cursor, named RNG states, accepted-checkpoint identity, partial Fisher
accumulators, metrics cursor and resource ledger together. Publish metrics
only with their committed state. An unexpected halt may replay an uncommitted
block, but must not duplicate acquisitions, metrics, archive admission or
Fisher contributions. Replayed computation still counts toward cost. Keep
existing real-time collection safety and episode recovery; do not apply an
offline checkpoint shortcut to live actuation.

Before expensive work, add focused CPU tests for neutral STM with live future
gradients, LTM-only initial fitting, absence of initial penalties/EMA,
equal Fisher weights and partition/order invariance, fixed-anchor model scores,
normalization/count handling, episode/context split isolation, empty initial
replay, and exactly-once bulk admission. Test interruption and `--resume`
mid-fit and mid-Fisher against uninterrupted results, immutable completions,
and the completed-run no-training path. A tiny exact-output Fisher reference
is appropriate for testing; a production dense matrix is not.

Append a concise **Phase 3 Fix 1** section chronologically in
`plan19_results.ipynb`; retain the earlier development and its limitations.
Refresh committed results after a stage/data-size unit and at roughly
15-minute intervals when new results exist. Near the top show stage, acquired/
usable training/validation counts, passes, Fisher progress, completed/remaining
pilots, charged hours and revised remaining-time range. Mark pending outcomes
as pending, never as zero. Keep detailed journals outside the narrative.

The reader-facing story is four compact diagnostic groups: coverage/data size;
fixed-set optimization and validation curves; Fisher stability/local quadratic
checks; and the paired acquisition/retention comparison. Include selected
synchronized clips and a small settings/outcome table. Define each metric next
to its plot. The notebook remains artifact-only: no training, downloads, large
Fisher calculations or repairs. Show a clear incomplete/schema-incompatible
message when needed, while permitting explicitly labeled committed progress.

##### Compute Allocation And Check-In

| Work | Additional active wall-clock estimate |
|---|---:|
| Stationary collection, repeated offline fitting and validation | 3--4 h |
| Bulk Fisher, stability and local quadratic diagnostics | About 1 h |
| Bounded Replay/EWC and FD development reattempt | 3.5--4 h |
| Final checks, notebook and closeout | 0.5--1 h |
| **Total planning range / ceiling** | **8--10 h / 10 h** |

The original controls measured 45--52 minutes per pilot, and comparable FD
pilots were projected near 70 minutes; whole-trajectory FD cost remains
unverified. Offline fitting previously spent roughly three-quarters of its
time checkpointing, motivating the block-checkpoint repair, not a promised
speedup. Include an early 15--30-minute measured timing/recovery check inside
the allocation. Reforecast collection, fitting, Fisher and evaluation before
admitting larger units. Count all active testing, scoring, I/O, checkpointing,
reporting and resumed/replayed work once; engineering labor and idle user
pauses are separate. This is a compute ceiling, not a ten-hour coding promise.

At approximately four to five charged hours, publish an initialization
readiness review and remaining forecast. Permit multiple passes and evidence-
guided data growth; do not abandon a promising fit because one small checkpoint
looks poor. Equally, do not spend the rest on FD trajectories from an obviously
inadequate anchor. Sol may redistribute the above shares within ten hours,
but must reserve closeout time and report any omitted development units.
Additional data are a later explicit decision, not an automatic budget extension.

**Exit:** a versioned initialization asset with diagnostic evidence, or a
specific unresolved initialization limitation; a bounded development comparison
where feasible; and a concise notebook check-in proposing the next action.
Publish optimization, data, Fisher, initial capability and retention readiness
separately. Preserve partial useful results and recommend more data only when
the observed diagnostics support it. Convergence is not guaranteed by the
budget, nor should a budget expiration be presented as a scientific rejection.
Stop for review; no automatic Phase 4 or physical motion.

##### Fix 1 Execution Recipe (2026-11-13)

The user authorized this repair. A separately versioned implementation now
uses whole-episode hash splitting, approximately 20% validation episodes,
and a fixed first-rung validation panel across the nested data-size study.
Compatible original teacher records are reused without reusing any fitted
parameters, Fisher, anchor or optimizer. New collection chunks remain at A.

The fixed offline policy permits up to 12 KL passes and 16 NLL passes, with
at least six passes before a training-plateau decision, four-pass patience
and relative training-improvement tolerance $10^{-4}$. Validation selects
the earliest minimum of the stated stage objective, including epoch zero;
training plateau and validation selection are distinct diagnostics. Batch
size is one initially. Checkpoint blocks target 45 seconds or 32 numerical
items, whichever comes first. Likelihood temperature is 2.8375266913896 and
action variance 16, shared across all repaired initializations and methods.
STM remains neutral; all-bank online Adam moments reset equally at handoff.

Attempt at least two data-size rungs when admitted. After the second, a
numerically usable fit with less than 1% further fixed-validation NLL
improvement can stop growth; preserve the development reserve after roughly
four charged hours. Seal each growth decision so a later restart cannot
change a past admission. Select the minimum fixed-validation NLL among
completed rungs, with the earliest tie, and retain every candidate and curve.

Five preselected easy-A layouts at each rung compare distillation and NLL
behavior. The selected asset receives the full 20-A/10-B initial panel;
these are development measurements, not independent efficacy replicas.
Bulk Fisher uses four model-label draws per training history, nested 1/2/4
diagnostics and independently seeded draws on eight diagnostic histories.
An initial relative-diagonal disagreement guide of .5 is descriptive and
does not certify full-Fisher accuracy or a LAN regime. Zero/near-zero scales
retain absolute-error diagnostics. No initial adaptation weight is used.

Acceptance passed 69 focused tests, including abrupt interruption/resume,
completed-run no-Torch immutability and a tiny CPU end-to-end handoff. The
19 historical completion seals and scientific sources passed a read-only
audit. The campaign started in tmux `plan19-phase3-fix1`; operational notes
and the same-flags restart command are in `PLAN19_HANDOFF.md` and the README.
The separate repair ledger includes a conservative ten-minute pre-execution
validation allowance and ten-minute closeout allowance. This is an execution
recipe and progress record, not evidence that initialization or FD succeeded.

##### Fix 1 User-Requested Pause (2026-11-13, 12:09 PST)

The campaign stopped cooperatively for node reuse, preserving STM FD seed
195101 at 329/640 incoming intervals during its midpoint evaluation. The
preceding Replay/EWC trajectory is complete; the second-seed pair remains
unstarted. Initialization and the 515-history bulk Fisher are already sealed;
resumption must continue the existing trajectory, not recollect or refit.

The durable repair charge is 17,376.676289215 seconds (4.827 hours), with
5.173 hours left inside the separate ten-hour cap, including closeout.
Twenty-one completed-unit scalar seals, 74 scientific source hashes, the
parent/active recovery journals and the reserved mathematical overview passed
handover verification. The GPU is released, the root STOP marker remains,
and restart instructions are recorded in `PLAN19_HANDOFF.md`. No Phase 4 or
additional Fisher reference computation was started. This interruption does
not change the experimental recipe or imply an FD outcome.

##### Fix 1 Closeout And Observed Limits (2026-11-13, 18:43 PST)

The separately versioned repair is complete; the previous studies and their
limitations remain immutable. Both fitted data rungs and all four development
pilots are sealed. Accepted training sizes were 259 and 515 histories with
the same fixed 65-history validation pool. Selected validation joint NLL was
19.3439 and 19.3282; the recorded growth rule stopped before 1,024 because
improvement was below 1%. Distillation and accepted-NLL full A panels both
returned 5/20 successes. Passing the fit's plateau/selection rule is not proof
of global optimization, adequate data or navigation competence.

All 515 training histories contributed equally to the bulk initial Fisher,
with no initial adaptation weight or decay; validation remained excluded.
Online replay began empty and bulk archival occurred exactly once. A separate,
independently seeded 16-model-draw reference on the same histories/anchor was
admitted after all pilots completed. This diagnostic did not replace the
primary four-draw Fisher, refit any parameters or change either condition.
The primary/reference traces were 176.1032/200.3178 and their relative diagonal
L2 difference was .24687. The eight-history subset remained much noisier;
the primary-four/reference-sixteen discrepancy there was 1.2166. Neither
reference is an oracle; retain the initial stability caveat rather than
retroactively changing its tolerance or declaring Fisher convergence.

| Development seed | Replay/EWC endpoint A | STM FD endpoint A | Endpoint B, both methods |
|---|---:|---:|---:|
| 195101 | 0/20 | 4/20 | 0/10 |
| 195102 | 4/20 | 4/20 | 0/10 |

All pilots began at A 5/20 and B 0/10. FD has a descriptive endpoint retention
lead on one seed and ties on the other; only the second seed met the recorded
retention-matching guide. No B acquisition was observed at any measured panel.
Teacher most-probable actions remained forward-only, and the four online
trajectories produced only three training successes in 159 episodes. These
observations motivate a separately versioned steering-coverage/online-
acquisition diagnostic, not immediate fresh confirmation or an assumption
that more copies of the same demonstrations will solve the problem. The
present repair does not isolate the acquisition bottleneck or establish
sample savings. **Phase 4 remains deferred.**

Main repair charge was 25,536.977911302 seconds including its ten-minute
closeout allowance; the reference charged 354.395144109 seconds including its
one-minute closeout allowance. Combined additional repair charge is
**7.192048 hours**, below the separate ten-hour cap; cumulative historical
study charge is 17.911503 hours. No omitted development units or further
data acquisition are silently assumed.

Final checks passed 146 focused tests, all 45 historical/new scalar completion
seals, all 74 frozen scientific source hashes, unchanged reserved theory, and
trusted completed pilot checkpoints with no queued updates or duplicate
retirements. All 12 canonical notebook code cells executed with model/training
imports blocked. Completed main resume preserved its 25 seals without Torch.
A post-seal notebook-refresh exception was repaired in reporting-only code:
metadata-only campaign versions no longer obstruct generic held-out plotting
or masquerade as fresh evidence. The scientific completion and original log
remain untouched. The notebook now includes final paired outcomes, Fisher
reference, limitations and a qualified next action; no GPU worker remains.
Operational details are in `PLAN19_HANDOFF.md`.

#### Phase 3 Fix 2: Curvature-Aware Updates And Solver Cost (2026-11-14)

**Motivation:** Fix 1 repaired initialization, but investigation of its online
solver exposed a separate failure. Of 2,170 online optimization events, 2,134
(98.34%) reported exactly zero EWC penalty at the gradient evaluation. Each
event used one Adam step. The LTM anchor was fixed inside that step, then
retirement usually copied the accepted parameters into the anchor before the
next event. The new displacement therefore did not encounter the EWC restoring
gradient in another optimizer iteration. A tiny CPU reproduction through the
actual learner produced identical parameter trajectories after a large change
in EWC strength when ridge and FD were disabled to isolate this mechanism.
The per-event STM ridge also has zero starting gradient in a one-step explicit
update. These findings establish an implementation/solver concern; they do
not establish the cause of every retention or navigation failure.

The agreed statistical interpretation is a **recurrent centered information
summary**, as described in `mathematical_overview.ipynb`. Preserve that model.
Do not add an independently estimated archived score or a new statistical
regularizer merely to obtain a nonzero initial gradient. Instead compare two
economical numerical mechanisms: use the current summary's curvature
implicitly, or use a one-event-old EWC center to supply an explicit restoring
gradient. Include three proximal iterations as a bounded optimization
reference. The question is which recipe provides useful learning and retention
for its compute cost, not which produces the largest penalty value.

**Scope and ownership:** Astra specifies the mathematical/numerical contract
here; after execution is authorized, Sol implements, checks, selects and runs
the bounded repair autonomously, recording material corrections. Preserve all
previous code identities and completed artifacts. Reuse the sealed Fix 1
initialization and primary Fisher; do not collect another initialization
dataset, substitute the later 16-draw reference, or edit the reserved theory
notebook. This amendment supersedes the online solver and anchor-publication
rules for the new version only. Phase 4, physical actuation, LFUs, adaptive
$\pi$, new architectures and a broad solver/hyperparameter factorial remain
outside this repair. Writing this section does not authorize execution.

##### 1. Statistical Contract And The Meaning Of The Anchor

Let $c_k=(c_{L,k},c_{S,k})$ be the accepted parameters before statistical update
event $k$, and let $D_k$ be the archived, mean-per-observation LTM Fisher
diagonal. Conditional on the calibrated recurrent summary, represent its
weighted contribution by

$$
Q_{A,k}(\theta_L)
=\mathrm{const}+\frac{\omega}{2}
(\theta_L-c_{L,k})^TD_k(\theta_L-c_{L,k}),
\qquad \omega=\frac{1-\pi}{\pi}.
$$

The population justification, with $P_c$ held fixed while the candidate moves,
is the regular-model identity

$$
\mathbb E_{X\sim P_c}
[-\log f(X;c+\delta)+\log f(X;c)]
=\operatorname{KL}(P_c\Vert P_{c+\delta})
=\tfrac12\delta^T\mathcal I(c)\delta+o(\|\delta\|^2).
$$

The old expected score vanishes at its current modeled center; motion of the
next generating distribution appears in the live-data gradient. Zero expected
score alone does not eliminate the random linear term in a finite-sample LAN
expansion. In the centered-summary representation, that information is already
encoded in the random estimated center and its uncertainty. Appendix A's
information-summary assumption supplies this recurrent approximation; neither
copying an arbitrary tensor nor accurately estimating curvature proves it.
This phase adopts the agreed approximation rather than introducing another
archived-gradient estimator. [Local asymptotic normality][lan]

For an LTM-only illustration, suppress STM and ridge and approximate the live
likelihood by its gradient $g_k$ and Hessian $H_k$ at $c_{L,k}$. The locally
accepted displacement is

$$
\delta_k^*=-(H_k+\omega D_k)^{-1}g_k
$$

on regular directions where $H_k+\omega D_k$ is positive definite. Completing
the combined quadratic's square places its linear information in the next center. With
matched population curvature and no extra penalties, this gives
$\delta_k^*\approx\pi(\theta_{L,k+1}^\star-c_{L,k})$. Thus zero initial EWC
gradient is compatible with effective first-step retention. The implementation
below uses diagonal positive numerical metrics and does not require an inverse
of the network Fisher or claim an exact Gaussian sufficient statistic.

Define the live objective $f_k$ as the existing mean new/replay NLL recipe plus
the existing age-dependent STM FD term. Its gradient is $g=\nabla f_k$; only
the NLL component is a negative score. Retired information enters through the
summary, not through another pass over retired observations. The replay buffer,
conditional likelihood, loss normalization, frozen return targets and FD
definition remain those already admitted.

##### 2. Three Numerical Recipes, With Common Ridge And Scaling

For compact formulas use full trainable-coordinate diagonal operators

$$
E_k=\omega\operatorname{blockdiag}(D_k,0_S),\qquad
R_k=\omega\kappa_k I,\qquad
\kappa_k=c_r\max\!\left(\frac{\operatorname{tr}D_k}{d_L},s_{\min}\right).
$$

$E_k$ protects LTM only; $R_k$ is the previously declared statistical ridge
on both banks, centered at $c_k$. Keep this ridge treatment identical between
recipes. In particular, do not give the lagged candidate an effectively absent
STM ridge merely because its explicit gradient is zero on the first step.
Only the EWC center is lagged in that candidate; ridge remains centered at the
current event's accepted parameters and is handled implicitly in every recipe.

At inner iterate $x_j$, let $M_j$ be a positive diagonal optimizer metric.
Use the same specified rule in every recipe: a bias-corrected exponential
second moment of the **live gradient only**, with initial values zero,
$\beta_2=.999$, $\epsilon_{\mathrm{opt}}=10^{-8}$, and

$$
v_r=\beta_2v_{r-1}+(1-\beta_2)g_r^{\odot2},\qquad
M_r=\operatorname{diag}
\left(\frac{\sqrt{v_r/(1-\beta_2^r)}+\epsilon_{\mathrm{opt}}}{\alpha}\right).
$$

$r$ counts gradient evaluations, not acquired observations. Use the actual
current $g_r$ in the numerator, with no first-moment momentum, implicit weight
decay or EWC/ridge contribution to $v_r$. This is a specified adaptive proximal
gradient method, not unchanged Adam. Reset this optimizer state consistently
for all forks; do not reinterpret historical Adam moments as this state.
Start from the previously used $\alpha=.003$ and record all numerical settings.
The numerical term $\delta^TM_j\delta/2$ controls optimizer steps; it is not
another statistical ridge term or an additional information admission.

| Recipe | EWC center | EWC handling | Optimizer steps/event | Role |
|---|---|---|---:|---|
| `proximal_1` | $c_{L,k}$ | Exact diagonal proximal correction | 1 | Economical candidate |
| `lagged_1` | $c_{L,k-1}$ | Explicit gradient; shared ridge stays proximal | 1 | Economical delayed-anchor candidate |
| `proximal_3` | $c_{L,k}$ | Same proximal correction at each iterate | 3 | Refinement reference and eligible candidate |

For either proximal recipe, start $x_0=c_k$ and minimize the local subproblem

$$
g_j^T\delta+\tfrac12\delta^TM_j\delta
+\tfrac12(x_j+\delta-c_k)^T(E_k+R_k)(x_j+\delta-c_k).
$$

Its exact diagonal solution is

$$
\boxed{\delta_j=-(M_j+E_k+R_k)^{-1}
\left[g_j+(E_k+R_k)(x_j-c_k)\right],\quad x_{j+1}=x_j+\delta_j.}
$$

For `proximal_3`, recompute the live prediction/gradient and numerical metric
at each new iterate. Freeze $c_k,D_k,\kappa_k$, batch membership, targets and
FD probes across all three iterations. Three iterations are not three new
observations, three archive admissions, or three anchor publications. This is
an exact solve of each diagonal subproblem, not an exact solve of the nonlinear
network objective or a proof that three steps are converged. The general
proximal construction follows [Parikh and Boyd][proximal]; the particular
splitting and adaptive metric here are this repair's declared recipe.

For `lagged_1`, define $a_k=(c_{L,k-1},c_{S,k})$. At its sole iterate $x_0=c_k$,
linearize the EWC term as well as the live term, keeping the same implicit
ridge. The accepted proposal is

$$
\boxed{\delta_k^{\mathrm{lag}}
=-(M_k+R_k)^{-1}[g_k+E_k(c_k-a_k)].}
$$

Evaluate the live gradient at the current parameters, not at the lagged anchor.
Keep two accepted centers and advance the lag by one accepted statistical
event, never by one inner optimizer iteration or one retirement. At the first
event initialize the two centers identically; its zero lagged EWC correction
is a documented startup transient. Do not manufacture a previous displacement.
This recipe changes the EWC center and hence its local objective; present it
as a practical approximation rather than an algebraically identical solver.

The reason to give lagging a chance is explicit. With constant local gradient,
curvature and metric, set $W=M+R$ and $u_k=c_{k+1}-c_k$. Its recurrence is

$$
u_k=-W^{-1}(g+Eu_{k-1}),\qquad
u_* = -(W+E)^{-1}g.
$$

The equilibrium is precisely the centered one-step proximal displacement.
However, $e_k=u_k-u_*$ obeys $e_k=-W^{-1}Ee_{k-1}$. Contraction requires
$\rho(W^{-1}E)<1$; in one coordinate with $R=0$, $M=\alpha^{-1}$ and
$E=\lambda$, this is $\alpha\lambda<1$. Opposing successive corrections can
oscillate or grow outside that regime. Log coordinatewise $E_{ii}/W_{ii}$ and realized step
oscillation. This frozen-coefficient result motivates diagnostics, not a
stability theorem for changing network gradients. Both one-step recipes have
one live-gradient evaluation and inexpensive diagonal arithmetic.

##### 3. Event Boundaries, Publication And Recovery

An event owns one declared live-data objective. Its current center and Fisher
are frozen until its proposed parameters are accepted or rolled back. At
acceptance, publish the parameters, advance the recurrent center once, and
record the previous accepted center for the lagged recipe. This occurs even
when no observation retires. It deliberately replaces the earlier coupling
between anchor publication and retirement, under the agreed recurrent-summary
interpretation; it is not exact re-expression of an unchanged old quadratic.

Retirement alone admits observations and updates $D_k$ with the existing
$\eta_e=1-(1-\pi)^{e/m_0}$, $m_0=1$, and mean model-score-square estimate at
the accepted parameters. No retirement means no Fisher admission or decay.
Several retirements after one accepted event do not advance the anchor again.
Leave the equal-weight bulk initialization intact. Preserve sample/count
normalization and the numerical floor separately from statistical ridge.

Distinguish a sleep drain processing newly ready labeled observations from
extra optimizer passes over a fixed replay-only objective. The former can
contain separate recorded events; the latter retains its event center for
the complete declared solve. Repeated fitting never creates new transitions
or repeated Fisher admissions. Record event IDs, exposure counts and accepted
center versions so these boundaries can be audited.

Online inference must see a complete accepted version. The current runtime
stops yielding to inference after the first parameter mutation; naively using
three steps can lengthen that uninterrupted interval. Measure it. If necessary,
use isolated candidate trainable tensors with functional evaluation so the
actor can keep reading the accepted version between safe compute blocks.
Do not publish intermediate inner iterates, freeze simulation time, or slow
the nominal control cadence to conceal solver cost. Charge any staging/copy
overhead. Reject a recipe as operationally infeasible only after this bounded
scheduling check, and distinguish that outcome from mathematical failure.

Provide a separately versioned entry point with `--resume`, graceful stop,
status and report refresh. Atomically checkpoint parameters, both centers,
second moments and bias-correction count, inner-iteration/event cursor, frozen
batch/probe identities, RNG states, Fisher, eligibility/retirement ledgers and
cumulative timing. A halt can restore a complete event or replay its unfinished
work without duplicate evidence. Preserve actor/exploration RNG progress when
rolling back a numerical proposal. Keep completed historical source snapshots
recoverable; do not modify sealed units or their scientific fingerprints.

##### 4. Bounded Numerical Comparison Before Live Pilots

**CPU acceptance:** test the centered recurrence and both updates against
analytic scalar/diagonal quadratics, including skewed spectra, zero Fisher
coordinates and nonzero ridge. Test first-step EWC influence, ridge on STM,
correct off-center inner gradients, and convergence of repeated fixed-objective
proximal iterations to a known solution. Verify the lagged equilibrium and its
oscillatory instability on both sides of the contraction boundary. A historical
one-step explicit/recentered regression test should reproduce the old blind
spot; it is not another full experimental condition. Test actual model-bank
integration, dtype/realized displacement, neutral initialization, and paired
abrupt-resume equivalence, including interruption before publication and
between publication and exactly-once retirement.

**Recorded comparison:** target 15--30 minutes of additional GPU compute using
existing development artifacts, with no new Qwen demonstrations or reward
generation. Before seeing solver outcomes, identify two short contiguous
recorded segments, preferably early and later in the curriculum, their source
checkpoints and history/episode IDs. Start with 64 events per segment. Restore
an identical starting model, archive and eligibility state for every recipe.
If a previous accepted center is unavailable, use identical initial centers
and an explicitly reported warm-in; never infer it from a future checkpoint.
Use the same chronological arrivals, return targets, replay selections and
named FD/model-label randomness in all forks. Run all three solvers for the
existing Replay/EWC and STM FD objectives on these short segments. These six
small forks are a numerical comparison, not six live experimental campaigns.

Maintain each fork's own accepted model and Fisher evolution using the same
estimator/admission rule. Use shared saved model-label random variates where
possible, not shared synthetic labels when distributions differ. Reserve
small whole-episode predictive validation pools not used for fitting, replay
or Fisher in that fork, with no future data entering its starting state.
The source histories were acquired by historical behavior policies: these
are conditional recorded-data diagnostics, not counterfactual robot rollouts
or fresh statistically independent efficacy replicas.

Check both single-event behavior and short sequences; a single snapshot cannot
test delayed-anchor stability. At a few preselected snapshots, compare proposals
against the same centered target objective using identical current parameters,
gradient, metric and probes. Also retain each recipe's own objective diagnostics.
Do not compare raw regularized losses with different centers as though they
were the same estimand. Across evolving forks, compare predictive losses on
the same held-out histories. Three steps are a refinement reference, not ground
truth; on at most four snapshots a bounded longer centered solve may measure
remaining objective/stationarity error within the same diagnostic budget.

Record first-/second-/third-step progress, pre/post-update objective components,
and a scaled full-objective gradient residual at selected diagnostic points.
Report the extra evaluations required for residuals. Record the counterfactual
one-step proposal with $E=0$, using the same live gradient, metric and ridge,
to quantify how EWC changed the actual proposal without another network pass.
For three steps this is a local per-iteration diagnostic, not a reconstructed
full no-EWC trajectory. Check realized parameter differences after rounding.
A zero pre-step EWC penalty at $c_k$ is expected; nonzero post-step penalty
alone is not sufficient proof of useful EWC influence or adequate optimization.

If a numerical step-scale correction is needed, allow one recorded common
reduction of $\alpha$ and rerun the same short paired comparison for all
recipes. In particular, allow the lagged candidate this bounded opportunity
when stiffness predicts oscillation. Keep failed versions visible. Do not
quietly clip the lagged EWC force, selectively weaken its regularization, or
give a recipe an unrecorded learning-rate search. The screen may extend to
128 events per segment only when its measured forecast remains within the
allocated diagnostic allowance; otherwise publish unresolved comparisons.

##### 5. Selection, Live Development And Compute As An Outcome

Use an explicit quality/cost comparison to select **one common solver recipe**
for the subsequent Replay/EWC-versus-STM-FD pilot. Inspect initial-domain
retention, held-out live-domain prediction, numerical stability and measured
cost together. A low residual obtained by preserving the initial model without
useful learning is not automatically preferable. Nor is a larger EWC gradient
the objective. Record trade-offs and the selection rationale without claiming
significance or equivalence from the small recorded comparison.

Prefer a one-step recipe when the three-step refinement has no persuasive
predictive or numerical benefit for its added cost. Promote `proximal_3` when
the observed benefit justifies that cost. Give a stable, competitive `lagged_1`
the same opportunity as `proximal_1`. If differences remain unresolved, choose
the stable centered one-step method provisionally and report the uncertainty;
do not automatically fund a full solver-by-FD factorial. The same solver and
step budget must be used in both live methods to keep the FD contrast clear.

Reuse the sealed 515-history initialization and primary four-draw Fisher, with
empty initial replay and identical optimizer reset. Retain the architecture,
likelihood, action/exploration protocol, curriculum, buffer capacity and
initial/midpoint/final 20-A/10-B development panels. Start from $\pi=.025$,
ridge coefficient $.1$ and the admitted FD strength. Use only bounded existing
development calibration if the repaired updates require it; keep retention
calibration development-only and display unmatched trade-offs. Do not optimize
solver choice against fresh confirmation outcomes.

After a short live latency/readiness check, attempt two paired 640-interval
development replicas with newly named seeds and shared initialization/layout
schedules. Differences in visited histories are expected after policies diverge.
Report B acquisition and A retention together; this is not a sample-savings or
fresh significance study. Earlier defective-solver runs remain contextual,
not additional replicas of the repaired methods. Further initialization data
or steering/demonstrator changes require a separate decision after this repair.

**Timing is a selection metric, not merely a budget log.** For each solver and
each FD/control objective, report:

- Isolated completed-update wall time and GPU execution time, mean/median/p95,
  milliseconds per inner step and per accepted event, and peak VRAM.
- Gradient evaluations, FD evaluations and optimizer exposures per event;
  accepted events and unique incoming observations per charged compute hour.
- Online event service time, actor wait/blocked time, publication latency,
  deadline misses and stop/fallback counts, separately from isolated compute.
- Whole-trajectory charged wall time, with fitting, inference, Fisher,
  checkpointing, validation/evaluation and reporting costs identified.
- Initial/live validation quality versus both accepted-event count and measured
  cumulative compute, plus the observed cost ratio to `proximal_1`.

Warm up the actual kernels and report setup/model-load time separately rather
than dropping it from the resource ledger. Alternate timing order across
replicas/repeats. Use CUDA events or explicit synchronization at isolated timing
boundaries so asynchronous launches do not masquerade as completed computation.
Measure online latency under the actual scheduler; do not use a forced global
synchronization policy that changes the controller being timed. Label CPU
preparation, GPU work and waits explicitly; overlapping categories cannot be
summed into fictitious total hours. Initialization reuse counts neither as
fresh observations nor as new collection compute.

##### 6. Reporting, Budget And Completion

Append a concise **Phase 3 Fix 2** section to `plan19_results.ipynb`, preserving
chronological order and earlier results. Open with the solver failure and the
recurrent-summary motivation. Put the three recipes and their step counts in
one small settings table. Show a quality-versus-compute plot, an EWC/update
diagnostic plot, and a compact timing/selection table before any live results.
Then show paired A/B capability curves and selected synchronized clips. Keep
the full derivation in this plan and detailed traces in linked artifacts.
Explain that a centered penalty can act through curvature while its initial
gradient is zero; do not label such events as archived data being ignored.

Near the notebook top show completed/remaining stages and methods, charged
hours, forecast range and the selected solver when settled. Refresh on committed
stage completions and approximately every 15 minutes when new results exist.
Pending methods remain pending, not zero-valued. The notebook must remain
artifact-only and must not train, time GPU kernels or repair runs on execution.

The preceding four pilot trajectories took 3.0669 h total, with 40.395 min
inside fit events. Holding all other work fixed, duplicating those fit passes
twice projects an additional 1.3465 h and a 4.4134 h four-trajectory total.
Those fit timers include some actor-inference waits; this is a conservative
scaling estimate, not a measured three-step result. Changed policies, caching,
publication scheduling and diagnostic passes can change actual wall time.

| Work | Additional active compute estimate |
|---|---:|
| Focused acceptance, recovery and real-model smoke | 0.25--0.5 h |
| Three-recipe recorded comparison, including bounded references | 0.25--0.5 h |
| Common calibration and live scheduling/readiness check | 0.5--1.25 h |
| Four live trajectories if a one-step recipe is selected | 3--3.75 h |
| Four live trajectories if three steps are selected, replacing the preceding row | 4.25--5.25 h |
| Notebook, integrity checks and closeout | 0.25--0.5 h |
| **Planning allowance: one-step selection / three-step selection** | **5--7 h / 6--9 h** |

The proposed ceiling is **nine additional active compute hours** once this fix
is authorized, not a grant to spend the unused Fix 1 allowance. Engineering
labor is separate; allow roughly 1--3 h initially and revise from actual
implementation progress. Keep the historical cumulative ledger and charge new
testing, retries, diagnostic passes, I/O, warm-up and closeout once. Idle user
pauses do not count. The larger planning ranges include contingency beyond
the individual nominal rows; they are not additional allocations per method.

Sol may select among the three recipes, make bounded numerical/scheduling
corrections, and redistribute this allocation without waiting for the user.
Before live admission, publish the recorded comparison and a measured forecast.
If an essential correction changes the declared statistical objective, record
a new version and explanation; do not pool it with the prior recipe. Reserve
closeout time, preserve incomplete useful work when the allowance runs short,
and request an extension before exceeding the ceiling. An unresolved result
or a compute limit is not a scientific rejection of STM or EWC.

**Exit:** a tested implementation of the declared recipes, reproducible
first-step/sequence diagnostics, measured method-specific compute costs, a
documented solver selection, and paired live acquisition/retention results
where feasible. Close with whether the repair makes archived information
numerically effective, whether extra iterations earn their cost, what remains
unresolved about learning, and the next proposed action. Leave a clean restart
or completion handoff. Stop for review; no automatic Phase 4 or physical motion.

##### Fix 2 Execution Recipe (2026-11-14)

Execution is authorized. New implementation and tests are separately housed in
`picar_solver_repair`; historical scientific files remain untouched. Restore
the primary 515-history initialization, its four-draw diagonal and fixed initial
20-A/10-B panel. Use no further initial collection, fitting or teacher action
distillation. Initialize the numerical second moments equally, with no inherited
Adam momentum. Keep $\alpha=.003$, $\pi=.025$, ridge $.1$ and FD strength
$1742.42640280057$ initially.

The recorded source is Fix 1's Replay/EWC seed 195101. Preselect 64 usable
events near exposure zero and 64 near exposure 328, reserving whole episodes
for eight live-domain validation histories; also use eight histories from the
original held-out initialization pool. Both segments restart at the common
pre-stream asset. This avoids using future information in a historical late
checkpoint but does not emulate the policy that would have reached that point.
Publish exact IDs and source seals before numerical outcomes. Reuse recorded
labels; no reward-model calls or new experience are needed for the screen.

Evaluate validation at events 0, 16, 32, 48 and 64. Extra full-objective residual
passes occur at the first event and the 16-event checkpoints and are charged
separately. Exclude those diagnostic events and initial warm-up from reported
per-update cost comparisons; keep all work in the charged ledger. Record
synchronized CUDA timing only in the isolated screen and ordinary scheduler
latency in live execution. A finite recorded comparison initially selects the
fastest candidate within .1 initial-domain NLL deterioration of the best and
.05 live-domain NLL of the best among that retained set. These are development
guides, not equivalence margins or inferential success criteria. Inspect the
curves, oscillation and numerical diagnostics before live admission and record
any judgment overriding the guide.

After selection, run a 48-interval live timing check for each FD/control
objective with the full nominal curriculum still configured at 640 intervals.
This is scheduling readiness, not acquisition evidence. Then use fresh paired
development seeds 196101 and 196102 for the admitted four trajectories. Keep
the actual control clock running and publish the observed solver/cost decision
and revised forecast before beginning those trajectories.

**Execution correction before live admission:** the initial `solver-fix2-v1`
diagnostic reused a replay-batch helper in validation, which truncated frozen
held-out recurrent histories to the suffix represented by the small validation
pool. It was stopped at 88 committed events in the first solver fork, before
any live readiness or pilot run. Preserve its source snapshot, four completed
administrative units and incomplete diagnostic; exclude it from solver selection.
The corrected `plan19-phase3-fix2-v2` / `solver-fix2-v2` uses full frozen held-out
histories while retaining replay trimming for training and retirement. A focused
regression test enforces this distinction. The original approximate 628-second
charge plus a closeout/rounding reserve is conservatively charged as 700 seconds
against the same nine-hour ceiling, leaving 31,700 seconds for corrected work.
No collected experience, initializer, Fisher reference or statistical likelihood
is changed by this diagnostic correction.

**Numerical failure handling correction:** the v2 lagged-anchor candidate
generated nonfinite predictions during retirement after a few accepted updates.
The sampler raised a finite-output `ValueError`, while the numerical supervisor
only classified `FloatingPointError` as candidate failure. The campaign stopped
before live admission. Version `plan19-phase3-fix2-v3` / `solver-fix2-v3` records
that numerical failure and continues to the other candidates; unrelated schema
or data errors still raise. The two completed, correctly conditioned v2
`proximal_1` measurements are referenced by completion seal after numerical-source
and protocol-equivalence checks, not counted as new replicas or recomputed.
Earlier invalid-context v1 outcomes remain excluded.

Give all three solvers the single common reduction $\alpha=.003\to.001$ if
any original-scale numerical candidate fails, then select within the common
reduced-scale comparison. Preserve original-scale results and label both scales
in plots/tables. This is the already allowed bounded numerical correction, not
a per-method hyperparameter search. The two preceding attempts are conservatively
charged as 1,500 seconds including preparation and closeout reserves; v3 has
30,900 seconds left inside the same nine-hour ceiling. The extra screen replaces
contingency time and requires a measured forecast before live admission.

**Recorded supervisor guard:** the failed lagged candidate also produced an
infinite relative diagnostic, which strict JSON correctly refused to serialize.
Keep the frozen v3 numerical sources and their fingerprints unchanged. The
separately versioned `picar_solver_supervisor` wrapper seals its own source and
records candidate-level nonfinite-output failures at the last committed event
boundary. It converts only nonfinite scalar summary diagnostics to null plus
their signed value and field path; it does not clip parameters, forces, losses
or optimizer updates, and does not coerce configuration/schema errors. Existing
failed candidates have no additional fitting work on resume. Its five focused
tests and 34 reporting regressions passed before resumption. Every subsequently
completed unit records the supervisor identity; raw binary diagnostic recovery
state and all prior scalar seals remain preserved. Guard testing/preparation is
covered by the existing conservative acceptance allowance. Resume v3 through
`python -m numerical_experiment.picar_solver_supervisor` using the same flags.

**Recorded screen decision and live admission (2026-11-14):** all twelve
solver/objective/scale forks are sealed, with the two valid original-scale
proximal-one measurements referenced rather than rerun. Both delayed-anchor
objectives failed numerically at both allowed scales. At the common reduced
$\alpha=.001$, the declared guide selects `proximal_3`: averaging the two
objectives, old-pool NLL deterioration is 9.8097 versus 9.8476 for `proximal_1`,
and final live-pool NLL is 23.4717 versus 23.7325. The old-pool averages conceal
different per-objective trade-offs; these eight-history validation pools do not
support equivalence or significance claims. Visual review of the complete
quality, cost, stiffness and residual curves accepts the recorded guide without
override. Three iterations remain visibly short of stationarity.

At this scale measured mean completed-event times are 1.1356 s for Replay/EWC
and 1.5163 s for FD, versus .7962 s and .9212 s for one step (1.43x and 1.65x).
These exclude diagnostic-gradient events; the resource ledger includes them.
The preceding four-pilot timing extrapolates to roughly 3.4--4.8 additional
hours for the new four trajectories, plus two short latency checks and closeout.
This is a provisional planning range, not a promise of throughput or a confidence
interval. The notebook will replace it with extrapolated live-check costs and
then completed-pilot costs. Continue the authorized two checks and seeds 196101
and 196102 at the same selected solver, pi, ridge and FD scales. All frozen
scientific and supervisor hashes were rechecked unchanged before live admission;
35 reporting tests pass after the compact residual/forecast presentation update.

**Measured live-check forecast:** the two checks completed in 117.6051 s
(Replay/EWC) and 126.0766 s (FD), each capturing 38 transitions within the
48-interval cap and completing 35 optimization events. There were no recorded
inference-deadline misses or non-startup fallback commands. Mean fit service
times were 1.1573 s and 1.3223 s; maximum actor lease waits were .3307 s and
.3837 s. Extrapolating those checks and the sealed Fix 1 evaluation cost gives
a 2.38--4.76 h four-pilot planning range, with 7.96 h of repair allowance left.
These latency samples do not establish learning or worst-case scheduling
guarantees. The four authorized trajectories now proceed unchanged. The
complete focused numerical, campaign, guard and reporting suite passes 96 tests.

##### Fix 2 Execution Closeout (2026-11-15)

The bounded repair is complete and stopped for review. All twelve recorded
forks, the selection, both latency checks and all four live development
trajectories are sealed in `phase3/solver-fix2-v3`; no trajectory was omitted.
The node restart recovered seed 196102's Replay/EWC pilot from its committed
checkpoint without repeating completed trajectories or changing settings.
All 275 completion markers present before this resumption remained unchanged.
Phase 4 and physical actuation remain deferred.

**Numerical result:** the selected three-step proximal recipe uses archived
curvature from its first proposal: EWC changed that proposal in 256/256 recorded
events across both objectives. The explicit lagged-anchor recipe failed at both
allowed scales. Three proximal iterations cost 1.43x (Replay/EWC) and 1.65x
(FD) the isolated one-step updates; they do not establish nonlinear convergence.
This repairs the demonstrated first-step EWC blind spot, not every learning
failure.

| Development seed | Method | Acquired transitions | A successes: initial / mid / final | B successes: initial / mid / final | Cumulative pilot / fit minutes |
|---|---|---:|---|---|---:|
| 196101 | Replay/EWC | 621 | 5/20 / 5/20 / 5/20 | 0/10 / 0/10 / 0/10 | 43.49 / 13.40 |
| 196101 | FD | 621 | 5/20 / 4/20 / 3/20 | 0/10 / 0/10 / 0/10 | 49.83 / 16.77 |
| 196102 | Replay/EWC | 622 | 5/20 / 4/20 / 5/20 | 0/10 / 0/10 / 0/10 | 44.96 / 14.01 |
| 196102 | FD | 621 | 5/20 / 5/20 / 5/20 | 0/10 / 0/10 / 0/10 | 49.25 / 17.70 |

A is the initial/easy task and B the hard task, evaluated without training on
fixed 20-layout and 10-layout panels. The initial panel is reused from the
common initializer, not an independent replicate. Pilot times use checkpointed
cumulative active runtime, including evaluation but excluding shared model
loading and idle pauses. Overlapping fit, sleep and other timers are not added.
The resumed pilot's top-level callback timer covers only its last invocation;
the report now uses `timings.active_seconds` for throughput and forecasts.
No sealed artifact was altered to make this presentation correction.

**Applied result:** no pilot demonstrates hard-task acquisition, and FD has no
established benefit here. The inherited FD/ridge strengths were not freshly
retention-matched under the repaired solver. Two development seeds sharing one
initializer cannot establish significance, retention equivalence or sample
savings. Better exploration/demonstration coverage remains a plausible next
diagnostic, not a proven cause or an authorization to expand the experiment.

The whole Fix 2 charge is **4.3382 active hours**, including the conservative
1,500-second charge for superseded attempts and the 300-second closeout reserve;
the cumulative study ledger is 22.2497 hours. This is below the separate
nine-hour repair ceiling. Acceptance passed **120 focused tests**. All four
recovery states passed center, queue, retirement uniqueness, finite-parameter
and nonnegative-Fisher checks; 25 current completion envelopes, 4,989 frame
blobs and 16 videos verified. Current/historical scientific fingerprints and
the reserved theory notebook are unchanged. Completed `--resume` preserves
all seals; all 13 final notebook code cells execute with training/model/runtime
imports blocked. The chronological notebook ends with the repair's conclusion.

#### Phase 3 Fix 3: Six-Example Visual Rewards And Reward-Scale Pilot (2026-11-17)

**Motivation:** Fix 2 repaired the demonstrated EWC/solver blind spot, and
initial-task retention was mostly preserved, but every hard-B evaluation still
failed. Saved training rewards suggested a separate limitation: Qwen usually
gave a visible ball a proximity score of one, providing little distinction
between seeing the target and approaching it. That is evidence of weak reward
resolution, not proof that reward alone explains the navigation failures.
Exploration, demonstration coverage, partial observability and optimization
remain plausible contributors. Held-out reward trajectories were not saved;
the retrospective review cannot manufacture them from training curves.

The subsequent, separately saved prompt diagnostics replaced physical-distance
judgments with apparent horizontal ball width. The user requires Qwen to remain
the visual evaluator for transfer to physical robotics. Four worked examples
substantially improved a twenty-image diagnostic over a single-image prompt.
Adding a middle-sized and a partially occluded reference produced a further,
modest improvement on twenty fresh images:

| Fresh diagnostic, not a learning trial | Four examples | Six examples |
|---|---:|---:|
| Mean absolute reward error, on the 0--10 scale | 1.1875 | 1.0801 |
| Mean absolute width error, percentage points | 9.8906 | 8.5469 |
| Partially visible targets incorrectly given zero reward | 2/2 | 1/2 |
| Mean inference seconds per scored image | 1.5160 | 1.6755 |

The six-example version improved reward error on seven cases, worsened three
and tied ten. Both versions returned zero on all three no-visible-ball cases.
These are fixed coverage panels, not random population samples, independent
learning replicas or evidence of hard-task acquisition. Large individual
errors and copying of reference scores remain. Freeze the imperfect evaluator
and test whether it supports learning rather than continue an open-ended
prompt search.

The second hypothesis is that emphasizing larger rewards helps pursuit and
completion. Compare the agreed signed square with a linear control. The
signed square preserves zero and negative penalties, unlike raw exponentiation,
but can compress small magnitudes, amplify evaluator errors and change the
success/collision trade-off. It is a deliberate reward-objective change, not
a generally policy-invariant transformation. [Reward transformations][shaping]
The existing likelihood already contains exponential advantage weights;
reward units must therefore be explicit. [Advantage weighting][awr]

**Scope and authority:** Astra specifies this contract; once separately
authorized, Sol implements, profiles, runs and closes out this bounded repair.
Record material corrections with a new version and preserve failed attempts.
Do not modify `mathematical_overview.ipynb`, historical scientific identities,
completed artifacts or old reward definitions. This section is a proposal,
not a launch request. No new Qwen demonstrations, physical actuation, Phase 4,
LFUs, adaptive $\pi$, architecture changes or broad hyperparameter search are
included.

##### 1. Freeze The Six-Example Qwen Evaluator

Use the original **direct-width prompt**, unchanged, from
`numerical_experiment/picar_ball_width_probe.py`. The frozen quantized
Qwen2.5-VL-3B evaluator receives six worked RGB/assistant-answer pairs and
one current post-action RGB image, with no robot history, previous scores,
actions, geometry or segmentation masks. Each worked answer contains known
`width_percent` and `reward`; the final target has no supplied answer. Reset
generation context between calls. Keep deterministic native generation,
96 output tokens, the 2,048-token context limit and the existing per-image
76,800-pixel cap. Never silently truncate the references or target.

Freeze these references and their order from the completed refinement:

| Order / identity | Reference | Width percent | Reference reward |
|---|---|---:|---:|
| 1 / A | No visible ball | 0 | 0 |
| 2 / B | Far ball | 4.6875 | 0.5859375 |
| 3 / C | Intermediate ball | 10.3125 | 1.2890625 |
| 4 / F | Partially occluded ball | 10.9375 | 1.3671875 |
| 5 / E | Middle-sized ball | 41.5625 | 5.1953125 |
| 6 / D | Very close ball | 87.8125 | 10 |

Reference identity is not positional alphabetical order: the admitted order
is **A, B, C, F, E, D**. Preserve the actual images, assistant-answer rounding
to four decimal places and processor behavior, not just these descriptions.
The canonical provenance is
`cache/numerical_experiment/picar/prompt-probes/refined-width-evaluation-v1-20261116`;
its fresh targets are in `refined-width-panels-v1-20261116` under the same
parent. The added references originate in `diverse-width-panels-v1-20261116`;
the original four originate in `ball-references-v2-20261116` and its recorded
frame source. Verify completion seals and content hashes, then bundle the
six references in the new ignored campaign cache with parent identities.
No dependency on a personal model path or sibling software is introduced.

Use Qwen's returned **reward** $q\in[0,10]$, not a renderer measurement or
a recomputed reward from its width estimate. Save both numeric fields and
raw text, including their arithmetic disagreement. The diagnostic did not
support replacing the returned reward with code-computed arithmetic. Keep
the prompt and example answers identical in both learning conditions;
apply the treatment downstream in code. Do not give squared example scores
to only one evaluator. Replace the old proximity-plus-centering score with
this width score in both conditions; do not add a new centering prompt or
bonus during the pilot. The task instruction and teacher remain unchanged.

Cache a score by model/revision, prompt, ordered reference/answer hashes,
processor configuration and exact target RGB hash. A second occurrence of
the same input can reuse the frozen answer without acquiring another sample.
An invalid response is not zero: retain it and allow one identical retry,
then checkpoint a pending score if unresolved. No privileged fallback or
silent exclusion of the associated episode is allowed.

##### 2. Exact Reward Units, Terminal Events And Return Encoding

Define the two fixed transformations on **dimensionless score units**:

$$
F_1(x)=x,\qquad F_2(x)=x|x|.
$$

For elapsed physical time $\Delta t_i$ in seconds, current-image Qwen score
$q_i$ and one-time terminal bonus $b_i$, use

$$
\boxed{r^{\mathrm{raw}}_{p,i}
=\Delta t_i\,[0.01F_p(q_i)-0.04]+F_p(b_i),
\qquad p\in\{1,2\}.}
$$

The linear condition reproduces the previous dense-reward arithmetic with
the newly admitted evaluator. For the quadratic condition, square Qwen's
0--10 score **before** converting it to a physical-time reward rate. Do not
square an already time-integrated interval reward, the conversion coefficient,
or the sum of visual reward and terminal bonus. The $0.04$-per-second time
cost stays fixed in raw units; it is not another transformed Qwen score.
This explicitly settles the order-of-operations ambiguity discussed before
drafting. In particular, avoid squaring tiny interval rewards and thereby
almost erasing dense feedback. For a fixed score, splitting an interval
must preserve its undiscounted reward. This does not assert exact invariance
of discretized discounted returns when the physical control cadence changes.

| Terminal event | $b_i$ / linear raw bonus | Signed-square raw bonus |
|---|---:|---:|
| Target contact, success | +10 | +100 |
| Unsafe obstacle collision | -5 | -25 |
| Episode deadline/timeout | -1 | -1 |
| Nonterminal interval | 0 | 0 |

Use the existing terminal precedence: contact with the red ball is success,
not an unsafe collision. Add a bonus exactly once, without multiplying it
by elapsed time. A software crash, unresolved label or external halt is not
a task timeout. Keep the existing 20-second episode horizon and control
cadence. Maximum undiscounted visual contribution over that horizon is 2
for linear and 20 for quadratic. Timely success must remain preferable to
merely accumulating maximum visibility until timeout. Preserve genuine
visual reward on terminal observations, including partial final intervals.

Use the same physical-time discounts in both conditions:

$$
\gamma_i=.99^{\Delta t_i/.5},\qquad
G^{\mathrm{raw}}_{p,i}=\sum_{j=i}^{T-1}
\left(\prod_{\ell=i}^{j-1}\gamma_\ell\right)r^{\mathrm{raw}}_{p,j}.
$$

Complete-episode returns, not new TD/Bellman targets, remain the labels.
Conservative enclosing ranges are $[-6,12]$ for linear and $[-26,120]$ for
quadratic. Do not inherit an incompatible return head or clip out-of-range
returns.

**Fixed return encoding, not a tuned hyperparameter:** use $c_1=1$ and
$c_2=10$, the ratio of raw success bonuses, and encode

$$
\widetilde G_{p,i}=G^{\mathrm{raw}}_{p,i}/c_p,
\qquad \widetilde b_{p,i}=b^{\mathrm{baseline,raw}}_{p,i}/c_p.
$$

Both coded returns fit the existing **161-bin support $[-6,12]$**. Use
the same bin edges, action variance 16 and temperature
$\widetilde\tau=2.8375266913896$ in these common coded units. Thus

$$
w_{p,i}=\exp\!\left(
\frac{\widetilde G_{p,i}-\widetilde b_{p,i}}{\widetilde\tau}\right)
=\exp\!\left(
\frac{G^{\mathrm{raw}}_{p,i}-b^{\mathrm{baseline,raw}}_{p,i}}
{c_p\widetilde\tau}\right)
$$

before the existing categorical approximation. This fixes how numerical
units enter advantage weighting: the raw quadratic temperature is ten times
the raw linear temperature, with no outcome-driven temperature search.
Raw terminal bonuses remain the agreed +100/-25/-1; the coded quadratic
bonuses are +10/-2.5/-.1. Display raw and coded quantities distinctly.
This positive constant recoding does not change which policy maximizes
that condition's expected return. It is **not** a claim that keeping raw
temperature unchanged after recoding preserves the likelihood, or that the
two nonlinear reward objectives have the same optimum. The normalization
prevents the contrast from being dominated by an accidental tenfold
overall likelihood-weight scale while retaining its changed relative
preferences. Do not add a third unnormalized condition automatically.

##### 3. Two Learning Conditions, Not A Reward-By-Memory Factorial

For this readiness repair, propose the cheaper **Replay/EWC learner in both
conditions**, with identical trainable LTM and STM capacity and FD strength
zero. This is the existing capacity-matched control, not a smaller frozen-STM
network. The comparison is:

| Condition | Frozen evaluator | Reward map | Online solver / memory |
|---|---|---|---|
| `width6_linear` | Six examples, fixed | $F_1$ | Three-step proximal; replay + diagonal EWC |
| `width6_signed_square` | Identical | $F_2$ | Identical |

Hold the Fix 2 selected `proximal_3` solver, $\alpha=.001$, $\pi=.025$,
ridge coefficient $.1$, numerical floor, replay capacity/batch, exploration
standard deviation 4, network, preprocessing, action mapping, sleep protocol,
and continuous texture/steering/barrier curriculum fixed. Advance the recurrent
center once per accepted event; admit Fisher information only on retirement.
Do not rerun the solver screen or introduce a lagged anchor. Use the same
nominal 640-interval outward-and-return curriculum without shortening its
ramps. Policy-dependent visited images will differ after actions diverge.

Run two paired development seeds, **197101 and 197102**, with named component
seeds and alternating reward-condition execution order. Keep matching layout,
initial random tensors, exploration variates, replay and model-label RNG
policies where meaningful. Do not force identical categorical model labels
when fitted distributions differ. Finish a pair before admitting another.
The frozen initial student for each condition is an evaluation reference,
not a third full-budget condition. The two-learner FD-versus-control study
resumes only after reviewing this repair; do not silently expand to eight
trajectories or infer an FD result from a pilot that does not test FD.

##### 4. Reward-Compatible Stationary Initialization

Reuse Fix 1's **same 515 stationary-A training histories and 65 fixed
validation histories**, whole-episode split, recorded teacher actions,
initial sampling protocol and independently identified evaluation layouts.
No new teacher demonstrations or data-size ladder are authorized here.
Audit complete source episodes and post-action frames first. Score all
required unique training/validation images once with the frozen six-example
evaluator, derive both reward versions, and save them in new artifacts.
The evaluation and prompt-diagnostic panels never enter this training set.
Report reused observations separately from new scoring or fitting compute.

Restore the same neutral-STM, post-KL-distillation checkpoint from the sealed
Fix 1 fit for both reward versions. If it cannot be independently recovered,
repeat the same one-time offline teacher-KL stage from the recorded data and
pristine model once, then fork; do not collect new demonstrations. Keep all
original artifacts unchanged.

The old reward labels, baselines and four-draw Fisher are **not** a valid
reward-consistent fitted initialization by assertion. For each version:

1. Recompute complete raw and coded returns. During stationary joint fitting,
   use the detached mean coded training return as the common initial baseline
   for that version. Compute it from training records only, freeze it before
   fitting, and apply it unchanged to validation. Do not import the old-reward
   baseline or estimate it from validation outcomes.
2. Fit the same declared joint likelihood with STM neutral, EWC/FD/ridge off
   and no online $\pi$ weighting. Use Fix 1's bounded joint-NLL fitting and
   checkpoint-selection rules: at least six passes if numerically feasible,
   at most sixteen, patience four, training plateau tolerance $10^{-4}$,
   minimum fixed-validation joint NLL with earliest tie including epoch zero.
   Keep batch size, order-seed policy and optimizer settings common. The
   shared KL stage is not repeated separately merely to alter return scales.
3. Plot train/validation NLL and teacher KL at fixed exposure checkpoints,
   retaining accepted-checkpoint identities and gradient/update diagnostics.
   Do not compare raw NLL values across the two different reward models as
   though they measured identical targets. Show A/B initial capability too.
4. At each accepted model, rebuild the LTM model-Fisher diagonal using equal
   weights over the 515 training histories and four model-label draws per
   history, with nested 1/2/4-draw stability diagnostics. Use per-sample
   likelihood scores, not regularized gradients. No $\pi$, decay or repeated
   archive admission enters this bulk average. The reward-compatible baseline,
   coded bins, temperature and action variance belong to its identity.
5. Seal separate accepted parameters, centers and Fisher assets; mark their
   initialization observations archived once and start online replay empty.
   Reset the online numerical optimizer state identically. Future online
   baselines remain detached predictions made before the action, as before.

The two reward versions can yield different post-fit initial actors and
Fisher estimates. Report these differences rather than claim an identical
post-fit initialization. The estimand is the **complete reward-consistent
initialization-and-learning recipe**, not the isolated effect of changing a
reward after a common online starting checkpoint. Paired raw demonstrations,
pre-fit model, fitting rules and budgets are common; fitted statistics need
not be identical under different targets. This necessary reinitialization is
not a new architecture, extra dataset or reward-specific hyperparameter search.

##### 5. Acceptance, Live Pilot And Held-Out Reward Recording

Before learning, CPU-test signs/zero, terminal precedence, raw/coded units,
elapsed-time additivity, partial final intervals, complete discounted returns,
support bounds, and failure on out-of-range/nonfinite targets. Verify the
raw-to-coded advantage identity when bins/baselines/temperature are converted
consistently, including corresponding categorical-bin values. Preserve the
joint likelihood's normalizing terms and score sign conventions.

Audit scripted immediate/delayed success, maximum-visibility loitering,
ball disappearance, collision and timeout sequences at the admitted cadence.
Report raw and coded returns, bin ties and log-weight differences for paired
approach trajectories. A numerical score difference that disappears in return
bins is not usable reward density. Check actual-model gradient sensitivity
to the new return targets, finite model-score draws, and both neutral-STM
initialization and the first-step EWC effect. Reuse Fix 2's proximal/recovery
tests; no full Hessians or new solver factorial are needed.

Then run a **48-interval timing check per reward version**, preserving the
full 640-interval curriculum clock. Measure evaluator latency, queue growth,
label availability, fitting time, actor lease waits, fallback/deadline events
and peak VRAM. Qwen reward generation must not freeze physics or occupy the
actor's accepted-model lease across generation. Serialize GPU work safely and
cache identical inputs. Publish the actual forecast before the four full
pilot trajectories. Recheck that useful exploration includes steering; do
not alter the prompts, exploration or barrier schedule to rescue one version.

Evaluate at **initial, midpoint and final** checkpoints on the same fixed
20-A/10-B development layouts used for the preceding repairs. Score the
saved post-action evaluation images after rollout with the same frozen
six-example evaluator. Save test rewards now; do not repeat the historical
omission. The per-condition initial panel can be shared by its two online
seeds, but that is one shared reference, not two independent initial tests.
Evaluation must not fit, train replay, retire observations, update EWC or
consume the training RNG state. Frozen initial reference predictions need
not be rerun for every seed.

Retain elapsed times, raw Qwen text/width/reward, terminal reason/bonus,
linear and squared **counterfactual arithmetic on the same saved scores**,
raw/coded stage rewards and returns, bin IDs, frozen pre-action baselines,
episode/frame/checkpoint identities and scorer provenance. Deriving both
arithmetic versions costs no additional Qwen call. It does not make a
recorded trajectory a counterfactual rollout under the other learned policy.
Cache train/test roles and eligibility separately even when image inference
can be safely shared.

##### 6. Reader-Facing Outcomes And Interpretation

Append a concise chronological **Phase 3 Fix 3** section to
`plan19_results.ipynb`; preserve the earlier findings and their conclusions.
Open with the flat-reward motivation, the modest six-example diagnostic,
the two reward formulas/terminal bonuses and the fact that this pilot holds
FD off. Keep the full derivation here, not in a wall of notebook prose.

Near the notebook top show scoring done/remaining, each initializer's
fit/Fisher state, checks and completed pilot trajectories out of four,
charged hours and a measured remaining-time range. Refresh after committed
stages and about every fifteen minutes when new results exist. Artifact-only
reporting never loads Qwen, trains, scores missing images or repairs a run.
Missing/unscored outcomes remain unavailable, not zero. Budget admission or
numerical failure is not a finding that a method cannot learn.

Prioritize these compact displays:

- **Predictive/task capability:** one A/B success-rate figure against incoming
  intervals at initial/mid/final, and one endpoint table with paired-seed
  outcomes, collisions, timeouts and A retention changes. Report evaluated
  episode counts and shared-initializer dependence explicitly.
- **Reward trajectories:** a 2-by-2 figure with rows A/B and columns training/
  held-out evaluation; use color for reward condition and line style for
  early/middle/late training windows or initial/mid/final tests. Plot the
  **common raw Qwen score** so the vertical scale means the same thing for
  both objectives. Label training windows versus fixed test checkpoints.
  Show a compact separate table of actual raw/coded cumulative returns;
  larger squared returns alone are not evidence of better behavior.
- **Initialization and numerical health:** two compact panels for fitted
  train/validation curves and Fisher stability, with EWC influence/return-bin
  and advantage-weight diagnostics summarized in a small table or linked
  artifacts. Include reward-spike frames rather than interpreting every
  high-score episode as successful pursuit.
- **Behavior and cost:** preselect common ego/top-down clips spanning A/B
  and initial/mid/final, plus a separately labeled failure gallery. Summarize
  steering/forward action use, inference/scoring/update times, completed
  observations, unique scored images, deadline/fallback counts and VRAM.

For average reward curves, use a common elapsed-episode-time grid, first
average within each replica and then across replicas, show contributing
episode/replica counts and state terminal handling. Qwen-score curves stop
at termination; cumulative earned rewards stay flat afterwards. Do not pad
post-terminal visual scores with zero or turn training windows into tests.

With two seeds and shared stationary demonstrations, this is development,
not a statistically powered efficacy study. Do not claim sample savings,
retention equivalence or FD benefit. Report whether either recipe acquires
any reproducible B capability, its A-retention trade-off, whether visually
high rewards actually accompany pursuit/contact, and whether latency/queues
permit useful online learning. Do not optimize only B while hiding A loss.
Keep $\pi$/ridge fixed here; mandatory development-only retention matching
returns before a later FD-versus-control efficiency comparison. A practical
linear win is as useful as a quadratic win.

##### 7. Implementation, Immutability And Restart

Implement a separately versioned `picar_reward_repair` entry point/config
and a new campaign root, provisionally
`cache/numerical_experiment/picar/phase3/reward-fix3-v1`. Reuse project helpers
without changing frozen historical numerical files. Seal evaluator references,
prompt/native-output parsing, reward/return coding, initializer policies and
learner settings before the pilot. Completed prompt probes remain separate
diagnostic evidence; reference them by identity, not as learning replicas.

Provide `--resume`, stage selection, status/report and graceful-stop commands.
Retain Qwen model download into this checkout's ignored cache as the default;
an explicit local model override is optional. Archive roots are arguments,
never personal absolute paths in tracked configs. Keep existing bounded local
storage and free-space reserves; forecast artifact growth before admission.
No physical backend command is authorized.

Checkpoint scoring after each valid cached image; checkpoint fitting/Fisher
in short transactional blocks, targeting at most 30--60 seconds of replayed
work, plus event/stage boundaries. Persist raw/scored-frame cursor and cache
identity, reward-version labels/baselines, parameters/optimizer state, RNGs,
accepted current/previous centers, partial Fisher sums/counts, actor state,
simulation snapshot, replay/pending queues, retirement ledger, evaluation
cursor, metrics and cumulative timing together as appropriate to each unit.
An abrupt halt must neither drop an acquired interval nor duplicate a bonus,
optimizer acceptance, archive admission, score or resource charge.

Test interruptions before/after score and return-label commits, inside a
multi-step candidate solve, between parameter publication and retirement,
and partway through held-out rollout/scoring. Recovery must preserve the
uninterrupted causal ordering and paired settings. Only committed complete
units acquire `COMPLETED`; resume never mutates a completed unit or backfills
an older unscored evaluation in place. Material code/protocol corrections
get a new version and an explicit notebook note; retain useful partial work.

##### 8. Proposed Budget, Autonomy And Exit

The selected Fix 1 fit took **1.3900 active hours** including its KL and NLL
stages; its primary bulk Fisher took **0.0486 hours**. Fix 2's four live pilots
took **3.1255 hours** including their evaluations but not new Qwen evaluation
scoring. The six-example image diagnostic measured **1.6755 seconds/image**.
These are inputs to a forecast, not guarantees: new rewards change behavior,
episode lengths, queue pressure, fitting and evaluation image counts.

| Work | Additional active wall-clock estimate |
|---|---:|
| Focused acceptance, source/reference audit and real-model smoke | 0.25--0.5 h |
| Stationary image re-scoring and both return-label versions | 0.25--0.5 h |
| Shared distilled-state restoration, two NLL fits and two bulk Fishers | 1.5--3 h |
| Two live timing checks and label-resolution/weight audit | 0.25--0.5 h |
| Four 640-interval live trajectories, including ordinary held-out rollouts | 3--4 h |
| New held-out Qwen scoring across all checkpoints | 0.75--1.5 h |
| Notebook, artifact/recovery audit and closeout | 0.25--0.5 h |
| **Planning range, approximately** | **6.25--10.5 h** |

The user approved execution on 2026-11-17 with a
**twelve-additional-active-hour ceiling**, replacing the proposed ten-hour
ceiling to cover the forecast's 10.5-hour upper end. This is not a renewed
whole-plan twenty-hour promise or reuse of an old
repair's unspent allowance. Implementation labor is separate, provisionally
1--3 elapsed hours before compute; revise that estimate if integration is
more involved. Keep the historical cumulative ledger, recording the prompt
diagnostics separately rather than inventing an unmeasured retrospective
charge. Charge new scoring, failed attempts, fitting, rollouts, I/O, reporting
and warm-up once; overlapping timers are not additive and user pauses are
not compute.

After source audit, publish unique image counts and their measured scoring
forecast. After the timing checks, publish a whole-pilot forecast including
held-out scoring. Reserve closeout time and admit the next complete pair
only if it fits. If four trajectories do not fit, finish one paired seed,
publish the partial scope and stop for review; do not shorten the curriculum,
drop evaluation scoring or silently exceed the cap. An extension can be
proposed from measured costs. No significance-driven stopping is intended.

Sol may correct implementation/scheduling defects, reuse identical cached
scores, choose the common checkpoint via the stated validation rule and
redistribute this allowance without waiting for a user check-in. If the fixed
reward/units contract fails a numerical or loitering audit, report the failure
and preserve the evidence; do not invent a third reward or independently tune
temperature, penalties, prompts or regularization for one version. Material
mathematical changes require a separately recorded revision before continuing.

**Exit:** tested six-example scoring and signed-reward/return kernels;
reward-compatible fitted/Fisher assets and initialization diagnostics; a
bounded paired reward-scale comparison where feasible; saved and charted
training **and held-out** rewards alongside real task outcomes; measured
compute/latency; an honest short conclusion and restart/completion handoff.
State whether to keep linear or signed-square provisionally, or whether
reward quality/coverage/learning remains unresolved. Stop for review. Do not
automatically start Phase 4 or the renewed STM comparison.

##### Fix 3 Execution Authorization (2026-11-17)

The two-condition design is authorized with a twelve-hour additional active
compute limit. Implementation, source/reference checks, reward-compatible
initialization, live readiness, paired pilots, held-out scoring and closeout
remain within that shared limit. Preserve the original forecast and report
measured revisions; unused historical allocations are not carried forward.
The earlier draft-status prose is historical. Phase 4 and physical motion
remain deferred.

##### Fix 3 Execution Recipe (2026-11-17)

Implementation is separately housed in `numerical_experiment/picar_reward_repair`.
The new reward/scoring kernels, initialization/live integration and scalar-only
reporter passed 287 focused acceptance/regression tests. Fake-clock recovery
checks include reward-label commits and midpoint/final test-score commits;
they compare accepted parameters, optimizer moments, Fisher, centers, replay,
retirement and evaluated episode results, excluding wall-time diagnostics.
Historical numerical files remain unchanged. The actual post-KL checkpoint
was recovered and the six original RGB/reference seals verified in ABCFED
order, so no new demonstrations or repeated KL fitting are needed.

The admitted campaign is `phase3/reward-fix3-v1`, with its own source snapshot,
12-hour ledger and an unchanged notebook-history snapshot. Re-score stationary
images into a shared frozen input cache, refit each reward's likelihood and
bulk Fisher, score initial A/B panels, measure both live checks, then admit
paired pilots from the measured forecast. The evaluator's actual processed
target pixels and response are checked against the saved six-example probe
before new initialization scoring. No fresh significance claim is planned.

##### Fix 3 Initialization Milestone (2026-11-17)

All 659 unique stationary post-action images have frozen scores, without a
retry. Linear fitting completed 16 passes and retained validation-best pass
five. Signed-square fitting completed 12 passes; both reward-specific,
equal-weight initial Fisher assets are sealed. Linear initial success is
5/20 on A and 0/10 on B, with its live readiness check complete. The expanded
focused suite passes 307 tests; all 16 notebook code cells execute with
model/simulator imports blocked. The scientific source fingerprints remain
unchanged. Full pilot outcomes and their measured forecast are still pending.

One important evaluator limitation is already visible: every saved frame in
the linear initial B panel received zero (58 frames). A qualitative inspection
of its first frame shows a small red ball above the barrier despite that
judgement. Thus zero reward does not prove absence or full occlusion. Preserve
this diagnostic and inspect behavior alongside reward curves; do not retune
the frozen evaluator mid-comparison. The gradual curriculum may still provide
useful learning opportunities, so the authorized pilot continues unchanged.

##### Fix 3 User-Requested Pause (2026-11-17)

The checkpoint-boundary stop completed at 19:41 UTC. The runner exited and
released CUDA; the trailing `InterruptedError` is the deliberate stop. Both
initializers/Fishers, initial panels and live readiness checks are sealed.
Signed square retained validation-best NLL pass nine of twelve. Its initial
A/B success is also 5/20 and 0/10. Readiness projected 2.61--4.54 active hours
for the four pilots, including the upper estimate's held-out scoring allowance.

The seed-197101 linear pilot is sealed with 620 captured transitions: A was
5/20 at initial, midpoint and final, while B remained 0/10 throughout.
Its EWC term changed the first-step proposal in all 568 recorded learning
events. The paired signed-square pilot is committed at 544 captured
transitions, with initial/midpoint panels fully scored and an unfinished
episode's reward-label cursor preserved. Finish it, then run seed 197102 in
reversed condition order. No final outcome is inferred from the partial run.

The active ledger is 18,718.244 seconds (5.200 h), leaving 6.800 h of the
authorized ceiling; downtime does not count as compute. Parent/child recovery
payloads and committed metadata hashes pass, as do all 17 completed-unit
envelopes. Scientific hashes are unchanged. The expanded focused suite passed
307 tests and the final reporting suite passes 53. The notebook is refreshed
with a pause status, compact legends, explicit captured-transition labels,
sealed outcomes and the evaluator limitation above.

`STOP` remains present. Resume only upon a new request, with `--clear-stop
--resume`, the same twelve-hour cap and the same recorded model-data override.
See `PLAN19_HANDOFF.md`. Preserve the existing log when relaunching. There has
been no prompt or numerical change, and no authorization to start Phase 4 or
actuate the real robot.

##### Fix 3 Resumption And Theory Provenance (2026-11-17)

The user requested resumption. Parent/child committed payloads and metadata,
all 17 sealed-unit envelopes, and scientific source hashes pass preflight.
The original command refused the changed theory-document hash before GPU
execution: the user had committed a new STM appendix, updated introduction
and citations. The frozen numerical code and experimental settings did not
change. This documentation update is not a reason to discard the saved pilot
or adopt new theory partway through it.

The separately versioned `numerical_experiment.picar_reward_resume` wrapper
recovers the exact original notebook from Git into ignored run provenance,
verifies its frozen hash and redirects only the campaign's theory-document
reads to it. All other paths, configuration checks, source hashes and numerical
functions remain unchanged. The current `mathematical_overview.ipynb` is not
modified. An immutable operational receipt records both document hashes,
the historical Git object, current Git state, wrapper hash and identity match;
an outcome receipt records exit status and elapsed invocation time.

Seven deterministic CPU tests pass, including numerical-source/other-identity
rejection, corrupt snapshots, and restoration of normal paths after interruption.
The same saved pilot resumes under the same twelve-hour ledger. Finish the
seed-197101 signed-square condition, then the reversed seed-197102 pair.
The wrapper's restart command is in `PLAN19_HANDOFF.md`. There is no changed
mathematical treatment or permission to start Phase 4 or physical robot motion.

##### Fix 3 Execution Closeout (2026-11-17)

The authorized campaign is complete at
`cache/numerical_experiment/picar/phase3/reward-fix3-v1`. Both seed pairs, both
reward-compatible initializers/Fishers, initial panels, live readiness checks
and all held-out reward scoring are sealed. No pilot was omitted or shortened.
The runner exited successfully and released CUDA. Charged runner compute is
28,578.719 seconds (7.9385 h), within the twelve-hour ceiling; final CPU-only
verification/reporting adds a small closeout overhead. The artifact directory
occupies about 1.2 GiB. The four pilots themselves used 4.646 active hours,
slightly above readiness's 4.539-hour upper estimate.

| Seed | Reward | Captured transitions | A initial / midpoint / final | B initial / midpoint / final | Active min |
|---|---|---:|---|---|---:|
| 197101 | Linear | 620 | 5/20 / 5/20 / 5/20 | 0/10 / 0/10 / 0/10 | 66.73 |
| 197101 | Signed square | 630 | 5/20 / 4/20 / 3/20 | 0/10 / 0/10 / 0/10 | 68.85 |
| 197102 | Signed square | 622 | 5/20 / 2/20 / 5/20 | 0/10 / 0/10 / 0/10 | 64.63 |
| 197102 | Linear | 625 | 5/20 / 0/20 / 4/20 | 0/10 / 0/10 / 0/10 | 78.56 |

**Observed result:** neither reward recipe demonstrated hard-task acquisition.
Mean final A success is 22.5% linear and 20% signed square, versus 25% initially.
Signed square did not produce a consistent capability benefit. These are two
development trajectories per recipe, with shared initial panels, not fresh
significance or retention-equivalence evidence. FD was off: no FD efficacy,
causal transfer or sample-savings claim follows. Keep Phase 4 deferred.

The saved training episodes contain only two successes out of 187 episodes.
Together with the already recorded visible-ball/zero-Qwen-score example, this
supports investigating successful-path coverage and reward support as possible
bottlenecks; it does not identify the cause of failure. Linear initialization
also did not establish a training plateau within its pass cap. Do not turn
these limitations into a retrospective success criterion or a claim that the
continual-learning machinery itself has been isolated and falsified.

The final notebook contains three compact figure groups, endpoint/cost tables,
video links and a conclusion. Visual review found that grouping success by
each replica's slightly different captured count incorrectly joined independent
replicas into a curve. The reporting-only correction now averages replicas
at each initial/midpoint/final checkpoint, including mean captured count on
the x axis. Collision counts use the recorded terminal reason. Scalar outcomes
and frozen numerical sources are unchanged. Reward curves retain equal replica
weights and explicitly note changing surviving-episode support.

Acceptance passed 317 focused tests. Independent closeout checks validate all
21 completed envelopes (20 units plus orchestration), 20 distinct evaluation
panels, raw/coded reward and return arithmetic on 487 episodes / 5,305 intervals,
20 videos, and 5,773 frame blobs. All 2,299 recorded learning events have unique
IDs and nonzero first-step EWC influence. Optimizer and retirement counts match
three steps per event and exactly-once evidence admission. There were no Qwen
score retries. The numerical source fingerprint, original theory snapshot and
unchanged user-updated theory notebook all pass their respective hash checks.
The operational wrapper's source and successful outcome receipt are preserved;
the theory update did not change this experiment's estimand or settings.

Stop for review. Do not use unused allowance for additional learning or proceed
to Phase 4 or physical robot motion without authorization.

##### Fix 3 Reporting Addendum (2026-11-19)

Plot the saved online training joint NLL as an additional artifact-only
diagnostic. Use data-only loss before the first inner optimizer step on each
active new/replay batch, excluding EWC, ridge and FD penalties. Include online
and sleep learning events, subtract the recorded initialization acquisition
offset, average within 32-captured-interval windows per replica, and then give
replicas equal weight. Keep spikes; do not replace means with medians or hide
unfavorable intervals. Sampling distributions change by design, and the two
reward recipes define different likelihood targets, so absolute levels are not
a common performance scale. **Held-out online NLL was not recorded**; stationary
initialization-validation NLL must not be mislabeled as online held-out loss.
These curves diagnose training fit, not sample savings or navigation success.

For the next authorized learning experiment, record and plot held-out
unregularized joint NLL and its actor/return components at evaluation
checkpoints, with explicit conditioning, target, baseline and reward-unit
definitions. Preserve sufficient predictive outputs to audit those likelihoods;
a predicted mean return alone cannot reconstruct a categorical return NLL.
Evaluation must remain isolated from learning, replay admission and EWC.
This reporting addendum does not authorize new training or retrospective GPU
scoring of the completed pilot.

#### Phase 3 Fix 4: Staged A-To-B Learning And Predictive Loss (2026-11-19)

**Motivation:** give one continually learning student a fair opportunity to
acquire obstacle navigation, then carry that capability into changed steering
and appearance. Fix 3 mostly compared reward recipes: neither demonstrated a
success-rate advantage, both had FD off, and held-out online NLL was not
recorded. Its retained A skill and falling training NLL are useful evidence,
but not a test of the proposed FD sample-efficiency mechanism.

Artifact review found a concrete curriculum mismatch. The barrier distribution
reached B only at 80% of exposure, whereas B's texture/steering held from
45--55% and then returned toward A. Learned parameters and memory did persist;
the problem was **not** a model reset. The training environment nevertheless
never settled at the complete B endpoint used for evaluation. A/B evaluation
differences consequently cannot be attributed to texture alone.

Repair this with two sequential smooth changes and explicit learning periods:
first acquire concentrated-blockage navigation with A's steering/texture,
then adapt that skill to B's steering/texture while blockage stays fixed.
Give these stages more observations, not merely smaller shares of the old
640-interval budget. Record training and held-out NLL so unsuccessful episodes
can still reveal fitting progress. Fix 3's NLL spike near 200--250 followed its
two rare successes and their large advantage weights; retain such spikes and
diagnose them rather than treating every rise as failed learning.

**Status and precedence:** draft for review, not execution authorization.
Astra specifies this amendment; Sol implements, profiles, calibrates and
executes it after approval. It supersedes the outward-and-return schedule
only for a new Fix 4 campaign. Keep Fixes 1--3, their code identities, results
and conclusions intact. Do not modify `mathematical_overview.ipynb`. Phase 4,
physical robot operation, LFUs and adaptive $\pi$ remain outside this repair.

##### 1. One Learner, Five Learning Stages

![Draft continuous A-to-B training schedule](../../docs/figures/plan19_phase3_fix4_transition.png)

The diagram shows actual proposed parameter settings, not measured results.
The interval counts below are a **provisional 2,048-interval schedule** to
profile and freeze before the paired development runs. Stationary initialization
is separate and precedes interval zero.

| New training intervals | Stage | Barrier placement | Steering / texture | Learning |
|---|---|---|---|---|
| 0--128 | A hold | Broad A distribution | A | Continues |
| 128--768 | Blocking ramp | Smooth A to concentrated B | Remain A | Continues |
| 768--1,024 | Initial-B hold | Concentrated B | Remain A | Continues |
| 1,024--1,664 | Steering/texture ramp | Remains concentrated B | Smooth A to B | Continues |
| 1,664--2,048 | Final-B hold | Concentrated B | B | Continues |

Call the three fixed evaluation environments **A**, **B initial**, and
**B final**. B initial is not a second initializer or a new student. A includes
some blocked paths; it is not synonymous with an unobstructed layout. Distinguish
these environments from the two learner conditions below, and distinguish
"final A evaluation" (the final model tested on fixed A) from late training.

Keep parameters, LTM/STM banks, optimizer state, replay, pending returns, EWC
statistics and retirement accounting continuous across every stage boundary.
Only ordinary episodic state resets between trials. Continue fitting new and
replay data throughout both ramps and all holds; do not switch learning off
upon entering B, reset memory, redistill, or train on an evaluation panel.

##### 2. One Explicit Observation Clock

Let $n$ count newly captured training intervals, excluding initialization,
evaluation and repeated optimization exposures. Use

$$
S(r)=\begin{cases}
0,&r\leq0,\\
r^3(10-15r+6r^2),&0<r<1,\\
1,&r\geq1,
\end{cases}
\quad
u(n)=S\!\left(\frac{n-128}{640}\right),\qquad
v(n)=S\!\left(\frac{n-1024}{640}\right).
$$

Set the barrier's pre-truncation lateral standard deviation and the remaining
environment settings to

$$
\begin{aligned}
\sigma(n)&=\exp\{[1-u(n)]\log(1.00)+u(n)\log(0.08)\}\ \mathrm m,\\
\operatorname{steering\ gain}(n)&=1-0.35v(n),\\
T(n)&=[1-v(n)]T_A+v(n)T_B.
\end{aligned}
$$

Preserve the existing path-centered truncated barrier sampler, bounds,
footprint-aware blockage diagnostic and policy-independent feasibility screen.
Draw a new barrier only at an episode reset; do not move a physical obstacle
mid-episode. Texture and steering use the current acquisition clock, not a
second hidden episode counter. Record each reset's sampling settings and each
interval's actual steering/texture progress. A boundary-spanning episode may
retain its earlier barrier draw; do not label it a fresh endpoint-B draw.

Both ramps have zero first and second derivatives at their boundaries. Once
reached, each parameter stays at its new endpoint: **there is no return to A**.
Smooth environment parameters support the intended local-drift setup but do
not by themselves prove LAN or guarantee that the learner keeps pace.

Freeze one schedule shared by all conditions before the main runs. Do not
advance a method because it succeeds, hold another back because it fails, or
let evaluation, sleep fitting, I/O or a disconnected client advance exposure.
Finish the first complete training episode at or after the final observation
budget, record any overshoot, and drain pending labels/updates. Do not reuse
the old early-exit reserve to omit the final learning period.

##### 3. Compare The Mechanism, Not Reward Recipes Again

Use the frozen six-example Qwen evaluator and **linear** reward/return coding
from Fix 3. Linear is a practical default after no demonstrated advantage from
squaring, not a proven superior reward. Do not add a reward factorial.

| Learner condition | Trainable capacity, replay and diagonal LTM EWC | STM finite-difference KL |
|---|---|---|
| Replay/EWC control | Identical LTM and STM banks | Off |
| FD learner | Identical | Positive, development-calibrated strength |

Reuse the verified linear-reward stationary initializer and its equal-weight
four-draw Fisher, with explicit source/checkpoint hashes and unchanged likelihood
units. It contains 515 training histories from 101 episodes and 65 validation
histories from 12 disjoint episodes. Reuse the one-time distillation; do not
collect new demonstrations, repeat distillation per condition, or import the
signed-square Fisher. Audit compatibility and initial A capability; report
the inherited unresolved linear training plateau rather than claim a global MLE.

Start each trajectory from this same asset with fresh online replay and the
initialization training records archived exactly once. Preserve the repaired
three-step proximal solve, accepted-center scheduling, eviction-only Fisher
admission, $\pi=.025$, numerical floors, network, action mapping and observation
processing. Start from $\alpha=.001$, ridge $.1$, and exploration SD 4, held
constant across the two conditions. Do not change temperature, exploration,
architecture or optimizer step count as an undocumented rescue.

Numerically recheck positive FD using the inherited stable finite-difference
step and a small replay-age/gradient-ratio probe. Screen at most three positive
strengths around the measured scale; report the historical strength as a
reference, not an automatically valid optimum. Use a bounded independent
development stream to select among them. Mandatory **development-only retention
calibration** compares fixed-A success and predictive NLL; if necessary, test
at most one additional ridge multiplier per method, with all choices recorded.
This is sequential calibration, not a strength-by-ridge factorial.

If retention cannot be matched within the allotted calibration, retain the
best stable candidates and describe their A/B trade-off. Do not call a
nonsignificant A gap proof of equivalence. Do not require the control to solve
B before admitting the FD learner, or silently replace the comparison with
another FD-off readiness study.

##### 4. Resource Pilot, Then Paired Development

Implement CPU tests first, then a short, separately identified paired timing
pilot. A compressed pilot schedule may test boundary traversal and resource
use, but it must be labeled an engineering diagnostic, not evidence that the
full learning schedule is adequate. Also audit the full proposed schedule
without model fitting: parameter curves, blockage rates and endpoint identity.

Profile ordinary and FD learning, evaluator/predictive-scoring costs, label
delay, completed updates per incoming interval, actor waits/fallbacks, VRAM
and artifact bytes. Report actual episodes and fresh/usable observations in
each stage. Inspect training NLL, returns, steering, and preselected videos
for evidence that either transition is outrunning useful learning.

Sol may select one common longer schedule after this pilot, within the
approved compute allowance, and record the reason before the main runs.
Keep each ramp at least 640 intervals and each B hold at least its proposed
length. Do not shorten the final-B period to fit a misleading forecast. A
stable negative pilot is informative, not an automatic stop or permission to
drop FD. Material numerical defects require a separately recorded version.

Then run two paired development seeds, **198101 and 198102**, with method order
reversed for the second seed. Use separate named seeds for resource pilots,
retention calibration, reference data, evaluation and numerical algorithms.
Pair initial state, environment/exploration RNG policies and nominal observation
schedule. Actual visited images and episode lengths may differ after actions
diverge; do not claim identical on-policy data. Complete a pair before adding
another. The pilots/calibration never enter the two-seed outcome summary.

##### 5. Held-Out Loss And Task Capability

Evaluate fixed A, B initial and B final throughout the same uninterrupted
training trajectory. Proposed checkpoints are $n=0,448,768,1024,1664,2048$,
at the first drained complete-episode boundary at or after each value. Record
actual counts. A then B initial then B final are **evaluation order only**;
the model must remain frozen across those panels. Evaluations have their own
RNGs, and their histories/rewards never enter fitting, replay, EWC or an online
baseline. They do not replace the intervening B training episodes.

Use eight preselected layout seeds per environment at interim checkpoints,
and twelve per environment at the final checkpoint. Reuse matched initial
panels only when their entire policy/task/scoring identity matches; count a
shared panel once. Report these as repeatedly inspected development panels,
not a fresh confirmation study or hundreds of independent replicas.

**Do not omit held-out NLL again.** Provide two explicitly different views:

1. **Fixed-reference predictive NLL:** before main-run selection, collect and
   seal a small independent reference bank for each environment using the
   frozen initial student with the fixed exploration distribution. Target
   at least 32 usable histories spanning at least eight complete episodes
   per environment; cap acquisition at 256 intervals per environment and
   report any shortfall. Save full causal histories, executed logits, complete
   return/bin labels and pre-action baselines, then freeze them. No learner
   optimizes on this bank. Evaluate the same records at every checkpoint,
   with data-only joint NLL and separate actor/return-head components. All
   conditions share the reference behavior and targets. This measures fit to
   a fixed, off-policy reference distribution, not navigation success or
   on-policy return prediction under an unchanged continuation policy.
2. **Current-policy evaluation:** on the held-out rollout panels, save full
   predictive outputs at decision time and score completed outcomes afterward.
   Record categorical return NLL and the declared joint NLL with the exact
   conditioning/normalizers; report deterministic-action conventions explicitly.
   Scoring a policy's own chosen actions is not an imitation-accuracy test.
   Keep these policy-dependent likelihoods separate from the common-reference
   curves and from genuine task success/reward.

Freeze the evaluation likelihood design, reference sampling and checkpoint
rules before main outcomes. A predicted mean return is insufficient: preserve
return logits, action means, labels, baselines, bin values, temperature and
action covariance so every reported NLL can be recomputed. Keep penalty terms
out of all predictive losses. Cache frozen-prefix features where exact and
safe; never use caching to detach trainable paths during actual fitting.

Also save success, collision, timeout, full linear rewards, completion time,
actual training exposures, and interval-level progress. Plot training NLL as
in the reporting addendum, including spikes. Link spikes to return/advantage
weights, first/last inner-step losses and successful/replayed cohorts so that
rare rewarding experience is not confused with global numerical failure.

Use new/current-domain performance versus observations as the efficiency
story, with A retention beside it. Compare paired budget-averaged curves and
report compute multipliers. Only estimate samples saved where a common target
is actually supported within the observed learning curves; show nonattainment
and do not extrapolate through flat success curves. NLL progress is useful
even without success, but fixed-reference NLL alone is not proof of better
robot behavior. Two development seeds do not establish a powered efficacy result.

##### 6. Readable Reporting And Reliable Execution

Append **Phase 3 Fix 4** after Fix 3 in `plan19_results.ipynb`. Its introduction
must state the mismatched-clock motivation, the extra learning opportunities,
the restored FD comparison and the missing-held-out-NLL repair. Include the
**same transition diagram** as this plan; regenerate it if the frozen stage
lengths change. Clearly label a draft/provisional diagram versus measured
results. Do not overwrite Fix 3 or manufacture Fix 4 result placeholders.

Near the top, show one compact current-run summary: stage/within-stage
observations, completed pairs, charged active time, remaining-time range and
stop/resume state. Keep old progress tables historical, not competing current
statuses. Use explicit labels: not applicable, not collected, stopped,
superseded, and not yet run are different; do not reuse one generic pending
label. During execution, refresh after sealed stages and about every fifteen
minutes when new evidence exists.

Keep the main new section concise: one schedule/progress figure, training
and fixed-reference NLL curves, A/B-initial/B-final task/reward curves, a
paired effect/retention table, a cost/data-count table and preselected video
links. Put large diagnostics and per-event tables in linked artifacts. End
with a plain-language account of what was learned, what remains uncertain,
and whether observations were saved at additional compute cost.

Implement a separate versioned campaign, provisionally
`cache/numerical_experiment/picar/phase3/curriculum-fix4-v1`, with `--resume`,
status/report and graceful stop. Freeze resolved stage settings, references,
source/theory hashes and seeds. Persist actual exposure clock, pending labels,
optimizer/RNGs, parameters, current/previous centers, replay/retirement ledger,
simulation and recurrent episode state, evaluation/predictive-scoring cursors
and cumulative timing transactionally. Do not duplicate a training event or
advance the schedule after recovery. Completed artifacts remain immutable.
Retain the project's default model download/cache and optional explicit model
override; do not introduce sibling-project imports or hard-coded archive paths.

Acceptance must cover exact A/B-initial/B-final endpoints; monotonic and smooth
ramps; no return to A; learned-state continuity across every boundary;
nonlearning evaluation; positive FD actually affecting gradients; first-step
EWC use; fixed-reference label/conditioning identity; joint NLL decomposition
and recomputation; paired seeds; and interruption during ramps, B learning,
episode labeling, predictive scoring and checkpoint publication. Run a tiny
CPU smoke and one bounded real-model readiness check before longer work.

##### 7. Additional Wall-Clock Forecast And Exit

Fix 3's four FD-off pilots cost **4.646 active hours for 2,497 captured
intervals**, including their ordinary evaluations and reward scoring. Scaling
that entire measured cost to four 2,048-interval trajectories gives about
15.2 hours even before new FD and measurement costs; it is a rough anchor,
not a certified forecast or a reusable per-observation constant. A single
paired trajectory set is roughly 7--10 hours before shared preparation.

| Work | Additional active wall-clock planning range |
|---|---:|
| Integrity, CPU/smoke acceptance and bounded CUDA readiness | 0.25--0.75 h |
| Restore common linear initialization / Fisher and audit | 0.10--0.35 h |
| Seal fixed-reference banks and predictive-scoring pipeline | 0.5--1.5 h |
| Resource pilot and bounded FD/retention calibration | 1--3 h |
| Two paired 2,048-interval runs, including FD and evaluations | 14--19 h |
| Final notebook, integrity/data-count audit and closeout | 0.25--0.5 h |
| **Approximate total, allowing forecast uncertainty** | **16--26 h** |

Implementation labor is separate, provisionally 3--6 elapsed hours. Propose a
**28-additional-active-hour hard ceiling**, subject to user approval; Fix 3's
twelve-hour ceiling and unused allowance do not authorize this work. Publish
a revised forecast after the resource pilot and before the main pairs. If
the approved budget cannot fit the selected complete paired scope, seek an
extension or agree to fewer complete pairs; do not silently shorten ramps,
omit the final-B learning period, disable FD or drop held-out NLL.

Bound the local working set and forecast frames/checkpoints/reference-bank
growth before admission; archive to a user-supplied destination if needed,
with checksum verification before pruning. Count initialization reuse,
reference/evaluation observations, new usable training histories, repeated
optimization exposures and active compute separately. Charge preparation,
scoring and failed attempts; overlapping timers are not additive and user
pauses are not compute. Keep the existing free-space reserve and publish a
safe checkpoint if external storage disappears.

**Exit:** an audited uninterrupted A-to-B-initial-to-B-final learner trajectory;
paired FD/control development outcomes; training and held-out losses, rewards,
retention and cost/data counts; immutable recoverable artifacts; and a succinct
conclusion. Missing capability is not hidden, and a negative result is not
permission for an unbounded rescue search. Sol may correct recorded software
defects and continue within the approved contract without routine user review.
Material scientific changes get a new version and an explicit notebook note.
Stop for review after this repair; do not automatically launch Phase 4 or the
physical robot. **This draft has not been authorized or executed.**

##### Execution Record (2026-11-19)

The user subsequently authorized this repair and its **28-additional-active-
hour ceiling**; the draft-only statements above are retained as planning
history. The separate `numerical_experiment.picar_curriculum_repair` package
implements the approved staged curriculum, complete-episode budget handling,
fixed-reference and current-policy predictive scoring, bounded positive-FD
calibration, paired development and transactional recovery.

Canonical software acceptance passed **182 CPU tests**, followed by a real
PyBullet/tiny-model CPU smoke: 12 accepted learning events, first-step EWC
influence in all 12, and 21 FD evaluations. Additional reporting checks remain
separate from numerical acceptance. The runner snapshots 102 scientific
source files and the unchanged theory notebook. The frozen six-example Qwen
evaluator passed actual input/response parity before reference collection.
The GPU campaign is running in `tmux` session `plan19-fix4`; this is execution
in progress, not completed outcomes or authorization for Phase 4.

The resource/calibration runs use a declared **128-interval compressed
diagnostic schedule**; the four main trajectories retain the proposed 2,048-
interval schedule. Calibration candidates target FD/live-gradient ratios
of .01, .1 and 1 after the finite-difference resolution check. Match A
success within one small development-panel episode and A fixed-reference NLL
within .25 of the control, then select the lowest B-initial reference NLL.
This is a deliberately bounded exploratory matching diagnostic, not a test
of equivalence; an unmatched candidate is reported as a trade-off. At most
one additional FD ridge multiplier (from .1 to 1) is tried if needed. The
calibration/control runs share a separate seed and never enter main outcomes.

Actual simulator acquisition cadence remains **one second per interval**;
the likelihood/reward's nominal discount period remains .5 seconds. Keep
these different quantities explicit when profiling. Reference banks target
32 usable histories across at least eight episodes per environment, admitting
only whole episodes that fit within the 256-interval cap and reporting
shortfalls. Each learner's trajectory cost includes evaluations and scoring;
shared preparation and the campaign's cumulative charge are reported
separately. Full paired results and a measured forecast are not yet available.

Stop/status/resume instructions are in `PLAN19_HANDOFF.md`. The results
notebook preserves prior results and shows provisional active checkpoint
previews separately from sealed paired outcomes. Its budget-averaged
reference NLL is an average over observed sample budgets, not a direct claim
of navigation improvement or samples saved. No model update or new GPU work
occurs when the notebook is opened or refreshed.

**Measured main-run admission:** preparation/calibration charged 1.942 h. The
three positive FD multipliers were 44.9848, 449.848 and 4498.48, corresponding
to probed live-gradient ratios .01, .1 and 1. The matched development selector
chose **4498.478657338156 with ridge .1**; the control keeps FD=0/ridge=.1.
No additional ridge candidate was required. This tiny-panel matching is not
retention equivalence or evidence of absolute skill preservation. The pilot
forecast for all four main runs is **17.634--22.924 additional active hours**,
approximately **19.576--24.866 total**. Main seeds 198101 and 198102 now use
the unchanged full schedule, reversing condition order for the second pair.
The hard ceiling remains 28 h, not the upper forecast plus a new allowance.

**User-requested pause (2026-11-19):** the runner stopped cleanly at a committed
checkpoint and released the GPU. The first main control trajectory (seed
198101) retains 517 captured training intervals, 463 accepted learning events
and 1,389 optimizer steps, with its in-progress episode and pending labels
preserved. Initial and nominal-448 evaluations, including common-reference
predictive losses, are saved; the latter occurred at 450 actual captures.
No main trajectory is complete yet. Cumulative active compute is 2.9522 h
against the existing 28 h ceiling. Checkpoint integrity, retirement accounting
and all frozen numerical source hashes passed verification. The notebook is
refreshed; restart instructions are at the top of `PLAN19_HANDOFF.md`.
Do not resume until requested; the pause does not authorize Phase 4.

**Resumed after user request (2026-11-19):** verified the same saved checkpoint,
all 102 numerical source hashes, unchanged theory, available storage and actual
PyTorch CUDA operation. The detached `plan19-fix4` runner resumes the existing
517-capture control trajectory and reuses sealed preparation. The active-time
ledger continues from 2.9522 h under the original 28 h ceiling. No scientific
settings or scope changed; Phase 4 remains unauthorized.

**Second user-requested pause (2026-11-19):** stopped cleanly at 1,787 captured
intervals / 1,636 accepted events / 4,908 optimizer steps on the first control
trajectory, now in the final-B learning hold. All three-environment task and
reference evaluations through nominal 1,664 are saved (actual boundary 1,667).
The final evaluation and all FD trajectories remain pending; no complete
method pair exists yet. The in-progress episode, pending labels and ready
updates are preserved. Checkpoint/retirement integrity, accepted-center and
finite-Fisher checks, all 102 numerical source hashes and unchanged theory
passed verification. Cumulative active compute is **5.7929 h of 28 h**; the
runner exited and released the GPU. The notebook and latest handoff notes
are refreshed. Wait for a new resume request; do not launch Phase 4.

**Resumed from final-B hold (2026-11-19):** at the user's request, reverified
the saved 1,787-capture checkpoint, frozen numerical source/theory hashes,
retirement and solver state, storage and actual PyTorch CUDA execution. The
same detached campaign resumes its saved episode and queues with 5.7929 h
already charged against 28 h. No initialization, calibration or scientific
setting was replaced, and Phase 4 remains unauthorized.

**First main control sealed (2026-11-19):** seed 198101 completed at 2,053
captured intervals (five whole-episode overshoot), 1,898 accepted events,
zero FD evaluations and nonzero first-step EWC influence in all events.
Its inclusive active trajectory time was 5.0225 h. Final success is 0/12 in
each fixed environment; retain these results without an efficacy claim.
The same campaign has started the paired positive-FD trajectory with the
frozen selected strength. Sealed control curves are in the notebook; this
milestone is not completion of Fix 4 or authorization for Phase 4.

**First main pair sealed (2026-11-19):** the positive-FD trajectory completed
at 2,056 observations, 1,781 accepted events and 5,226 FD evaluations, with
first-step EWC influence in every event and no unfinished learning. It took
4.1126 active hours; final A success is 4/12 versus the control's 0/12, but
both B panels remain 0/12 for both methods. The one-pair reference-NLL effects
are recorded in the notebook without between-replica confidence intervals or
sample-savings claims. The .8188 total-time multiplier is policy-dependent,
not evidence that an FD update is intrinsically cheaper. Seed 198102 has
started in reversed condition order, with cumulative charge about 11.2 h of
28 h. This is still paired development, not fresh confirmation or Phase 4.

**Detached continuation after interim review (2026-11-20):** the user requested
the rest of Fix 4 continue in `plan19-fix4` tmux while discussing the next
repair. Resumed the verified seed-198102 FD checkpoint at 1,027 observations /
938 events, preserving the recovery charge of 13.1649 h against 28 h.
All numerical source/theory hashes and actual CUDA checks passed. The runner
will finish FD, run the final matched control and close out this campaign;
the notebook retains its automatic progress/report updates. Replay and STM
capacity concerns are for the next design, not changes to this frozen run.
Phase 4 and physical operation remain unauthorized.

**Fix 4 completion and next-design pointer (2026-11-22):** the campaign is
sealed, with all four trajectories / two paired streams complete and 19.6866
charged active hours. No worker or subsequent phase is required to finish it.
The next repair is the append-only [Phase 3 Fix 5 draft](#plan19-phase3-fix5)
at the foot of this file. The user referred to the new draft as Fix 4, but
that identifier already belongs to this completed experiment; preserve its
identity and use Fix 5 for the new AWAC/head-only design. Neither this pointer
nor the new draft authorizes execution or physical robot operation.

### Phase 4: Sol Fresh Paired Learning

#### Evaluation Reward Recording Requirement (2026-11-16)

Artifact review after Fix 2 found that held-out evaluations intentionally saved
success/controls/images but skipped frozen Qwen reward scoring. Consequently,
their full reward trajectories cannot be recovered from scalar artifacts alone.
At the user's direction, the present review uses saved **training rewards only**;
do not launch retrospective GPU scoring or reinterpret training windows as
initial/mid/final tests. Training plots classify recorded clear/blocked paths
and early/middle/late exposure thirds, explicitly distinct from frozen A/B panels.

For future evaluations, save and plot **test rewards** as well as success.
Before another learning campaign, implement separately versioned, resumable
evaluation scoring with the same frozen reward model, prompts and reward scales
as training. Save per-interval elapsed time, visual proximity, centering bonus,
complete visual score, terminal bonus, resulting stage reward and discounted
return, with scorer identity and source episode/frame IDs. Score recorded images
after rollout so reward processing does not freeze the control clock. Preserve
all test/train isolation: evaluation data must never train the student, enter
replay, or update EWC/STM; evaluator state/RNGs must not perturb training.
Report the added cost in the fresh-run forecast. Near the corresponding success
plots, show compact average reward trajectories by method, A/B and
initial/mid/final checkpoint, with explicit episode/replica weighting and
post-termination treatment. Keep existing unscored evaluations immutable and
label missing reward values unavailable, never zero. This requirement does not
authorize Phase 4 or new GPU work.

**Purpose:** evaluate new-task sample efficiency and retained capability under
the frozen design, not continue hyperparameter tuning on fresh results.

Target six paired replicas. If the profiled 20-hour allocation cannot fit six,
choose four complete pairs before confirmation or request a measured extension.
Do not start an infeasible allocation and later stop when significance looks
convenient. Alternate method order within pairs and prioritize finishing pairs
when the remaining resource allowance becomes small.

Evaluate initialization and post-update checkpoints near exposure fractions
.15, .30, .45, .55, .80, and 1.0. Start the cost forecast with four A and four B
held-out layouts at intermediate checkpoints and twelve of each at the end;
Phase 3 must increase these or weaken the sample-crossing claim if resolution
is inadequate. The exact counts are sealed before fresh outcomes. Evaluation
has its own RNG and does not advance training, mutate recurrent training
state, add replay observations, or update EWC.

Run at realistic control cadence, including deadline behavior for evaluation.
Measure both learning and full operational costs. Save checkpoint videos on
preselected common layout seeds and an explicitly separate failure gallery.
Keep raw outcomes and learning trajectories even if a run is disappointing.

Refresh the notebook after completed pairs or every 15 minutes when meaningful
new artifacts exist. Show counts for completed, incomplete, and remaining
units, elapsed charged hours, current stage, and a range for remaining time.
Intermediate views are for progress and health, not significance-driven stopping.

### Phase 5: Sol Efficiency Analysis And Closeout

**Purpose:** answer the applied question succinctly and leave reusable robotics
infrastructure, regardless of which method wins.

Verify final manifests, pairing, retirement accounting, seeds, and resource
charges. Produce the primary paired effect table, A/B capability curves,
sample-equivalence graphic with censoring, cost table, and representative
synchronized videos. Separate retention-matched conclusions from trade-offs.

The conclusion should state what to do with the method, how many new
transitions it saved where supported, the compute multiplier and $S$, whether
old capability was preserved, and which uncertainty prevents stronger claims.
Discuss frozen-controller and Replay/EWC results without treating a negative
STM outcome as an implementation failure by default.

Deliver a simulation-to-physical calibration checklist and a working fake-driver
Pi deployment test, not an assertion that the real robot was validated. Do
not automatically run a physical demonstration. Preserve code, configs,
initial assets, and run manifests needed to revisit a result from the archive.

## Wall-Clock Budget And Autonomy

These are planning estimates, not measured Qwen timings. Engineering effort
is distinct from experiment runtime; expected Phase 0 coding/debugging is
roughly 6--14 hours of elapsed work and can exceed that if dependency or
hardware issues arise. Do not charge idle user pauses as active compute.
The Phase 0 model split changes who performs that work, not this unmeasured
estimate or the experimental compute allowance. Reforecast engineering time
and model usage from actual progress; do not promise a token-saving percentage
before collecting usage evidence.

| Phase | Active compute forecast | Initial share of 20-hour target |
|---|---:|---:|
| 0: Acceptance and bounded real-model smoke | 0.5--1.5 h | 1.0 h |
| 1: Simulator, roles, and resource calibration | 1--3 h | 1.5 h |
| 2: Teacher collection and student initialization | 2--5 h | 3.0 h |
| 3: Development and retention matching | 3--6 h | 4.0 h |
| 4: Fresh paired trajectories and held-out panels | 8--16 h | 9.5 h |
| 5: Final audit, figures, and closeout | 0.5--1.5 h | 1.0 h |
| **Total** | **15--33 h** | **20 h** |

The target shares are not additional allowances. All active experiment work,
failed attempts, reporting, I/O-bound work, teacher/evaluator inference,
sleep, and acceptance runs count once in a cumulative wall-clock ledger.
Concurrent activities do not each create another full allocation. Track GPU
busy time, operational simulated time, and total elapsed time separately.

After Phase 1 and again after Phase 2, use measured throughput to forecast the
remaining work. Sol may reduce the predeclared sizing choices within the
allowed bracket, narrow optional diagnostics, or redistribute time between
phases. Do not remove the control, language path, retention matching, or
resume requirements to fit a misleading budget. If a sound experiment needs
more than 20 hours, report why, the revised estimate, and what fits without
the extension; wait for approval before exceeding the cap.

Sol may fix implementation/numerical defects, improve scheduling, and choose
development settings without requiring Astra or an available user. Material
changes get a dated notebook note, code/config version, affected artifact IDs,
and rerun decision. Changing the likelihood, control estimand, reward target,
physical safety policy, or confirmed recipe requires a new experimental
version; affected results cannot be pooled as if unchanged. The original
artifacts remain immutable. Budget extensions and physical motion remain
explicit user decisions.

## Human-Friendly Notebook And Video

The notebook should be short enough to read as a research narrative, not an
execution log. Aim for the following visible structure:

1. **Question and progress:** motivation, live stage/status table, elapsed/remaining resources.
2. **Task and setup:** one scene view, drift plot, action mapping, tiny settings table.
3. **Readiness:** initial capability, language checks, and measured latency/VRAM.
4. **Development:** acquisition/retention frontier and selected recipes.
5. **Fresh learning:** B success and A retention versus unique new transitions.
6. **Efficiency:** sample-saving arrow plot, attainment/censoring, compact $f,c,S$ table.
7. **Behavior and mechanisms:** synchronized clips and a few diagnostic summaries.
8. **Conclusion:** applied recommendation, limitations, and transfer readiness.

Keep phases chronological. Put a concise definition beside each unfamiliar
metric; distinguish training returns from held-out performance, online samples
from replay, and observed versus fitted crossings. Use consistent labels and
units, legends for references, uncertainty bands, and visible evaluation
checkpoints. Tables should summarize effects, not contain every logged field.

Detailed per-step logs, model manifests, all trial rows, covariance diagnostics,
and failed-case galleries live in linked artifacts or a secondary diagnostic
report. Do not auto-insert hundreds of configuration or status paragraphs.
The theoretical derivation lives in this plan; the notebook needs a short
explanation and a link, not a duplicate textbook chapter.

Render egocentric camera and top-down vehicle trajectory together, with
timestamps, drift, intended/executed controls, relevant language, and outcome.
Top-down privileged information is for the reader only. Use common preselected
seeds across checkpoints for a fair visual comparison. Clearly label a
separately selected failure gallery so it is not mistaken for a representative
random sample. Small inline previews may link to external full-resolution
clips; missing external media should produce a clear message, not block all
scalar analysis.

Progress reporting may show incomplete studies, but must never treat a
partially written scientific unit as complete or silently repair its data.
Display missing results as pending/unavailable with a reason. Reporting must
not load the VLM, train, sample scores, download data, or rebuild large matrices.

## Organization And Restart Contract

### Proposed Layout

```text
numerical_experiment/picar/
    plan19.md
    plan19_results.ipynb           # created by Phase 0
    PLAN19_HANDOFF.md              # updated at milestones and pauses
    configs/
    run.py                        # stage runner and resume entry point
    report.py                     # artifact-only report generation
    ...                           # task-specific implementation
src/robotics/                     # shared protocol, clients, calibration
src/continual/                    # only genuinely shared learning components
demo/picar/                       # lightweight Pi service and applied entry points
cache/numerical_experiment/picar/plan19/<version>/
```

These are proposed modules, not a requirement to create empty abstractions.
Reuse existing utilities with honest dependencies; extract generic code only
where it actually serves multiple callers. Avoid a robotics runtime dependency
on an entire MNIST experiment package. Do not copy code solely to avoid a
small, legitimate shared import. Document the new experiment namespace in
the repository map.

Provide a standalone command of the following form after implementation:

```bash
~/.venv/bin/python -u -m numerical_experiment.picar.run \
  --config numerical_experiment/picar/configs/plan19.json \
  --root cache/numerical_experiment/picar/plan19 \
  --archive-root "<external-directory>/plan19" \
  --resume
```

This is an interface requirement, not a currently executable command. Support
phase selection, status, report refresh, and graceful stop. The runner must
work without an active assistant or IDE session, including inside `tmux`.
Log readable progress and the next recovery command.

### Immutable Artifacts And Atomic Progress

Each bootstrap, development trajectory, fresh trajectory, evaluation panel,
and final analysis has a versioned manifest with resolved config/hash, role
and model revisions, seeds, code commit/dirty state, software/CUDA/device/dtype,
schema versions, timestamps, completion status, and artifact checksums.
Completed scientific units are append-only. Write temporary payloads, flush,
then atomically commit their manifest and completion marker.

Checkpoint at bounded action/learning transactions, not only at the end of a
multi-hour replica. Include model/adapters, optimizer, EWC diagonal and anchor,
retirement ledger, replay eligibility and context refs, pending returns,
language/recurrent state, all named RNGs, action sequence IDs, training clock,
simulator state, update/label queues, and cumulative resource charges.
Do not acknowledge scientific completion before external payloads are durable.

A process-local PyBullet `saveState` identifier is not a reboot checkpoint.
Implement and test durable restoration or deterministic reconstruction from
an episode boundary and recorded actions, including velocities, controller
state, collision behavior, and randomization. Compare resumed trajectories
within declared numerical tolerances. If exact mid-episode restoration cannot
be supported, preserve the interrupted prefix and restart an explicitly new
episode; do not invent returns or claim bitwise uninterrupted equivalence.
Physical world state cannot be restored by loading a model: physical resumption
requires a fresh operator-approved safe reset.

The eviction transaction must atomically record archival admission, updated
Fisher/anchor, and eligibility removal. A crash may retry an uncommitted
transaction, never admit the same transition twice. Similar ledgers protect
new-experience counts, return labels, and action acknowledgements.

On SIGTERM or a stop request, finish or roll back the current bounded write,
stop issuing motion, checkpoint, refresh status, and exit. Stop checks belong
inside long validation/archive loops too; do not make a user wait an hour for
a read-only report scan. Forced restart loses at most the declared unfinished
transaction, whose status remains visible.

Resume validates config/recipe identity, required schemas, and incremental
artifact manifests. Do full integrity audits at acceptance and closeout,
with interruptible streaming checks; do not rebuild every historical notebook
or reread an entire video archive at every restart. Cache verified immutable
summaries by manifest hash and invalidate them if inputs change.

## Interpretation And Deferred Work

A positive result would establish a useful retention-qualified experience/cost
trade-off for this simulator and this shared initialization, not automatically
for arbitrary real robots or all RL objectives. A negative result can localize
the difficulty to initial competence, action ambiguity, reward support,
retention trade-offs, dependence, or online resource limits. Preserve those
distinctions rather than folding every failure into one success-rate number.

Keep these outside the initial comparison: real-world learning runs, retired
archive replay during sleep, online teacher distillation, adaptive $\pi$, LFUs,
actor mixture models, learned reward-model updates, changing return targets
mid-run, and broad replay/architecture factorials. Each is a plausible later
question, not a hidden fallback that changes what this experiment estimates.

The immediate deliverable is a credible bridge from the small controlled
studies to a maintained robot learning stack: clear likelihood semantics,
working language-to-action conditioning, bounded online computation, realistic
timing, inspectable behavior, and a fair test of STM's practical sample value.

## References

The algebra above is the proposed Plan 19 construction. These sources supply
precedents, assumptions, and implementation guidance, not prior experimental
validation of this exact combination.

1. Peng, Kumar, Zhang, and Levine (2019). [Advantage-Weighted Regression: Simple and Scalable Off-Policy Reinforcement Learning][awr]. Weighted regression as an off-policy policy-learning mechanism.
2. Levine (2018). [Reinforcement Learning and Control as Probabilistic Inference: Tutorial and Review][inference]. Qualified links between control and probabilistic inference.
3. Abdolmaleki et al. (2018). [Maximum a Posteriori Policy Optimisation][mpo]. Related probabilistic policy-improvement construction.
4. Bellemare, Dabney, and Munos (2017). [A Distributional Perspective on Reinforcement Learning][distributional]. Return-distribution modeling precedent.
5. Kirkpatrick et al. (2017). [Overcoming Catastrophic Forgetting in Neural Networks][ewc]. Fisher-based retention regularization.
6. Schwarz et al. (2018). [Progress & Compress: A Scalable Framework for Continual Learning][progress]. Consolidation precedent, distinct from this plan's one-time distillation.
7. Hinton, Vinyals, and Dean (2015). [Distilling the Knowledge in a Neural Network][distillation]. Predictive-distribution distillation.
8. Hu et al. (2021). [LoRA: Low-Rank Adaptation of Large Language Models][lora]. Additive low-rank adaptation.
9. Dettmers et al. (2023). [QLoRA: Efficient Finetuning of Quantized LLMs][qlora]. Quantized frozen-backbone adaptation.
10. Kapturowski et al. (2019). [Recurrent Experience Replay in Distributed Reinforcement Learning][r2d2]. Recurrent-state staleness and replay context.
11. Ng, Harada, and Russell (1999). [Policy Invariance Under Reward Transformations: Theory and Application to Reward Shaping][shaping]. Potential-based shaping conditions.
12. Farama Foundation. [Gymnasium: Handling Time Limits][time]. Task termination versus external truncation.
13. Qwen Team. [Qwen2.5-VL-3B-Instruct model card][qwen]. Pin the actual model revision at implementation.
14. Hugging Face. [PEFT LoRA reference][peft]. Layer-selection configuration; verify behavior in the installed version.
15. PyTorch. [Autograd mechanics][autograd]. Gradient recording and frozen-module boundaries.
16. Bullet Physics. [Bullet/PyBullet repository][bullet]. Dynamics and simulator implementation.
17. Parikh and Boyd (2013). [Proximal Algorithms][proximal], especially section 4.2. Proximal-gradient splitting and exact treatment of simple quadratic penalties; the adaptive diagonal recipe in Phase 3 Fix 2 is specified separately.
18. Van der Vaart (1998). [Asymptotic Statistics, Chapter 7: Local Asymptotic Normality][lan]. Local likelihood expansions underlying the centered information-summary approximation.

[awr]: https://arxiv.org/abs/1910.00177
[inference]: https://arxiv.org/abs/1805.00909
[mpo]: https://arxiv.org/abs/1806.06920
[distributional]: https://proceedings.mlr.press/v70/bellemare17a.html
[ewc]: https://arxiv.org/abs/1612.00796
[progress]: https://proceedings.mlr.press/v80/schwarz18a.html
[distillation]: https://arxiv.org/abs/1503.02531
[lora]: https://arxiv.org/abs/2106.09685
[qlora]: https://arxiv.org/abs/2305.14314
[r2d2]: https://willdabney.com/publication/r2d2/
[shaping]: https://people.eecs.berkeley.edu/~russell/papers/icml99-shaping.pdf
[time]: https://gymnasium.farama.org/tutorials/gymnasium_basics/handling_time_limits/
[qwen]: https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct
[peft]: https://huggingface.co/docs/peft/en/package_reference/lora
[autograd]: https://docs.pytorch.org/docs/stable/notes/autograd.html
[bullet]: https://github.com/bulletphysics/bullet3
[proximal]: https://web.stanford.edu/~boyd/papers/pdf/prox_algs.pdf
[lan]: https://www.cambridge.org/core/books/abs/asymptotic-statistics/local-asymptotic-normality/558B4798D5D70D9B1C3ABC15FAFE3BA7
[openai-models]: https://developers.openai.com/api/docs/models
[openai-selection]: https://learn.chatgpt.com/docs/model-selection

<a id="plan19-phase3-fix5"></a>

## Phase 3 Fix 5: Head-Only AWAC And Replay (Draft, 2026-11-22)

**Status:** the user authorized Sol to implement and execute Fix 5 on
2026-11-22, including the accepted conditional likelihood and signed-square
reward decisions below. The completed
Fix 4 and its artifacts retain their identity. This revision consolidates the
earlier theoretical draft and adds the requested EWC ranks; it does not revise
any completed result. The user has now settled two design choices: use the
frozen-reference conditional likelihood for each local fit, consistently for
training, EWC and STM KL; use signed-square rewards with divide-by-ten encoding
in every learner condition. Sections 5 and 8 are the operational contract.
The stronger efficiency results in sections 1--3 remain motivation, not a
prerequisite proof or an instruction to implement a different likelihood.
Leave `mathematical_overview.ipynb` unchanged.

**Execution opening (2026-11-22):** implementation is in
`numerical_experiment/picar_head_awac`. CPU acceptance precedes actual frozen
Qwen initialization and a short end-to-end resource pilot. Run from the project
root with `~/.venv/bin/python -m numerical_experiment.picar_head_awac`;
`--resume` restores partial work and `--clear-stop` acknowledges an intentional
earlier stop. An explicit `--model-path` can reuse an available download; the
default remains the project's pinned model download. The initial active
compute ledger is capped at 13 hours, including profiling and calibration.
The pilot must replace the forecast before the longer trajectories.

The small critics initially use width-12 tanh hidden maps of the concatenated
64-dimensional frozen state and seven action coordinates, with dense LTM
and rank-one STM on each map. The actor starts from the existing distilled
action map; its frozen representation is reused, not re-distilled. Initial
critic fitting uses encoded observed returns and a whole-episode validation
split. The first declared numerical variant bounds log advantage weights
to $[-5,5]$, consistently in data NLL, Fisher and predictive KL, and records
bound-hit rates. These are numerical implementation settings for calibration,
not new acquired observations or established efficiency results.

**Motivation:** Fix 4 preserved some easy-A behavior but did not establish
blocked-path B acquisition or robotics sample savings. Its fixed observed-return
labels cannot incorporate improving continuation estimates during replay.
Freezing the initialized representation and training only small heads could
make substantially more replay practical. Combine head-only AWAC, refreshed
Bellman targets, useful repeated replay, and development calibration on a
modestly changing A task before returning to blocked B.

Archive representation is also worth revisiting. Plan 18's matched
development comparison favored rank-64-plus-diagonal EWC over diagonal EWC
under STM FD: mean novel risk was 2.2227 versus 2.3275, with better old-data
retention, but approximately 3.83 times the online learning time. This
motivates testing much smaller ranks here; it does not establish a universal
representation benefit or an interaction specifically caused by FD.
See [Plan 18, Phase 9E](../../mnist_experiment/plan18.md).

### 1. One Local Statistical Model

The objective is efficient use of observations acquired near each current
population parameter, not a globally efficient fit to an entire changing
history. At local time $t$, let $p_\theta(y\mid x)$ be one normalized conditional
model, with current true parameter $\theta_t^\star$. Here $x$ contains the
declared conditioning information and $y$ the modeled response. Write

$$
\ell_n(\theta)=\sum_{i=1}^n\log p_\theta(y_i\mid x_i),\qquad
s_\theta=\nabla_\theta\log p_\theta,\qquad
\mathcal I(\theta)=\mathbb E_\theta[s_\theta s_\theta^T].
$$

The data loss is $-\ell_n$, so its gradient has the project's convention
$g=-s$. The expectation includes the local input sampling law. Conditional
Fisher contributions and their LTM/STM blocks belong to this same model.

Under a correctly specified regular local model, identifiable coordinates,
adequate information, and the usual score CLT and Hessian convergence,

$$
\sqrt n(\widehat\theta_{\rm ML}-\theta_t^\star)
\ \Rightarrow\ \mathcal N(0,\mathcal I(\theta_t^\star)^{-1}).
$$

Conditionally independent observations suffice. Sequential observations can
also qualify when the correctly conditioned scores are martingale differences
and the corresponding conditional CLT and information limit hold. Require
local distribution drift to contribute $o_p(\sqrt n)$ to the accumulated score
and $o_p(n)$ to its curvature over the local fitting window. These are explicit
local assumptions, not consequences of visually smooth parameter motion.
[Local asymptotic normality][lan]

This is the statistical target inherited from the mathematical overview.
Stale replay, finite solving, and a compressed archive introduce approximation
error. Reusing observations improves the solve without increasing $n$.
Inverse-information statements use identifiable coordinates; redundant
LTM/STM adapter coordinates use the same Fisher's pullback.

### 2. Bellman Recursion Within That Model

Bellman recursion can specify the predictive mean of a likelihood. It need
not introduce another unknown parameter. In a local fixed-policy example,
let $q$ be the vector of state-action values, $P$ the known policy transition
matrix, and $0\le\gamma<1$. Termination may make $P$ substochastic. Set

$$
B=I-\gamma P,\qquad
r_{ij}\mid j\sim\mathcal N((Bq)_j,\sigma^2).
$$

This is a single normalized Gaussian model whose mean reward is
$q-\gamma Pq$. Equivalently, a two-slot numerical expression
$\ell(r;q,c)$ is evaluated at $c=q$: $\ell(r;q,q)$. The same value parameter
appears on both sides of the Bellman equation.

With $n_j>0$ independent observations at each pair, reward means $\bar r_j$, and
$D_n=\operatorname{diag}(n_j/\sigma^2)$,

$$
\boxed{
\widehat q_{\rm ML}=B^{-1}\bar r,\qquad
\mathcal I_n=B^TD_nB,\qquad
\operatorname{Cov}(\widehat q_{\rm ML})=\mathcal I_n^{-1}.
}
$$

Repeated frozen-reference fits give

$$
q^{(j+1)}=\bar r+\gamma Pq^{(j)}
\ \longrightarrow\ \widehat q_{\rm ML}.
$$

Thus a Bellman iteration can recover a classically efficient estimate from
the **same acquired data**. For one state this reduces to
$\widehat q=\bar r/(1-\gamma)$ and
$\operatorname{Var}(\widehat q)=\sigma^2/[n(1-\gamma)^2]$.
The repeated fitting steps are computation, not additional evidence.

This is an exact constructive example derived here. Known $P$, Gaussian
rewards, and unrestricted values make the result transparent; they are not
claims about the robot. The general framework needs a normalized local model
and a solver that approximates its local fit, not a literal tabular world model.

### 3. When An RL Solver Inherits Local Efficiency

The algorithm need not take the likelihood's ordinary gradient steps. Let
$U_n(\theta)=0$ be its estimating equation. A sufficient local compatibility
condition is

$$
U_n(\theta)=M_n(\theta)\nabla\ell_n(\theta)+o_p(\sqrt n),
$$

uniformly in the relevant local neighborhood, where $M_n$ and its inverse
are bounded in probability. If a consistent approximate solution satisfies
$U_n(\widetilde\theta)=o_p(\sqrt n)$, Taylor expansion of the likelihood score
under section 1's assumptions gives

$$
\widetilde\theta-\widehat\theta_{\rm ML}=o_p(n^{-1/2}).
$$

It therefore inherits the local MLE limit. In section 2,
$U_n(q)=D_n(\bar r-Bq)$ and
$\nabla\ell_n(q)=B^TU_n(q)$, so compatibility is exact.

This supplies the bridge: **a single statistical model, a Bellman-based
numerical solve, and a criterion for preserving its statistical efficiency.**
Equal-valued anchors alone do not establish that criterion. For an expression
$\ell(x;\theta,\theta)$ the score is its total derivative; detaching the second
argument is a solver choice, not a definition of its Fisher.

AWAC is the agreed practical starting point: bootstrapped critic fitting and
advantage-weighted policy regression. Its weighted actor projection and a
restricted critic's TD fixed point do not automatically satisfy this
compatibility condition for one joint likelihood. Establishing that stronger
result is deferred. For this experiment the user accepts the frozen-reference
conditional family in section 5 and empirical assessment of its sequence of
local fits. This is a settled implementation choice, not a claim that the
conditional family's Fisher equals the self-consistent model's Fisher.
[AWAC][awac19]

### 4. The Existing Memory Theory Applies Locally

For the same predictive family and a nearby accepted reference $c$,

$$
D_{\rm KL}(p_c\|p_{c+u})
=\tfrac12u^T\mathcal I(c)u+o(\|u\|^2).
$$

With the trainable implementation coordinates split into LTM and STM, the
local continual-learning objective has the familiar form

$$
-\ell_{\rm buffered}(\theta)
+\frac{\omega}{2}(\theta_L-a)^TF_{\rm archive}(\theta_L-a)
+\lambda_{\rm FD}\sum_{i\in\mathcal B}a_i\,\mathcal K_{S,i}(\theta)
+R_{\rm ridge}(\theta).
$$

Here $a_i$ is the declared age weight and $\mathcal K_{S,i}$ the finite-difference
predictive-KL sensitivity to an STM perturbation. All predictive KLs and the
archive Fisher must come from the same declared likelihood. Archive center
$a$ summarizes retired information; it is held fixed through the accepted
numerical solve.

Eviction alone admits an observation into the archive. Reducing STM
sensitivity before eviction makes an LTM-only approximation more faithful;
retaining useful LTM correlations can reduce a different source of archive
error. These are exactly the two terms separated by the archive-fidelity
bound in Appendix C of the mathematical overview.

The efficient-MLE limit applies when the fit and retained information
approximate that local likelihood to the required order. A finite-rank
archive, stale data or persistent regularization can instead introduce bias.
Measure acquisition, retention and compute to assess the practical balance;
an inverse approximate Fisher is not by itself a measured efficiency result.
In Fix 5 apply this geometry to the explicitly conditioned family below,
holding its reference fixed throughout each fit and each KL comparison.

### 5. Accepted Frozen-Reference Likelihood Contract

**Decision:** implement the following conditional working likelihood, not the
fully differentiated self-consistent Bellman likelihood. The reference is
conditioning information for each local fit. This resolves the prior
likelihood-to-solver ambiguity; Sol should implement and test this contract
without reopening the deferred MLE-efficiency proof.

An acquired transition is $(h,z,\widetilde r,h',\gamma,d)$ with causal history $h$,
actual sampled action coordinates $z$, encoded observed reward $\widetilde r$,
next history $h'$, physical-time discount $\gamma$, and task-terminal flag $d$.
Put $\beta=\gamma(1-d)$. An infrastructure pause is not a terminal.
The Gaussian action policy is $\varphi_\psi(z\mid h)=
\mathcal N(\mu_\psi(h),\Gamma)$; use $\varphi$ to distinguish it from the
archive adaptation weight $\pi$. All $Q$, $V$, advantages and critic targets
below use the encoded reward units defined in section 8.

At an accepted reference $c$, use small action-conditioned critics and a
declared conservative target $Q_c^{\min}=\min(Q_{1,c},Q_{2,c})$:

$$
V_c(h)=\mathbb E_{Z\sim\varphi_{\psi_c}}Q_c^{\min}(h,Z),\quad
y_c=\widetilde r+\beta V_c(h'),\quad
w_c=\exp((Q_c^{\min}(h,z)-V_c(h))/\tau).
$$

Refresh both $y_c$ and $w_c$ when the numerical reference advances. During each
inner fit hold the reference, weights, action-integration draws, selected
batch, age weights, FD probes and archive fixed. One-step TD already supplies
Bellman recursion; in TD($\lambda$) terminology it is TD(0). A target-network
lag is an explicit solver setting, with measured value lag and policy motion.
Record the actual actor and critic snapshot identities if their reference
versions differ. Refresh only between accepted local fits; never refresh from
inside an optimizer closure or a finite-difference endpoint evaluation.

For one recorded transition define $D=(h,h',\beta,w_c,V_c)$, with its realized
$w_c>0$ fixed, and $Q_\theta^{\rm av}=(Q_{1,\theta}+Q_{2,\theta})/2$. Use

$$
\boxed{
p_{\theta;c}(Z,R\mid D)=
\mathcal N(Z;\mu_\psi(h),\Gamma/w_c)\,
\mathcal N(R;Q_\theta^{\rm av}(h,Z)-\beta V_c(h'),\sigma_Q^2).
}
$$

The observed $R$ is $\widetilde r$. Integrating over $R$ and then $Z$ gives
one. For MC-Replay use the same conditional family with $R=\widetilde G$,
the complete encoded observed return, and continuation offset zero; its
advantage weights still refresh from its frozen current critics. The two
target definitions remain distinct experimental conditions.

At fixed $D$, the data NLL is exactly

$$
-\log p_{\theta;c}(z,\widetilde r\mid D)=
\tfrac{w_c}{2}\|z-\mu_\psi(h)\|_{\Gamma^{-1}}^2
+\frac{(y_c-Q_\theta^{\rm av}(h,z))^2}{2\sigma_Q^2}+K(D),
$$

where $K(D)$ includes both Gaussian normalizers. Keep these constants in
reported NLL. Add $(Q_1-Q_2)^2/(8\sigma_Q^2)$ as a separate disagreement
regularizer to recover the **mean** of the two Gaussian critic losses.
Do not count it as data NLL, a second reward, or Fisher information.
This implements the specified AWAC-style weighted actor and twin-critic
regression. [AWAC][awac19]

Fix positive $\Gamma,\sigma_Q^2,\tau$ after development. Any bounded-weight
variant or weight normalization must be explicit, development-selected and
used identically in the loss, Fisher and KL. Do not silently clip overflowing
weights, recalculate them inside a fit, or replace them with batch averages.

**One model, one derivative convention:** compute
$s=\nabla_\theta\log p_{\theta;c}=-g$ at fixed $D$, fixed numerical response
and action, and fixed $\Gamma,\sigma_Q^2$. No gradients flow through $c$,
$w_c$, continuation targets or their action-integration draws, even when
the reference and candidate have equal numerical values. For model-label
integration, use the realized $w_c$ from the recorded transition: do not
recompute it as a function of a newly sampled $Z$.

With $J_\mu=\partial\mu_\psi(h)/\partial\theta$ and
$J_Q(h,Z)=\partial Q_\theta^{\rm av}(h,Z)/\partial\theta$, the model Fisher is

$$
F_D(\theta)=
J_\mu^T w_c\Gamma^{-1}J_\mu+
\sigma_Q^{-2}\mathbb E_{Z\sim\mathcal N(\mu_\psi(h),\Gamma/w_c)}
 [J_Q(h,Z)^TJ_Q(h,Z)].
$$

The cross term vanishes because the Gaussian reward residual has conditional
mean zero given $Z$. Use the LTM block of this Fisher for archive admission;
average per-transition contributions with the declared evidence weights.
The working actor covariance is $\Gamma/w_c$, whereas the executed exploration
policy uses $\Gamma$. These distributions must not be silently interchanged
in Fisher or KL integration. Numerical integration draws are not observations.

For two candidates $u,v$ with the **same frozen $D$**, use the joint KL

$$
\begin{aligned}
\mathcal K_D(u,v)
&=\tfrac12\|\mu_u(h)-\mu_v(h)\|_{w_c\Gamma^{-1}}^2\\
&\quad+\frac{1}{2\sigma_Q^2}
\mathbb E_{Z\sim\mathcal N(\mu_u(h),\Gamma/w_c)}
 [(Q_u^{\rm av}(h,Z)-Q_v^{\rm av}(h,Z))^2].
\end{aligned}
$$

Use this KL for the STM finite-difference penalty. The common continuation
offset cancels. Integrate over the **source** working actor; evaluating only
at the recorded action is not the same joint KL. Common seeded base draws
may approximate the integral. When differentiating the FD objective, retain
dependence on its candidate endpoints, including the source distribution
through a reparameterized draw; detaching the reference does not detach the
trainable actor or critics. Validate the small-perturbation KL curvature
against this same score Fisher.

At eviction evaluate the conditional Fisher at the accepted learner using
the declared retirement reference, then admit it once. The archive retains
that locally conditioned approximation; later teacher refreshes do not
recompute retired inputs. Hold the archive and its anchor fixed inside each
fit. Initialization uses the same likelihood and equal-weight initial data.

This is an explicit normalized **working** likelihood, not an assertion that
the real behavior data are sampled from it. Data-dependent weights, replay
dependence and estimated references leave the stronger local-MLE equivalence
unproved. Assess applied sample efficiency with paired replicas; do not turn
the inverse working Fisher into an empirical sampling-covariance claim.
The theoretical extension may be revisited after useful results, without
blocking this now-specified experiment.

### 6. Fast Low-Rank-Plus-Diagonal EWC

Use $F_{\rm archive}=LL^T+\Lambda$ with $L\in\mathbb R^{p_L\times r}$,
$\Lambda=\operatorname{diag}(\lambda)$, $\lambda\ge0$, and development
candidates $r\in\{0,3,5,10\}$. This $r$ is **EWC rank**; STM LoRA rank remains
one. Rank zero is the diagonal control. Ranks approximate the same LTM block
of the same likelihood Fisher.

**Preferred estimator: incremental thin SVD with a residual diagonal.**
Reuse per-observation model-score or analytic Fisher factors already needed
for archive admission. For example, a fixed-covariance Gaussian model supplies a factor
$J^T\Sigma^{-1/2}$; only its LTM rows enter the LTM archive. For a joint model,
use its full derived factorization, not an assumed sum of unrelated Fishers.
Score-draw weights include their numerical integration normalization.
Neither draw count nor factor column count represents additional observations.

Suppose $GG^T$ is the new evictee Fisher estimate, and $\alpha,\beta\ge0$
are the existing archive/fresh mixing coefficients. They are fixed by the
declared evidence clock, not by the number of optimizer steps. Maintain the
full represented diagonal $d=\operatorname{diag}(F_{\rm archive})$ and form

$$
A=[\,\sqrt\alpha L,\ \sqrt\beta G\,],\qquad
d^+=\alpha d+\beta\,\operatorname{diag}(GG^T).
$$

For a thin SVD $A=U\Sigma V^T$, take

$$
\boxed{
L^+=U_r\Sigma_r=AV_r,\qquad
\lambda^+=d^+-\operatorname{diag}(L^+(L^+)^T).
}
$$

Because truncation discards a PSD factor contribution,
$\lambda^+\ge\alpha\lambda\ge0$ in exact arithmetic. Thus the update preserves
the full diagonal and trace while retaining up to $r$ correlated directions.
For $r=0$ it is exactly the diagonal update. Initialization averages all
initial observations equally; no initial $\pi$ half-life is introduced.
Incremental SVD supplies the numerical precedent; this residual-diagonal
archive construction and its audit are our specified approximation.
[Brand, thin SVD updates][thin-svd19]

If $G$ has $m$ columns, only a $p_L\times(r+m)$ factor is decomposed. Start
with bounded chunks of fresh columns and benchmark thin SVD against a
symmetrized FP64 Gram decomposition of $A^TA$. In the latter,
$L^+=AV_r$ avoids dividing by tiny singular values. Thin QR followed by SVD
of its small triangular factor is the stability fallback when the Gram
method loses weak directions. Nominal direct costs are
$O(p_L(r+m)^2+(r+m)^3)$ rather than a dense $p_L$-dimensional eigenproblem.
All methods must use identical factor weights and truncation decisions for
the equivalence audit. Profile CPU/GPU transfer-inclusive timings.

This is a streaming approximation, not the exact top eigenspace of the full
historical Fisher: directions already absorbed into $\Lambda$ are not
recovered by later small SVDs. Do not call it equivalent to Plan 18's dense
recompression. Record chunk order/size; truncation can depend on them.
Use development snapshots to audit this loss. If it is material, first try
a modestly wider internal sketch with the same applied ranks and account
for its cost. Frequent Directions is a bounded-memory fallback with covariance
error guarantees; call it "Frequent Directions" in full to avoid confusing it
with the STM FD penalty. The legacy Lanczos operator path remains a fallback
if the actual head dimension/factor width makes it competitive, not the
default. [Frequent Directions][frequent-directions19]

The existing `src/representations.py` already implements factor-plus-diagonal
quadratics, products and Woodbury solves. Use it rather than reconstructing a
dense matrix each fitting step:

$$
u^TF_{\rm archive}u=\|L^Tu\|^2+\sum_j\lambda_j u_j^2.
$$

Penalty and gradient evaluation cost $O(p_Lr+p_L)$. For a damped/proximal
solve, factor the small Woodbury system once per unchanged archive and damping
coefficient; apply it repeatedly during the inner solve. Setup costs
$O(p_Lr^2+r^3)$ and subsequent applications $O(p_Lr+r^2)$.
This requires a strictly positive diagonal after damping. Recompute when
its inputs change and preserve the accepted-center EWC utilization tested in
Fix 2. Re-centering and natural-parameter updates must use the represented
operator, not diagonal-only formulas silently left in place.

**Health and cost diagnostics, kept compact in the notebook:**

| Diagnostic | Meaning and inexpensive calculation |
|---|---|
| Eigenvalues of $LL^T$ | Nonzero eigenvalues of $L^TL$, at most ten; these are not the full archive's eigenvalues |
| Correlated trace fraction | $\|L\|_F^2/\sum_j d_j$; undefined for a zero-trace archive |
| Retained spectrum and rank | Sorted eigenvalue trajectories, realized rank, leading share and spectral gaps |
| Compression loss | Fresh-factor tail trace and largest discarded squared singular value; a local truncation diagnostic, not global Fisher error |
| Diagonal/PSD integrity | Diagonal and trace error, minimum residual, and negative residual mass **before** roundoff correction |
| Predictive fidelity | Sampled operator/solve error against the uncompressed update at audit snapshots, including the realized LTM update direction; this measures current compression error, not all accumulated history loss |
| Resource cost | Score/Jacobian generation, compression, solve setup/application, whole fitting time, end-to-end time and archive bytes |

Use a small spectrum plot and a summary table rather than another wall of
diagnostics. Check subspace stability with projectors/principal angles when
spectral gaps support it; eigenvector sign flips are not failures. Diagnose
the archive along actual displacements as well as its trace. A material
negative residual is an error, not permission for silent PSD clipping.
Detailed numerical audit records stay in artifacts.

### 7. Development-Only Calibration And Evidence Accounting

Development may learn from the entire new A curriculum, including new data,
on dedicated development replicas. Separate held-out development episodes
guide resource/rank choices and initial-A retention matching. They do not
enter replay or EWC. Freeze settings before fresh assessment; keep development
outcomes separate from confirmation outcomes.

Each transition has a permanent ID and is acquired once. Report acquisition,
reward readiness, replay draws, numerical integration and optimizer exposures
separately. Only eviction admits its information to EWC, exactly once.
Changing a Bellman reference updates the use of existing information; it
neither collects a new observation nor refreshes retired raw data. LFUs remain
outside this repair. The numerical model and accepted archive center remain
fixed throughout each inner solve.

### 8. Experimental Scope And Conditions To Preserve

**Question:** with one initialized frozen representation and a small trainable
head subspace, can refreshed Bellman learning and useful repeated replay improve
A-task learning per acquired observation, and does the STM FD penalty add value
at comparable initial-A retention and measured compute?

Use three named learner conditions; do not call these environments A and B:

| Learner | Critic fitting target | Actor/representation/replay resources | STM FD |
|---|---|---|---|
| MC-Replay | Complete observed discounted return | Matched head-only design and calibrated resource recipe | Off |
| TD-Replay | Refreshed one-step AWAC Bellman target | Same | Off |
| TD-FD | Same as TD-Replay | Same | Positive, development-calibrated |

The main FD comparison is TD-FD versus TD-Replay. TD-Replay versus MC-Replay
is the matched bootstrap control. An MC-plus-FD fourth arm is not needed for
this bounded pilot and is not automatically authorized. The MC control is a
new matched-head control, not a rerun of the historical categorical AWR code:
it shares the action-conditioned critic architecture and critic-derived actor
weight rule, changing the critic's target source. Report its behavior-policy
return interpretation rather than claiming it evaluates the current policy
exactly. Any proposal to change the actor rule as well must be separately named.

For this first target-source comparison, use common full-episode reward-ready
admission for all three learners so the MC arm is not silently given fewer
optimization opportunities. Raw acquisitions retain their original timestamps.
Targets may refresh and replay repeatedly between acquisitions; label readiness
never creates new acquisitions. This intentionally forgoes TD's potential
earlier-update advantage. A reward-ready, immediate-TD deployment variant can
be considered later, not mixed into this contrast without being labelled.

Keep Gaussian exploration and the seven-logit-to-four-control mapping, the
frozen six-example Qwen evaluator, physical-time discounts, and maintained
simulator/robot interfaces. Use the signed-square reward recipe below for
**all three learners**, replacing the earlier linear default. This is a shared
task definition, not another reward-treatment arm. No new reward-prompt contest,
LFU, adaptive $\pi$, physical robot motion, or B-only evaluation/learning
campaign is included. Begin with fixed $\pi=.025$; do not
search it merely to rescue a negative result. EWC rank is selected from
$\{0,3,5,10\}$ during development; observations enter it only at retirement.
The main fresh FD contrast uses the **same selected EWC rank** for TD-FD and
TD-Replay, and the MC control shares it. A different rank per method would
compare tuned packages rather than isolate FD, so do not silently do that.

**Trainable capacity:** output/action and critic heads only, with the same LTM
and head-only rank-one STM layout in all arms. Freeze transformer weights and
adapters, the input projector, and all LSTM weights/adapters. Keep a parameter
inventory for the final architecture; do not reuse the historical 11,216-head
count after replacing the old 161-bin return head. The two small Q heads need
state-action interactions. Do not thaw earlier layers as an undocumented rescue.

Cache final frozen history representations, keyed by exact raw/context/control
history, remaining task time where applicable, preprocessing, encoder weights,
and normalization identity. Replay trimming must change the cache key. Raw
transitions remain available while eligible; do not retain frozen summaries
of retired context as an uncharged extension of replay. Keep raw immutable
artifacts for audit separate from scientifically eligible replay.

#### Shared Signed-Square Reward And Encoding

Use the existing Fix 3 signed-square arithmetic, with Qwen's returned score
$q_i\in[0,10]$ and one-time terminal bonus $b_i\in\{0,10,-5,-1\}$:

$$
F(x)=x|x|,\qquad
r_i^{\rm raw}=\Delta t_i[0.01F(q_i)-0.04]+F(b_i),\qquad
\widetilde r_i=r_i^{\rm raw}/10,\qquad
\gamma_i=.99^{\Delta t_i/.5}.
$$

Transform the dimensionless Qwen score and terminal bonus separately, before
time integration. The $0.04$-per-second time cost stays unchanged in raw units.
Do not square an already integrated reward or the combined score-plus-bonus.
Contact is success, not an unsafe collision; apply its terminal bonus once.
Keep the 20-second task horizon. External halts are not timeouts.

| Terminal event | Raw signed-square bonus | Encoded bonus |
|---|---:|---:|
| Target contact | +100 | +10 |
| Unsafe obstacle collision | -25 | -2.5 |
| Task timeout | -1 | -0.1 |
| Nonterminal interval | 0 | 0 |

The fixed divisor ten is numerical encoding, not another tuned parameter.
Store raw and encoded stage rewards and observed discounted returns.
MC-Replay fits the encoded observed return $\widetilde G$; TD learners use
$\widetilde r+\gamma(1-d)V_c(h')$. All critics, advantages, continuation
estimates and losses use encoded units. The frozen Qwen prompt and its six
reference answers stay in their original 0--10 score units.

Calibrate the encoded advantage temperature $\widetilde\tau$ and critic
standard deviation $\widetilde\sigma_Q$ on development, along with the
planned FD/ridge retention calibration. If comparing raw versus encoded
calculations, $Q^{\rm raw}=10\widetilde Q$,
$\tau^{\rm raw}=10\widetilde\tau$, and
$(\sigma_Q^{\rm raw})^2=100\widetilde\sigma_Q^2$; transform offsets and
references consistently. Equivalent unit conversions preserve advantage
weights and predictive KL. Reward-density NLL satisfies
$\mathrm{NLL}_{\rm raw}=\mathrm{NLL}_{\rm encoded}+\log 10$
per scalar response; label the units.
Do not reuse historical linear-scale hyperparameters as calibrated settings.

The new heads are continuous Gaussian critics. Reuse the underlying reward
arithmetic, not the old 161-bin categorical head, its binning requirement, or
its Fisher. Never clip learned TD targets to the old categorical support.
Rebuild reward-compatible head initialization and the initial Fisher before
online comparison, using the same encoded recipe for all three learners.

This recipe emphasizes substantial scores relative to modest ones; it is not
a proved cure for loitering. At maximum visibility, both visual reward and
success increase tenfold relative to the old linear recipe. The maximum raw
visual contribution is 20 over the episode versus a contact bonus of 100.
Preserve success, collision, timeout, raw Qwen score and return diagnostics;
the earlier Fix 3 comparison remains a result with no demonstrated advantage.

### 9. A-Only Curriculum And Initialization

Keep A texture and steering throughout. Start with the initial broad A barrier
distribution, hold briefly, then continuously narrow it to a **moderate**
difficulty that still permits some clear paths, and hold again. Use the existing
smooth easing and episode-boundary placement rules; no abrupt reset to a harder
distribution and no continuation to the reliably blocked B law.

A provisional resource-pilot schedule is 128 acquisition intervals of initial
A, 768 intervals of smooth change, and 128 intervals of moderate-A hold,
total 1,024. Initial barrier sigma 1 m and a provisional moderate endpoint
0.5 m are development proposals, not selected scientific settings. Inspect
layout and navigation diagnostics before freezing them; never tune difficulty
using fresh confirmation results. Stationary initialization is additional.
All learners persist through the ramp without resetting weights or memory.

Reuse compatible frozen representation/distillation assets and saved raw
stationary-A initialization observations to avoid another Qwen collection job.
Recompute signed-square encoded labels from saved raw scores, durations and
terminal events. Refit compatible new heads, ground the critic using these
observed returns, and validate any TD warm-up before rebuilding a shared
initial Fisher. Use all
initialization observations equally, without $\pi$ decay. Construct each rank
candidate from the same ordered initial Fisher factors, with identical full
diagonals and trace at that common state. Keep evidence weights, ridge and
likelihood scales fixed for the representation audit. Check held-out
initial capability, head-loss/optimization convergence and Fisher stability;
do not declare a converged initialization merely because it ran for a chosen
number of epochs. Preserve all historical assets; the new likelihood and head
layout and reward recipe require a newly versioned initialization/Fisher,
not an in-place edit or a transplant of a linear/categorical Fisher.

The frozen representation may retain useful spatial information or may be a
bottleneck. Diagnose this without automatically unfreezing it. Any request for
more demonstrations or a different representation is a separately recorded
design/budget change, not an autonomous expansion of this A-only pilot.

### 10. Broader Development Survey And Bounded Fresh Assessment

Sol should survey useful configurations rather than repeat the old two-episode,
three-penalty scale check. Include EWC rank $r\in\{0,3,5,10\}$ alongside replay
resources, with speed and applied quality both affecting selection. Use the
following staged design, not a Cartesian product of every setting:

1. **Cached-data screen:** numerical grounding, target refresh, batch timing,
   head fitting stability, target/advantage ranges, and expected reuse. A
   proposed starting capacity set is $C\in\{32,128,256\}$, replay batch sizes
   $b\in\{8,32,64\}$ with $b\le C$, and one, two, or four resampling rounds
   per acquisition. Early in a run, draw at most the available eligible count
   without replacement; report actual counts. These are proposals for the
   resource pilot, not a demand to evaluate every combination online. Compare
   all four EWC ranks on the same cached Fisher factor stream and realized
   update vectors, including penalty/solve time, compression error, and spectrum.
   A common factor stream is an audit fixture, not a claim that separate
   online policies will acquire identical data.
2. **Shortlist online A pilots:** compare a small diverse set of promising
   resource recipes on dedicated development streams, including stronger reuse
   than the historical capacity-eight/single-draw baseline. Carry rank zero and
   at least one numerically healthy positive rank into these pilots; a spectrum
   alone cannot establish applied value. Compare a shortlisted positive rank
   against zero in a small paired development comparison under both TD-FD and
   TD-Replay, holding the replay recipe fixed. This checks whether the rank
   effect accompanies FD without expanding all learners across every rank.
   Survey actor/critic fitting rates, target update rate, advantage temperature,
   exploration and
   likelihood scale as needed, with an explicit finite candidate ledger.
   Evaluate real observed return/success and initial-A retention, not only
   small training or TD errors. Short paths are resource/viability screens,
   not evidence of the full ramp's sample efficiency.
3. **Full development curriculum and retention:** run shortlisted recipes
   through the full moderate-A ramp on separate development seeds. Choose
   common replay/architecture resources and a common EWC rank using the measured
   quality/compute frontier, then calibrate method-specific FD/ridge retention
   trade-offs on held-out development panels. Fix acquisition and replay-work
   budgets for matched contrasts and report actual wall time; equal settings do
   not imply equal compute. If rank effects differ by FD condition, retain that
   development observation rather than silently selecting separate fresh ranks.
   If the methods cannot be matched, preserve the frontier and label the failure;
   do not call
   a nonsignificant retention gap equivalence. Do not reuse development data
   in the fresh outcome sample.
4. **Freeze and assess:** a provisional small assessment uses two fresh paired
   stream replicas, all three learners, 1,024 new intervals each. Share the
   initialized checkpoint and exogenous layout/exploration seed streams, not
   an impossible assertion that different policies see identical trajectories.
   Preserve each trajectory. Start with a shared initial evaluation, then
   midpoint and final fixed initial-A/moderate-A panels; provisional per-panel
   counts are eight episodes at midpoint and sixteen at final. These counts
   must be priced and frozen after profiling. This is a small assessment,
   not a promised significance result; additional replicas need approval.
   Confirmation tests the selected common-rank recipe. The rank survey itself
   remains development evidence unless a separate fresh rank contrast is agreed.

Keep the age function tied to the declared acquisition clock, with its horizon
explicitly recorded. Plot first-fit and replay age weights plus visits before
eviction. If the larger buffer still produces almost universal initial age
saturation, revise the documented candidate capacity/horizon before freezing
confirmation; do not silently change to a different time unit mid-run. Maintain
adequate trajectory length for multiple turnovers of the selected buffer.

Keep fitting targets, weights, selected replay batch, FD probes, and archive
fixed across each inner solve. Multiple resampling/refresh rounds can use the
same acquired data, accepting a new numerical reference between solves. Retain
the verified curvature-aware EWC utilization and monitor solve residuals;
neither a three-step convention nor larger batches prove sufficient solving.
Account for every round as compute/exposure, never as new data or EWC admission.

### 11. Reporting, Recovery, And Acceptance

Append a concise chronological Fix 5 section to
`numerical_experiment/picar/plan19_results.ipynb` when implementation begins;
preserve historical sections and outputs. Its introduction must explain the
observed-return limitation, cheaper frozen-head learning, stronger replay,
A-only scope, the small EWC rank survey, the shared signed-square recipe and
the explicitly frozen conditional likelihood. Distinguish this operational
choice from the deferred stronger MLE-efficiency claim.
Put clear execution progress near the top: completed versus planned units,
active stage, acquisitions,
accepted fits, charged hours, and measured remaining-work range. The notebook
only reads artifacts and never performs training or silent repair.

The main visual story should remain small:

- Success and **observed** discounted-return trajectories on fixed initial-A
  and moderate-A held-outs, with contributing episode/replica counts.
  Label raw versus encoded reward units and preserve raw Qwen scores.
- Training data loss and a common frozen-reference diagnostic, with the target
  and conditioning written down. Separately show refreshed TD residuals and
  critic calibration against realized evaluation returns. Different teacher
  versions, target definitions, weight scales, or fitted variances do not
  automatically produce comparable absolute NLLs.
- A compact retention/acquisition/compute table and replay-health panel:
  visits before eviction, fraction never replayed, age-weight saturation,
  target lag, effective batch size, FD influence, and fitting time. Add the
  compact EWC spectrum/trace/cost panel specified in section 6; show selected
  EWC rank separately from the unchanged STM LoRA rank.
- Preselected top-down/video examples spanning learning progress, including
  failures. Save and plot evaluation rewards and sufficient prediction outputs;
  do not repeat the earlier omission of held-out losses or rewards.

Calculate acquired-sample equivalence/$S$ only if there is a supported common
capability crossing with retention qualification. Do not extrapolate flat
success curves or equate lower self-generated TD loss with samples saved.
Bootstrap whole paired replicas for applicable exploratory uncertainty; two
replicas and common initialization do not establish broad efficacy.

Create a separate configuration/versioned campaign, provisionally
`cache/numerical_experiment/picar/phase3/head-awac-fix5-v1`, and a tiny CPU smoke
configuration. Keep runtime dependencies self-contained and model downloads
pinned in this checkout's ignored cache by default; an explicit model path is
only an optional reuse/offline override. Code belongs in this repository.

Checkpoint current and target heads, optimizer/proximal state, reference/target
refresh counters, raw transition IDs, replay and pending-label queues, cached
feature identities, ages, actual target-action integration draws or RNG states,
actor weights, FD probes, EWC factor/diagonal, compression chunk state and
retirement ledger, simulator state, reward scorer cache, metrics and charged
time. `--resume` must restore the same
sub-transaction, including before/after refresh or eviction, without adding
observations, changing teacher order, or reusing a stale hidden state. Reuse
completed units by validated manifest; no repeated full notebook/video replay
on every restart. Interruptible validation and final immutable completion
seals remain mandatory. Do not require `tmux` for correctness; optionally use
it if the user requests detached execution.

Before online calibration, test the declared conditional likelihood's
normalization and Gaussian constants, score sign, per-sample Fisher versus
joint KL curvature, and frozen reference/weight behavior in fitting, model
integration and FD endpoints. Check differentiation through the trainable
source distribution in the joint KL, and exclude twin-disagreement curvature
from the data Fisher. Also test signed-square event/time arithmetic,
raw/encoded reward and advantage consistency, reward-variance rescaling,
the exact Bellman-MLE example, terminal handling,
age/reuse clocks, frozen-module invariance, cache identity, paired seeds,
EWC utilization, and interruption/resumption equivalence. For each archive
rank test PSD/diagonal/trace invariants, rank-zero equivalence, rank-deficient
and repeated-eigenvalue cases, and products/solves against small dense
references. Compare operators, not arbitrary eigenvector signs. Verify the
archived diagonal is not double-counted when adding $LL^T$, and that
compression changes neither acquisition counts nor information weights.
Section 5 settles the operational model: do not substitute derivatives of the
self-consistent likelihood or require its deferred efficiency proof to proceed.
Sol may repair implementation defects after execution authorization and record
material changes.

### 12. Provisional Work Breakdown And Compute Forecast

These are new planning estimates, not a reuse of Fix 4's measured runtime or
28-hour allowance. The earlier millisecond head-fitting forecasts are
unbenchmarked; the new critic, Fisher, FD and target refresh must be timed.
Qwen reward scoring and evaluation may dominate even if fitting becomes cheap.
The rank survey is staged within the proposed scope, not four copies of every
online run. The 5--13-hour range below remains provisional: the new low-rank
costs and paired development checks must be priced in 5B, and the forecast
revised if they do not fit.

| Sub-step | Deliverable | Provisional additional time |
|---|---|---|
| 5A: Sol implementation after execution authorization | Frozen-conditional head learner, signed-square encoding, tests, caching, recovery, compact report | 2--4 h engineering; not a GPU-run forecast |
| 5B: Initialization and resource pilot | Shared initialization, all four EWC ranks, measured primitive and end-to-end costs | 0.25--1.5 active compute h |
| 5C: Cached-data candidate survey | Stable replay/rank shortlist with spectrum and compression audits | 0.25--1 active compute h |
| 5D: Online development and retention calibration | A-only learning, paired rank check, retention-qualified recipes | 2--5 active compute h |
| 5E: Bounded fresh assessment | Two fresh paired streams, three learners, fixed settings and panels | 2--5 active compute h |
| 5F: Integrity and closeout | Audit/seals, final notebook, handoff and qualified conclusion | 0.1--0.5 active compute h |

The provisional sum is about **5--13 additional active compute hours**, plus
implementation time, for this bounded scope. It is not execution authorization
or a hard guarantee. Sub-step 5B must replace this with a measured forecast
that separately prices scoring, fitting, initialization, replay/FD/Fisher,
evaluation, checkpointing, and reporting before committing to long online runs.
Removing B is a scope reduction, not a promised factor-of-two speedup.

Do not require a positive development result or statistically significant
sample saving to call the *approved scope* complete. Preserve failures, report
whether more replay and Bellman updates actually improved applied learning,
and state what remains unresolved. Do not automatically launch Phase 4, B,
physical learning, a fourth learner arm, or a larger confirmation campaign.

### 13. Execution Review: Corrected Preflight (2026-11-22)

Implementation and the short resource pilot are complete, not the full Fix 5
experiment. The first pilot remains immutable under `head-awac-fix5-v1`.
The corrected `head-awac-fix5-v2` campaign reuses verified compatible sealed
initialization assets and is currently `profile_complete`. Its cumulative
charge, including the first pilot, is **0.375 active compute hours**.

Initialization reused **515 histories from 101 training episodes** and **65
histories from 12 validation episodes**, with no new demonstrations. The
critic's lowest recorded validation MSE occurred at epoch 6; those weights
were restored, rather than the epoch-60 stopping weights. The initial Fisher
uses all 515 training histories with equal weight and no adaptation decay.
The rank-10 representation has trace 21.6766, correlated trace fraction
0.8948, and no material negative diagonal residual. These diagnostics do not
establish an optimal initialization or navigation capability.

The first live pilot acquired **132 training intervals across 10 episodes**
and **147 evaluation intervals**. Three-step cached fits were roughly 20 ms
without FD and 60 ms with FD on the first CUDA-head implementation. Those
first timings confounded rank and FD, so v2 replaces them with repeated
rank-by-FD cached measurements, including retirement, and uses CPU heads with
CUDA frozen-feature extraction and Qwen scoring. In the live pilot, fitting
took 4.86 seconds and scoring 425.78 seconds; the complete pilot unit took
921.73 seconds. Scoring, simulation and evaluation dominate, not head fitting.

Runtime accounting now divides the complete pilot cost by **all 279 scored
training/evaluation intervals**, giving about **3.304 seconds per interval**.
The priced remaining scope is four short resource paths, five full
development/calibration paths, and six fresh assessment paths with shared
initial behavioral panels. This yields a central estimate of approximately
**13 additional active hours**, with a wide pilot-derived range of
**8.5--17.6 hours**. The proposed **16-hour cumulative cap** is pending the
user's response; the existing 13-hour cap is not silently increased. No long
online stage has started while that allocation is unsettled.

Before v2 was frozen, implementation checks repaired episode-boundary resume
scheduling, actual-versus-nominal acquisition reporting, resumed-unit charge
accounting, and the numerical dependency fingerprint. Common initial-policy
behavioral evaluations have explicit shared provenance; incompatible initial
NLLs are omitted, not pooled. The short development survey covers different
replay capacities/reuse, advantage temperatures, critic variances, exploration
scales and fitting rates before the staged rank/FD and retention calibration.
No new observations are counted for replay, model integration or profiling.

The standalone `numerical_experiment.picar_head_resume` launcher restores
recorded paths and tracks later approved compute contributions separately
from the immutable scientific settings. Reporting exposes both nominal
checkpoints and actual acquisition ranges when episodes finish naturally.
The notebook contains initialization, feature-health and EWC diagnostics now;
it does not present the resource pilot as evidence of FD or TD efficacy.

**Allocation decision (2026-11-22):** the user approved **up to 16 cumulative
active compute hours for the full scope**, including prior pilot charges.
Resume the verified v2 campaign with `--max-hours 16`. This resolves the
pending choice above without changing scientific settings or adding arms.

**User-requested pause (2026-11-22):** the campaign stopped through its normal
checkpoint/STOP path after 2.071 cumulative active hours. All four short
resource recipes are sealed. The first full development path (TD replay,
diagonal EWC, seed 199301) is saved at 562 acquired intervals, 1,972 accepted
fits and 5,916 inner steps. No fresh assessment has started. Current episode
state, labeling cursor, replay, retirement ledger, learner and RNG states are
preserved; recovery checks and all 88 scientific source hashes pass. Resume
only upon request with `numerical_experiment.picar_head_resume --resume
--clear-stop --max-hours 16`. Full details are in `PLAN19_HANDOFF.md`.

### 14. Measured Full-Path Forecast (2026-11-22)

After the requested resumption, the first full rank-zero TD-replay development
path completed at 1,034 actual incoming intervals across 98 training episodes.
Its **1.48218 active hours** include both invocations; pause time is excluded.
Eight nonshared evaluation episodes contributed a further 98 scored intervals.
Fitting took 38.79 seconds and reward scoring 1,649.13 seconds. Other elapsed
time includes collection, frozen-feature extraction/re-encoding, storage and
reporting; those components were not separately timed and cannot be assigned
to one cause. The short pilot did not exercise the filled replay buffer for
most of a long trajectory and underestimated this cost.

At about 2.9 cumulative charged hours, applying that full-path cost to the ten
remaining paths projects approximately **17.7 total hours**, before the larger
fresh-assessment evaluation panels and additional FD work. The revised
practical forecast is **18--20 cumulative active hours**, not 14--16. The
assistant has requested approval for a 20-hour cap; **the current authorization
remains 16 hours pending the reply**. Continue under that existing cap rather
than blocking work or silently increasing it. If retained, checkpoint any
unfinished scope honestly. Preserve the earlier immutable pilot forecasts and
scientific settings; this is a measured forecast correction, not a new arm.

### 15. Orchestration-Only Restart Repair (2026-11-23)

The interrupted worker left a committed fourth-development checkpoint near
936 incoming intervals. Restart admission incorrectly priced the entire long
campaign again, including completed paths. This is bookkeeping, not evidence
that more observations or different scientific settings are required.

Continue in the separately versioned `head-awac-fix5-v3` directory, retaining
v2 and its sealed units unchanged. The continuation validates the old identity
and every numerical source hash except the explicitly revised orchestration
files. It verifies each source unit before importing its exact checkpoint,
records lineage, and preserves learner/target/anchor, optimizer and RNG states,
simulator state, replay and retirement ledger. Completed evidence is imported
with its original measured durations; it is not rerun. Prior cumulative time
is inherited once, including the crash-recovery accounting reserve. Paused
wall time is excluded. Unit tests require identical next-fit results after
the import and rejection of changed numerical sources or settings.

The historical pilot forecast remains visible. Restart admission permits
partial progress rather than pricing already-completed work again; the hard
**16-hour cumulative active cap**, including closeout reserve, remains in
force. The proposed 20-hour extension is still unapproved. No likelihood,
reward, curriculum, calibration criterion, sample budget, or learner changes
are part of this correction. The theory overview remains untouched.

First continuation, from the checkout root:

```bash
~/.venv/bin/python -u -m numerical_experiment.picar_head_resume \
  --continue-from cache/numerical_experiment/picar/phase3/head-awac-fix5-v2 \
  --resume --clear-stop --max-hours 16
```

Later v3 resumes restore that lineage from the recorded configuration and do
not require `--continue-from`. Keep both campaign directories for recovery.

**User-requested pause (2026-11-23):** v3 stopped cleanly after **13.3793
cumulative active hours**, with 24 of 28 units sealed. Development and
calibration are complete; selected common EWC rank is zero, and the original
FD coefficient/ridge passed the development retention tolerance. Fresh
MC-replay and TD-replay trajectories for seed 199101 are complete. Its FD
trajectory is saved at 796 incoming intervals, 2,896 accepted fits and 8,688
inner steps, with the current completed episode awaiting remaining labeling.
Integrity checks pass and the GPU is free. Resume only upon request; details
and the command are in `PLAN19_HANDOFF.md`. Finishing all remaining paths
still needs roughly 5--6 active hours, more than the 2.62 hours left under the
approved 16-hour cap. The pending 20-hour extension is not assumed approved.

### 16. Allocation-Limited Checkpoint (2026-11-23)

Following the requested resumption, the runner reached the **16-hour
cumulative active allocation** and stopped normally at **15.9503 hours**,
preserving its three-minute closeout reserve. This is budget exhaustion, not
a failed numerical run or completed Fix 5 scope. All 26 sealed units remain
immutable; four of six fresh trajectories are complete. The notebook was
refreshed with provisional/incomplete status.

Seed 199101 is complete for MC replay, TD replay and TD+FD; all have 4/8
initial-A successes and 1/8 moderate-A successes. The second MC-replay path is
also complete, with the same counts. Those descriptive observations do not
demonstrate a success-rate advantage or equivalence. Final paired reporting
remains gated on completion of the approved scope.

Seed 199102 TD replay is preserved at 316 incoming intervals, 1,080 accepted
fits and 3,240 inner steps, with a completed episode awaiting remaining
labeling. Integrity checks pass, all 89 numerical source hashes match, and
the GPU is free. Finishing this path and the remaining FD path needs roughly
**three more active hours**, around 19 cumulative hours at measured costs.
Further execution therefore requires an explicit allocation increase; the
earlier 20-hour proposal remains pending. Keep both v2 and v3 artifacts and
follow `PLAN19_HANDOFF.md` for recovery. No scientific settings or scope were
changed to fit the time limit.

### 17. Remaining-Scope Resumption (2026-11-24)

The user requested resumption with a whole work day available. This
continuation uses the announced **20-hour cumulative active cap** to finish
the existing two remaining fresh paths, not to expand the design. Inactive
pause time is excluded and all previous active charges remain counted.
The earlier allocation-limited checkpoint is preserved as history.

Before launch, all 89 scientific source hashes and the theory notebook
matched; checkpoint checks verified finite learner/target/moments, accepted
anchor equality, nonnegative archive residuals, unique retirements and
consistent fit/inner-step counters. PyTorch CUDA execution succeeded on the
RTX 4070. Seed 199102 TD replay resumed its saved 316-interval state and
completed episode awaiting labels. It is followed by seed 199102 TD+FD.
Scientific settings, development selection, paired seeds and scope are
unchanged. Expected remaining active time at restart was about three hours.

Use `numerical_experiment.picar_head_resume --resume --clear-stop
--max-hours 20` for this continuation. The log is
`head-awac-fix5-v3-resume2.log` beside the v3 run directory. Notebook refreshes
continue automatically; read `PLAN19_HANDOFF.md` and current progress before
any further restart so a duplicate worker is not launched. No subsequent
phase or physical robot motion is authorized.

### 18. Remaining-Scope Completion (2026-11-24)

Fix 5 is complete: all **28 units and six fresh trajectories** are sealed.
The runner exited normally at **19.024 cumulative active hours**, about
**3.07 additional active hours** after the allocation-limited checkpoint,
under the announced 20-hour cap. No subsequent phase was started.

A reporting-only interruption occurred after the fifth fresh path sealed:
completed scalar summaries occupied 65.90 MiB, exceeding the old 64 MiB
aggregate read limit. Raising that finite bound to 96 MiB accommodates the
approximately 73 MiB full planned scope; a regression test verifies that the
aggregate bound still rejects oversized inputs. The fifth result remained
sealed, and the final path resumed without changing numerical code, settings,
selection or scope. Preserve both `resume2.log` and `resume3.log` beside v3.

Final observed outcomes, pooled descriptively over two paired replicas:

| Method | Initial-A Successes | Moderate-A Successes | Mean Moderate-A Raw Return |
| --- | ---: | ---: | ---: |
| MC replay | 8/16 (50%) | 2/16 (12.5%) | -8.556 |
| TD replay | 8/16 (50%) | 3/16 (18.75%) | -2.068 |
| TD + FD | 8/16 (50%) | 2/16 (12.5%) | -8.545 |

These counts reuse the same eight evaluation layouts per replica, not sixteen
independent layouts. The mean paired FD-minus-TD moderate-A return gap is
-6.477, and its success gap is -6.25 percentage points. This pilot does not
demonstrate an FD success advantage or sample savings; two paired replicas
do not establish significance, equivalence or general harm. Initial-A success
is retained. The measured mean paired FD/TD whole-trajectory active-time
ratio is 1.0185, not a sample-efficiency estimate.

The canonical notebook is refreshed with final paired tables, the post-fit
EWC measurement, HTML video index, and a new immutable six-path action
extraction at `head-awac-fix5-v3-action-diagnostics-complete-v2` beside v3.
The earlier four-path extraction remains unchanged. This complete-cohort
extraction recovers **147 full late-window command histories out of 510
training episodes**; the missing early history is not inferred. Notably,
FD/199102 made 16 qualifying steering bouts in its 27 recovered episodes,
whereas FD/199101 made zero in 25. The earlier sparse-turning observation
therefore does not generalize to every replica, and more turning alone did
not establish successful detours. The full difficulty-ramp trend remains
unavailable. Fourteen saved video links resolve.

All **202 focused tests** pass. Closeout verifies the parent and 28 child
completion seals, all 58 final-file checksums, the newly finished learner
states, all 89 numerical source hashes and the unchanged theory notebook.
No experiment GPU process remains. Use the explicit complete-cohort action
directory when refreshing this notebook; see `PLAN19_HANDOFF.md`.

### 19. EWC Rank Evidence Review (2026-11-25)

The user requested a fuller account of the representation comparison before
choosing the next navigation experiment. This is an artifact-only review;
the completed selection and all numerical runs remain immutable. The notebook
now exposes development rank outcomes and cached rank timings before the fresh
assessment. Previously, fresh-result filtering hid these learning curves,
while the archive panel mainly exposed initialization/geometry spectra.

Ranks 0, 3, 5 and 10 received cached fit/retirement checks. Only 0 and 10
received full 1,024-interval development paths under both TD replay and TD+FD,
all on seed 199301, with two final held-out episodes per environment:

| Method | EWC Rank | Initial-A Raw Return | Moderate-A Raw Return | Active h |
| --- | ---: | ---: | ---: | ---: |
| TD replay | 0 | 81.0137 | -20.0567 | 1.4822 |
| TD replay | 10 | 80.9491 | -19.5284 | 1.4437 |
| TD + FD | 0 | 81.2105 | -18.9035 | 1.4677 |
| TD + FD | 10 | 80.5112 | -19.3826 | 1.4786 |

Every row had 2/2 initial-A and 0/2 moderate-A successes. Rank selection
maximized the sum of the four mean returns per rank: 123.2639 for zero,
122.5493 for ten. The difference is only .1787 raw-return units when expressed
as a mean over the four panels. This small development screen is not strong
evidence for diagonal superiority. Retention refinement followed selection at
rank zero only; there is no fresh positive-rank assessment or rank-specific
FD/ridge calibration frontier.

The cached C256/b64/four-round screen measured median three-step fits of
10.20/10.58/10.63/10.67 ms without FD and 30.86/31.17/31.15/31.28 ms with
FD=1 at ranks 0/3/5/10. The likelihood settings and FD coefficient differ from
the final selected recipe; these timings establish inexpensive feasibility,
not a universal overhead or sample-efficiency result.

A CPU-only inspection of checksum-verified saved factors adds a structural
lead. The final rank-10 TD/FD archives retain 63.75%/66.99% of total trace in
their correlated factors. Splitting their 2,209 LTM rows using the saved head
inventory (455 actor rows, 1,754 critic rows) reveals seven actor directions
and three critic directions above numerical noise. Actor rows account for
81.56%/85.02% of retained correlated energy; correlated factors cover only
24.54%/23.40% of the critics' full diagonal trace, versus about 99.8%/99.7%
of the actor trace. The remaining trace is still in the residual diagonal,
not discarded information magnitude. These are block-factor diagnostics,
not eigenvalues of the full Fisher or proof of a navigation bottleneck.
Sources are the sealed `trajectory-7a3ec9eaacde` and
`trajectory-691a161b3aab` CURRENT checkpoints. The inspection used
`picar_head_action_report.source_files` for manifest/size verification,
checked the state SHA256, loaded weights-only on CPU, and diagonalized only
the two 10-by-10 block Gram matrices.

This suggests testing whether a wider correlated representation preserves
useful critic geometry. A sensible next design would retain rank zero as a
control, screen a modest wider rank and rank 64 for cost/geometry, then compare
one positive rank against zero with FD on and off and development-only
retention calibration. That is a proposal, not authorization to execute.
Plan 18 provides positive motivation, but its dense recompression and rank-64
archive were not reproduced by this rank-10 streaming truncation. The current
results neither establish that larger rank rescues FD nor close that question.

<a id="plan19-phase3-fix5a"></a>

## Phase 3 Fix 5A: Correlated EWC And STM FD (2026-11-25)

**Status and ownership:** design agreed; this amendment is planning only.
The user explicitly requested that Astra author the sub-phase without starting
implementation or experiments. **All subsequent implementation, acceptance,
profiling, calibration, execution and closeout belong to Sol**, after the user
instructs it to proceed. No process is launched by this amendment. Preserve
the completed Fix 5 study and leave `mathematical_overview.ipynb` unchanged.

### 1. Motivation And Research Question

Our objective remains statistically efficient continual learning with limited
data and compute. Plan 19 is intended to carry useful controlled-experiment
findings toward robotics. Plan 18's four-replica development comparison favored
rank-64-plus-diagonal EWC with STM FD over diagonal EWC for both acquisition and
retention. Different tasks do not, by themselves, explain away that evidence.
See [Plan 18, Phase 9E](../../mnist_experiment/plan18.md#phase-9e-adaptive-pi-with-the-original-non-diagonal-f1).

Fix 5 screened ranks 0, 3, 5 and 10, but its full rank comparison had only one
development replica and two evaluation episodes per environment. Every rank/
method combination tied on success counts; rank zero won a very small
aggregate-return comparison. Only rank zero then received retention refinement
and fresh assessment. That establishes neither diagonal superiority nor the
absence of a correlated-EWC benefit under FD.

The saved rank-ten factors also suggest a mechanism worth investigating:
seven retained directions serve the actor and three serve the critics. At the
development endpoints, correlated factors cover about 99.7--99.8% of actor
trace but only 23.4--24.5% of critic trace. Remaining trace is represented
diagonally, not lost outright. These measurements motivate a wider archive;
they do not establish that critic geometry is the navigation bottleneck.

**Question:** at comparable initial-A retention, does a wider correlated EWC
archive improve moderate-A learning per acquired observation, particularly
when combined with STM FD, at an acceptable measured compute cost?

This is a bounded extension of Fix 5. It adds two conditions and reuses the
completed diagonal controls, rather than repeating initialization, the MC
comparison or the broad replay survey. B remains a subsequent application
target, not part of this extension's data law or evaluation.

### 2. Conditions And Preserved Contract

Let $r_+$ denote the one positive EWC rank admitted after resource assessment.
Prefer **64**, with **32 as a resource/numerical fallback**, not a second full
online rank sweep. Existing rank-ten results remain visible development
context; they are not substituted for the new comparison.

| ID | Learner | EWC rank | STM LoRA rank | Assessment trajectories |
| --- | --- | ---: | ---: | --- |
| T0 | TD replay | 0 | 1 | Reuse Fix 5 seeds 199101 and 199102 |
| F0 | TD + FD | 0 | 1 | Reuse Fix 5 seeds 199101 and 199102 |
| T+ | TD replay | $r_+$ | 1 | Two new paths, same replica seeds |
| F+ | TD + FD | $r_+$ | 1 | Two new paths, same replica seeds |

All four conditions have trainable STM. FD labels the additional age-weighted
predictive KL penalty, not the presence of adapters. EWC rank counts retained
correlation directions, not trainable model parameters. Retain the 2,209 LTM
and 263 STM coordinates in the current actor/twin-critic heads. Transformer,
input projector and LSTM weights/adapters remain frozen.

Inherit the exact Fix 5 likelihood, reward, simulator, action mapping, clocks
and update equations. In particular:

- Train with the same conditional Gaussian actor/critic model. Detach and
  hold Bellman targets, advantage weights and other reference quantities fixed
  throughout each local fit; use that same family for EWC and STM KL.
- Use the same frozen six-example Qwen evaluator, signed-square rewards and
  divide-by-ten encoding, physical-time discount and Gaussian exploration.
- Keep capacity 256, replay batch 64 plus the current eligible transition,
  four resampling rounds, three inner optimizer steps, learning rate .001,
  advantage temperature 1, action/critic variances 16/16, exploration SD 2,
  target update rate .05, and adaptation weight $\pi=.025$.
- Begin at ridge ratio .1 in both new conditions and FD coefficient
  12.142951965332031 in F+, with finite-difference step .01 and four numerical
  integration draws. The sole optional retention correction is specified below.
- Preserve episode-end reward-ready admission, acquisition-based age weights,
  eviction-only EWC admission, unique retirement IDs and the accepted-anchor
  update. Keep the archive and anchor fixed within an inner solve. No LFU,
  adaptive pi, new reward recipe or additional trainable layer is introduced.

Each new trajectory starts from the **shared initialized model**, not from a
trained diagonal or rank-ten endpoint. Use a 1,024-new-interval nominal horizon
and the identical A-only smooth barrier curriculum: initial hold through
12.5%, continuous deformation through 87.5%, then moderate-A hold. Preserve
natural episode completion and report actual acquisitions beyond a nominal
checkpoint. There is no change to texture, steering, total training horizon
or B difficulty to favor an outcome.

### 3. What Rank Changes Mathematically

Maintain the same likelihood Fisher and its LTM block, represented as

$$
F_t^{(r)}=L_tL_t^T+\operatorname{diag}(\lambda_t),\qquad
\lambda_t=d_t-\operatorname{diag}(L_tL_t^T),\quad \lambda_t\ge0.
$$

Here $d_t$ is the full represented diagonal, not the residual diagonal. Rank
zero gives $\operatorname{diag}(d_t)$. For a common factor/evidence stream,
rank changes preserve diagonal and trace; the operator difference from rank
zero need not be PSD. Correlations can penalize harmful coordinated movement
while allowing compensating changes that a diagonal penalty opposes. This
is the proposed connection to FD-driven redistribution of predictive reliance
between STM and LTM, not a guaranteed information-transfer result.

Use the existing streaming thin-SVD update and Woodbury solve from Fix 5.
This does **not** reproduce Plan 18's dense recompression exactly, even at
rank 64. Keep that approximation explicit. Do not silently add block quotas,
change Fisher weights or rescale the critic's likelihood to make more critic
directions appear in the factor.

### 4. Reuse, Initialization And Numerical Implementation

The sealed source is
`cache/numerical_experiment/picar/phase3/head-awac-fix5-v3`.
Create a separate extension, provisionally
`cache/numerical_experiment/picar/phase3/head-awac-rank-fix5a-v1`, with its own
configuration, source identities, completion markers and incremental ledger.
Do not reopen the completed Fix 5 orchestration as an unfinished campaign.
Its current continuation mechanism requires an unfinished parent and is not
an API for adding conditions to a sealed study.

Sol should implement a small extension runner, provisionally
`numerical_experiment.picar_head_rank`, using the existing numerical modules.
Prefer a separate scheduler/report over edits to the frozen scientific source
set. Record exact upstream manifests, completion seals, checkpoint/summary
hashes, model/tokenizer revisions and component seeds in a reuse manifest.
Reference compatible large assets read-only; avoid duplicating model downloads
or frames. Normal fresh-clone model download and explicit path overrides must
continue to work without sibling-project dependencies.

Reuse the saved frozen encoder/LSTM, fitted initial heads, initialization
features and labels, and the immutable T0/F0 trajectories. The initial Fisher
for a wider rank must be rebuilt from the **515 original initialization
training records**, all equally weighted at the same accepted initial model.
Do not fit the heads again or use validation/assessment observations in this
Fisher. Match the selected likelihood scales, detached reference design,
integration draws and their recorded random-state convention. Padding or
recompressing the existing rank-ten factor cannot recover its discarded
correlations and is not a valid wider initialization.

Important implementation checks:

1. Generate one compatible initial factor stream and feed ranks 0, 10, 32
   and 64 the same evidence/order for the cached audit. Keep full diagonals
   equal within documented floating-point tolerances. Verify reconstructed
   rank-zero initialization against the sealed source, including prediction,
   diagonal, target/optimizer state and RNG conventions. Numerical probes
   must not consume production trajectory random streams.
2. Preserve the old `new_learner` state contract exactly: matching model,
   target, moment, accepted anchor and component RNGs. Rebuilding a Fisher
   does not mean inheriting the initializer's spent RNG state or optimizer
   counters when the original online learner did not inherit them.
3. Exercise finite differences, archive quadratics and gradients, implicit
   solves and recentering at the new ranks. Check residual nonnegativity
   before roundoff correction, symmetry/PSD, exact diagonal/trace, finite
   proposals, zero-rank equivalence, and rank-deficient factor cases.
4. Thin-factor operations may grow to rank 64; do not form a dense
   parameter-square Fisher in every update. Benchmark transfer-inclusive CPU
   fitting, factor generation, compression and solve costs with the actual
   selected replay batch and FD coefficient. Use FP64 or thin QR/SVD as an
   explicitly tested numerical repair if needed, preserving the intended
   operator. Numerical equivalence tests precede any such substitution.
5. Audit compression on a bounded cached factor stream with an uncompressed
   operator reference. Measure operator/solve errors and penalty error along
   actual cached update directions, plus actor/critic correlated trace and
   factor spectrum. A large trace fraction alone is not sufficient fidelity.
6. Extend report schema validation explicitly for at most 64 factor
   eigenvalues. Fix 5's JSON reader currently allows ten; do not disable
   artifact validation or reinterpret a source schema to bypass that limit.

On the common initialized policy, deterministic behavior is rank-independent.
Reuse compatible saved initial evaluation episodes as shared measurements,
not independently acquired results for each condition. Additional evaluations
must leave learned weights, targets, moments, replay/archive state and training
RNG streams unchanged. Runtime/platform drift that prevents compatible control
reuse must be documented before claiming a paired rank contrast; do not
silently repair old results or charge unplanned control retraining to this scope.

### 5. Staged Execution For Sol

#### 5A.0: Extension And Acceptance

Implement the versioned runner, read-only reuse, larger-rank diagnostics,
incremental notebook section and interruption recovery. Add focused unit tests
and a tiny CPU integration fixture. Test an interrupted/resumed extension
against an uninterrupted fixture, including identical source artifact hashes,
evidence counts, RNG continuation and learner/archive states. A completed
`--resume` verifies/skips work; it never reruns training.

Implementation and smoke execution begin only after the user's later Sol
instruction. Astra's deliverable for the present request is this document.

#### 5A.1: Wider Archive And Resource Assessment

Rebuild/audit the wider initial archives and benchmark ranks 32/64, with ranks
0/10 as cached reference points. Use repeated timings after warmup, recording
the number of repeats and both isolated component and whole-fit times.
Update the full remaining-work forecast from these measurements and Fix 5's
observed 1.63--1.69 hours per assessment trajectory. Its recorded head fits
occupied only about 40--120 seconds per trajectory, but do not assume that
rank-64 compression will therefore be negligible.

Admit rank 64 if numerically healthy and the expected remaining scope fits
the incremental ceiling. Use rank 32 only for a recorded resource or numerical
reason. Do not rank these candidates by the already-inspected assessment
outcomes or by a tiny observed-return difference. Apply the same admitted
rank to T+ and F+. If neither is viable, publish the measured blocker and a
bounded closeout; do not call a resource failure evidence against correlated
EWC, or quietly fall back to the completed rank-zero answer.

#### 5A.2: Development And Retention Calibration

Run T+ and F+ from common initialization on development seed **199301**, the
same seed as the completed rank-zero/rank-ten development comparisons. Keep
the existing two-episode initial/midpoint diagnostic panels; expand final
evaluation to **eight episodes per environment** using the existing development
layout namespace (`199701`, with environment and episode index). Avoid
comparing a two-layout initialization mean to an eight-layout final mean as
if they were the same panel; retention matching below compares final means
on identical layouts. A common-subset trajectory can use the first two layouts.

Load the sealed T0/F0 **development** endpoints into evaluation-only jobs and
add final development indices 2--7 per environment. Reuse verified indices
0--1, so there are 24 additional evaluation episodes across these two controls.
Write additions into new sealed evaluation units referencing the originals.
There is no extra fitting, retirement or admitted training observation. Do not
use the two assessment seeds or their layouts to choose coefficients.

Let $J^{\rm old}_{m,r}$ be final mean raw discounted return on this shared
eight-layout initial-A development panel. Use the expanded T0 development
endpoint as the common retention reference. Preserve Fix 5's descriptive
band of **five raw-return units**:

$$
\left|J^{\rm old}_{m,r}-J^{\rm old}_{T,0}\right|\le5.
$$

This is a development matching rule, not a confidence interval or a claim of
equivalence. Show all gaps and success counts, including F0 if its expanded
panel lies outside the band. Do not change old controls or widen the band
after seeing results. Also report the direct F+-versus-T+ retention gap; both
being near T0 does not guarantee they match one another closely.

Reserve **at most one extra full development trajectory** for a targeted
correction. Default to changing the ridge ratio alone so FD strength remains
common to F0/F+: double .1 to .2 for materially worse retention, or halve it
to .05 for materially better retention accompanied by an acquisition trade-off.
The direction is a calibration heuristic, not a monotonicity theorem. If both
new conditions miss the band, target the larger absolute retention gap; break
a tie in favor of F+. Record the decision before running the candidate. If
the mismatch instead reflects a diagnosed software/numerical error, repair
and version that error rather than pretending a coefficient change fixes it.

For the condition receiving a corrected candidate, prefer an in-band candidate
with higher moderate-A development return. If neither candidate is in-band,
prefer the smaller absolute retention gap and label calibration unsuccessful.
No correction is required solely to produce a favored winner. Preserve every
candidate and freeze the selected recipes, rank, layouts and evidence labels
in a sealed selection artifact before assessment. If matching remains poor,
the assessment can proceed within budget to describe the acquisition/retention
trade-off; it must not be called retention-matched sample savings.

The equal-coefficient development comparison isolates the rank intervention
within this algorithm. A ridge-adjusted comparison estimates a calibrated
policy effect. Keep that distinction explicit for the interaction below.

#### 5A.3: Four Additional Assessment Trajectories

Run T+/F+ on seeds **199101 and 199102**, sharing the original initialization,
component seed derivations and exogenous layout/exploration conventions with
T0/F0. Recommended execution order: T+, F+ for the first seed, then F+, T+
for the second. Seeds are paired; the visited states, episode counts and
acquisitions can differ because the policies act differently.

Match Fix 5's assessment protocol: nominal evaluations at 0, 512 and 1,024
acquired intervals; four initial, four midpoint and eight final episodes per
environment, with the original assessment layout namespace **199601**. Reuse
the shared initial policy panel, retain actual checkpoint acquisition counts,
and keep terminal episode handling identical. Do not count replay draws,
optimizer steps, Fisher draws or evaluation intervals as new training samples.

Use completed T0/F0 trajectories as immutable reused controls, not four new
replicas. The resulting comparison has two paired training replicas per cell,
one common initialized model, and reused evaluation layouts. It is an
**exploratory paired extension**, not independent confirmation of a hypothesis
chosen before Fix 5. Freeze extension settings using development only, and
do not tune during assessment. Inspecting progress is allowed; stopping for
significance, favorable rank effects or disappointing rewards is not the
execution policy. User interruption, resource limits and invalid numerics
remain legitimate reasons to pause or stop.

#### 5A.4: Analysis And Closeout

Let $Y_{m,r}(n)$ denote mean held-out raw discounted return on the fixed
moderate-A panel after nominal acquisition budget $n$; higher is better.
Report corresponding initial-A return and success as retention outcomes.
Within each paired training seed calculate:

$$
\Delta_{\rm rank}^{T}=Y_{T,r_+}-Y_{T,0},\qquad
\Delta_{\rm rank}^{F}=Y_{F,r_+}-Y_{F,0},
$$

$$
\Delta_{\rm FD}^{r}=Y_{F,r}-Y_{T,r},\qquad
\mathcal J=(Y_{F,r_+}-Y_{T,r_+})-(Y_{F,0}-Y_{T,0}).
$$

Positive $\mathcal J$ means the FD advantage is larger with correlated EWC
for this outcome and these policies. If retention calibration changed a
coefficient, it is an interaction between the calibrated policies, not an
isolated mechanistic interaction of rank and FD. Show both individual paired
effects and their mean; two seeds do not support a precise population ranking.
Do not treat evaluation episodes or repeated layouts as independent training
replicas. Preserve the negative/null outcomes as clearly as positive ones.

Sample efficiency is assessed through held-out performance versus genuinely
acquired intervals, with retention shown alongside it. The initial, midpoint
and final panels have different counts. For a trajectory comparison requiring
the same panel across checkpoints, use their common first four layouts; use
all eight for final endpoint comparisons, and label both denominators.
Do not present own-target TD/NLL reduction as a common navigation-risk metric.

Estimate samples saved only if a shared capability target has a supported,
reasonably monotone crossing within the observed range and the retention
qualification is met. If shown, keep interpolation inside that range, plot
the underlying checkpoint means, report unsupported crossings rather than
assigning an endpoint, and label the estimate preliminary. Three checkpoints
may be insufficient: reporting no identifiable sample-equivalence estimate is
acceptable. Return-versus-acquisition and final matched-budget differences
remain informative without inventing a samples-saved number.

### 6. Diagnostics And Human-Readable Notebook

Append **Phase 3 Fix 5A: Correlated EWC And STM FD** after Fix 5 in
`numerical_experiment/picar/plan19_results.ipynb`. Preserve all earlier cells
and conclusions. Put current phase, completed/planned new units, acquisitions,
charged incremental hours and remaining-time estimate near the notebook top.
Refresh at sealed units and approximately ten-minute intervals while active;
mark unsealed previews explicitly. The notebook only reads bounded scalar
artifacts and renders lightweight analyses; it never trains, rebuilds a
Fisher, evaluates new episodes or loads model checkpoints.

Keep the visible story short:

- A motivation paragraph and four-condition settings table, with clear
  **reused** versus **new** labels and separate EWC/STM ranks.
- A development table showing all original/corrected recipes, the expanded
  eight-layout retention gaps and acquisition returns, and the rank admission
  reason. Do not hide a failed match in an aggregate selection score.
- Initial-A and moderate-A return/success curves. Color distinguishes TD
  replay from TD+FD; line style distinguishes diagonal from correlated EWC.
  Keep development and assessment in different panels/sections.
- One paired-effect table with the two rank contrasts, FD contrasts and
  interaction, acquisition counts and actual fitting/whole-path compute.
- A compact archive panel for actor/critic correlated trace coverage, retained
  spectra and compression/solve diagnostics; explain that $LL^T$ spectra are
  not spectra of the full archive. Preserve detailed numerical data in JSON.
- Preselected initial/final videos with outcomes and a turning-versus-difficulty
  diagnostic. Record compact per-episode commanded-action/turn summaries for
  every new training episode before replay eviction. Keep this reporting-only
  so it cannot affect policy RNG or data selection. Old controls have only
  partial late-history recovery; restrict direct turning comparisons to their
  shared coverage and visibly mark the unavailable early control history.
- A short conclusion identifying whether rank helps, whether FD benefits
  differently, retention/calibration limits and evidence for proceeding toward
  B. Absence of sample-equivalence evidence is not replaced by training NLL.

Record per-fit/post-fit EWC and FD contributions using the verified Fix 5
definitions, not the necessarily zero first-step EWC scalar alone. Track
first-proposal EWC influence, age weights, visits before eviction, initial
Fisher averaging counts, actual rank, actor/critic trace allocation, component
timers and source/extension artifact bytes. Keep full action histories or their
compact sufficient diagnostic summaries independent of the finite replay FIFO.

### 7. Recovery, Authority And Budget

Provide an explicit `--resume` entry point and clean-stop mechanism. Use
transactional state commits with atomic pointers and immutable completion
seals. Resume collection, scoring, evaluation, replay rounds and Fisher
rebuilding without duplicate admissions, retirements or numerical draws.
Save enough state to recover from a process kill or node restart, not only a
cooperative stop. Keep source Fix 5 artifacts read-only, version corrections,
and verify source checksums again during closeout. Preserve software/schema,
environment, seed and source provenance for every extension unit.

Sol owns all implementation and subsequent decisions within the declared
scope once execution is requested. It may make documented operational fixes
and choose the rank-32 resource fallback without requiring a model switch or
routine user review. Record materially significant mathematical corrections
in the notebook and version their outputs. A change that invalidates reuse
of the original controls must be reported as such; do not silently call a
changed learner or data law the same paired experiment. No B study, new
replicas, extra rank factorial or expanded calibration grid is authorized by
this design.

**Forecast: 11--14 additional active wall-clock hours**, including Sol's
implementation allowance. **Ceiling: 16 additional hours**, with up to one
extra development trajectory as contingency. The completed Fix 5 cost is
sunk and reported separately, not charged again to this extension.

| Work | Additional active wall-clock forecast |
| --- | ---: |
| 5A.0: Extension implementation and acceptance | 0.75--1.5 h |
| 5A.1: Initial Fisher reconstruction and rank/resource checks | 0.25--0.5 h |
| 5A.2: Two positive-rank development trajectories | 3.0--3.6 h |
| 5A.2: Expanded evaluation of saved diagonal endpoints | 0.25--0.5 h |
| 5A.3: Four additional assessment trajectories | 6.6--7.6 h |
| 5A.4: Reporting, integrity audit and closeout | 0.25--0.5 h |
| Optional: One targeted development correction | 1.5--1.8 h |

The unrounded base sum is 11.1--14.2 hours. A correction is contingent on the
updated remaining-work forecast fitting the 16-hour ceiling; it is not a
requirement to overspend. Keep implementation/support time and campaign time
separately visible, count overlapping work once, and exclude user pauses or
unrelated idle time. Initial numerical/setup experiments and failed attempts
are still charged. Preserve a closeout reserve and refresh the forecast after
the first positive-rank development path. Do not reduce the agreed horizon,
drop an unfavorable condition, silently shrink assessment panels or expand
the cap to finish. If resources prevent the full scope, seal available results,
report the exact unfinished units, and leave a resumable checkpoint for a
subsequent allocation.

Reusing the four completed diagonal trajectories avoids roughly 6.6 hours of
assessment work, in addition to avoided demonstrations, model fitting and the
original broad calibration. The minimum useful final result is a transparent
rank/FD comparison at equal acquired-data budgets with retention and measured
costs, whether or not it supplies the hoped-for sample savings.

### 8. Execution Opening And Resource Pilot (2026-11-25)

The user instructed Sol to execute Fix 5A. The separate extension is implemented
in `numerical_experiment/picar_head_rank`, with read-only source receipts and
transactional `--resume`. Initial acceptance covers source corruption,
bootstrap equivalence, interruption recovery and rank-64 numerical operations.
The exact original likelihood, learner, archive and simulator modules remain
unchanged. Two parallel Sol agents handled numerical audits and reporting.

The first pilot rebuilt all four archives from the 515 original training
records in 7.83 CPU seconds. The full initial diagonal matches the source
bit for bit. Initial actor/critic correlated trace coverage is 96.99%/59.86%
at rank 10 and 99.9997%/97.65% at rank 64. Rank-64 numerical realized rank is
62 at the existing floating-point threshold; the applied factor width is 64.
All ranks passed finite/PSD/gradient/solve checks. The rank-64 cached solve
relative residual was about $4.20\times10^{-4}$, within the declared tolerance.

| EWC Rank | TD Fit, Three Steps (ms) | FD Fit, Three Steps (ms) | TD/FD Retirement (ms) |
| --- | ---: | ---: | ---: |
| 0 | 11.05 | 32.18 | 5.68 / 6.00 |
| 10 | 11.07 | 33.89 | 6.32 / 6.26 |
| 32 | 11.40 | 32.54 | 7.01 / 6.86 |
| 64 | 11.54 | 32.86 | 7.94 / 8.00 |

These are isolated warmup-plus-three-repeat cached timings at the actual
selected recipe, not whole-trajectory guarantees or evidence of applied lift.
Rank **64** is admitted. The remaining forecast is approximately **10--12.8
active hours**, and the incremental ceiling stays 16 hours. At pilot close,
0.379 hours were charged, including 0.375 hours of implementation/support
overlap; those times are counted once. The full learning assessment is pending.
The notebook progress scaffold is available while reporting acceptance and
the long-run integration finish.

### 9. User-Requested Pause (2026-11-25)

The user requested the node at 17:44 UTC. Fix 5A stopped cooperatively after
checkpointing the TD+FD rank-64 development path at 423 acquired intervals.
Six new units are sealed, including the completed TD-replay rank-64 development
path. Its eight-layout endpoints are initial A 3/8 successes, mean raw return
16.636658, and moderate A 0/8, -19.989765. The initial-A gap against expanded
T0 is -0.046585, inside the predeclared development band. These are development
results; the fresh positive-rank assessment has not started.

The final invocation reports 2.6976 incremental charged hours. The parent and
active trajectory checkpoints pass manifest/payload checks, all 95 frozen
numerical source hashes still match, and the notebook records the pause.
The worker and tmux session have exited and the GPU is released. The user pause
is excluded from active compute accounting. Resume with the versioned extension's
`--resume --clear-stop`; do not restart or modify sealed Fix 5 controls.

### 10. Saved Success Example (2026-11-25)

At the user's request, the video table now includes one explicitly
outcome-selected moderate-A endpoint success from the reused TD-replay
seed199101 trajectory. Its original scored camera observations were recovered
by pixel hashes and assembled offline into a separately sealed media artifact;
no policy, simulator, reward evaluator or optimizer was run. That final
moderate-A layout leaves the direct path open, and no top-down recording was
saved. The example illustrates an observed success, not representative barrier
navigation or an extra statistical observation. Preselected clips remain.
The main campaign continued after a brief checkpointed reporting reload;
scientific source hashes, settings and outcome statistics are unchanged.

### 11. Assessment Pause For Node Use (2026-11-25)

At the user's request, the worker stopped cooperatively at 13:11 PST after
checkpointing the first rank-64 assessment path (TD replay, seed199101) at
619 incoming intervals. Eight mandatory units are sealed, including both
development paths and the fixed selection; no retention correction was needed.
The final invocation reports 4.7862 incremental active hours. Parent/child
manifest and payload checks pass, all 95 scientific source hashes match, and
279 focused tests pass. The notebook records the pause and retains the saved
success example. The worker has exited and the GPU is released. Resume the
same trajectory later with `--resume --clear-stop`, excluding this user pause
from compute accounting. No final paired rank/FD conclusion is available yet.

### 12. Completed Assessment And Interpretation (2026-11-25)

**Fix 5A is complete.** All 12 required new units and the orchestration are
sealed. Rank 64 was admitted without a fallback; development retention matched
without a ridge correction. Both development paths and all four new assessment
paths ran to their agreed natural-episode endpoints. The original diagonal
controls, initialization and source data remain unchanged.

| Condition | Initial A successes | Moderate A successes | Moderate A mean raw return |
| --- | ---: | ---: | ---: |
| T0: TD replay, diagonal | 8/16 | 3/16 | -2.068264 |
| F0: TD + FD, diagonal | 8/16 | 2/16 | -8.545098 |
| T+: TD replay, rank 64 | 8/16 | 2/16 | -8.657295 |
| F+: TD + FD, rank 64 | 8/16 | 2/16 | -8.729854 |

Counts summarize two paired training seeds evaluated on the same eight
layouts, not 16 independent training replicas. Mean paired moderate-A return
effects are -6.589030 for T+-T0, -0.184756 for F+-F0, and -0.072559 for F+-T+.
The positive interaction is +6.404275 raw-return units (+6.25 success percentage
points). It comes from T+ losing one success relative to T0 on seed 199102;
F+ did not improve over F0. A positive interaction alone would therefore be
a misleading success claim. All four conditions retain 8/16 initial-A successes,
and the corresponding mean rank effects on initial-A return are -0.075438
for TD and +0.165416 for FD. These are descriptive results, not significance
or equivalence findings.

The wider archive was genuinely exercised: assessment-endpoint critic
correlated trace fractions range from 85.1% to 95.4%, versus the much smaller
rank-ten coverage that motivated this extension. Numerical checks passed,
but better correlation coverage did not produce FD acquisition or sample-
efficiency lift here. Three checkpoint means on the common four-layout
assessment panel do not identify a supported samples-saved/S estimate. Final
endpoint tables use all eight layouts; this denominator distinction is now
visible below the plots. All conditions retain trainable rank-one STM; this
study compares FD regularization and EWC geometry, not STM presence/absence.

Observed rank-64 whole-path time changes versus diagonal are +2.2% for TD and
+1.4% for FD, including collection, scoring and evaluation. These are policy-
trajectory measurements, not isolated archive-operation overheads. The
practical incumbent remains diagonal TD replay for this A-only pipeline.
The result does not negate Plan 18's evidence or establish what will work in B.
No further phase or physical experiment was started.

The campaign charged 10.7163 incremental active hours, including the original
implementation allowance; final checks/support bring the overall spend to
about 11.1 hours, below the 16-hour ceiling and excluding user pauses. The
extension occupies about 3.6 GB. Final acceptance is 282 passing focused tests;
all 95 numerical source hashes, the theory hash, 29 original-source receipts,
13 extension receipts and 42 recovery payload checksums pass. All 56 earlier
notebook cells are preserved. Audit and source snapshots are separately
versioned under the extension's `provenance/`; no completed artifact was
modified. The worker exited cleanly and released the GPU.

[awac19]: https://arxiv.org/abs/2006.09359
[gae19]: https://arxiv.org/abs/1506.02438
[thin-svd19]: https://www.merl.com/publications/docs/TR2006-059.pdf
[frequent-directions19]: https://arxiv.org/abs/1501.01711

<a id="plan19-phase3-fix6"></a>

## Phase 3 Fix 6: Tapered Geometric Coaching (Draft, 2026-11-26)

**Execution update (2026-11-26):** the user requested execution, including the
three-clips-per-outcome video amendment. Sol is implementing the approved
two-condition scope under the 28-hour active ceiling. The draft status below
records the original review state; implementation and readiness findings will
be appended without replacing earlier results.

**Status:** drafted for review. This subsection authorizes neither execution
nor physical robot motion. Astra owns this design; Sol implements, profiles,
executes and reports after the user requests execution. Preserve Fixes 1--5A,
their code identities, artifacts and conclusions. Leave
`mathematical_overview.ipynb` unchanged.

### 1. Motivation And Research Question

The objective remains statistically and computationally efficient continual
learning. Fix 5A explored EWC correlations but did not improve FD navigation.
The subsequent artifact review identified a more basic weakness: all 628
collected teacher-action examples in the selected initialization dataset had
`drive-forward` as their dominant action, with zero commanded steering. The
selected fitting subset contained 515 training histories. General advice to
approach the ball and avoid obstacles did not create turning demonstrations.
The student was therefore asked to discover navigation after learning an
almost constant action policy.

In the six new Fix 5A training paths, 433/536 episodes had no commanded turn
bout above five degrees while moving above 0.04 m/s. Fresh-assessment training
paths averaged only 0.61 degrees of absolute commanded steering during motion.
These are training-command diagnostics, including exploration, not measured
yaw or a count of independent trials. They motivate better teaching, not a
claim that Qwen alone explains the failure.

The user's successful physical-robot distillation included frequent verbal
corrections. This simulation largely omitted that intervention. Test whether
informed, intermittent coaching supplies useful demonstrations and directs
early exploration, leaving a more capable student after coaching is removed.
Instruction adherence receives both positive and negative feedback. Guidance
starts near 50% availability and fades with curriculum progression, providing
unassisted practice from the beginning and an entirely unassisted final leg.

**Question:** at matched acquired-experience budgets, does a package of coached
initialization and tapered online coaching improve final unassisted A-task
performance relative to the same FD+TD learner without coaching? Report its
additional compute and supervision. This is not another FD-versus-replay or
EWC-rank comparison, nor does it isolate text advice from adherence rewards.
It is a bounded development and exploratory assessment, not a powered claim
of robotics sample savings.

Language-correction learning has relevant precedents in
[Shi et al., 2024][coaching-yay19] and [Liu et al., 2023][coaching-olaf19].
Interactive supervision can also address states reached by the learner rather
than only those reached by its demonstrator [Ross et al., 2011][coaching-dagger19].
Our fixed templates, reward channel and one-time distillation are this plan's
construction; they are not an implementation of those papers or their guarantees.

### 2. Conditions, Pairing And Fixed Scope

| Condition | Stationary initial collection | Online A curriculum | Final evaluation |
| --- | --- | --- | --- |
| U: Uncoached FD+TD | Frozen Qwen, task and general navigation instructions; no corrective coaching or adherence reward | Student FD+TD; task reward only | No coaching; original task reward |
| G: Coached FD+TD | Same frozen Qwen, plus geometric text coaching in approximately half of available windows; adherence reward | Student FD+TD; tapered coaching and adherence reward | No coaching; original task reward |

Both use `td_fd`, **EWC rank 64 plus residual diagonal**, and the same head-only
rank-one STM architecture. Use the Fix 5A recipe: replay capacity 256,
batch 64 plus the current observation, four replay rounds, three inner steps,
learning rate .001, archive adaptation weight .025, ridge .1, target rate .05,
AWAC temperature 1, action/critic variances 16/16, exploration standard deviation
2, FD strength 12.142951965332031, FD step .01 and four integration draws.
Verify these against the sealed selection before implementation. A discrepancy
is a provenance issue to resolve, not permission to choose whichever value wins.

The online trainable inventory remains 2,209 LTM and 263 STM parameters in
the actor and twin-critic heads. Qwen, its adapters, the input projector and
the LSTM are frozen online. Refit the projector/LSTM/action-head LTM during
initial distillation as specified below; do not accidentally freeze the
all-forward student before it sees useful demonstrations. No extra transformer
fine-tuning, LFU, adaptive adaptation weight, rank sweep, B curriculum, or
external model API is included.

Use common pretrained Qwen weights, pre-distillation parameter initialization,
normalization, initial layout-seed sequences, episode split rule, fitting
policy, acquisition budgets and evaluation layouts. Name independent RNGs for
layouts, coach gates, collection, fitting order, exploration, replay, Fisher,
FD probes and evaluation. Use a new `plan19-fix6` seed namespace. At least one
development pair and two subsequent assessment pairs use distinct stream seeds.

**The fitted initializations and initial Fishers intentionally differ between
U and G:** coached demonstrations are part of the treatment. Construct one
paired set of initial assets and reuse each condition's asset across its
development and two assessment streams. Thus fresh-stream comparisons remain
conditional on one initialization per condition. Do not call the resulting
four trajectories four independent full-pipeline initializations. Historical
Fix 5A results provide context, not a substitute for a freshly matched U control.
Action-dependent observations and episode lengths can differ; shared seeds do
not make their realized trajectories identical.

### 3. Geometric Coach And Wall Avoidance

**Explicit scope amendment:** the coach may use current simulator pose,
velocity, calibration, target position, barrier geometry and wall boundaries.
This supersedes the earlier visible-history-only coaching restriction for
Fix 6. Such geometry is privileged external teaching information. It enters
the policy only through issued text; raw coordinates, planned paths, audit
labels and top-down images never enter actor or critic features. The frozen
Qwen task/compliance evaluators receive only their declared visual, instruction
and action-history inputs. No future states or rewards inform a current cue.

Implement a small stateful geometric teacher, reusing the simulator geometry
and `PrivilegedFeasibilityController` where appropriate. Existing feasibility
checks covered selected initial layouts; they do not establish correctness
from arbitrary learner states. Validate maneuvers in the actual dynamics.
Account for the full chassis/wheel footprint, steering limits, turning radius,
velocity and control latency. Inflate obstacle/wall clearances conservatively;
audit the swept vehicle footprint, not just a center-point ray or distance to
the nearest wall. The current arena interior is 3.6 m by 2.4 m; read dimensions
from a shared declared geometry specification rather than duplicating literals.

| Priority / situation | Allowed template family | Completion or reassessment |
| --- | --- | --- |
| Projected wall/barrier contact | Stop; or a checked brief reverse maneuver | Motion stopped, safe clearance regained, or window expires |
| Obstructed approach | Pass left / pass right; begin the corresponding turn | Reach a safe intermediate route segment |
| Passing the barrier | Continue the selected maneuver; straighten when appropriate | Full vehicle clears the inflated barrier envelope |
| Clear approach | Steer left/right toward the ball; drive forward when aligned | Alignment within tolerance or route becomes obstructed |

Keep the passing side stable unless it becomes infeasible. Wall clearance has
priority over target alignment. A reverse cue requires clearance behind the
robot; a ball-centered image does not establish chassis alignment when the
camera is panned. Use neutral/deadband regions and persistent maneuver state
to prevent alternating instructions at thresholds. Abstain if no reliable
cue is available; do not manufacture advice to earn adherence reward.

The coach never executes its planned controls for the learner. Qwen chooses
demonstration actions; the student chooses later actions. Existing independent
safety/fallback behavior remains common to U and G, and its interventions are
not credited as policy compliance. When a coaching gate is off, geometry must
not silently inject advice or replace an action. Pure geometric rollouts are
diagnostics, separately labeled and excluded from demonstrations/replay/EWC.

### 4. Guidance Clock, Exposure And Expiry

Initialization holds the environment at initial A and coaching probability
fixed at .5 for G and zero for U. It does not pool data from a changing barrier
distribution. After initialization let $n$ count newly captured online
intervals, $N=1024$, and $x=n/N$. Difficulty keeps the Fix 5 A-only law:

$$
d(x)=H\!\left(\frac{x-.125}{.75}\right),\qquad
\sigma_A(x)=1\,\mathrm m\,(.5)^{d(x)},
$$

where $H(z)=6z^5-15z^4+10z^3$ for $0<z<1$, extended as zero/one outside
that interval. Set G's coaching availability to

$$
p_G(x)=\tfrac12\left[1-H\!\left(\frac{x-.125}{.625}\right)\right].
$$

It stays at .5 for the initial eighth, decreases smoothly to zero by $x=.75$,
and is zero throughout the final quarter. Difficulty reaches the existing
moderate-A endpoint at $x=.875$, leaving the final eighth both fixed-difficulty
and unassisted. No steering-gain or texture drift is added. These are
acquisition clocks, not replay visits, gradient steps or wall-clock progress.

```text
Stationary initialization       Online A learning, n / N
initial A only                  0        .125            .75    .875       1
G availability: 50%             50% ------ smooth fade --- 0% ---------------
Barrier sigma: 1.0 m            1.0 ------ smooth tightening ----- 0.5 m ---
U availability: 0%              0% ----------------------------------------
All held-out assessments: no corrective guidance; original task reward only
```

Draw one Bernoulli gate per nonoverlapping **four-second simulator-time
window**, using a separately named RNG and the acquisition count at window
start. Windows reset at episode boundaries. If a window crosses $n=.75N$,
close it at that boundary; do not issue further guidance or bonuses in the
unassisted leg. No reward-dependent gate retries or resampling at every frame.
Fifty percent is availability, not a promise that exactly half of all frames
will carry a useful instruction. Report enabled-window fraction, actual
active-instruction time, abstentions and delivered cues per acquired interval.

At most one active instruction exists. Allow a safety-relevant correction
within an enabled window, superseding the old instruction, but award at most
one adherence outcome for the window. Use the instruction ledger's issue,
availability, completion and expiry times. Score only commands generated after
the cue was available and with enough time to react. Measure this against the
action receipt, not merely the video timestamp. If inference latency leaves no
response opportunity, mark the window unassessable. The resource pilot may
select a six-second window if four seconds is demonstrably too short; freeze
that single duration before collection and include it in every artifact hash.

Completed instructions may remain marked as history, never as active commands.
Uncoached windows must have no surviving active cue. Completion preserves the
completed response's eligibility for the window's single judgment; it does
not create another reward opportunity. Supersession is not itself a violation.
Gate-off, infrastructure truncation and $n=.75N$ cancel unfinished eligibility
as applicable. An interrupted computational write resumes the same window
rather than starting a new opportunity. Ongoing real-time physics is never
frozen to wait for a model judgment.

### 5. Frozen Qwen Adherence Reward And Likelihood

Keep the six-example, image-only width scorer and its current prompt/references
unchanged. Add a separate frozen-Qwen compliance call only for assessable
coached windows. Its inputs are the exact issued instruction(s), their causal
times/status, a bounded before/after camera sequence, and executed controls in
plain calibrated units. It receives no geometric audit answer, hidden pose,
future frame, requested numeric score or condition identity. Prefer a small
JSON result containing the window/instruction identity and
`adherent`, `violated`, or `uncertain`; attach parsed reason codes to artifacts.
The evaluator must distinguish compliance from successful task completion:
appropriate turning can temporarily reduce apparent ball width.

Map the categorical judgment to a separate component $c_j\in\{-2,0,+2\}$
for window $j$. Uncoached, inactive, ambiguous or legitimately unassessable
windows contribute zero. Invalid JSON or failed inference is a recorded error
with bounded retry/resume, not an invented neutral judgment. Geometry audits
the evaluator but never silently replaces its output. Freeze the prompt,
reference examples if any, decoding settings and model revision before the
main data collection; the learner never tunes the evaluator.

Key any compliance cache by the full instruction/status timeline, before/after
images, executed controls, evidence times and frozen evaluator identity, not
RGB alone. Keep the reward-receipt ledger separate from inference caching so
recovery cannot pay a reused judgment twice. By default, score compliance with
the existing post-episode label work, outside active control; measure its queue
and end-to-end latency. The instruction is available online, while its reward
becomes eligible for fitting only after the relevant evidence is scored.

Assign a window's single bonus to its closing physical transition. Do not
spread or duplicate it over every frame, replay draw, optimizer step or cue
refresh. Bound cumulative guidance magnitude by $2$ times the number of
scored windows. A window cut short by true task termination can be judged if
a response opportunity existed; a process pause is not task termination.
At the fade cutoff any unfinished window has no new bonus. Reward evaluation
may finish computationally later; its evidence cutoff remains the recorded
physical transition. The completed label is immutable on replay.

Let $q_t\in[0,10]$ be the existing width score, $\Delta t_t$ the physical
interval, $b_t\in\{0,+10,-5,-1\}$ the existing terminal bonus, and $c_t$ the
window bonus on a closing transition (zero otherwise). Use

$$
r_t^{\rm task}=\Delta t_t(.01q_t^2-.04)+b_t|b_t|,
\qquad
\widetilde r_t=\frac{r_t^{\rm task}+c_t}{10}.
$$

Thus success remains +100 raw/+10 encoded and collision -25 raw/-2.5 encoded,
before other components; adherence is +/-2 raw, **+/-0.2 encoded**. Never
square the adherence channel or the combined reward again. Log task, adherence,
total raw and total encoded rewards/returns separately. Equal reward and
punishment magnitudes do not imply zero expected shaping. These bonuses are
not asserted to be potential-based or policy-invariant [Ng et al., 1999][shaping].
Check bounded-window reward arithmetic for incentive to stop/loiter and retain
any failures; unassisted task performance is the deciding outcome.

Continue Fix 5's normalized frozen-reference AWAC likelihood, score convention
$s=-\nabla L$, FD predictive KL and rank-64 LTM Fisher. The new component changes
observed reward, hence Bellman targets, not the declared loss family. Hold the
reference, weights, targets, integration draws, FD probes and archive fixed
through each inner solve. Include the actual instruction/status history in
both current and next-history features and all cache keys. Do not relabel an
old coached sample as uncoached when the calendar or curriculum advances.
Previously acquired coached data can remain in replay after fresh guidance
ends; its labels stay fixed and its learning exposure is reported separately.

The heads use continuous Gaussian critics. Do not route the new total returns
through the old categorical return-bin bounds or silently clip them. If a
shared initialization utility still requires those bins, separate the actor
distillation path from that obsolete critic path. Bootstrap critics and the
initial Fisher in the same encoded working likelihood used online.

### 6. Implementation And Readiness: 6.0--6.1

**6.0: Software and recovery.** Add a versioned entry point such as
`numerical_experiment.picar_coaching` with small coach, compliance, collection,
campaign and reporting modules. Reuse the robot protocol, instruction ledger,
storage, actor/critic, rank-64 archive and numerical kernels. Do not mutate
frozen Fix 5/5A numerical files in place; new behavior belongs in a versioned
wrapper or an explicitly versioned shared API. Freeze source fingerprints
before scientific execution. Local pinned Qwen is reused through an optional
model-path argument; a fresh checkout still downloads it into ignored cache.

Fast tests must cover frame/chassis coordinates, forward/reverse steering,
wall and barrier swept clearances, passage persistence, expiry/supersession,
gate replay and fade cutoff, instruction/action causal alignment, one reward
per window, component scaling, terminal versus interruption handling, feature
cache invalidation when language changes, and exactly-once replay/retirement.
Assert that hidden geometry never enters policy or evaluator inputs. Keep
the existing FD/Fisher consistency, residual-diagonal and EWC-utilization
tests; test the actual rank-64 continuation on a tiny CPU smoke pipeline.

**6.1: Bounded geometry, teacher and evaluator checks.** Use cheap diagnostic
layouts/states covering both passage sides, wall approaches, camera pan,
reverse clearance, partial barrier clearance and ambiguous cues. Audit
projected maneuvers against actual simulated motion; do not use the coach's
own predicate as the sole ground truth. These controls never enter training.
Create approximately 60 preselected compliance windows with known appropriate,
opposing and ambiguous actions, split between prompt development and a sealed
audit panel. Publish the judgment confusion matrix, uncertainty frequency and
annotated examples. Aim for at least 90% agreement on clear audit cases and no
systematic left/right or stop inversion; report numerators, uncertainty and
coverage, not a population accuracy guarantee. One bounded prompt/geometry
correction with a fresh audit panel is allowed within the reserve.

On six paired development layouts, check actual frozen-Qwen responses with
and without enabled coaching. Require demonstrable correct turns in both
directions across the relevant examples, and report reward, collisions and
instruction-following separately. Do not demand full barrier mastery before
collection. Profile the longer language history, pending reward queue,
compliance scoring, video construction and the unchanged rank-64 fits.
Publish a revised cost forecast before initialization or long learning paths.

If the teacher still never turns, compliance scores are systematically wrong,
or the coach points into walls, spend the declared targeted correction reserve
on that defect. If it persists, publish the failed diagnostics and pause for
review rather than consume the whole assessment budget on an invalid teaching
pipeline. This is implementation readiness, not early stopping for significance.

### 7. Stationary Initialization: 6.2

Collect **768 captured intervals per condition**, stopping at the next natural
episode boundary. Use the fixed initial-A layout distribution and frozen
teacher; G uses a stationary .5 gate throughout collection, U zero. Include
failures and uncoached windows. Do not collect only successful turns, and do
not substitute the geometric planner's actions for Qwen's. Save all raw
instructions, actual teacher distributions, action receipts and reward parts.
Report captured intervals, usable action histories, episodes, turns, gate
coverage and whole-episode training/validation counts. The target is roughly
500 or more fitting histories, not a claim that 768 dependent captures are
768 iid observations. A whole-episode 80/20 split is named and frozen; no
validation episode contributes to fitting or the initial Fisher.

Both conditions start from identical pre-distillation learner parameters and
the same pretrained frozen encoder/role weights, with the accepted input
normalization. Fit projector, LSTM and action-head **LTM** to the recorded
teacher distributions; keep STM neutral (random A, zero B) and fixed. This
offline initialization scope is the same in U/G. Cache frozen Qwen features
with their complete causal language/image/action keys; they cannot be reused
across different instruction histories merely because RGB matches. No
additional transformer tuning is required. Keep the encoder/evaluator/teacher
role identities fixed and independent of learner optimization.

Start from the existing bounded multi-epoch KL selection policy: at most
12 passes, at least six before a plateau decision, four-pass patience, and
minimum whole-episode validation KL with earliest ties. Include epoch zero.
Plot overall and turn-example KL/action agreement; a good average dominated
by forward examples is insufficient evidence that turning distilled. Also
probe changed instructions on the same scene to verify their effect reaches
the student, and execute a few preselected student episodes before the long
run. Preserve all checkpoints/diagnostics whether or not capability improves.

Freeze the accepted representation for online use. Copy the distilled action
head into the current AWAC architecture, initialize/fill the twin critics from
encoded observed returns with the common Fix 5 fitting policy, then build each
condition's rank-64 LTM Fisher at its accepted anchor. Use **every training
history equally**, no adaptation-weight decay or online retirement during
initial fitting. Retain raw summed diagonal/factors/counts, compression error,
two independent small integration checks, and train/validation fit diagnostics.
Archive these initial training IDs once and start online replay empty. Reset
online optimizer state and counters; initialization exposures remain visible.

Do not inherit the old all-forward student's fitted projector/LSTM/action
head or its Fisher as a shortcut. Reuse pinned model downloads, geometry and
software, not treatment-incompatible numerical initialization. If an initial
asset or split has inadequate data/coverage, state that before launching the
full study; additional collection is a versioned, separately costed decision.

### 8. Development And Fresh Assessment: 6.3--6.4

**6.3: One development pair.** Run U and G for 1,024 newly captured online
intervals each, allowing natural terminal completion and recording overshoot.
Hold the accepted recipe common. Teacher control ends after distillation;
online action selection belongs to the student, including exploration. The
geometric coach continues to provide only gated text in G. Use full-episode
reward-ready admission consistently in both conditions; extra compliance calls
must not create hidden extra samples, updates or discarded intervals.

Evaluate at nominal $n=0,256,512,768,1024$ on four fixed held-out layouts each
for initial A and moderate A. At the final endpoint extend both environments
to eight layouts. All assessments use the same original task reward, no active
corrective instructions, no adherence bonus, no exploration and no learning.
Use the common first four layouts for checkpoint trajectories; label full
eight-layout endpoint counts separately. These are common *environment*
distributions, not a continuation from evaluation A into evaluation B. There
is no B condition in this sub-phase. Show which moderate-A layouts actually
block the direct path so an open-path success is not described as avoidance.

Inspect coaching correctness, turn transfer, reward decomposition, initial-A
retention and actual costs. Allow at most one targeted operational/prompt
correction using development evidence and the reserve. A change to collection
guidance or compliance scoring invalidates the corresponding downstream
initial asset; version and rebuild it, or pause if the remaining cap cannot
cover that work. Do not relabel sealed samples, selectively keep successful
teacher episodes, widen rank, thaw online layers or adjust one condition's
ridge merely to force favorable retention. Freeze the entire selected protocol
before exposing the fresh assessment outcomes.

**6.4: Two fresh stream pairs, four trajectories.** Reinitialize each condition
from its own accepted initial asset for each new seed. Run the same acquisition
horizon, schedule and held-out panel sizes. Interleave conditions across pairs
to reduce systematic machine-order effects. Keep evaluator, coach and learner
settings fixed; do not choose guidance or hyperparameters from these outcomes.
Report per-seed differences first and their equal-weight mean. With two
training-stream pairs, ranges are descriptive and are not 95% confidence
intervals. Held-out episodes or repeated checkpoints do not increase the
number of independent trained agents.

No third learner condition or broader rank/reward factorial is included.
Failures remain useful evidence about whether richer teaching transfers;
they do not automatically authorize longer runs or an easier test panel.

### 9. Metrics, Videos And Notebook

Append **Phase 3 Fix 6: Tapered Geometric Coaching** chronologically at the
bottom of `numerical_experiment/picar/plan19_results.ipynb`. Preserve previous
sections. Near the top, show current stage, completed/planned units, active
condition/seed, captured intervals, charged hours, remaining forecast and
paused/active/completed status. Refresh at sealed units and roughly every ten
minutes. Unsealed previews are visibly provisional. No training, model loading,
new reward inference or checkpoint repair occurs in the notebook.

Keep the visible results concise, following the readable Plan 13 style:

- Motivation, a two-condition settings table, and a rendered schedule diagram
  showing stationary initialization, barrier tightening, 50%-to-zero coaching
  and the final unassisted leg. Label acquisition and physical-time clocks.
- Initialization: demonstration action/turn coverage and train/validation
  distillation curves, including turn-specific agreement and initial Fisher
  health. Show the missing historical turning coverage as motivation.
- Main results: initial-A and moderate-A held-out **task return** and success
  against online acquisitions. Overlay the guidance-off boundary. Add one
  paired endpoint table with raw return, successes/episodes, collisions and
  compute; visibly distinguish development from fresh streams.
- Coaching diagnostics: actual instruction coverage and adherence outcomes;
  separate task/adherence/total reward trajectories. Report reward-return
  improvement over a whole episode, not a requirement for every detour's next
  image score to improve. Include compliance audit errors and abstentions.
- Behavior: mean absolute commanded steering during motion, time above the
  turn threshold, bouts per episode, and measured yaw change. Use binned
  summaries/distributions rather than hundreds of overlapping integer dots.
  Action histories survive replay eviction. Explain units and denominators.
- Compact estimator diagnostics: post-fit EWC, FD contribution, archive trace
  allocation/PSD/compression checks, replay ages/visits and component timings.
  Held-out losses are stored too, but own-target TD/NLL is a training diagnostic,
  not a common navigation metric across different reward histories.
- A short conclusion separating guided execution, successful distillation,
  persistent unassisted learning, retention, supervision and compute costs.

**Video requirement:** save synchronized camera and top-down views for common
preselected collection, training and unassisted assessment episodes in both
conditions. In addition, target **three distinct successful and three distinct
failed episode recordings per condition at each of three difficulty levels:
initial, medium and final**, wherever those outcomes occur in the scheduled
runs. This is a campaign-wide coverage target, not three clips per checkpoint
or seed. Use only these three difficulty groups, not a gallery for every
intermediate setting. For training, predeclare episode-start difficulty
windows $d\in[0,.1]$, $d\in[.4,.6]$ and $d\in[.9,1]$, respectively, and label
each clip's actual start/end difficulty. Here final means this sub-phase's
moderate-A endpoint, not category B. Difficulty is distinct from the model's
learning checkpoint: an initial-A evaluation of the final model still belongs
under initial difficulty. The existing held-out panels cover initial and final
difficulty; medium-difficulty clips come from training, not an invented
held-out panel. Do not change the curriculum or add evaluation episodes merely
to fill the video gallery.

Retain original episode camera frames and simulator snapshots/events until
outcome-based selection is resolved; select the first three eligible episodes
of each outcome in a stable declared run/seed/episode order. Save all available
examples when fewer than three occur. Show recorded/available counts and
explicitly distinguish no successes, pending runs and missing recordings.
Preserve full compact event/action trajectories for all episodes. Save bounded
camera strips around every issued cue so the same judged evidence can be
reviewed even outside the selected full videos.
Add a stable subtitle band with exact delivered guidance, issue time,
new/active/completed/expired status, short geometric reason, actual requested
and executed controls, Qwen compliance outcome and task/guidance reward parts.
Keep text wrapped and uncropped. Reward judgments appear at the transition
they evaluate, labeled retrospective when computed later; never imply the
actor knew them before acting. Overlays/top-down imagery never enter training.
Store snapshots/events needed to regenerate these videos, not just scalar
results.

Present links in a rendered collapsible hierarchy matching Fix 5:
**condition -> difficulty (initial / medium / final) -> success / failure**.
Reuse its HTML `<details>` / `<summary>` presentation in notebook display
output so readers see expandable groups rather than raw Markdown. Each link
identifies collection/training/held-out provenance, development/fresh cohort,
seed, episode, learning checkpoint, actual difficulty, guidance status and
whether the barrier blocks the direct path. Keep common preselected clips
separate from this explicitly outcome-selected gallery; equal numbers of win
and loss examples do not estimate a success rate. Show the same-cohort
evaluated denominators alongside held-out clips. Never present training or
newly rerun episodes as the held-out episodes behind a plotted success rate.

Primary outcomes are final unassisted task return/success and their learning
curves. Also report trapezoidal budget-averaged held-out task return over
acquisitions, paired differences, and initial-A change from each condition's
own initialization. Improved initial capability is part of this package's
effect, not automatically faster subsequent learning. Show absolute initial-A
retention alongside moderate-A performance; substantially worse retention
qualifies any claimed efficiency advantage rather than disappearing into an
aggregate score. Include initial collection/fitting cost when comparing total
sample or compute requirements. Count instructions and scored windows as
additional supervision, not as extra environment observations or free data.

Only estimate samples saved if both conditions reach a common unassisted
capability target within observed budgets, with an interpretable retention
comparison. Plot the interpolation against the data; unsupported crossings
remain unavailable. If reporting the prior $S$ statistic, define it simply as
fraction of samples saved divided by the compute multiplier, use matching
capabilities/cost scopes, and label the estimate preliminary. No extrapolated
50% saving, own-target NLL crossing, or endpoint substitution is justified.

### 10. Recovery, Storage, Authority And Compute

Provide `--resume`, explicit stage selection, report/status and clean-stop
commands before GPU experimentation. A proposed interface is
`python -m numerical_experiment.picar_coaching --resume`; this is a requirement,
not an implemented command at drafting. The runner must also work unattended
under `tmux`. Use `~/.venv/bin/python` on the current node; dependencies remain
self-contained or declared packages, and personal model/archive paths remain
arguments. No paid model API or physical robot connection is required.

Every versioned unit records config/hash, source/model/prompt/calibration
identities, named seeds, environment/dtype/schema, timing, parent lineage and
completion receipts. Checkpoint the coach maneuver/route, gate draw, active
instruction ledger, physical/acquisition clocks, action receipts, pending
compliance evidence/results and score-to-transition assignment, as well as
all learner, replay, archive, optimizer and simulator recovery state. Resume
must neither draw a new gate nor issue/pay the same instruction twice. Test
forced restart during collection, a compliance call, an inner solve, eviction
and video assembly. Completed runs remain immutable; changed prompts or reward
semantics require new run identities. Preserve the original artifacts.

Graceful stop releases the simulator/GPU after a bounded transaction. Long
read-only verification loops remain interruptible. Do not replay every prior
notebook report on resume. Keep the last durable recovery payloads and declared
milestones, deduplicate image blobs, and cap new media growth. Enforce the
existing **500 GB artifact budget**, report current aggregate bytes/free space,
and reserve space for the next transaction and closeout. An optional external
archive root is an argument; a missing mount pauses writes rather than
silently filling the primary disk. No deletion of completed scientific data.

Sol may fix implementation defects, improve reporting and apply the single
bounded development correction without a model switch or routine user review.
Record material changes and their scientific consequences in the notebook;
version affected outputs. It may not silently change the two-condition
estimand, enable B, replace Qwen compliance with a geometric reward, reduce
the agreed assessment horizon/panels, add replicas or raise the cap.

**Provisional forecast: 18--25 additional active wall-clock hours. Proposed
ceiling for review: 28 hours**, including implementation, diagnostic failures
and a targeted correction reserve. This is a new allocation, not unused time
from Fix 5A, and is not approved merely by drafting it. Exclude user pauses
and unrelated idle time; count overlapping work once. The measured Fix 5A
rank-64 paths took about 1.65--1.71 hours each; their cached FD fits were about
0.033 seconds. Collection/scoring/evaluation dominate. New compliance inference,
refitted initialization and two extra checkpoints justify a larger forecast;
the pilot must measure them rather than assuming head-fit speed predicts it.

| Work | Additional active wall-clock forecast |
| --- | ---: |
| 6.0: Implementation, unit tests and resumable CPU smoke | 2.0--3.0 h |
| 6.1: Geometric audit, Qwen checks and resource pilot | 0.75--1.5 h |
| 6.2: Paired collection, distillation, critic/Fisher initialization | 3.0--4.5 h |
| 6.3: Two development trajectories with scored panels | 3.8--4.8 h |
| 6.4: Four fresh assessment trajectories with scored panels | 8.0--10.0 h |
| 6.5: Final notebook, integrity and source/artifact closeout | 0.4--0.7 h |
| Optional targeted correction, only within the ceiling | 1.5--2.0 h |

The base sum is 17.95--24.5 hours. Hold at least 0.7 hours for closeout and
reforecast after readiness, initialization and development. Admit fresh work
only if it fits the remaining allocation. If the measured forecast exceeds
the ceiling, checkpoint and report the concrete completed scope and remaining
cost rather than silently shrinking the experiment. No significant-result
early stopping or unbounded prompt search. At completion leave a concise
handoff, source snapshot, integrity receipts and an explicit node-free status.

[coaching-yay19]: https://arxiv.org/abs/2403.12910
[coaching-olaf19]: https://arxiv.org/abs/2310.17555
[coaching-dagger19]: https://proceedings.mlr.press/v15/ross11a.html

### Fix 6 Execution Note: Readiness And Versioned Correction (2026-11-26)

The first implementation/readiness pilot is sealed under
`cache/numerical_experiment/picar/phase3/coaching-fix6-v1`; its original source
snapshot, raw judgments, images, timings and `readiness_report.ipynb` are retained.
No learner was trained in that pilot.

| Readiness check | First-pilot observation |
| --- | --- |
| Actual-motion geometry | No unsafe contact in 12 audited initial/moderate layouts; separate wall/reverse unit tests also passed |
| Sealed clear compliance cases | 12/24 correct because every case was called a violation; none of the 12 compliant cases was recognized |
| Frozen teacher, six paired layouts | All 12 choices were drive-forward, including coached left/right requests |
| Median teacher generation | 1.66 s against a 1 s live control period |

These findings justify the one bounded prompt correction before larger data
collection. Version 2 retains the U/G estimand and fixed numerical recipe.
Both conditions receive the same short action-only teacher prompt, explicit
action/steering definitions, and operator-priority examples. The compliance
prompt receives plain-language descriptions derived only from actual control
telemetry, alongside the original numeric controls and images. Qwen still
chooses teacher actions and adherence judgments; geometry never substitutes
for its output. Compliance is rechecked on 60 newly seeded windows, including
a separate audit panel. Teacher timing is also checked against the live
deadline. A failed second readiness assessment requires a report and pause,
not an automatic long training run or further unbounded prompt search.

Integration review also identified implementation defects to correct before
training. Coaching now runs on the independent control clock before inference
submission, with a fresh camera observation after cue publication. Known
expiry is present in the policy-view context even during main-thread IO;
actual completion/reward eligibility remains in its separate ledger. Receipts
must identify instructions actually present in their saved inference context.
Scoring receives complete instruction/supersession timelines, actual
command/expiry execution segments, and separate image/evidence timestamps.
An earlier final camera image does not truncate later, already recorded
commands from the judged window.

One numerical correction preserves rewards paid during imposed fallback.
Such intervals have no eligible Gaussian policy-action label. Rather than
invent one or drop their rewards, absorb the gap into the preceding real
decision. If its physical rows are $i,\ldots,j$, use

$$
\widetilde r_i^{\rm decision}
=\sum_{k=i}^{j}\left(\prod_{h=i}^{k-1}\gamma_h\right)\widetilde r_k,
\qquad
\gamma_i^{\rm decision}
=\prod_{h=i}^{j}\gamma_h(1-T_h),
$$

where $T_h$ denotes true termination. These are the reward and discount in
the same frozen-reference TD working likelihood. Consecutive valid decisions
recover its original one-step targets. Raw physical rewards, closing-window
assignments and acquisition counts remain recorded separately; an entirely
fallback prefix creates no invented actor observation. Retirement/context
masking uses physical times so resident fallback covariates are not discarded
merely because their capture timestamps differ from inference timestamps.

Version 2 also restores the running-status label on resume and throttles
aggregate storage scans. All first-pilot and correction costs count toward
the same 28-hour ceiling. Its new campaign root is
`cache/numerical_experiment/picar/phase3/coaching-fix6-v2`. The reporting notebook
links the preserved first-pilot report and records these changes. Readiness,
initialization and development each precede an updated remaining-time forecast.

**Development refinement within that bounded correction:** V2's development
examples restored recognition of left/right turns and stopping, but still
misclassified compliant reverse motion. Its teacher made two correct left
turns and met all 12 timing checks, but still ignored the right-passage request.
V3 adds explicit reverse and exact passage-instruction examples. Its six paired
teacher layouts contain two left, two right and two straight requests, selected
using geometry alone rather than Qwen outcomes. The compliance audit uses
another newly seeded panel. V2's complete artifacts and `readiness_report.ipynb`
remain preserved; its audit labels were not used to choose the refinement.
No learner training or fresh learning outcomes informed either development
revision. V3 is the final prompt candidate within the correction reserve;
persistent readiness failure pauses collection and training. Its campaign root
is `cache/numerical_experiment/picar/phase3/coaching-fix6-v3`.

**Final readiness outcome (2026-11-26):** stop before 6.2 initialization and
all learner training. V3 passed geometry and teacher checks but not adherence
evaluation. Geometry produced no unsafe contact in 12/12 audited layouts.
The teacher followed two left, two right and two straight coached requests;
all 12 paired U/G calls met their timing margin, with median generation
0.507 seconds against the one-second control period.

| Prompt-development pilot | Clear audit judgments correct | Correct coached left / right turns | Median teacher seconds | Teacher / adherence readiness |
| --- | --- | --- | --- | --- |
| V1 | 12/24 (50.0%) | 0 / 0 | 1.664 | Fail / fail |
| V2 | 21/24 (87.5%) | 2 / 0 | 0.486 | Fail / fail |
| V3, final candidate | 15/24 (62.5%) | 2 / 2 | 0.507 | Pass / fail |

These are distinct prompt-development versions, not independent learning
replicas. V3's judge called six of twelve adherent maneuvers violations and
three of twelve violations adherent. Its six ambiguous audit cases are
reported separately. This misses the 90% clear-case guide and retains a
systematic positive-case error; proceeding would expose the learner to
unreliable adherence rewards. Do not substitute geometric labels for Qwen
rewards, choose the earlier prompt on audit performance, or relax the gate
after inspecting the audit.

The notebook now shows saved image examples and these readiness outcomes
instead of empty learning-result tables. **The coaching-learning hypothesis
remains untested:** no student was initialized or trained, and no sample
savings or $S$ statistic was estimated. The GPU is released. Repairing or
approving a different adherence evaluator requires a new version and review,
not an automatic further prompt search.

Final acceptance passed 407 tests, including 90 reporting/video tests also
run separately. The earlier integrity audit records the preceding 405-test run.
The sealed integrity audit verifies the five completed unit receipts and
recovery states, frozen scientific sources, unchanged mathematical overview
and all 60 historical notebook cells. It is stored at
`coaching-fix6-v3/provenance/readiness-integrity-v1` under the Phase 3 cache.
The charged ledger through that audit is 4,700.91 active seconds (1.306 hours),
including prior pilot/support charges once. The root progress record and
orchestration mark the campaign `readiness_failed`; later phases remain
unexecuted rather than being marked complete.
Final reporting code, tests, documents and the notebook are captured separately
at `coaching-fix6-v3/provenance/readiness-report-closeout-v1` under the same cache.

### Fix 6 Amendment: Coaching With Task Rewards Only (2026-11-27)

**Motivation and authorization.** The readiness pilots established that the
geometric coach can issue safe advice on the audited layouts and frozen Qwen
can respond with left and right steering within the control deadline. The
remaining failure is Qwen's adherence judge: it sometimes rewards violations
and penalizes correct maneuvers. The user does not recall reliable adherence
judgment in the physical-robot experiments either, and has authorized removing
that feature and proceeding. Unreliable shaping is not a prerequisite for
testing whether better demonstrations and intermittent language coaching help.

Preserve V1--V3, their source snapshots, raw judgments, audit examples and
notebook findings. Run the revised protocol in a new immutable root,
`cache/numerical_experiment/picar/phase3/coaching-fix6-v4`. Do not relabel the
failed audits as passed or resume their sealed orchestration. Append a new
task-reward-only notebook section after the existing Fix 6 readiness section;
keep progress near the top and all preceding result cells intact. This
amendment supersedes adherence-reward requirements only, not the learner,
coaching schedule, initialization or assessment scope.

#### Revised Comparison And Likelihood

| Condition | Stationary initialization | Online A curriculum | Reward and final assessment |
| --- | --- | --- | --- |
| U | Uncoached frozen-Qwen demonstrations | Uncoached FD+TD | Existing task reward; unassisted assessment |
| G | Intermittently coached frozen-Qwen demonstrations | Tapered geometric text coaching with FD+TD | The same task reward; unassisted assessment |

The question is now whether **coached initialization and tapered text guidance
improve later unassisted navigation when both conditions receive the same task
reward function**. The treatment still includes different demonstrations and
therefore different fitted initializations. It does not isolate online text
from initialization, nor does it compare two FD/EWC architectures. Online
guidance may be ignored without explicit adherence reinforcement; that is a
possible scientific outcome rather than a readiness defect.

Remove adherence inference, its pending-label queue, its bonuses/penalties and
its acceptance gate from the active protocol. Do not replace Qwen adherence
judgments with geometric rewards or heuristic penalties. Set $c_t=0$ for every
physical transition, in collection, training and evaluation. Retain the frozen
six-example width scorer, signed-square task reward and encoding unchanged:

$$
r_t=\Delta t_t(.01q_t^2-.04)+b_t|b_t|,
\qquad \widetilde r_t=r_t/10.
$$

Task success remains +100 raw/+10 encoded and collision -25 raw/-2.5 encoded,
before the interval component. Both conditions use the same function, though
their actions can lead to different realized rewards. The frozen-reference
AWAC likelihood, TD targets, rank-64-plus-diagonal EWC and head-only rank-one
STM/FD mathematics remain unchanged. Frozen local-fit quantities and
exactly-once retirement are still required. Preserve physical fallback rewards
in the preceding real decision's discounted TD target.

Keep cue publication, exposure, expiry, supersession, gate draws and text
history. Geometric completion/expiry governs the lifetime of advice only and
never contributes a reward. Mark adherence scoring **disabled by design** in
configuration, episode artifacts, captions and reporting, not pending, neutral
Qwen judgment, or missing evidence. Historical adherence code may remain for
reproducing the preserved versions but must never be invoked by V4. Recovery
must reject reward-mode mismatches and never import old guidance rewards.

#### Readiness, Execution And Reporting

Re-run software/recovery tests and the geometry/teacher readiness checks under
the new source identity. Keep both turning directions, control timing and
unsafe-contact diagnostics. No new adherence audit or prompt search is needed.
The teacher prompt, width evaluator, probability floors and existing seed
namespace remain fixed; the root/protocol/source identity distinguishes V4.
The earlier diagnostic layouts are not fresh learning-assessment replicas.

After those checks pass, proceed autonomously through the approved 6.2--6.5
scope: 768 stationary captured intervals per condition to a natural episode
boundary, paired pristine representation initialization, episode-split
distillation and equal-weight initial Fisher (no initialization $\pi$ decay),
one development pair and two fresh stream pairs of 1,024 online acquisitions.
Keep the five held-out checkpoints, panel sizes, continuous A curriculum,
50%-to-zero guidance, replay recipe and initial/medium/final outcome galleries.
No category B, additional condition, or rank/hyperparameter sweep is added.

Test that both U and G label identical task/encoded rewards on identical input
evidence without any adherence model call. Cover collection and learner paths,
fallback reward preservation, forced halt/resume, treatment identity rejection
and artifact-only reporting. Zero adherence components are compatibility
fields, not evaluator outputs. Keep instruction and steering diagnostics,
task returns, success fractions, held-out losses and estimator health. Videos
retain exact guidance/status, action controls, task rewards and top-down views;
replace compliance verdicts with the explicit disabled label. Interpretation
continues to distinguish initial capability, subsequent unassisted learning,
retention, supervision and compute cost.

The **existing 28-hour total active ceiling remains in force**, including
earlier Fix 6 work once, this amendment, implementation, diagnostics and final
closeout. Removing adherence inference should reduce compute, but do not claim
a measured speedup before profiling. Preserve at least 0.7 hours for closeout;
reforecast after readiness, initialization and the development pair. No
long-run allocation increase or silent scope reduction is authorized. Update
the notebook as units finish and about every ten minutes, retain resumable
checkpoints, and honor unannounced node interruptions as before.

#### Execution Pause (2026-11-27)

Paused gracefully at the user's request after 17/23 V4 units were sealed.
Both initializations and U development are complete; G development is saved
at 306/1,024 captured acquisitions, before the fresh stream pairs. The active
ledger is 6.285 hours including earlier/support work once. Checkpoint and
completion checks passed, the GPU was released, and the notebook was refreshed
without training. Resume instructions and the exact recovery pointer are in
`PLAN19_HANDOFF.md`. No scientific settings or completed artifacts changed.

#### Task-Only Execution Complete (2026-11-28)

All **23/23 V4 units** are sealed, including both initializations, the
development pair, both fresh stream pairs, and the final integrity audit.
The GPU is released. The sealed active-time ledger is **17.162 hours**,
including earlier/support work once and excluding user pauses; final
report/test/documentation closeout adds about 0.1 hours. Storage is about
26.91 GB, below the 500 GB cap. One interrupted direct worker recovered from
its checksum-verified checkpoint without changing settings or completed units.

| Final fresh unassisted panel | U successes | G successes | Mean G minus U task return |
| --- | --- | --- | --- |
| Initial A | 0/16 | 0/16 | -0.82255 |
| Moderate A | 0/16 | 0/16 | -0.22996 |

Fresh training recorded U 0/195 and G 5/181 successes. Training used
exploration and tapered G cues, whereas final assessment used neither.
Thus some coached-condition training successes occurred, but **no persistent
unassisted navigation or coaching advantage in task completion was
demonstrated**. Budget-averaged G-minus-U task-return differences were
-0.75575 (initial A) and -0.52039 (moderate A). These are descriptive
two-stream-pair results conditional on one fitted initialization per
condition, not independent full-pipeline replicas or 95% confidence intervals.
No sample-savings estimate is justified. Both arms used FD+TD; this does not
estimate an FD treatment effect.

The final audit verified task-only rewards, exactly-once retirement, finite
rank-64 learners, all required panels, and unchanged scientific sources and
theory. Independent checks verified 24 completion receipts and preservation
of all 64 historical notebook cells. The closeout suite passed **460 tests**.
Only reporting/conclusion text and its tests were refined after launch;
immutable scientific artifacts and all prior failed readiness pilots remain
untouched. The refreshed V4 notebook conclusion distinguishes exploratory
training wins from unassisted learning. No further phase was started.

<a id="plan19-phase3-fix7"></a>

## Phase 3 Fix 7: Incumbent-Preserving Initialization And Distillation (Completed Pilot, 2026-11-28)

**Status:** completed on 2026-11-28, within the authorized ten-hour incremental
active compute ceiling. The final panels and interpretation are in Section 14
below. U received a verified preserved-baseline handoff; G was withheld by the
development-only review. Sol completed implementation, bounded diagnostics,
fitting and closeout. This is an
initialization repair, **not another long online-learning campaign**. Preserve
all Fix 5/5A/6 artifacts and notebook findings; leave
`mathematical_overview.ipynb` unchanged. Phase 4, category B and physical robot
motion remain deferred.

### 1. Motivation And Question

Calibration is useful only if the capabilities it established survive the
next experiment's setup. Fix 6 retained the calibrated FD+TD settings but
replaced the fitted projector, LSTM, action head and initial Fisher. Its new
teacher prompt and demonstrations changed the starting behavior substantially:
the uncoached teacher chose left on 609/655 usable histories, forward on 46,
and right on none. It succeeded in 0/68 collection episodes, although 42 began
with an unobstructed direct route. The student achieved about 92% validation
action agreement: good imitation of an unsuccessful policy.

The coached teacher succeeded in 6/53 episodes, but its initialized student
did not demonstrate unassisted task completion. Both Fix 6 students had 0/4
initial-A successes before online fitting. The earlier Fix 5A initialization
had 2/4 on its assessment layouts, and the rank-64 FD+TD endpoints retained
8/16 initial-A successes across two streams. Those studies used different
layouts; these are diagnostic observations, not a paired causal estimate.
They nevertheless locate a serious regression before online learning. A
readiness check for timely commanded left/right turns did not establish that
the teacher navigated well or that distillation preserved useful behavior.

**Question:** can we extend the incumbent's useful approach behavior with
appropriate steering through coached initialization, without first losing
the competence that calibration established? Distinguish three possible
failures: a changed inference interface, poor demonstrations, and unsuccessful
distillation. Do not expect subsequent replay/EWC/FD fitting to repair an
unqualified starting policy automatically.

The purpose remains eventual sample-efficient continual learning. Better
initialization is a prerequisite, not itself evidence of STM sample savings.
This repair makes no FD treatment comparison and estimates no $S$ statistic.

### 2. Conditions And Fixed Boundaries

Here **incumbent initialization** means the exact saved pre-online student,
actor/critic heads and rank-64 archive used by Fix 5A's FD+TD paths. Later
trained checkpoints remain separate historical references. Do not choose a
fortunate endpoint after inspecting the new diagnostics or give its extra
online observations to just one initialization candidate.

| Label | Starting state | Initialization fitting | Role |
| --- | --- | --- | --- |
| I: Incumbent | Saved pre-online calibrated pipeline | None | Untouched reference for existing capability |
| U: Uncoached continuation | A copy of I | Original initialization examples plus new uncoached teacher examples | Matched additional-data/fitting control |
| G: Coached continuation | The same copy of I | The same original examples plus intermittently coached teacher examples | Candidate repair |

Use the same frozen encoder, architecture, normalization, head dimensions,
offline trainable inventory, fitting rules, observation budget and evaluation
layouts for U/G. Only corrective text exposure differs in their new collection.
Both receive the same common teacher prompt; a prompt change must never apply
only to G. Keep guidance availability at .5 in G's stationary collection and
zero in U; preserve causal publication, completion, expiry and supersession.
There is no online guidance taper because online learning is out of scope.

Use **stationary initial A throughout new initialization collection**. Do not
progress the barrier curriculum or alter steering/texture while assembling
the initial data. Moderate A is an evaluation diagnostic, not an additional
training distribution. Layout RNGs are paired; different actions can still
produce different histories, episode lengths and observation counts.

Retain signed-square task rewards and the frozen six-example width evaluator:

$$
r_t=\Delta t_t(.01q_t^2-.04)+b_t|b_t|,
\qquad \widetilde r_t=r_t/10.
$$

No adherence reward/judge, geometric reward, scripted action substitution,
extra transformer tuning, EWC-rank search, LFU or adaptive $\pi$ is introduced.
The intended eventual online learner remains Fix 5A's head-only FD+TD recipe,
rank-64-plus-residual-diagonal EWC and rank-one STM. It is not run here.

### 3. Restore And Verify The Incumbent: 7A

Resolve exact source assets from completion receipts in
`cache/numerical_experiment/picar/phase3/head-awac-fix5-v3` and
`cache/numerical_experiment/picar/phase3/head-awac-rank-fix5a-v1`.
Record the source chain for the original demonstrations and fitted
representation, accepted actor/critics, initial archive, model revision and
configuration. Pin hashes before use. Load on copies; never reopen a completed
source as a writable experiment or silently fall back to random parameters.

Reproduce saved features, actor outputs, action probabilities and mapped
controls on original causal histories using the **original inference path**.
Declare dtype-aware numerical tolerances before checking them; report maximum
errors. Restore normalization, camera/action history, context length, task
text, coordinate convention, deadlines and fallback behavior, not just tensors.
An archive/hash/shape mismatch is a software issue to repair before training.

Then pass the same histories through the new coaching-capable interface with
**no cues or status events**. Require equivalent model inputs and outputs
apart from explicitly irrelevant bookkeeping. Empty coaching metadata must
not change token content or bypass a cache key. Preserve the original role
adapters and do not share mutable training state with I.

Run the incumbent on the original four initial-A and four moderate-A diagnostic
layouts, first through the old path and then the no-cue new path. Save action
and timing traces, not just success. Real-time scheduling can prevent bitwise
rollout identity; compare identical-input parity separately from realized
timing/trajectory differences. Report a lost original success and investigate
its cause rather than treating exact scores as a physical determinism promise.

These previously inspected layouts are now **development data**. Existing
Fix 6 initialized-student results remain context; use a few paired reruns only
if necessary to resolve an interface discrepancy. Do not rerun entire old
campaigns. Publish restoration/parity evidence and a revised remaining-time
forecast before new collection. Failed checks enter the autonomous repair
process in Section 9; they do not immediately require user intervention.
Keep working on independent acceptance tasks while resolving the affected
dependency. Do not distill into an unverified pipeline or lower a numerical
tolerance merely to obtain a pass. Close out an unresolved reproduction only
after reasonable diagnosis/repair or when the remaining allocation requires it.

### 4. Teacher Quality And Paired Collection: 7B

Start with the incumbent's original navigation prompt and action parsing,
adding real operator corrections through the existing causal context channel.
Do not automatically reuse Fix 6's instruction-heavy prompt, whose uncoached
behavior was heavily left-biased. Frozen Qwen still chooses every teacher
action; privileged geometry supplies only the agreed text coaching and
separately labeled diagnostic annotations.

Use a small development panel covering clear approach, left/right passage,
straightening after a turn, and wall avoidance. Inspect commanded and executed
controls, measured motion and the associated images/video. Compare identical
scenes with and without cues. A directionally correct one-step response is
necessary but insufficient: include short closed-loop continuations that show
whether the teacher straightens, remains safe, or repeatedly turns away.
Record width-based task returns, collisions and direction-specific action
coverage; do not require immediate reward improvement during a useful detour.

Begin with the original common prompt, then make targeted clarifications if
it ignores guidance or shows a systematic action defect. **There is no fixed
two-prompt attempt limit:** the active budget and diagnostic evidence govern
iteration. For each candidate, use up to 12 diagnostic scene histories in
paired U/G form; reuse images and compatible cached inference where possible.
Shortlist using these cheap checks before spending up to eight short rollout
checks per shortlisted prompt. Record the reason for each revision rather
than conducting a blind prompt sweep. These development observations remain
excluded from student fitting and Fisher construction. Keep the deadline and
control mapping fixed and measure inference latency. A persistent
wrong-direction or near-constant inappropriate-action defect calls for repair,
not a large replacement dataset or an immediate request for user review.

Once acceptable, freeze the prompt and collect **512 new captured intervals
per condition**, completing the current natural episode. This smaller repair
budget supplements existing useful initialization; it does not replace it.
Report actual capture overshoot, usable histories, distinct episodes, left,
right, straight and stop examples, teacher successes and instruction exposure.
Keep all scheduled successes and failures. Do not discard failures, select
only successful turns, or collect until a favorable success count appears.

Retain the original episode-level train/validation split. Split new episodes
with a named, frozen hash rule before fitting; no histories from one episode
may straddle the split. Pair initial layout seeds and named random sources
where feasible. Prompt-development and later evaluation observations never
enter either fitting split. Missing directional coverage is a reported
limitation; a targeted additional acquisition block requires a new version
and revised forecast, not an invisible extension to this sample budget.

### 5. Warm-Started Distillation: 7C

Restore both candidates from the same verified incumbent initialization.
Refit projector, recurrent LSTM and action-head **LTM** offline; leave the
transformer frozen. This is not head-only offline fitting. Keep STM neutral
and fixed so the initialized skill is in LTM before continual learning begins.
First inspect the source STM: if any additive adapter is nonzero, merge its
contribution into the corresponding LTM weight and zero its STM output in a
versioned candidate copy, proving forward equivalence before optimization.
Never zero an active adapter and silently remove its learned function. I
remains untouched. Reinitialize optimizer moments identically for U/G.

Let $\mathcal D_{0}$ be the original training histories and
$\mathcal D_m$ the new training histories for $m\in\{U,G\}$. Preserve each
history's recorded teacher distribution $q_i$, instruction context and
executed controls. Minimize the existing categorical distillation objective:

$$
J_m(\theta_L)=\frac{1}{|\mathcal D_0\cup\mathcal D_m|}
\sum_{i\in\mathcal D_0\cup\mathcal D_m}
\operatorname{KL}\!\left(q_i\,\Vert\,
p_{\theta_L,\theta_S=0}(\cdot\mid h_i)\right).
$$

Here $\theta_S=0$ denotes a zero STM **contribution**, not zeroing both LoRA
factors. Teacher targets and covariates are fixed during the fit. Up to target
entropy, this is conditional cross-entropy; it measures fidelity to those
targets, not navigation optimality. This offline objective is distinct from
the frozen-reference AWAC joint likelihood used for critic initialization and
the eventual EWC Fisher. Do not substitute a categorical actor Fisher for that
joint likelihood's Fisher.

Deduplicate by observation ID. Give every unique history equal objective
weight; use the same original-data rehearsal rule in both conditions. If
stratifying mini-batches for directional coverage, correct the sampling weights
to preserve this objective. Do not secretly change the effective target
distribution or count rehearsal passes as newly acquired data. Report original
and new histories and fitting exposures separately; policy-dependent counts
can differ despite matched capture budgets.

Use the existing Adam learning rate .001 and mini-batch size 16 initially.
Allow 12 passes, record epoch zero, and use at least six passes before applying
four-pass validation patience. Save all epoch checkpoints. Compare overall
validation KL with per-direction KL/agreement and original-history retention;
neither a mostly-forward nor a mostly-left average is sufficient. Both
conditions have the same maximum fitting allocation and selection policy;
record actual exposures/seconds rather than claiming equal realized compute.
Compare condition-specific validation KL to its own epoch-zero value. New
U/G validation histories and teacher targets differ, so their pooled KLs are
not a common navigation outcome; use matched unassisted layouts for that claim.

Cache frozen transformer outputs with complete image/action/language/version
keys. Recompute projector/LSTM outputs while those modules are trainable.
Never reuse old recurrent features after changing their weights. On disjoint
development histories, probe left/right/straight corrections at fixed visual
input. Report changed actions and their correctness, not merely a nonzero
feature norm. If directions remain indistinguishable, inspect representation
and label coverage before enlarging the online learning budget.

Before selection is locked, Sol may autonomously make targeted fitting
repairs: extend training while validation improves, adjust learning rate or
mini-batch size in response to diagnosed optimization behavior, and correct
software/data-alignment defects. **There is no one-repair or 24-pass hard
limit.** The stated 12-pass settings are a starting recipe, not a reason to
stop a promising inexpensive fit. Keep the objective, equal observation
weights, trainable scope and episode splits unchanged. Apply each candidate
fitting protocol to U/G with the same initialization, maximum allocation and
selection rules; do not give only G a favorable optimizer search. Preserve
epoch zero and unsuccessful checkpoints, and identify every material revision.
Use targeted development evidence, not a broad hyperparameter grid or fresh
assessment outcomes. Freeze the common protocol before the fresh panel.

### 6. Capability-Based Selection And Small Fresh Check: 7D

Use the same fixed development layouts for I, U and G, with no corrective cues,
no exploration and no parameter updates. Reuse I's verified evaluations when
their full simulator/scoring/timing identities match. Initially shortlist each
condition's best validation-KL checkpoint. Additional material repairs may
submit new shortlists within the remaining budget; do not roll out every
epoch. Score four initial-A and four moderate-A layouts per shortlisted
checkpoint. This is a diagnostic selection exercise, not an independent
claim of improvement.

The admission checklist is deliberately behavioral:

- Restoration and no-cue interface parity passed; no data leakage or invalid
  score/action alignment is present.
- Initial-A approach remains useful compared with I on matched layouts.
  Inspect paired task return, each original success/loss and collisions.
- Steering responds appropriately in both directions and can straighten;
  turn counts or teacher agreement alone do not establish this.
- Any moderate-A benefit is shown alongside its initial-A retention trade-off.

Record this checklist and the selected checkpoint explicitly. Prefer a
candidate that preserves the incumbent's development success count and task
return while adding useful steering. Small discrepancies require inspection
of the paired recordings and timing, not a claim of statistical equivalence.
A clear collapse in incumbent capability cannot pass on low KL alone. If
several checkpoints are behaviorally acceptable, choose lowest validation KL,
with earliest ties within the selected fitting protocol. Development outcomes
may motivate the targeted repairs above, but fresh outcomes may not. Record
the evidence for choosing the common fitting protocol and all tried versions.
Sol may report a qualified trade-off rather than invent a guaranteed floor.

If a viable candidate remains, lock both candidates and all decisions before
a **small fresh unassisted panel of eight initial-A and eight moderate-A
layouts**, common to I/U/G. This is 48 episodes, with no learning or cues.
Retain U even if it is weaker: beating U is not enough if G loses to I.
The fresh panel is used once, not to choose prompts, epochs or repair settings.
If neither candidate retains useful capability, omit this conditional panel,
seal the negative development result and explain what remains unresolved.
If a development-selected candidate collapses on the fresh panel, retain its
selection and report failed transfer; do not substitute another checkpoint.
Such a result does not qualify it for a ready-for-online handoff.

There is one fitted initialization per condition. Report paired layout effects
and successes/episodes descriptively; layouts are not independent training
replicas. Do not infer population sample savings, a statistically established
performance floor or a general coaching failure. **No outcome here starts a
1,024-interval online campaign automatically.** The next decision belongs to
the user after the initialization evidence and an explicit forecast are shown.

### 7. Initialization Handoff And Fisher Integrity: 7E

For behaviorally accepted candidates, freeze the representation, copy the
accepted actor into the existing AWAC head interface and fit the twin-critic
LTM with the existing encoded-return initialization policy. Keep the actor
fixed during critic fitting and verify its predictions are unchanged. The
offline observed-return critic seed does not change the subsequent TD/AWAC
algorithm. Do not import obsolete categorical return bins or guidance rewards.

Build the rank-64-plus-residual-diagonal initial **joint-likelihood** Fisher at
the accepted candidate anchor, using every unique original-plus-new training
history with equal weight. No $\pi$ decay, online eviction, or adaptation
weight is used during this construction. Recompute features and frozen local
likelihood quantities at the new accepted parameters; the incumbent's old
Fisher is not assumed valid after representation changes.

Do not combine a reused old archive with the same original observations again:
this is a complete initialization rebuild, not double insertion. Validation,
prompt audits and held-out episodes contribute no Fisher mass. Record IDs,
counts, raw summed diagonals/factors, compression and pre-projection residual
diagnostics. Start future online replay empty with initial evidence already
accounted for once; reset online optimizer/counters. Export sources, parameters,
normalization, cache identities, archive and likelihood settings as one
recoverable handoff. If no initialization qualifies, report that explicitly
instead of exporting a misleading ready-for-online marker.

### 8. Concise Notebook And Visual Evidence

Append a chronological **Phase 3 Fix 7: Incumbent-Preserving Initialization**
section to `numerical_experiment/picar/plan19_results.ipynb`. Open with the
Fix 6 regression and the distinction between imitation and capability. Keep
progress near the top: stage, completed/planned units, active condition,
unique captures/histories, active hours, remaining forecast and pause status.
Refresh after sealed units and about every ten minutes while running.

The visible reading path should contain only:

1. A short motivation and the three-row I/U/G comparison table.
2. A small diagram: verified incumbent -> paired stationary collection ->
   warm-started fitting -> capability checks -> optional fresh assessment ->
   accepted initialization/Fisher handoff. Mark that no online learning occurs.
3. Teacher action coverage and compact train/validation distillation curves,
   separating original-history retention and new directional examples.
4. Matched unassisted task returns and successes/episodes, with I as the
   reference; separate development selection from the fresh panel.
5. One concise outcome/cost table and a short conclusion identifying the
   remaining bottleneck or the initialization ready for further study.

Keep timing components, IDs, full parameter inventories and audit tables behind
collapsed details or artifact links. Use numeric parameter counts, not JSON
cells. Plot Fisher trace allocation/low-rank coverage rather than printing
factor arrays. Do not add empty online-learning curves or unavailable $S$
tables. Report held-out task rewards and imitation losses when defined; never
equate own-target critic loss with a common task-performance measure.

Save camera/top-down videos with exact guidance/status and executed controls.
Keep a few matched, preselected recordings and a collapsed outcome gallery
organized by condition, initial/moderate A, success/failure and provenance.
Target up to three observed examples per group, without extra episodes to
fill a gallery. Distinguish teacher collection from unassisted student tests;
show missing outcomes honestly. There are no medium-curriculum training clips
in a stationary initialization study. Preserve full compact action/event logs.

### 9. Implementation, Recovery And Scope Authority

The implemented entry point is `numerical_experiment.picar_initialization_repair`.
Its current ignored root is
`cache/numerical_experiment/picar/phase3/incumbent-fix7-v6`; the first draft's
`incumbent-fix7-v1` is a sealed diagnostic predecessor, described below.
Reuse existing numerical, simulator,
storage and visualization code; do not mutate frozen prior numerical sources
to make a checkpoint load. Resolve ambiguous source assets explicitly rather
than selecting the first file found. Keep model/archive paths as arguments;
fresh-checkout model download behavior remains supported.

Provide `--resume`, stage selection, status/report and clean-stop commands.
Checkpoint collection session/clocks, instruction ledger, pending labels,
named RNG states, data split, frozen targets, optimizer/minibatch cursor,
accepted checkpoint and partial Fisher accumulation. Halts must not create
extra observations, duplicate fitting steps or restart a partially collected
episode as new data. Record pending work separately from sealed comparisons.
Completed units remain immutable; changed prompts, targets or trainable scope
create new identities. Resume validates only required receipts/payloads and
does not rebuild every historical report or scan all old transaction files.

Fast acceptance tests must cover incumbent forward/control parity, no-cue
context parity, function-preserving STM merge, trainable-scope enforcement,
cache invalidation after representation changes, causal cue/target alignment,
episode-level split leakage, equal per-observation weighting, exactly-once
initial Fisher counting, actor preservation during critic initialization,
and forced resume during collection, fitting and Fisher construction. Test
that reporting does not load a model, train, rescore or alter completed runs.

**Budget-based autonomy amendment (2026-11-28).** The first draft allowed two
prompts, one fitting repair and an eight-hour ceiling. These attempt limits
are superseded by the following authority and the ten-hour ceiling below.
Checks should identify work to do, not create routine approval requests.

- **Software/numerical failures:** diagnose and repair loading, context,
  caching, optimizer, numerical and recovery defects autonomously. Retry the
  affected checks, keep independent work moving, and preserve failed receipts.
  Do not treat an ordinary first failed test as a reason to stop the campaign.
- **Teacher or fitting weakness:** iterate on common prompts before collection
  and on targeted optimizer settings using development evidence. Log each
  material change, its reason, cost and outcome. Version changed scientific
  inputs/code, rebuild affected descendants, and do not silently relabel saved
  observations or resume an incompatible checkpoint.
- **Behavioral discrepancies:** inspect paired trajectories and timing.
  Modest/noisy differences are evidence to interpret, not automatic rejection.
  Clear capability collapse needs a genuine repair; good KL cannot waive it.
- **Allocation:** move unused time between development tasks without asking.
  If a specific repair is more valuable than the optional fresh assessment,
  defer that panel explicitly and finish with development-only evidence.
  Keep at least .5 hours for reporting, integrity checks and a usable handoff.

Integrity and scientific boundaries are not optional: retain the untouched
incumbent, valid provenance, disjoint splits, causal targets, equal unique-data
weighting, matched U/G procedures and the frozen fresh-assessment decision.
Never relax tolerances just to hide a defect, fabricate a source identity,
overwrite completed evidence, cherry-pick layouts, or count rehearsal as new
data. The 512-capture-per-condition collection budget remains unchanged,
apart from natural episode completion. New architecture, trainable scope,
objective/reward changes, extra training data, a full online campaign and
physical robot motion require separate approval.

Escalate only for a needed resource/scope expansion or a genuine unresolved
integrity/external-access problem that prevents meaningful further work.
Otherwise continue autonomously within the budget, without model swapping.
If reasonable repairs cannot produce useful capability, close out with the
localized failure evidence rather than waiting indefinitely for the user or
claiming a ready initialization. Poor performance is a valid result, not an
infrastructure blocker. After fresh assessment begins, no tuning against its
outcomes is authorized; retain failed transfer as an outcome.

### 10. Incremental Wall-Clock Forecast

Fix 6 measured about 38 minutes per 768-capture collection, 6--9 minutes per
frozen-feature preparation, 9--12 minutes per recurrent/next-feature preparation,
and roughly one minute per 12-pass distillation fit. Those observations suggest
that collection, scored rollouts and feature extraction dominate this repair,
not the optimizer. They do not guarantee identical costs under a restored
teacher or different episode lengths. Assume cached model weights on this
node; initial network downloads and time while the node is borrowed are excluded.

| Work | Additional active wall-clock estimate |
| --- | ---: |
| 7A: implementation acceptance, source restoration and interface/rollout parity | 0.75--1.5 h |
| 7B: teacher checks and paired 512-capture stationary collection | 1.0--1.75 h |
| 7C: feature preparation, warm-started fitting and initial fitting repairs | 0.5--1.0 h |
| 7D: development capability checks and conditional 48-episode fresh panel | 1.25--2.5 h |
| 7E: critic/Fisher handoff, report and final audit | 0.5--0.75 h |
| **Baseline scope** | **4.0--7.5 h** |
| Additional targeted development-repair reserve | 0--2.5 h |
| **Total, including any repair reserve used** | **4.0--10.0 h** |

Use a **ten-hour incremental active ceiling**, replacing the eight-hour draft
limit; execution was authorized on 2026-11-28. This includes diagnostics,
failed candidates, development repairs and at least .5 hours reserved for
closeout. The extra allowance buys repair options, not guaranteed improvement
or a requirement to consume ten hours. No prior compute is charged again.
Record interactive implementation/support time separately from instrumented
experiment time and include active checks in the forecast. Reforecast after
7A, after collection and after material repairs. Reallocate optional assessment
time if a promising initialization repair needs it; report that choice instead
of presenting a development-only outcome as fresh confirmation. Beyond ten
hours requires approval, not reuse of Fix 6's unused hours.

Continue the 500 GB strict artifact ceiling with a checked free-space reserve;
target at most 20 GB incremental storage here. Deduplicate images/features and
reuse read-only source data instead of copying full campaigns. Checkpoint
retention must not grow once per optimizer step indefinitely. Archive/cleanup
paths remain arguments. The deliverable is a verified, behaviorally assessed
initialization or a localized failure diagnosis, plus a concise report and
restart/handoff notes. It is not a claim that robotics sample efficiency has
already been established.

### 11. Implementation Record: Teacher Repair (2026-11-28)

Version 1 restored all 580 original histories with the original 515/65 split.
Saved-feature and actor maximum errors were 1.79e-7 and 4.77e-7; adding empty
coaching metadata changed outputs by exactly zero. Old and new interfaces
matched successes and failures on all eight original layouts: initial A 2/4,
moderate A 1/4. Small real-time return differences were retained.

The original navigation prompt and two targeted clarifications then chose
forward in all paired audit scenes, missing all four requested turn cases.
No new training collection or student fit followed. One plausible ambiguity
is that the permanent task was also listed as a current operator instruction.
The separately versioned `incumbent-fix7-v2` tests moving that fixed task into
the common teacher system prompt, retaining all actual operator context/status
events, and adding balanced conditional action examples. Student histories,
model architecture, targets already recorded and the incumbent are unchanged.
This is a prompt/interface repair, not evidence yet that the ambiguity caused
the failures. Version 1 artifacts and a reporting snapshot remain preserved.

The new invocation explicitly records `--prior-attempt` and carries its active
ledger forward: approximately .240 hours were spent in version 1. This is one
ten-hour allocation across versions, not a fresh allowance. Software and
restoration checks are repeated for the new version before new data collection.

Version 2's first revised prompt passed all four requested turn cases, including
both directions, at about .49 seconds per call. U also selected a left turn in
the off-center clear scene, so this did not recreate the earlier constant-left
uncoached policy. In the short paired closed-loop trial both teachers failed;
G nevertheless executed two turn bouts, with 11.38-degree average absolute
steering, versus U's straight driving. Inspection showed G clearing the barrier,
approaching the ball and overshooting a late correction into a wall. This is
evidence of improved instruction following, not navigation mastery. Context
handling and examples changed together, so their individual causal effects
are not isolated. The bounded stationary collections proceed with this common
prompt frozen in both conditions and all scheduled failures retained.

From the checkout root, operational commands are:

```bash
~/.venv/bin/python -m numerical_experiment.picar_initialization_repair status
~/.venv/bin/python -m numerical_experiment.picar_initialization_repair report
~/.venv/bin/python -m numerical_experiment.picar_initialization_repair stop
~/.venv/bin/python -u -m numerical_experiment.picar_initialization_repair --resume --clear-stop --offline
```

The resume command restores the explicitly supplied model override and prior
attempt's ledger from the ignored configuration. Fresh runs still support a
pinned model download by default and `--model-path <model-directory>` as an
optional reuse override. `--stage software|restore|teacher|development|all`
allows bounded implementation/debug invocations; `--resume` reuses completed
units. A development-stage return is for Sol's assessment, not a new user
approval requirement. Sol must inspect retained capability and directional
behavior before running the locked fresh panel. No online campaign follows
automatically.

### 12. Implementation Record: Matched Fitting Repair (2026-11-28)

Version 2 collected 522 captures / 456 histories in U and 515 / 460 in G,
supplementing the same 580 original histories. U's new labels were almost all
forward; G included 59 left, 65 right and 40 stop labels. Equal-weight fitting
and the original/new episode splits were retained. The initial common fitting
protocol selected epoch zero for U and epoch six for G. G's validation KL
fell from 1.513 to .662, but held-out turning agreement was only 3/22.
Both students preserved the development success pattern of I: initial A 2/4,
moderate A 1/4. These are inspected development layouts, not fresh evidence.

A separate fixed-image language diagnostic used three original validation
histories with none/left/right/straighten cues, adding no training data.
G responded to text, but left and right steering nearly coincided. This is
not enough to establish useful instruction following. Before selecting any
fresh panel, version 3 therefore tries Adam .0003 with a 60-pass maximum and
the same validation patience, scope, objective and equal observation weights.
U/G receive the same protocol and start from I again. No new collection is
authorized or performed. Compare protocols first by retained initial-A
capability, then G validation KL, then moderate-A development return; retain
the same earliest-minimum validation checkpoint rule within each fit.

Version 2's orchestration and all 16 units are sealed. Version 3 reuses its
unchanged numerical/data units through pinned receipts, retaining original
producer/configuration identities instead of relabeling them as new runs.
It excludes selection, fresh assessment and candidate-dependent archives from
reuse. The separately archived producer code supports recovery of predecessors.
All 1.967 active hours, including version 1 and the fixed-image probe once,
carry forward into the original ten-hour allocation. The optional fresh panel
has not begun and cannot guide these repairs. The current ignored root is
`cache/numerical_experiment/picar/phase3/incumbent-fix7-v3`.

Version 3's matched lower-rate fit preserved the same development success
pattern but did not improve validation KL (.675 versus .662). Its best G
checkpoint was epoch four; validation patience stopped at eight. No fresh
assessment followed. To test the visible minibatch oscillation rather than
mistake a 60-pass maximum for actual prolonged fitting, version 4 adds one
focused common protocol: **Adam .0001, batch 64, maximum 120 passes, minimum
40, validation patience 20**. The conditional KL, equal-history weights,
targets, trainable scope, splits and earliest-minimum checkpoint selection
are unchanged. Epoch-zero/original retention remains visible. Both U/G get
the same protocol from I, using the same already acquired observations.

The default numerical routine's six-pass/four-patience trajectory is preserved
exactly and tested against explicit defaults; only those two allocation
settings become arguments. Reuse permits this explicitly reviewed producer
hash transition and records old/new numerical hashes, rather than allowing
arbitrary numerical changes. Version 3 and its report are sealed; version 4
inherits both earlier datasets/fits by receipt and carries forward **2.206
active hours**. Current root/default is
`cache/numerical_experiment/picar/phase3/incumbent-fix7-v4`. No extra data,
online learning or extension of the ten-hour cap is introduced.

The version-4 preflight identified a storage-reader issue before its longer
fit began: retained per-epoch states can exceed the legacy 128 MB source-read
bound. It stopped cleanly after software acceptance, without acquiring data
or fitting a candidate. Version 5 adds a **512 MB bounded, receipt-verified,
weights-only reader specifically for distillation states**; other source
read bounds are unchanged. Version 4's 78 seconds are included once in the
carried ledger (2.227 active h). Current execution uses
`cache/numerical_experiment/picar/phase3/incumbent-fix7-v5` with the same planned
larger-batch protocol and unchanged ten-hour ceiling. All preceding artifacts
and producer identities remain available.

### 13. Development Readiness Review Before Fresh Assessment (2026-11-28)

The larger-batch G fit selected epoch 120: validation KL .6114 (from 1.5132),
original-history validation KL .00192, and new left/right label agreement
5/16 and 2/6. U again selected epoch zero. Both retain 2/4 initial-A
development successes, but G lost the incumbent's moderate-A success (0/4
versus 1/4 for I/U). The three fixed-image validation histories also showed
almost no distinction between left and right requests: at most .013 degrees
of commanded steering difference for the longer fit. The cue was introduced
only at the latest decision, so this is an immediate-response diagnostic,
not a test of sustained instructions over several decisions. Text changed frozen
encoder and recurrent features, so the channel was not simply absent. This
does not establish useful directional instruction following.

The automatic initial-A retention screen was never intended as the entire
behavioral checklist. Sol's separately pinned **development-only handoff
review** therefore admits **U only** as a preserved-baseline control, not an
improved navigation policy. **G remains in the preplanned once-only fresh
I/U/G comparison, but cannot receive a ready-for-online export or be promoted
because of a fortunate fresh result.** No further fitting is selected using
fresh data. This is the agreed autonomous readiness decision, not another
experimental treatment or a new success criterion based on fresh outcomes.

Version 6 changes only orchestration/admission and reporting; it reuses every
sealed numerical/data/fitting unit and the fixed-image probe by receipt.
The review embeds candidate identities, diagnostic receipts and reasons in
the resolved configuration before fresh assessment. Resumption must preserve
that identity. Version 5 and its report are sealed; its 19.20-second probe is
charged exactly once. **3.032 active hours** carry forward into the same
ten-hour cap. Current root is
`cache/numerical_experiment/picar/phase3/incumbent-fix7-v6`. Rebuild the joint
critic/Fisher handoff only for U if it retains useful capability on the fresh
panel; otherwise preserve the failure without a ready marker. No online
campaign, category B or physical robot motion follows automatically.

### 14. Fresh Assessment And Interpretation (2026-11-28)

The locked fresh panel is complete, with no learning, cues, exploration or
post-result tuning. Each condition used the same eight layouts within each
environment; initial and moderate A used different seed panels.

| Initialization | Initial A successes | Moderate A successes | Handoff status |
| --- | ---: | ---: | --- |
| I: untouched incumbent | 1/8 | 3/8 | Reference |
| U: uncoached continuation | 1/8 | 3/8 | Preserved-baseline candidate |
| G: coached continuation | 2/8 | 2/8 | Withheld before fresh assessment |

U selected epoch zero and matched I's success/failure sets exactly. G rescued
one initial-A layout but lost one incumbent moderate-A success; it retained
the remaining baseline successes. Its paired mean task-return changes against
I were +12.47 on initial A and -12.16 on moderate A. This is a fragile
initial-A lead alongside a generalization trade-off, not a clear broad
navigation win. There is one fitted initialization per condition, not a
population of independently trained replicas. No sample-saving claim follows.

A descriptive artifact review is consistent with a leftward steering bias:
eight of G's sixteen fresh episodes had net leftward heading changes above
0.5 degrees, with no comparable net rightward change. I/U stayed within about
0.3 degrees of their starting heading. The rescued layout needed a leftward
correction; the lost moderate-A layout needed a rightward correction but G
turned left. The paired recordings show these contrasting cases. This does
not prove a general inability to learn steering, and the language probe tests
new cues at one decision rather than sustained instructions.

The preservation repair succeeded on these panels. Useful coached navigation
remains unresolved despite improved imitation fidelity. U's fixed-actor
critic initialization and rank-64-plus-residual-diagonal joint Fisher are
complete. Its archive contains exactly **830 unique training histories**
(515 original + 315 new); 206 validation histories were excluded, with no
episode leakage or initial $\pi$ decay. The actor-preservation check passed.
An independent recomputation matched the raw summed Fisher diagonal exactly;
the compressed diagonal's relative error was $7.07\times10^{-7}$.
These checks establish numerical/provenance integrity, not a claim that the
critic or population Fisher has reached statistical optimality.

All **32 units** are sealed. The recorded active-compute ledger is **3.885 h**
across all Fix 7 versions, including failed diagnostics and both fixed-image
probes once; post-run CPU checks/reporting add a few minutes. The six version
directories occupy about **4.14 GB**, below the 20 GB incremental target and
500 GB experiment artifact ceiling. The independent audit verified 53
completion receipts/checkpoint payloads, 30 fresh videos and all 68 historical
notebook cells. Mathematical-overview content is unchanged. The final notebook
keeps selected results prominent and earlier fits, full receipts and critic
health plots in collapsed details.

After completion, a metadata-only CLI safety correction made completed
`--resume` readback strictly read-only and prevented an existing reuse index
from being overwritten before configuration validation. It neither reran the
experiment nor changed numerical methods, settings or completed artifacts.
The executed V6 producer remains archived in its software unit; all numerical
source hashes remain unchanged. Tests verify that completed readback never
loads the model/source data, preserves file contents and modification times,
and rejects incompatible overrides. The frozen completion summary is returned
unchanged. The closing suite passed **171 targeted tests**. G cannot be
promoted from these fresh results. Phase 4, category B
and physical robot motion remain deferred.

<a id="plan19-phase3-fix8"></a>

## Phase 3 Fix 8: Timely Geometric Coaching And Learning (Authorized, 2026-11-29)

**Status:** execution authorized on 2026-11-29; implementation and acceptance
checks are underway. The immutable results and execution record are appended
below as work progresses.
Astra authors the design; Sol implements, improves the coach using development
evidence, and executes the complete sub-phase under an **eight-hour incremental
active wall-clock ceiling**. Protect **4.75 hours for two complete G learning
trajectories** and **0.5 hours for closeout**. Preserve all preceding results.
This is a G-only repair followed by online learning in A. Phase 4, category B,
physical robot motion and edits to `mathematical_overview.ipynb` remain deferred.

### 1. Motivation And Research Question

The objective remains statistically efficient continual learning with limited
data and compute. Useful demonstrations and timely instructions are prerequisites
for testing whether the student can acquire navigation skills with those
resources. Fix 7 preserved incumbent behavior but did not establish improved
unassisted navigation. Reviewing its recordings exposed weaknesses in the
teaching process that imitation loss and one-step instruction-following checks
had not captured.

G's collection delivered 62 cues in 29 of 36 episodes. Its saved successes were
mostly straight approaches; none of the three recorded collection successes
established successful corrective steering. In one failure, the coach said
to drive straight with 10.7 degrees of target-heading error, withheld guidance
during simulator seconds 8--12, then requested a turn at 12.32 seconds with
the ball already 68 degrees to the left. Another recording did contain an
early barrier-avoidance instruction and an executed turn, so useful instruction
following is possible. These inspected examples are diagnostic evidence, not
a representative estimate of coaching quality.

The four-second gates originated in Fix 6's adherence-reward design. After
that reward was removed, the gates and ordinary within-window replacement
restriction remained. With roughly one action per second, short episodes,
and appreciable command latency, they can withhold corrections or preserve
obsolete advice through several actions. The fixed 12-degree turn threshold
also permits approaches that miss the target. The prior outcome therefore
does not establish an inability to learn from good guidance.

**Question:** does timely, geometrically useful text coaching, combined with
incumbent-preserving initialization and the calibrated FD+TD learner, produce
better navigation that persists as guidance fades to zero? This phase includes
both coaching development and subsequent learning. It is not solely a coach
audit, a new FD treatment comparison, or a powered claim of sample savings.

### 2. Conditions, Starting State And References

| Role | Treatment and use |
| --- | --- |
| G: repaired coaching | New per-action geometric text, improved stationary demonstrations, warm-started distillation, then two independent online streams with tapering guidance |
| Incumbent I | Read-only pre-online Fix 5A initialization, restored and verified in Fix 7; source of useful behavior and development reference |
| Historical U / FD+TD | Existing Fix 5A/6/7 results, labeled with their initialization, sampling and evaluation differences; no new U learning trajectory |

Start G from a copy of the verified **pre-online incumbent I**, not the
withheld Fix 7 G checkpoint or a favorable post-learning endpoint. Reuse its
original initialization observations and split by pinned receipts. New coached
observations supplement them. Fix 7 U's handoff is a separate artifact with
additional uncoached evidence; do not silently substitute it for I.

Keep the calibrated `td_fd` recipe from Fix 5A/6: EWC rank 64 plus residual
diagonal; replay capacity 256; replay batch 64 plus the current observation;
four rounds and three inner steps; learning rate .001; ridge .1; archive
adaptation weight .025; target rate .05; AWAC temperature 1; action/critic
variances 16/16; exploration standard deviation 2; FD strength
12.142951965332031, FD step .01 and four integration draws. Resolve and verify
these values against the sealed selection. Online training remains restricted
to actor/twin-critic heads: 2,209 LTM and 263 rank-one STM parameters under the
existing architecture. Qwen, its adapters, the projector and LSTM are frozen
online. The broader offline distillation scope is specified below.

Retain the six-example frozen Qwen width evaluator and signed-square task
reward, with no adherence judge or bonus:

$$
r_t=\Delta t_t(.01q_t^2-.04)+b_t|b_t|,\qquad
\widetilde r_t=r_t/10,
$$

where $q_t\in[0,10]$ and $b_t\in\{0,+10,-5,-1\}$ retains the existing terminal
meaning. No geometric reward, direct planner action substitution in learning,
extra transformer tuning, rank search, LFU or adaptive $\pi$ is introduced.
The frozen-reference AWAC likelihood and retirement-only EWC insertion remain
as specified in Fix 5/5A; initialization still uses equal unique-data weights.

Existing baselines save compute but are not automatically matched controls.
Reuse saved evaluations only when checkpoint, inputs, simulator, scoring and
inference identities match. Otherwise show historical comparisons descriptively.
New pre/post evaluations of G measure its progress conditional on its starting
state; they do not isolate coaching from additional data, fitting and online
learning. Sol must not add a new U campaign to strengthen attribution.

### 3. Per-Action Guidance And Continuous Curriculum

Preserve Fix 6's acquisition-based schedule exactly. Let $n$ be newly acquired
online intervals in the current stream, $N=1024$, $x=n/N$, and define

$$
H(z)=\begin{cases}
0,&z\leq0,\\
6z^5-15z^4+10z^3,&0<z<1,\\
1,&z\geq1.
\end{cases}
$$

During stationary initialization, hold initial A fixed and use guidance
probability .5 at every teacher decision. Reset the online acquisition clock
after initialization. During online learning, use

$$
p_G(n)=\tfrac12\left[1-H\!\left(\frac{x-.125}{.625}\right)\right],\qquad
d(n)=H\!\left(\frac{x-.125}{.75}\right),\qquad
\sigma_A(n)=1\,\mathrm m\,(.5)^{d(n)}.
$$

```text
Stationary initialization          Online acquisitions n / 1024
initial A, guidance p = .50        0       .125          .75    .875      1
                                  |--------|-------------|------|--------|
Guidance availability             .50      smooth fade   0---------------
Barrier spread                   1.0 m    smooth narrowing      0.5 m----
Student acts and learns            continuous learning through final leg
Held-out assessments              unassisted at every checkpoint
```

Thus the first 128 online intervals retain .5 availability, it decreases
smoothly to zero by interval 768, and the final quarter is unassisted. Barrier
difficulty reaches this phase's moderate-A endpoint at interval 896. Replay
visits, optimizer iterations, episode count and compute time never advance
these schedules. Episodes reset physical state, not the online curriculum.

Draw **one Bernoulli gate per policy decision/action**, with probability at
that decision's acquisition count and a separately named RNG. Initialization
uses the same action-level mechanism at fixed .5. A false gate supplies no
new advice; a true gate permits one current cue or a recorded abstention.
Never redraw until a gate succeeds, resample after seeing the action/reward,
or choose gates based on whether a situation appears difficult. Record actual
availability and delivery fractions separately from the prescribed probability.

Use one-action semantics: "For the next action, ...". Reassess geometry at
every decision and allow ordinary steering/straightening changes between
actions. Remove the four-second window and safety-only replacement restriction
from the new protocol. The permanent task remains in context; previous advice
may remain explicitly inactive history. A false gate must not inherit an
active instruction from the preceding action.

Bind each cue to the specific decision and resulting command receipt. Publish
before constructing the image/language history consumed by inference. Because
the execution pipeline is delayed, a cue's response opportunity belongs to
that command's actual execution, not an arbitrary one-second expiry that can
precede its arrival. Distinguish issue, observation, generation, receipt and
execution times. Retries/resumption retain the same gate and identity. A
pre-cutoff command that executes after $n=768$ remains labeled as coached;
do not issue new cues at or beyond the cutoff or mislabel pipeline spillover
as unassisted behavior. Independent robot safety/fallback remains active.

### 4. Improving The Geometric Coach

Keep privileged simulator geometry confined to the external coach and reader
diagnostics. The policy receives only the issued text through its normal
causal context. No coordinates, route features, geometric scores, top-down
images or future simulator states enter actor/critic inputs or reward labels.

Sol should improve the existing compact controller in these five areas:

1. **Approach alignment.** Replace the broad angular permission to drive
   straight with a predicted intercept/miss-distance check. From the predicted
   pose when the next command takes effect, project the chassis trajectory
   toward the target. A straight approach must intersect the simulator's actual
   target-contact region with suitable tolerance and a clear vehicle corridor.
   Use chassis orientation, not camera pan or image centering. Derive distances
   from shared geometry; do not introduce another arbitrary success radius.
2. **Latency-aware advice.** Predict motion under the currently executed
   controls until the next command is expected to take effect, then evaluate
   the proposed action over its actual hold duration. Recorded collection
   showed roughly one-second capture-to-command delay despite about .5-second
   inference. Use the complete pipeline timing, with a bounded uncertainty
   margin, rather than equating inference duration with command latency.
3. **Action-sized steering.** Compare feasible next actions, including
   straightening and stopping, to avoid maintaining a full turn after useful
   alignment has been achieved. Use concise templates such as "For the next
   action, steer left while moving forward." Give a clear straighten cue when
   appropriate; keep high-level route intent separate from immediate steering.
4. **Reachable route progress.** Choose waypoints ahead of the vehicle along
   a feasible route, advance past reached/passed waypoints, and recover from
   overshoot without steering back toward an obsolete waypoint. Preserve the
   passing side when viable, but allow replanning when the current state makes
   that route infeasible. Respect turning radius and full vehicle clearance.
5. **Executable maneuvers.** Use the same calibrated control map and durations
   as the real policy. Extend the existing short swept-footprint checks with
   a bounded look-ahead over a small set of maneuver sequences if useful.
   Account for walls, barriers, braking and safe reverse motion. A clear
   straight ray or a desirable heading alone does not establish a feasible
   maneuver. Abstain if the geometric model cannot support reliable advice.

A small deterministic search over one to three subsequent actions is a
permitted implementation choice; a new navigation framework or large planner
search is unnecessary. Sol may adjust thresholds, look-ahead and cue wording
from development evidence within the preparation allowance. Log the reasons
and before/after examples. Account for geometric planning latency itself.
Text cues still leave Qwen/student action selection intact, including the
probability-weighted control vector already used by this experiment.

### 5. Bounded Implementation And Coaching Development: 8A

Use the first **1.25 active hours** as the initial allocation for implementation,
focused tests and coach/teacher trials. It can exchange time with 8B within
their combined 2.75-hour allowance. Build resumability and reporting before
long collection. Resolve the known gallery bug: collection summaries can have
nonempty `episodes` alongside empty `evaluations`; the report must not drop
those episodes by assuming every summary is an evaluation panel.

Choose a small development panel with both target-offset directions, straight
approaches that would miss, left/right obstructed passages, overshoot and
near-wall states. Include the inspected failures as labeled development cases
and additional preselected layouts. Run complete short episodes at the actual
control cadence and modeled latency, not just isolated turn commands or a
faster diagnostic controller. Separate two checks:

- **Geometric execution:** directly execute recommended calibrated maneuvers
  in diagnostic-only simulator runs. Verify that following the advice can
  approach the target, negotiate the barrier and straighten. These runs create
  no demonstrations, replay evidence or Fisher mass. An always-available coach
  can isolate maneuver quality; also inspect the intended .5 availability
  with an explicitly specified fallback on unguided decisions.
- **Frozen Qwen interpretation:** run the same short layout panel with Qwen
  choosing actions from the actual images/history and per-action text. Inspect
  delivered instructions, action receipts, measured yaw and task outcomes.
  The unguided action is Qwen's own choice. Compare the two stages to locate
  geometric versus interpretation failures; equal layout seeds do not make
  their action-dependent observations identical.

Use task return, success, collisions and complete recordings to assess whether
advice is useful. A useful detour need not increase the next image's width
score. Scored Qwen trials use the unchanged evaluator; geometric clearance and
progress are diagnostic quantities, not substituted task rewards. Bound new
reward inference and record its cost. Cache compatible inputs and reuse
previous receipt/parity checks where their dependencies are unchanged.

Sol may repair ordinary software defects, missed corrections, bad waypoint
progress and confusing prompts without another approval request. Spend effort
where the recordings show a defect, rather than sweeping many configurations.
Do not require perfect navigation or a statistically significant development
improvement before learning. Freeze the chosen coach, teacher prompt, timing
contract and configuration before collecting the new initialization dataset.

### 6. Incumbent-Preserving Initialization: 8B

Allocate **1.5 active hours** initially. Restore I by its verified receipt chain.
Retain the 580 original histories and their original 515/65 training/validation
split; append **512 new G captures**, finishing the current natural episode and
recording the actual overshoot. Collection remains stationary initial A, with
per-action .5 availability and frozen Qwen choosing every demonstration action.
Preserve failures, unguided decisions and all teacher targets. Do not select
episodes for fitting because their advice or outcome looks favorable.

Split new episodes by a frozen named 80/20 hash rule. Reuse Fix 7's equal-weight
original-plus-new distillation objective, with no cross-episode split leakage
or uncorrected directional oversampling. Refit projector, LSTM and action-head
LTM offline, with a frozen transformer and neutral, fixed STM contribution.
If a source adapter contributes nonzero output, use the tested function-preserving
merge before neutralizing it. Keep original and new fitting/validation metrics
separate and show left/right/straight behavior, not just aggregate KL.

Use the tested Fix 7 larger-batch protocol as a starting option (Adam .0001,
batch 64, maximum 120 passes, minimum 40, patience 20), retaining epoch zero
and earlier selected states. Sol may make targeted numerical fitting repairs
within the preparation allocation; no new architecture or objective is added.
Select on development retention, directional behavior and validation KL before
fresh assessment. Use a compact initial-A/moderate-A development panel; reuse
the incumbent's compatible saved development references. Fresh layouts never
select epochs, coach settings or fitting repairs.

Preserve useful incumbent capability. If epoch zero is the best defensible
choice, explicitly record that distillation added no established benefit and
continue the G online experiment from that preserved state. Modest/noisy
development regressions can be reported as a qualified trade-off; a clear
collapse is not excused by low imitation KL. No fresh performance result may
retroactively change this choice.

Freeze the accepted representation, copy the actor into the calibrated AWAC
head interface, and fit the twin-critic initialization without changing that
actor. Rebuild the joint-likelihood rank-64-plus-diagonal Fisher at the accepted
anchor using every unique original-plus-new training history equally. No
initial $\pi$ decay, no validation/audit evidence and no duplicate old archive
insertion. Retain raw summed diagonals/factors/counts, compression diagnostics
and actor-preservation checks. Start online replay empty; count initialization
evidence once. Cache semantic features using full causal image/action/language
identities and recompute recurrent features after their parameters change.

Freeze this one initialization and the complete online protocol before 8C.
The two subsequent streams share it; this phase does not purchase two separate
initialization datasets or establish variability across initializations.

### 7. Two Complete G Learning Trajectories: 8C

**Reserve 4.75 active hours for this stage.** Run two predeclared fresh stream
seeds, each reset to the accepted initialization and followed through
$N=1024$ new online intervals with natural episode completion. Do not shorten
the horizon, omit the unassisted tail, or spend this allocation on continuing
coach refinement. Use fresh named randomness for layouts, gates, exploration,
replay and numerical integration. Preserve sample counts, physical clocks and
actual endpoint overshoot. The student controls the robot throughout online
learning and receives only the scheduled text assistance.

Use the unchanged FD+TD updates, reward-ready episode admission, replay and
sleep/drain behavior. Repeated replay or offline updates are optimization
exposures, not new observations. Only retired online observations enter EWC;
STM FD remains active and recalculated under the existing implementation.
Record post-update EWC and FD contributions so another zero-at-anchor metric
cannot masquerade as lack of regularization.

Keep the Fix 6 assessment structure: nominal checkpoints
$n=0,256,512,768,1024$, four fixed held-out layouts each for initial A and
moderate A, extending to eight per environment at the endpoint. Use new
predeclared evaluation seeds; reuse the first four within each environment
for longitudinal curves. Panels are common across streams. Identical $n=0$
evaluations may be reused by exact receipt rather than rerun or counted twice.
Store the actual acquisition checkpoint if episode completion delays a panel.
All assessments disable exploration, guidance and learning, with clean episode
and instruction state. Record visual task rewards and defined held-out losses.

No full extra development learning trajectory is included. Once 8C begins,
performance does not trigger prompt/coach/hyperparameter tuning, favorable-seed
replacement or early stopping to declare significance. A discovered software
defect receives a versioned correction with affected results clearly identified;
it cannot be silently repaired inside a supposedly unchanged trajectory.

### 8. Metrics And Human-Readable Notebook

Append a concise chronological **Phase 3 Fix 8: Timely Geometric Coaching And
Learning** section to `numerical_experiment/picar/plan19_results.ipynb`. Open
with the timing/alignment failures and the schedule diagram above, rendered
as a figure with an acquisition axis. Keep the historical sections intact.
The top progress panel must show preparation versus the protected learning
allocation, completed trajectories out of two, current acquisitions out of
1,024, charged hours, remaining forecast and pause/completion status. Update
after sealed units and approximately every ten minutes during execution.

Keep the visible scientific story to a few figures and compact tables:

- Coach development: a small before/after table of complete task outcomes,
  with geometric execution and Qwen interpretation clearly distinguished.
- Initialization: original/new validation KL, directional agreement and
  retained capability; compact Fisher/count diagnostics in collapsed details.
- Learning: per-stream and mean unassisted task return/success for initial A
  and moderate A against unique online acquisitions, marking $n=768$. Include
  training return and data-loss trajectories, explicitly labeling their
  exploration, guidance and changing-distribution context. Define held-out
  NLL targets; own-target TD/NLL is not a common navigation-performance score.
- Guidance and motion: prescribed availability, empirical enabled/delivered
  fractions, cue-to-execution delay, and executed steering/yaw over progress.
  Distinguish helpful route correction, ignored advice and missing advice
  through selected visual examples rather than equating turn count with skill.
- One endpoint table with successes/episodes, mean task return, collisions,
  change from G's own initialization, acquired data and active compute. Include
  historical references with explicit provenance and comparability notes.

Report budget-averaged unassisted return over acquisitions and final capability
alongside initial-A retention. Show each stream; do not hide one weak trajectory
inside an average. Two streams share one initialization, and repeated panels
or many frames do not increase the number of independent training replicas.
Layout-based uncertainty, if reported, is conditional on the fitted agents and
must preserve paired layouts/repeated checkpoints. Do not claim population
learning superiority, equivalence, or a powered null result from this scope.
Historical differences do not establish a causal coaching effect. A sample
savings or $S$ estimate requires compatible observed learning curves and a
common attained capability; do not manufacture one from this G-only repair.

### 9. Guided Training Recordings Are Required Output

Put an **Inspect Guidance** gallery beside the new learning plots, not only
at the end of audit details. Fix and test the collection-versus-evaluation
episode reader before collection begins. Encode/link recordings as units
finish so the user can inspect teaching during execution. The notebook itself
only reads artifacts; it does not train, render expensive video, rescore rewards
or repair completed runs.

Use rendered HTML `<details>` groups in notebook output, following Fix 5:
**provenance (teacher collection / student training / unassisted assessment)
-> G -> difficulty (initial / medium / final) -> success / failure**.
Teacher collection is stationary initial A only. Training difficulty groups
remain $d\in[0,.1]$, $d\in[.4,.6]$ and $d\in[.9,1]$; show actual episode start/end
difficulty. Final refers to the moderate-A endpoint of this phase, not B.
Final training normally has zero guidance; never add cues just to fill a group.

Target up to three observed successes and three failures per applicable group
in stable seed/episode order, using only scheduled episodes. Keep a small,
preselected set regardless of outcome. Also highlight up to three first-occurring
episodes with delivered left/right or barrier corrections, so straight-drive
successes cannot exhaust the visible guidance examples. A clip can serve both
groups without duplicating its media. Label these selections descriptively;
they do not estimate success or coaching-quality rates. Show unavailable
outcomes honestly and retain full compact action/event logs for every episode.

Each synchronized camera/top-down recording must display the exact text,
target decision, availability gate/probability, instruction status, issue and
execution times, geometric reason, requested and executed controls, and task
reward. Clearly distinguish "guidance unavailable", "available but abstained",
and "unassisted assessment". Inactive text must not look like a current command.
Label delayed reward annotations as retrospective. Preserve original frames,
snapshots and bounded before/after strips around delivered cues. Top-down views
and privileged annotations remain for readers only. Keep captions concise,
wrapped and visible; no large JSON tables or uncollapsed lists of every episode.

### 10. Recovery, Budget And Sol's Authority

Implement a separately versioned entry point or mode, proposed root
`cache/numerical_experiment/picar/phase3/coaching-fix8-v1`. Document its concrete
commands once implemented; do not imply a draft CLI already exists. Reuse the
existing incumbent-restoration, fitting, AWAC, artifact and video components.
Keep software dependencies inside this checkout or declared packages, and
retain pinned model download defaults with optional explicit model-path reuse.

Provide `--resume`, status/report and graceful-stop support. Checkpoint decision
IDs, gate RNG/results, curriculum clock, route progress, cue lifecycle,
asynchronous inference/receipts, simulator state, data split, optimizer cursor,
replay/retired IDs, partial Fisher accumulation, evaluation cursor and budget
ledger. Restart must not redraw a gate, replay a physical action as new evidence,
duplicate archive insertion or reset the curriculum. Completed artifacts stay
immutable. Changed coach/prompt/model settings receive new source identities
and affected descendants are recomputed; compatible predecessors are reused
by receipt without scanning/rebuilding the whole historical archive.

Add focused tests for action-level gate reproducibility and resume, exact
taper endpoints, no active cue on unguided decisions, delayed command ownership,
ordinary correction/straightening, missed-target and passed-waypoint cases,
wall/reverse checks, causal cache separation, immutable reuse and gallery
inclusion of collection episodes with empty evaluation lists. Retain inherited
Fisher, equal-weight initialization and retirement tests. A tiny simulator
smoke is part of implementation acceptance when execution is authorized.

| Stage | Initial active wall-clock allocation | Budget rule |
| --- | ---: | --- |
| 8A: software and bounded coach/teacher development | 1.25 h | Exchangeable with 8B |
| 8B: stationary G collection, fitting and initial Fisher | 1.50 h | 8A + 8B at most 2.75 h |
| 8C: two full G learning trajectories, scoring and assessments | 4.75 h | Protected learning allocation |
| Reporting, integrity checks and restart/closeout notes | 0.50 h | Reserved |
| **Total** | **8.00 h** | **Incremental ceiling across all attempts** |

This is a resource allocation, not a promise of convergence or statistical
power. Fix 6 measured 2.22--2.31 hours per complete G path with roughly 1,024
acquisitions and scored panels. Fix 7's G 515-capture collection took .437 h,
frozen semantic-feature preparation .168 h, and the first distillation fit
.023 h; accepted recurrent features, critic/Fisher work and development checks
also cost time. Per-action language histories may change those timings.
Profile promptly and show the revised forecast before 8C.

Count implementation/support work, diagnostics, failed attempts, learning,
scoring and reporting in the same eight-hour active ledger, recording components
separately without double-counting overlapping work. User pauses/node borrowing
do not consume it. Cached weights are assumed for this node. Keep the 500 GB
strict artifact ceiling and a checked free-space reserve; target at most 20 GB
incremental data with deduplicated images/features and bounded checkpoints.

Sol may autonomously fix software and improve geometry, wording and offline
optimization using development evidence within 8A/8B. Use failed checks to
identify repairs, not routine requests for user review. Freeze the best valid
candidate and proceed despite imperfect performance; useful learning evidence
is the priority. Targeted tests must protect provenance and numerical meaning,
but there is no requirement for a perfect coach, an initialization success
quota or a development significance threshold.

Protect the 4.75-hour learning allocation and two-trajectory target. Preparation
cannot consume it through further refinements, broader grids or extra datasets.
Keep enough preparation time for a valid initialization, reusing verified
components rather than restarting historical audits. Do not silently shrink
the curriculum, replace a weak seed, add a learner condition or exceed eight
hours. If a genuine integrity defect or measured cost overrun prevents the
agreed scope, preserve resumable state and report the exact unfinished work;
the fixed ceiling takes precedence over claiming completion. Checkpoint before
the reserve is exhausted and keep partial results labeled incomplete.

Once implemented and authorized, the campaign must run without interactive
model swaps or routine approval gates, including in a detached session if
needed. Finish with a concise conclusion separating quality of teaching,
distillation, guided student behavior and unassisted learning, and identify
which remaining limitation the recordings actually support.

### 11. Implementation Record (2026-11-29)

The implementation is `numerical_experiment.picar_timely_coaching`. It adds
per-decision gates and command-owned cue metadata while retaining the existing
FD+TD loss and update implementation. A default-preserving factory hook in the
legacy trajectory supplies the new coach; the media renderer has an explicit
per-action branch identifying the executed action's advice. Prior artifact
producers remain archived with their immutable runs.

The new geometry uses categorical maneuvers that frozen Qwen can actually
request, rather than assuming a text cue produces a fractional steering mixture.
It predicts the full command delay, tests a straight intercept, and searches
short feasible maneuver sequences when a correction is needed. Initial CPU
geometry tests and action-gate recovery tests pass. These are development
diagnostics, not new demonstrations or a learning outcome.

From the checkout root, the concrete operational interface is:

```bash
~/.venv/bin/python -m numerical_experiment.picar_timely_coaching status
~/.venv/bin/python -m numerical_experiment.picar_timely_coaching report
~/.venv/bin/python -m numerical_experiment.picar_timely_coaching stop
~/.venv/bin/python -u -m numerical_experiment.picar_timely_coaching --resume --clear-stop --offline
```

Fresh runs download the pinned model by default; `--model-path <model-directory>`
is an optional explicit local reuse override. Resume restores a supplied model
override from its ignored resolved configuration. `--stage software|coach|initialization|all`
supports bounded execution; no model swap or user review is needed between
these stages. `--support-seconds` records cumulative active support work across
invocations, taking only the increase to avoid double charging a resumed call.
The canonical root is `cache/numerical_experiment/picar/phase3/coaching-fix8-v5`.
Check its progress and live processes before resuming; never start a duplicate.

Version 1 passed incumbent parity and sealed its geometry diagnostic. On six
preselected cases, legacy four-second/.5 guidance had one success and four
collisions; timely guidance reached six successes with no collisions at both
full and .5 availability. These are development controller checks, not Qwen
or student learning results. A first Qwen collection check stopped after ten
diagnostic captures when float32 history time rounded below the same cue's
double-precision publication tick. Version 2 corrects only identical-float32-tick
receipt matching; a distinct future simulator tick remains an error. Tests
cover both cases and verify rejection cannot insert an invalid action receipt.
All V1 artifacts remain preserved, and V2 carries its complete active charge
through `--prior-attempt` rather than starting a fresh eight-hour allowance.

Before scientific collection, V2 was checkpointed to address a second recovery
edge case: the legacy pre-inference callback could draw a new gate while an
earlier inference job was still pending. V3 records every accepted action
receipt but draws advice only when a new inference job can be submitted,
including during snapshot quiescence. Four focused tests cover pending jobs,
quiescence and the ordinary new-decision path. V3 carries V2's cumulative
ledger (already including V1); no charge or failed diagnostic is discarded.

V3's first live Qwen trial reached the ball after multiple steering corrections
(22 captured intervals, task return about 69.18). Finalization then correctly
rejected two different source descriptions for the same recording: early
corrective selection preceded the legacy finalizer's difficulty metadata.
V4 sets those final fields before either media publication. A regression test
exercises both publications against the actual immutable source writer.
The V3 successful diagnostic and all its original media remain preserved;
it is development evidence, not an initialized-student or online result.
V4 inherits the cumulative V3 ledger and retains the same protected learning
allocation. No reward or learner mathematics changed in these repairs.

V4 stopped at 328 stationary-collection captures when Qwen produced the invalid
action `reverse-forward`. A diagnostic replay reproduced it; a schema reminder
then produced `reverse-straight`, also invalid. V5 keeps ordinary valid teacher
generation unchanged, adds one recorded format retry, and finally restricts
Qwen's own scored choice to the existing eight-action alphabet if both generated
answers are invalid. This is output-interface recovery, not privileged geometric
action substitution, a fabricated stop, or a new learner/reward. Its raw texts,
scores and elapsed time remain in teacher diagnostics. Four focused tests and
an actual GPU replay exercise these paths, including propagation of genuine
model/input failures rather than mislabeling them as format errors.

The incomplete V4 collection and its `report-snapshot.ipynb` are preserved.
V5 restarts the named collection seed with its newly frozen producer instead
of silently treating the partial V4 data as identically generated. It inherits
V4's full ledger and all preceding charges; roughly one active hour had been
spent at this point, within the 2.75-hour preparation allowance. Both protected
online trajectories remain authorized and unchanged.

Reporting-only additions show the actual collection target (512, not 1,024),
retain a small explicitly historical endpoint reference with pinned source
hashes, and provide explicit saved-JSON cue-timing reduction. This postprocessing
does not train, rescore rewards, or mutate completed scientific units; the
notebook reads the resulting small summaries rather than scanning event logs.

An inherited media-quota issue shares success/failure counts between training
and evaluation, leaving some requested training groups without MP4s despite
retaining their original frames and event journals. The bounded CPU entry point
`numerical_experiment.picar_timely_media` completes the same first-three
provenance/difficulty/outcome selections in separately sealed derived-media
units under `reporting/media_runs`. It performs no policy inference, reward
rescoring, learning or new trials, and never writes into the scientific units.
The report overlays these explicitly labeled derived links; its integrity audit
checks their completion receipts and hashes too. This changes presentation
coverage only, not the frozen numerical producer or experimental scope.

The first full stream measured **2.539 active hours**, above the earlier
2.22--2.31-hour reference. Because the reporting, testing and media machinery
has already been prepared during GPU execution, Sol may reclaim **at most
15 minutes of the initial 30-minute closing reserve** if the ordinary 7.5-hour
stop interrupts the approved second stream or final audit. The absolute
eight-hour ceiling is unchanged; at least 15 minutes remain for closeout.
There are no extra trajectories, changed horizons, retuned parameters or
post-inspection selection decisions.

The recovery-only entry point is `numerical_experiment.picar_timely_finish`.
It first verifies the unchanged G-only scope and all frozen numerical hashes,
then resumes the same run identity with only the operational stopping guard
changed to 7.75 active hours. It cannot activate on a running campaign, a new
experiment, an ordinary user pause, or an exhausted budget. Once activated,
its recorded protocol supports reboot recovery under the original run lock;
an explicit `--clear-stop` is required to resume a user pause. Its archived
producer and small protocol record are presented in the notebook if used.

### 12. Resumption And Budget Checkpoint (2026-11-30)

Following an unannounced node reboot, V5 resumed from its verified second-stream
checkpoint without charging the borrowing interval. All 126 frozen numerical
sources matched; the focused acceptance suite passed 199 tests. No learner,
reward, curriculum or initialization setting changed during recovery.

Both learning streams finished: 1,031 and 1,032 acquired intervals, including
natural episode completion. The ordinary 7.5-hour guard stopped during the
second endpoint panel. The documented closing-reserve wrapper then continued
the same identity and saved 15 of that stream's 16 final test episodes before
its 7.75-hour guard checkpointed the simulator transaction (ledger 7.76066 h).
Only the last moderate-A test episode and final campaign sealing remain;
no additional training or new seed is required. The GPU worker has exited.

This is **not a completed two-stream result**. The notebook labels the second
endpoint provisional and does not pool it with sealed results. Initial-A
endpoint success is 1/8 in each stream; on the common four layouts the second
stream's intermediate 2/4 success fraction returned to 1/4 at the endpoint.
Common-four moderate-A success stayed 1/4 in both streams. These observations
do not demonstrate a persistent unassisted-navigation improvement.

A separately sealed partial audit verifies 20 completed payloads, both pending
recovery checkpoints, the 126 numerical source hashes and archived producers,
and unchanged theory and historical notebook cells. The current report source
is archived with that audit; 41 reporting/media/finish tests passed, including
the added explicit incomplete-endpoint regression. A request to reallocate up
to five more closing-reserve minutes, still inside the eight-hour absolute cap,
is pending rather than silently assumed. Earlier artifacts and operational
protocols remain intact.

**Subsequent decision (2026-11-30):** after initially allowing a few more
minutes, the user's later explicit reply selected keeping the current reserve
and leaving the endpoint resumable. That latest instruction takes precedence.
No further worker was started and no numerical or resume code was changed;
the single remaining test episode and campaign sealing are deliberately
unfinished, with all checkpoints and existing results preserved.

### 13. Authorized Final-Case Completion (2026-11-30)

The user clarified that the keep-reserve answer was a VS Code client
eccentricity and explicitly authorized finishing the remaining case, allowing
a few more minutes (up to fifteen if needed). The new operational entry point
`numerical_experiment.picar_timely_final_case` admits only the saved 15/16-case
endpoint or continuation of that same finish operation. It preserves the
original closing-reserve producer/protocol and all numerical run identities.
It archives its own producer and authorization record separately, moving only
the stopping guard from 7.75 to 7.9 hours, within the unchanged eight-hour cap.
No learning, fresh trajectories, new calibration or experimental setting changes
are permitted. The remaining six minutes are reserved for the already prepared
artifact verification, reporting and documentation. Seven focused tests cover
the scope restriction, ceiling, source preservation, restart and readback paths.

### 14. Completion Record (2026-11-30)

**Fix 8 is complete:** 16/16 scientific units, both full learning streams and
all planned held-out endpoint episodes are sealed. The final-case continuation
performed no additional learning. The campaign ledger ended at 7.86561 active
hours; the complete post-campaign audit was recorded about 102 seconds later.
The eight-hour ceiling was unchanged, and user waiting/borrowing time is not
charged. The GPU is released.

| Stream | Acquired intervals | Training episodes | Initial-A endpoint | Moderate-A endpoint |
| --- | ---: | ---: | ---: | ---: |
| G1 | 1,031 | 73 | 1/8 | 2/8 |
| G2 | 1,032 | 77 | 1/8 | 2/8 |

On the repeated common four layouts, success remained 1/4 in both environments
for both streams. G2 temporarily reached 2/4 initial-A successes, but returned
to 1/4 at the final checkpoint. Moderate-A common-four mean-return changes were
+0.48975 and -0.08100. **This repair did not demonstrate a consistent lasting
unassisted-navigation improvement.** It does not establish a causal coaching
effect or sample savings: the two streams share one initialization and there
is no matched fresh U control.

The notebook now contains both sealed streams, a concise endpoint conclusion,
all cue-timing summaries and the selected video gallery with no missing selected
clips. One missing video was rendered from saved pixels/events only, with no
new trials or reward rescoring. Original failed attempts, partial audits,
numerical producers and earlier notebook sections remain intact.

The complete verification and final reporting producer are sealed under
`reporting/closeout/51e953a874ac508f` in the V5 root. Verification covers 24
sealed payloads, 361 media/source artifacts, all 126 unchanged numerical source
hashes and archived copies, both operational allocation producers, all 72
historical notebook cells and the unchanged theory notebook. Completed readback
leaves the sealed receipt files unchanged. The full targeted regression suite
passed 209 tests in 28.07 seconds; `git diff --check` passed.

## Phase 3 Fix 9: Diverse Initialization And Spatial Student Features (Authorized, 2026-12-01)

**Status: execution authorized by the user on 2026-12-01.** Astra authored the
design; Sol implements and executes. The provisional forecast is
**10--14 additional active hours**, with a **14-hour ceiling** and an early
measured revision. Preserve Fix 8's completed artifacts and notebook section. This remains
an A-only readiness and learning experiment, not Phase 4, a new FD comparison,
physical robot operation, or permission to modify `mathematical_overview.ipynb`.

### 1. Motivation And Question

The goal remains sample-efficient continual learning under limited compute.
Fix 8 improved the timeliness and apparent quality of coaching, and its videos
showed corrective steering. However, the two learning streams did not establish
a consistent lasting gain in unassisted navigation. Before purchasing many more
replicas to resolve small effects, improve what the student can learn and the
opportunities it receives to learn it.

Three observations motivate this repair:

- **Initialization favored straight driving.** Fix 8 retained 515 original
  training histories whose teacher chose straight, alongside 328 new training
  histories. About 81% of the combined training targets favored straight.
  At the selected epoch, new-data validation agreement was about 12% for left
  and 63% for right. Later fitting changed these asymmetries substantially;
  insufficient capacity is plausible, but not the only explanation.
- **The endpoint did not require navigation.** The previous moderate-A endpoint
  narrowed barrier spread to .5 m without requiring obstruction. Straight-shot
  wins therefore remained possible even at its highest difficulty. A success
  there was not necessarily evidence of obstacle avoidance.
- **Representation and fitting may limit imitation.** The present student uses
  one contextual Qwen vector per frame, four frame histories and a 64-unit LSTM.
  Earlier physical-robot work used a 128-unit LSTM and multiple visual tokens,
  and the user found higher resolution useful. Those differences motivate a
  bounded comparison; they do not establish which change caused prior success.

**Question:** with broadly varied target positions from initialization onward,
more spatially informative frozen features, and adequately fitted students,
can the selected FD+TD agent learn navigation as barrier obstruction gradually
becomes unavoidable and guidance disappears?

This deliberately changes the task and representation together to repair the
learning setup. It is not a factorial attribution study. Fix 8 is historical
context, not a matched control or a floor that the harder task must exceed.

### 2. Scope And Comparisons

| Role | Treatment and purpose |
| --- | --- |
| S64 development reference | 64-unit LSTM with the new spatial features and new initialization data |
| S128 development candidate | 128-unit LSTM with the same features, demonstrations, splits and fitting protocol |
| Selected G1 / G2 | Two fresh online streams from one selected initialization, using timely coaching and FD+TD |
| Frozen selected initialization | Unassisted pre-learning reference on the same held-out layouts as the trained agents |

Only the selected student receives two complete online learning runs. Do not
launch online runs for both sizes or add a low-resolution learning condition.
Keep context length four in this phase; longer context is a subsequent option.
Keep category A's textures, steering calibration, action mapping, physical
clock and 20-second episode deadline fixed. Category B remains deferred.

Retain the calibrated Fix 8 FD+TD/AWAC recipe, rank-64-plus-diagonal EWC,
rank-one STM, replay capacity 256, replay batch 64 plus current data, four
rounds and three inner steps. Preserve its learning rate, ridge, adaptation
weight, target rate, likelihood variances, exploration and FD settings by a
resolved receipt. This is not another hyperparameter survey. Preserve the
frozen-reference likelihood of Fix 5, including its derivative conventions.

Retain the six-example frozen Qwen width evaluator and signed-square reward:

$$
r_t=\Delta t_t(.01q_t^2-.04)+b_t|b_t|,\qquad \widetilde r_t=r_t/10.
$$

Keep the evaluator's established preprocessing and score units, using an
explicit fixed resize from the new camera frames where necessary. Higher
teacher/student resolution must not silently introduce a different reward
prompt or scale. No adherence reward, geometric reward, planner action labels,
LFU, adaptive $\pi$ or transformer fine tuning is added.

### 3. Diverse Starts And A Genuinely Blocking Endpoint: 9A

Introduce a new layout version. The ball varies **between episodes**, not by
moving during an episode. All initialization episodes use the same revised
initial distribution: broad left/right target bearings and broadly distributed
barrier positions. Easy starts remain plentiful, but a clear path to an
off-center target can itself require steering.

Sample target bearing relative to the initial chassis heading. Start with a
symmetric candidate range of roughly $[-25^\circ,25^\circ]$, subject to the
arena, full target visibility and feasible routes. Retain start-position/yaw
jitter where feasible. Sol may adjust these geometric bounds using the
development audit, before collection. Do not implement this as arbitrary
world-coordinate jitter and assume that it creates diverse visual bearings.
Report the accepted distribution, including the fractions within 5 degrees
of center and on either side; rejection can materially change a proposal.
Also report the initial fraction of unobstructed approaches. Wide proposals
must actually leave a substantial easy subset, not merely look varied on paper.

Choose the accepted start/target distribution once and keep it unchanged
throughout initialization and online learning. It must support the full
barrier curriculum. A failed barrier draw must not silently resample the target
in a difficulty-dependent way. Admit geometry using method-independent rules,
not Qwen/student success or reward. Record rejected proposals and reasons.

At final A, place the barrier relative to the **start--target approach corridor**,
not merely near the arena center. Every accepted final layout must obstruct
a straight approach to target contact, including the vehicle footprint, with
positive physical overlap margin. Checking only a center ray, or only the
existing clearance-expanded collision test, is insufficient: a straight
approach that touches the edge of the ball must not evade the intended test.
Retain nonzero barrier variation and at least one feasible route around it.

An economical smooth sampler is a shared-quantile transport. For an admitted
start/target configuration $z$, construct a broad feasible barrier interval
$I_z$ and a positive-width blocking subinterval $J_z\subset I_z$. Let
$Q_{0,z}$ be a broad, bounded initial lateral quantile function and $Q_{1,z}$
one supported inside $J_z$, with a safety margin. For $U\sim U(0,1)$ use

$$
y_{\rm barrier}(d,z,U)=(1-d)Q_{0,z}(U)+dQ_{1,z}(U),\qquad 0\leq d\leq1.
$$

Use a connected feasible interval so interpolation does not cross an invalid
gap. Verify feasibility over intermediate difficulties as well as endpoints.
If a configuration has no suitable interval, reject it under the fixed
initial geometry rule. At $d=1$, variability remains but straight-line
obstruction is guaranteed by construction. Do not add a last-step rejection
rule or collapse the endpoint distribution to a point. A different sampler is
permitted if it preserves these properties and is recorded before collection.

Keep Fix 8's observation-clock schedules. With $x=n/1024$ and its clamped
quintic smoothstep $H$,

$$
d(n)=H((x-.125)/.75),\qquad
p_G(n)=\tfrac12[1-H((x-.125)/.625)].
$$

```text
Stationary initialization         Online acquisitions n
wide target + wide barrier        0       128             768    896     1024
guidance probability .50          |--------|---------------|------|--------|
Target bearings                  broad and unchanged throughout-----------
Barrier distribution             broad    smoothly contracts    blocking--
Guidance availability            .50      smoothly fades  0---------------
Learner                          same agent continues through all stages
```

Set layout geometry at episode reset using the current acquisition clock;
never teleport a barrier or ball during an episode. Record actual reset
difficulty and natural endpoint overshoot. The smoothly varying reset law
supports the intended gradual-change experiment; it does not by itself prove
LAN assumptions or make successive episodes independent observations.

Audit thousands of cheap seeded layouts across difficulty, then a small
predeclared physics-simulated rollout panel. Check target visibility, true straight-path
obstruction, wall clearance, turning radius, and routes executable with the
actual action map and deadline. Include a geometric controller as a feasibility
diagnostic only and recheck the timely text coach on the widened layouts.
Show left/right/off-center and blocked examples, not only easy successes.
Record Qwen's actual actions: environment diversity creates opportunities for
turning but does not guarantee useful demonstrations. Sol may make bounded
geometry/coach/prompt corrections here, without filtering later learning or
evaluation seeds according to success.

Use distinct identities and visible labels **Initial A**, **Mid A** and
**Final A** for this layout version. Final A is not the old `moderate_A` and
is not category B. Initial and final refer to task difficulty, independently
of the model's pre-learning or post-learning checkpoint.

### 4. Richer Frozen Features And Early Resource Report: 9B

Increasing visual information is part of this phase, not a fallback reserved
for failure. Start with a **320 by 240** camera image; profile **224 by 168**
and **448 by 336** on a small common panel as lower/higher resource options.
Compare to the existing 160 by 120 path for timing only. Record actual processor
resize, pixel count, vision-token count and effective resolution: nominal
camera dimensions alone do not establish what the VLM processes.

Keep one shared frozen quantized Qwen backbone. Reuse its forward pass to
expose a small ordered spatial feature grid as well as the final contextual
vector. The default design is six visual summaries, arranged as two rows by
three columns, plus the existing language-conditioned summary. Pool only
within declared image-grid cells using the processor's actual patch/merge
metadata; do not pool text tokens as if they were image patches. A small shared
projection, initially 64 dimensions per summary, bounds the recurrent input.
Concatenate the ordered summaries, executed controls and elapsed time before
the student's input projection. Preserve left/right ordering explicitly.

Visual tokens need not individually encode instructions. The retained causal
contextual summary carries task text, active guidance and completed action
history. Verify that changing valid guidance changes the conditioning path,
with no future information or expired instruction presented as an active command.
Expired guidance may remain explicitly inactive history, as in Fix 8. This is
a modest spatial extension, not a new large perception network.

Fit the small feature-fusion/projector, LSTM and actor offline; freeze them
online except for the existing actor/twin-critic heads. Keep STM neutral during
distillation and rank one in the online heads. With unchanged head width 12,
the existing head formulas give 2,209 LTM / 263 STM parameters for a 64-wide
recurrent output and 4,193 / 455 for a 128-wide output. Verify the actual
inventory rather than copying the old counts into new reports. Larger hidden
size changes online head/Fisher dimensions as well as offline capacity.

Memoize frozen Qwen features with identities covering images, preprocessing,
model/adapter revision, causal language/action history and feature schema.
Recompute recurrent features after fitting their parameters. Old semantic or
recurrent caches are not compatible merely because a tensor shape matches.
Do not enlarge context or unfreeze transformer layers to rescue this comparison.

**Publish the resource panel before full collection or long fitting.** Report
model loading separately, then warm median and p95 camera-to-command latency,
feature extraction, offline fitting throughput, cached online update time,
actual batch size, peak VRAM and feature-cache size. Measure deadline misses
and held/fallback actions, not just GPU inference milliseconds. Profile a real
FD+TD update and rank-64 archive operation at both head sizes. Publish the
revised full-run forecast near the notebook's progress panel.

Choose the richest bounded profile supported by end-to-end timing and memory,
not the maximum nominal resolution. Retain a VRAM reserve and calibrate the
coach's latency model to measured observation-to-execution delay. Keep physical
time running during inference and fitting. Sol may choose the lower profiled
resolution while preserving the spatial extension if necessary; report the
trade-off explicitly. Frozen-backbone fitting avoids transformer backpropagation,
but it does not make richer visual inference free.

### 5. Stationary Collection And Matched Student Fitting: 9C

Collect a target of **1,024 usable teacher-target histories** from the revised
initial distribution, finishing natural episodes and recording overshoot,
raw captures, failed targets and actual transitions separately. Qwen remains
frozen and chooses every demonstration action, with .5 per-action guidance
availability. Keep failures and unguided decisions. Do not collect only until
a success quota or directional quota is met.

Use a named episode-level 80/20 train/validation split. All histories from one
episode, including overlapping histories, stay on one side. This stationary
initialization is conditionally modeled as before; its correlated transitions
are not 1,024 independent episodes. Count unique observations separately from
fitting exposures and report the number of episodes.

The old narrow-layout 580 histories do **not** belong to this new initial law.
Do not silently combine them with the new dataset or admit their old archive.
Keep the old incumbent as an immutable historical reference. Reuse frozen
backbone components by verified identity, but initialize the changed small
students with named seeds rather than claiming an exact warm start across
incompatible recurrent/feature dimensions. Both sizes see exactly the same
new data, soft teacher targets, minibatch order and validation episodes.

Fit the equal-history forward KL from teacher to student, without silently
oversampling turns or changing sample weights. Use cached features and batched
recurrent execution. Start from Adam at .0001, batch 64, up to 240 passes, with
a validation-plateau learning-rate reduction and saved best states. Declare
the exact patience, stopping and gradient-clipping rules before the matched
fits; record clipping frequency if clipping is used. Inspect optimization
stability instead of assuming the last epoch or a larger LSTM solves it.
Both sizes receive the same fitting recipe and pass limit; report any binding
time limit and actual convergence evidence.

Track training/validation KL, teacher-action counts, left/right/straight
agreement and errors in the **probability-weighted physical controls**. Opposing
turn probabilities can cancel even when the most probable category is a turn.
Show mean steering error by teacher direction, alongside aggregate KL. The
teacher is a demonstration target, not ground-truth optimal navigation.
Separate guided and unguided validation summaries, with their denominators;
successfully imitating a prompted response does not establish unprompted skill.

For each size retain at most two development candidates: lowest validation KL
and lowest direction-balanced steering RMSE, where the latter averages MSE
equally across represented left/right/straight validation groups before taking
the square root. This changes checkpoint selection, not the training likelihood.
Deduplicate coincident checkpoints and show group denominators. Evaluate these
on one fixed eight-layout development panel spanning clear off-center starts
and blocked routes, with no exploration or guidance. Use mean task return for
selection, with collision/success and steering diagnostics to explain it; ties
within numerical tolerance favor the smaller student and then lower KL.
Do not call eight-layout selection a statistically proven capacity advantage.

Sol may make one targeted fitting or teacher-interpretation repair if diagnostics
show an actionable failure, within the preparation allowance. Version it and
apply shared numerical repairs to both sizes for a fair comparison. If neither
size clearly improves alignment, retain that finding, choose the best valid
candidate and proceed to bounded learning. Imperfect coaching, low success or
wide uncertainty are not automatic vetoes. Integrity defects remain blockers.

### 6. New Critic/Fisher Initialization And Two Learning Streams: 9D

Freeze the selected representation and copy its actor into the head-only AWAC
interface with prediction-parity checks. Fit new twin critics without changing
the accepted actor. Recompute the rank-64-plus-diagonal joint-likelihood Fisher
at this accepted anchor using all unique **training** histories equally; no
validation data, initial $\pi$ decay, stale Fisher import or duplicate archive
insertion. Record loss convergence, Fisher mass by module, leading eigenvalues,
residual diagonal, unique-data counts and numerical health. Approximate rank
compression remains the declared representation, not a second Fisher estimand.

Only after sealing this initialization start two fresh G streams, each through
1,024 newly acquired online intervals and natural episode completion. Reserve
time for both complete trajectories, including the unassisted tail, scored
assessment and media. They share one initialization; they are not two independent
initialization experiments. Use separately named seeds for layout, guidance,
exploration, replay and numerical integration. Do not replace a weak seed.

Preserve per-action guidance semantics and its .5-to-zero taper. The student
controls all online actions. Replay, sleep/drain updates, FD and retirement-only
EWC follow the inherited numerical contract; repeated updates do not increment
the acquisition count. Record actual accepted-update regularization, replay
ages and visit counts, and executed yaw rather than just requested turn labels.

Keep held-out **Initial A** and **Final A** panels fixed across checkpoints and
streams, with no guidance, exploration or learning. Evaluate eight fresh layouts
per difficulty before learning and at the endpoint. Use a fixed common four
at intermediate nominal acquisitions 256, 512 and 768. Reuse identical
initialization evaluations by receipt, not as independent evidence. The full
eight endpoint contrasts must have the corresponding pre-learning evaluations.

Plot longitudinal curves on the common four only, and label the eight-layout
endpoint table separately; do not change the plotted denominator at the final
point. Store actual checkpoint acquisitions, per-episode task rewards, action
histories and held-out loss components. Distillation KL compares to the fixed
teacher; own-target TD/NLL measures fit to a changing conditional target. Neither
is automatically a common task-performance scale across model checkpoints.

Task return and success on the same fixed task distributions remain the
capability evidence. Report paired pre/post return differences, standard errors
and descriptive 95% intervals conditional on these fitted agents and layouts,
with each stream visible. Preserve repeated-layout and shared-initialization
dependence; do not pool them as independent training replicas. Statistical
significance is not promised. This phase cannot establish an FD sample-savings
ratio against replay or turn its historical comparison into an $S$ statistic.

### 7. Concise Notebook And Inspectable Teaching

Append **Phase 3 Fix 9: Diverse Starts And Spatial Features** chronologically
to `plan19_results.ipynb`, preserving all earlier results. Open with the
motivation, a small rendered curriculum diagram and three top-down examples
at initial/mid/final difficulty. Explicitly state that final A now requires
navigation, unlike Fix 8's endpoint.

Keep the visible story to these compact outputs:

- Progress and early resources: stage, completed work, acquisitions/trajectories,
  active hours, remaining forecast, VRAM, latency and fitting/update times.
- Geometry and demonstrations: target-bearing and barrier/blockage distributions,
  teacher action proportions, valid-history and episode counts, collection split.
- Student fitting: two-size validation curves and directional/control errors,
  selected initialization, short development capability and compute table.
- Online learning: G1/G2 unassisted initial/final-A return and success against
  unique acquisitions, with coaching cutoff marked; training loss/reward in a
  clearly separate panel, showing its guidance/exploration/drift context.
- Conclusion: initial-to-final paired effects, resource cost and whether the
  evidence points to teaching, imitation or downstream learning as the bottleneck.

Use full sentences for metric definitions and small tables for summaries.
Do not expose JSON inventories, long float vectors or every episode path in
the main narrative. Plot spectra; put detailed diagnostics in collapsed output.
The notebook remains artifact-only, refreshed after sealed units and roughly
every ten minutes, with incomplete units visibly labeled.

Retain Fix 8's synchronized camera/top-down captions and rendered collapsible
gallery: **teacher collection / student training / unassisted assessment ->
student or stream -> initial / medium / final difficulty -> success / failure**.
Target up to three available clips per outcome/group in stable episode order,
plus a few preselected clips independent of outcome. Highlight early delivered
left/right and barrier corrections, not only straight-drive successes. Show
actual guidance text, gate/probability, active command, execution delay and
requested/executed controls. Final training has no new guidance by design.
Do not manufacture missing outcome groups or generate extra episodes for videos.
Keep training recordings near the learning plots for inspection during execution.

### 8. Recovery, Tests, Budget And Sol's Authority

Use a separately versioned entry point/root, provisionally
`cache/numerical_experiment/picar/phase3/spatial-student-fix9-v1`. Document actual
commands after implementation; this draft does not introduce an executable CLI.
Provide `--resume`, status/report and graceful-stop operations. Reuse bounded
artifact readers, timing ledgers and receipt checks instead of replaying the
entire historical archive at every restart.

Checkpoint layout draws/rejections, guidance RNG and command ownership,
curriculum/acquisition clocks, pending rewards/actions, simulator state,
collection splits, feature identities, fitting optimizer/epoch/minibatch and
learning-rate state, partial Fisher sums, replay/retired IDs and evaluation
cursors. Unexpected interruption must not redraw a gate, change a split,
double-count an acquisition or retire an observation twice. Completed units
are immutable; changes to geometry, features or fitting produce new identities
and explicitly invalidated descendants, not in-place scientific repairs.

Add focused tests for continuous sampler endpoints and intermediate support,
true physical blockage including off-center target contact, wall/visibility
screening, deterministic mirrors/seeds, fixed initial target law, image-token
grid ordering, causal language conditioning, cache invalidation, both hidden
sizes, neutral STM, actor-preserving handoff, equal-weight initial Fisher,
paired evaluation denominators and kill/resume consistency. Retain inherited
likelihood, FD, archive, guidance and media tests. A tiny CPU/simulator smoke
and measured device profile are included when execution is authorized.

| Stage | Proposed maximum allocation | What it includes |
| --- | ---: | --- |
| 9A--9B: implementation, geometry/coach audit, feature/resource pilot | 1.50 h | Software, tests and bounded development checks |
| 9C: stationary collection and frozen-feature preparation | 1.75 h | New demonstrations, reward scoring and caches |
| 9C: matched fitting and small development selection | 2.00 h | Both sizes, bounded repair, scored selection panel |
| 9D: accepted critic/Fisher initialization | .75 h | Actor parity, equal-weight archive and handoff |
| 9D: two complete online streams and held-out assessments | 7.00 h | Learning, scoring and scheduled recordings |
| Reporting, verification and clean closeout | 1.00 h | Reserved |
| **Authorized ceiling** | **14.00 h** | **Authorized 2026-12-01** |

This estimate uses Fix 8's roughly 2.5 hours per learning stream, 31-minute
accepted distillation and separately measured feature preparation as anchors.
Richer inference, a fresh dataset and two fitting candidates add uncertainty;
do not promise that doubling recurrent width has negligible total cost. The
first resource report must replace assumptions with measured stage forecasts.
Startup/download time is separate in the report but charged if incurred; this
node is expected to reuse its verified model download through an explicit path.
Fresh clones retain the repository's pinned-download defaults.

Charge implementation/support, unsuccessful attempts, scoring and reporting
once in the active ledger; user pauses and node borrowing are excluded.
Preparation may exchange time within its six-hour total. Protect seven hours
for learning/assessment and one for closing work; unused preparation may help
finish learning, not fund extra conditions. Do not silently shorten trajectories,
remove the unassisted tail, reduce mandatory evaluation or exceed the accepted
ceiling. Forecast an overrun early and leave an exact resumable remainder if
the agreed scope cannot fit. Keep the existing 500 GB strict artifact ceiling,
a checked free-space reserve, and a provisional 40 GB incremental target;
deduplicate pixels/features and retain bounded selected checkpoints.

Sol may repair numerical/engineering defects, improve the geometric coach,
select among the profiled resolutions, and make the bounded development fitting
repair without waiting for routine review. Record material changes concisely
in the notebook and provenance before affected collection/assessment. Once
fresh online assessment starts, freeze task, feature, initialization and learner
settings. Do not tune against fresh results or add conditions to chase a win.
The purpose is to give the corrected setup a fair learning opportunity, not
to stall on every imperfect diagnostic or to claim efficacy from a pleasing
demonstration. Finish with the best supported interpretation, including any
remaining limitation that prevents a sample-efficiency conclusion.

### 9. Execution Opening (2026-12-01)

The user authorized implementation and execution of Fix 9 and separately
approved two parallel Sol workers for geometry/tests and reporting. The parent
owns spatial features, matched numerical fitting, initialization, campaign
integration and GPU work. CUDA works in the host process; the project's venv
is used. Opening primary-disk free space is approximately 474 GB.

The versioned package is `numerical_experiment.picar_spatial_student`.
Implementation introduces default-preserving trajectory hooks for simulator
configuration, next-history sizing and collection completion. Fix 9 collects
1,024 usable teacher histories, recording the distinct number of raw captures
and physical intervals. It preserves camera resolution when extending histories.

The matched fitting protocol uses cached spatial features, equal-history mean
forward KL, Adam .0001, batch 64, at most 240 epochs, at least 60 before
validation-plateau stopping (40 epochs without best-KL improvement), and a
ReduceLROnPlateau factor .5/patience 10/minimum rate .000001. Global gradient
norm is clipped at 5 with frequency reported. Both students use the same
episode split and minibatch order. Batched evaluation groups equal-length
histories so padding does not change recurrent predictions. Resume tests
compare interrupted and uninterrupted fitting exactly.

The first readiness/resource invocation uses `--stage resource`, the explicit
local model override and a cumulative 1,020-second implementation charge. It
seals software, geometry and resource units plus two short teacher diagnostics,
then exits for a resource review before full stationary collection. The same
root resumes with `--resume --stage all`; completed units are reused.

The V1 resource pilot caught a teacher-interface defect before any new data:
the spatial wrapper delegated Qwen operations but failed the teacher's explicit
encoder type check. Teacher calls now receive the underlying frozen Qwen
encoder; learner calls retain the spatial wrapper. The V1 attempt and its two
completed units remain intact. V2 carries its 1,100.974 seconds of active work
plus the separately charged correction interval, rather than resetting the
14-hour ledger. A focused regression checks the teacher delegate.

V2 completed its resource and two teacher diagnostics at 1,433.641 cumulative
active seconds. Measured head FD+TD updates were approximately 33 ms (64 units)
and 35 ms (128 units). The nominal 448x336 learner image still produced the
same 88 tokens as 320x240: the fast processor retained its initial pixel cap.
V3 passes the pixel bound explicitly for each processor call and records the
effective grid dimensions, alongside offline fitting throughput and device
memory. V2 remains preserved; its diagnostics are not initialization evidence.
V3 carries its complete ledger and the additional correction interval. No
online learning or primary initialization collection preceded this correction.

### 10. Resource Readiness And Main Launch (2026-12-01)

V3 completed readiness at 1,703.488 cumulative active seconds. The selected
320x240 input is processed at 308x224 (88 merged visual tokens), compared with
24 tokens at the previous 160x120 setting. The correctly processed 448x336
candidate produces 192 tokens; its .166-second single-image feature time
exceeded the profile's 15% relative-cost allowance against .144 seconds at
320x240. Both resolutions retain six spatial summaries and the context vector.

Cached offline forward/backward for 64 histories measured .0093/.0115 seconds
at hidden sizes 64/128. Real FD+TD updates measured .0321/.0339 seconds for
65 records; initial Fisher operations measured about .007 seconds. These are
small timing panels, not precision benchmarks or full episode forecasts.
Device memory use was approximately 7.1 GB including reserved/non-tensor use.
The two Qwen teacher trials measured median command latency near .908 seconds
and p95 near .924 seconds, consistent with the inherited one-action latency
model. Neither trial won; one included five right-steer decisions. They remain
diagnostic-only and are excluded from the initialization dataset.

The resource report was published before primary collection. The same V3 root
then resumed with `--resume --stage all --offline` for the authorized remainder,
reusing all completed readiness units. Scope and 14-hour cumulative cap are
unchanged. Model weights are reused through the explicit model-path override
stored in the ignored run configuration, not a source-code dependency.

### 11. Live Recovery Check (2026-12-01)

A deliberate stop/resume check during collection preserved n=484 captured
intervals, 427 usable histories, 31 completed episodes and six rows of the
unfinished episode. The worker exited cleanly at 3,234.759 cumulative active
seconds. Resumption reused the five sealed readiness units and continued the
same episode, subsequently advancing to n=494. The ledger retained earlier
runtime and added 30 seconds of operational support (1,290 cumulative support
seconds). No data, seed or curriculum restart was introduced.

Reporting-only additions include initial-Fisher spectrum/allocation figures,
a clarification that collection stops by usable histories, portable notebook
load paths, and concise readiness-correction notes. Scientific sources and
settings remain frozen under V3. Final source/frame/media/history verification
is prepared as a separate immutable closeout operation.

### 12. Populated-Archive Timing Supplement (2026-12-01)

The first head timing used only one newly formed Fisher factor. A separate
CPU-only resource unit therefore populated the model-derived archive to 64
columns before measuring updates at both student widths. No observations or
accepted learner updates were added; fitting was confined to disposable timing
copies with synthetic covariates and the same conditional-likelihood Fisher.
The producer and its hash are sealed with this resource unit.

Median FD+TD update times were .03335/.03628 seconds at widths 64/128; retirement
Fisher operations including rank-64 compression cost .00812/.01056 seconds.
Five warm repetitions were recorded per size. The supplement ran concurrently
with collection, so its wall time is already covered by the campaign ledger.
It confirms the modest head-cost increase without treating the initial
one-factor timing as a full-rank measurement.

### 13. Operational Recovery And Reporting Correction (2026-12-01)

A VS Code window reload interrupted the harness-owned worker during frozen
feature caching. Resumption moved to detached tmux session `plan19-fix9`, with
the same V3 scientific configuration and all 137 numerical source hashes intact.
The sealed collection was reused; no recollection or fitting reset occurred.

Both student fits and their four predeclared eight-layout development panels
then completed. The selected candidate is S128's minimum-validation-KL checkpoint
at epoch 77. All four development candidates recorded zero successes; selection
therefore remains a best-valid-candidate decision based on mean task return,
not evidence that larger capacity establishes navigation proficiency.

The reporter stopped on selection's valid integer episode count because it
expected an episode list for every operation. A reporting-only correction now
validates this field by operation. Numerical producers, completed units and
selection are unchanged. The same root resumes with all completed evidence
reused and a 300-second additional support charge (1,590 cumulative seconds).
Twenty-four focused reporting, alignment and closeout tests passed.

An artifact-only supplement recovers signed physical steering errors omitted
from the original fitting summary. It reads saved student checkpoints and
cached features, uses student-minus-teacher probability-weighted steering,
and writes 24 small group summaries under `reporting/alignment`. It adds no
observations, fitting updates or selection changes. Its producer and input
receipts are sealed separately. The results notebook still reads scalar JSON
only; it does not calculate these predictions.

## Phase 3 Fix 10: Student Alignment And Initialization Coverage (Authorized, 2026-12-02)

**Status: implementation and execution authorized by the user on 2026-12-02.**
This amendment records the agreed design following inspection of Fix 9. Astra
authors the plan; Sol owns subsequent implementation, profiling, execution and
closeout after authorization. The proposed incremental forecast is **10.25--16.5
active wall-clock hours**, with an **18-hour proposed ceiling**, subject to the
early resource measurements below. It does not authorize resuming Fix 9 or
operating the physical robot. Preserve every earlier plan section and result.

### 1. Motivation And Scientific Question

The research goal remains statistically and computationally efficient continual
learning after a well-initialized model begins encountering distribution shift.
Fix 9 did not establish that starting point. Its selected student generalized
poorly on turns before online learning began, and its representations froze at
that imperfect initialization. Online head fitting was therefore being asked to
compensate for unresolved imitation and representation errors while the task
was also changing. This is weak evidence about the intended local statistical
efficiency of STM/LTM; first establish a more credible initialization.

The relevant saved alignment measurements are:

| Distillation candidate | Training left agreement | Validation left agreement | Training right agreement | Validation right agreement |
| --- | ---: | ---: | ---: | ---: |
| Fix 8, S64, selected epoch 118 | 22.6% | 12.0% | 53.5% | 63.2% |
| Fix 9, S64, best-KL epoch 113 | 91.1% | 54.3% | 69.9% | 55.9% |
| Fix 9, S128, selected epoch 77 | 86.1% | 40.0% | 69.3% | 67.6% |

These are teacher-command agreement fractions, not navigation success. The
validation episodes were used for checkpoint selection. Fix 8 mixed 580 old
straight-only demonstrations with 420 new histories; Fix 9 used 1,028 new
histories, split into 807 training and 221 validation histories. Fix 8 and Fix 9
also differed in features, geometry and initialization, so their comparison
does not isolate model size. Within Fix 9, both sizes show limited turn
generalization. Repeated epochs reused the same training histories; they did
not acquire additional data. A plateau therefore does not establish sufficient
initialization data or the local efficient-estimator assumptions of the theory.

Two implementation choices also deserve correction. The teacher generated
commands under a navigation-specific system prompt with explicitly highlighted
current guidance, while the student received features from a separate,
less explicit context rendering. Its visual information was reduced to six
averaged regions from the language decoder. The intended division of work is
for frozen Qwen to interpret language and provide guidance, while a compact
student turns visual evidence, guidance and action history into controls without
autoregressive command generation. Make that division explicit.

The user clarified that Initial A already has broad layout support: the later
blocking intervals are subsets of the initial feasible barrier interval, with
the target law fixed throughout. **Do not broaden, simplify or otherwise change
the game generator.** More initial episodes are intended to sample this same
distribution more thoroughly, not introduce a new diversity treatment. Later
reset distributions continue their existing smooth contraction toward Final A.

There is also a separate engineering defect. Fix 9 G1 sealed after 1,045 online
acquisitions; G2 stopped at 526/1,024 during low-rank archive SVD compression.
Its cumulative ledger was about 5.53 active hours, below the authorized cap.
The campaign was not completed. Preserve this partial evidence and distinguish
that numerical failure from poor predictive performance. Do not silently mark
Fix 9 complete or migrate its unfinished trajectory into this new experiment.

**Question:** with teacher-matched language conditioning and a direct visual
path, does increasing stationary initialization data improve held-out imitation
and physical steering enough to support useful subsequent head-only learning?
This is an initialization repair and bounded capability study, not a new claim
of FD superiority, MLE efficiency, or samples saved relative to replay.

### 2. Fixed Scope And Comparisons

Use one architecture, **S128**, meaning a single-layer LSTM with hidden/cell
width 128. This name is unrelated to EWC rank. Keep **EWC rank 64** in
$\widehat{\mathcal I}=LL^T+\Lambda$, and keep the inherited head-only FD+TD
treatment. The changed input architecture may change the total offline fitted
parameter count; holding recurrent width fixed is not a parameter-count match.
Report the actual offline inventory and the much smaller online inventory.

The only planned fitting comparison is nested **1x / 2x / 4x initialization
data**, using the repaired architecture and common fitting/selection rules.
There is no S64 repeat, EWC-rank survey, reward-scale comparison, old-architecture
refit campaign, new replay control, category B, LFU or adaptive-$\pi$ treatment.
Historical Fix 8/9 results remain contextual, not matched controls for the
combined architecture repair. The nested fits directly study the value of
additional observations within the repaired architecture.

Only the accepted **4x initialization** enters **one complete G online learning
trajectory**. The 1x and 2x models are offline data-size comparisons, not online
arms. This explicitly reduces Fix 9's two-stream follow-up to one stream so
resources concentrate on initialization. Do not add another stream without a
later instruction. Statistical significance across independent trained agents
and an FD-versus-replay $S$ statistic are outside this scope.

### 3. Numerical Repair And Software Acceptance: 10A

Inspect Fix 9's saved pre-failure checkpoint and reconstruct the failing
retirement operation on a disposable copy before proposing the final numerical
implementation. Check factor entries, scales, dtype/device, residual diagonal,
rank, and finite values; save a compact failure reproducer and diagnostics.
Repeated singular values alone do not prove that the learner diverged. Never
replay retirement into the original incomplete unit or modify its checkpoints.

The archive still represents the same declared Fisher approximation. For a
fresh factor $G$ and existing $L$, compression starts from

$$
A=[\sqrt{\alpha}L,\sqrt{\beta}G],\qquad
d'=\alpha d+\beta\operatorname{diag}(GG^T).
$$

Retain up to 64 leading singular directions, then preserve the full represented
diagonal by setting $\Lambda'=\operatorname{diag}(d'-\operatorname{diag}(L'L'^T))$.
Discarded off-diagonal structure is the existing rank approximation, not
permission to discard its diagonal mass. Keep the initial equal-weight mixing
and later $\pi$ weighting unchanged, including once-only scaling across chunks.

Implement a bounded robust decomposition route. Prefer thin QR plus SVD of the
small core in float64, with a CPU float64 fallback on decomposition failure if
the primary device/backend is implicated. The measured stable route may become
the default for this version. Avoid normal-equation inversion, a full
parameter-square matrix, random jitter that changes the matrix being estimated,
or a silent fallback to rank zero. Reject nonfinite inputs explicitly. Log the
backend, precision, fallback count, discarded mass, residual/diagonal errors and
timing. Convert back only after checking the resulting representation.

Numerically tied singular subspaces need not have identical factors or signs.
Compare represented matrix operations, retained/discarded energy and diagonal
accounting within dtype-aware tolerances. Require a finite PSD representation
and distinguish roundoff correction from material negative residuals. Publish
the new archive state only after validation succeeds. An interruption or failed
compression must leave the previous archive and retirement cursor intact.

Tests must cover the saved failure when reproducible, zero/rank-deficient and
repeated-spectrum inputs, wide dynamic ranges, rank zero, ordinary-spectrum
agreement with the existing method, multi-chunk scaling, failure atomicity,
exactly-once retirement, and resume equivalence of represented quantities.
Profile a populated rank-64 archive, not just its first insertion. Preserve
existing likelihood, FD, three-step EWC-utilization and Woodbury-solve checks.
This numerical change gets a new producer/config identity; it is not an edit
under Fix 9's frozen source hashes.

### 4. Teacher-Matched Conditioning And Direct Vision: 10B

Keep the pinned frozen, quantized Qwen backbone, Fix 9's 320x240 camera setting,
effective processor grid, teacher action vocabulary, probability floor, and
existing canonical navigation prompt and per-action guidance semantics.
The evaluator remains the frozen six-example visual scorer with its existing
160x120 preprocessing. Do not alter signed-square rewards or add compliance
rewards. All runtime dependencies must be in this checkout or declared packages;
the older robot repository is a reference, never an import dependency.

Build one shared canonical decision-input renderer for teacher and student.
It must preserve the same system instructions, current-operator emphasis,
permanent task, active/completed guidance, executed controls and timestamps.
The teacher continues generating its recorded action JSON. The student obtains
conditioning from the same frozen transformer prefill **before any teacher
answer tokens are generated**. Do not feed the recorded answer, generated
decision hidden states, future frames/rewards, or privileged geometry into the
student. A feature useful only after teacher command generation would defeat
the fast-student objective.

Record the canonical prompt and token-input hashes. Preserve and disclose
teacher schema-recovery attempts and effective retry prompts. Reused records
must have compatible canonical prompt/model/observation provenance; any retry
deviation is explicit, not evidence of bitwise prompt parity. Student features
always use the available canonical decision input, never a target-dependent
retry choice. Report recovery prevalence and its directional composition;
do not quietly filter out difficult turning examples or regenerate labels just
because a student fails to imitate them.

The intended two-input architecture is:

```text
Current image -> frozen vision encoder -> ordered visual tokens -> visual map --+
                                                                              |
Same image + canonical language context -> frozen Qwen prefill -> guidance map -+-> S128 LSTM -> actor
                                                                              |
Executed controls, elapsed time and spatial/token-position information ---------+
```

Extract visual tokens from Qwen's vision encoder/projector output, before the
language decoder, retaining spatial order and the recorded grid. These are
already learned image features, not raw RGB. Use a shared modest channel
projection, initially 64 dimensions, for each visual token and a separate
64-dimensional projection for the contextual guidance vector. Do not reuse one
map for both semantic roles. Feed spatial tokens in fixed frame/row/column order
with explicit position/type information and an action-readout step after each
frame. S128's final readout supplies the existing seven-logit actor and the
head-only critic interface. Use standard batched PyTorch recurrence where it
preserves the declared computation; avoid slow Python loops over every patch.

Keep the existing causal four-frame history and reconstruction from zero for
this fix. The new recurrent sequence contains visual tokens within each frame,
not just four pooled inputs, so its fitting cost must be measured. Do not add
longer episode memory, open-loop action chunks or asynchronous transformer
refresh in this experiment. The split visual/guidance design supports exploring
those later without requiring them now. The contextual transformer may still
use the image to interpret instructions and plan; a direct visual path does
not require making guidance blind to the scene.

All transformer/vision weights stay frozen. During offline distillation train
the visual and guidance maps, recurrent model and actor LTM parameters, with
neutral STM. After acceptance, freeze this representation and tune only the
existing actor/twin-critic LTM and rank-one head STM online. Representation STM
is not an additional treatment. Verify actor and feature parity at handoff.

Reuse vision computation between the two paths when exact and practical. Cache
frozen visual tokens by image/model/processor identity, and contextual vectors
by the entire causal input, role and prompt identity. A changed instruction on
the same image must invalidate the contextual cache. Never cache a trainable
projection as if it were frozen during fitting. Store shared frames/tokens
once and refer to them from histories; do not duplicate a four-frame payload
for every overlapping history. An explicit existing model path is optional;
fresh clones retain pinned-download defaults under the ignored project cache.

Before large collection, run causal prompt-parity checks and small development
probes with the same image and contrasting left/right/straight guidance. Verify
that the contextual vector responds and that the wiring remains differentiable
through the trainable maps. These probes are diagnostics, not extra teacher
training labels or a guarantee of semantic understanding. Profile representative
guided and unguided contexts, actual visual-token counts, VRAM, feature time,
cached fitting throughput, populated-archive updates and camera-to-command
latency. The physical clock continues during computation. Do not hide slower
inference by pausing simulation or silently changing the control interval.

### 5. Fourfold Stationary Initialization Data: 10C

Target **at least 4,112 usable unique teacher histories in total**, four times
Fix 9's 1,028, finishing the last episode. Aim for at least **3,228 training
histories**, four times its 807, after episode-level splitting; allow a modest
recorded episode overshoot to satisfy both counts. This is roughly 3,100
additional usable demonstrations when all Fix 9 records are reusable, not
4,112 additional demonstrations or four times as many optimizer exposures.

Reuse compatible sealed Fix 9 collection records, images, targets and task
scores by receipt. Recompute features under the new encoder identity. Check
model and primary teacher-prompt identity, geometry, resolution, action map,
guidance timing, rewards and causal histories before reuse. Do not reuse its
student parameters, fitted representations or Fisher as the new initialization.
If some observations cannot be reused, explain why and replace their count
through the same stationary collection process, updating the forecast.

All collection episodes use **Initial A**, with the broad existing target and
barrier distributions unchanged. Freeze the teacher, guidance rule and .5
per-action guidance probability throughout initialization. Do not advance the
difficulty clock, taper guidance, cherry-pick successful/turning episodes, or
change the reward/teacher after inspecting learning curves. If a demonstrated
implementation defect requires a change, version the affected collection and
resolve compatibility rather than mixing incompatible targets silently.

Record all physical intervals, schema recoveries, fallback commands and invalid
targets. Only a valid causal teacher-labeled history enters distillation; a
fallback interval remains an acquisition even when it supplies no imitation
target. Distinguish usable histories, raw acquisitions, episodes and optimizer
exposures. Repeated or overlapping histories do not become independent episodes.
Report action proportions and guidance coverage, including counts of left,
right, straight, reverse and camera commands; these are diagnostics of the
unchanged sampling process, not instructions to force class balance.

Preserve Fix 9's recorded episode train/validation assignments. Split newly
collected episodes with a separately named deterministic approximately 80/20
rule independent of outcomes and actions. Freeze the complete validation panel
before the nested fitting comparison and use exactly that panel for all three
fits. Keep every frame/history of an episode on one side of the split. The
separate fresh online evaluation layouts are not part of this validation set.

The 1x training set is the compatible original 807 training histories. Extend
it in a predeclared episode order independent of outcomes to at least 1,614
histories for 2x and to all eligible training histories for 4x, at least 3,228.
Never split an episode to hit an exact count. If full original reuse is
impossible, declare replacement nested subsets before fitting and report the
actual denominators. All three use the same random initial student weights,
feature definition and selection protocol; larger fits start from those weights,
not from the smaller fit's trained checkpoint. This makes the comparison about
additional data with adequate fitting, not extra inherited optimization.

### 6. Nested Fitting And Initialization Evidence: 10D

Fit each size by the equal-history forward-KL objective

$$
\widehat L_N(\phi)=\frac1N\sum_{i=1}^N
D_{\mathrm{KL}}\!\left(q_i\,\|\,p_\phi(\cdot\mid H_i)\right),
$$

where $q_i$ is the saved floored teacher command distribution, not a claim of
calibrated Qwen uncertainty. Each epoch reshuffles and visits the fixed training
set once; it never adds observations. Do not introduce class reweighting, a
steering-loss auxiliary term or label sharpening as another scientific knob.
Physical steering fidelity is measured directly alongside the KL objective.

Start from Fix 9's numerical protocol: Adam .0001, batch 64, global norm clip
5, at most 240 epochs, a minimum of 60, validation-KL plateau patience 40,
and learning-rate reduction by .5 after 10 plateau epochs down to .000001.
Use the same settings for the three sizes and independently named deterministic
order seeds. GPU fitting of cached features is allowed and encouraged if the
resource pilot shows a benefit; it must not enable transformer gradients.
Checkpoint epoch/minibatch, optimizer, learning-rate schedule, RNG and candidate
states. Report exposure counts and fitting time as well as dataset size.

Do not interpret a wall-time-truncated or still-improving fit as a data-size
plateau. Within the fitting allowance, Sol may make one evidence-driven common
optimizer repair or extend an under-solved fit. Record the change and rerun
affected comparisons under the shared rule; never selectively tune the 4x
model against its final test outcomes. Retain the original failed/partial fit.

The primary candidate at each size is minimum validation KL; resolve numerical
ties by lower direction-balanced steering RMSE, then earlier epoch. Retain a
best-steering checkpoint for diagnosis, not a separate online condition. Plot:

- Training and validation KL against actual unique training histories, with
  each size's selected checkpoint clearly marked.
- Training and validation left/right/straight agreement against dataset size,
  and corresponding probability-weighted steering RMSE and signed bias.
- Guided/unguided KL and directional errors, with their own denominators.
- Compact epoch curves and optimization/clipping diagnostics that establish
  whether each fit had a reasonable opportunity to converge.

For clarity, direction agreement is categorical argmax agreement conditional
on the teacher's chosen command. Executed steering is instead
$25^\circ(p_{\rm right}-p_{\rm left})$. Balanced steering RMSE is the square root
of the equally averaged left/right/straight group MSEs, with absent groups
labeled unavailable. Signed error is student minus teacher. The main notebook
must explain these differences so weak physical turns cannot hide behind a
correct most-probable label. Training/validation gaps are descriptive, and
validation used for selection is not an untouched test.

Inspect a bounded set of preselected development histories and initial-A
rollouts for the 4x candidate, including guided left/right cases and unassisted
pursuit. Budget at most eight development episodes for this check; it is not
a new hyperparameter tournament. Log cue age, delivered guidance, physical
steering and collisions. If imitation improves but steering remains weak,
identify that discrepancy rather than silently switching to argmax controls.

Low success or imperfect alignment is not an automatic execution veto. After
the bounded repair opportunity, proceed with the best valid **4x** candidate
and explicitly state any unresolved initialization limitation. Nonfinite
parameters, data leakage, broken prompt/input contracts or invalid archive
accounting require correction before scientific execution. More data and a
well-solved empirical objective do not themselves prove classical-MLE
efficiency or an accurate population anchor; report what the evidence supports.

### 7. Fresh Archive And One Online Assessment: 10E--10F

Freeze the accepted maps/LSTM. Copy the selected actor into the inherited
head-only learner and verify logits, probabilities and mapped controls on
preselected histories. Initialize the twin critics on training data while
preserving the actor. Rebuild the rank-64-plus-diagonal joint-likelihood Fisher
at that accepted anchor from all unique training histories with equal initial
weight, using the repaired compressor. No initial $\pi$ decay, validation
contributions, stale archive import or repeated counting of fitting exposures.
STM starts neutral. Record critic convergence, Fisher spectra/allocation,
diagonal conservation, unique-data count and decomposition diagnostics.

Retain the calibrated FD+TD recipe: replay capacity 256, batch 64 plus the
current record, four replay rounds, three optimizer steps per event, learning
rate .001, AWAC temperature 1, action and critic variances 16, exploration
standard deviation 2, target rate .05, EWC rank 64, ridge .1, $\pi=.025$,
FD strength 12.142951965332031, FD step .01, four integration draws and
log-weight bound 5. Validate these against the resolved inherited recipe at
implementation time and record any discrepancy rather than guessing a default.
Conditional targets/weights stay frozen within each local fit, as established
in Fix 5. Retirement alone inserts online observations into EWC; no LFUs here.

Run one fresh G stream through 1,024 unique online intervals and natural
completion of its last episode. Reset the online acquisition/difficulty clock
after initialization. Keep the existing smooth Initial-A-to-Final-A curriculum
and per-action guidance taper from .5 to zero. Initial data collection must not
consume this taper. All rewards, physical timing and action-mixture execution
remain unchanged. Record actual compute latency and its physical consequences.

Use fresh paired unassisted Initial A and Final A layout panels before learning
and at the endpoint: eight layouts per difficulty. Use the same preselected
common four at nominal online acquisitions 256, 512 and 768. Record actual
acquisitions at episode-boundary checkpoints. Evaluations have no guidance,
exploration, fitting or archive insertion. Keep longitudinal curves on the
common four, and report the full eight-layout paired endpoints separately.
Do not use these fresh outcomes for selection or a retrospective repair.

Save task rewards, success/collision/deadline outcomes, commanded/executed
steering and yaw, guidance receipts, and held-out likelihood components with
their target provenance. Teacher KL, changing-target TD/NLL and task return
are distinct quantities. Paired return intervals across layouts describe this
one trained agent conditionally; they do not establish an effect across
independent trained agents. No sample-equivalence or $S$ estimate is justified
without a suitable matched comparator and supported risk crossings.

### 8. Reporting And Human Inspection

Append **Phase 3 Fix 10: Student Alignment And Initialization Coverage** at the
bottom of `plan19_results.ipynb`, preserving Fix 9's partial outcome. Open with
the motivation, the teacher/vision/LSTM diagram and a short explanation that
Initial A already contains the later layouts in its support. Show the unchanged
curriculum diagram with initialization's separate stationary clock. The main
data-size x-axis is **unique initialization training histories**, never epochs
or an ambiguous acquisition count; include episode counts in a compact table.

Keep the visible report concise: progress/forecast near the top; early resource
costs; demonstration counts/action proportions; the three-point data-size curves
and a compact directional table; the one online stream's paired task outcomes;
and a conclusion distinguishing better initialization from downstream learning.
Expose total histories, training/validation split, raw intervals and fitting
exposures separately. Summarize numerical repair/fallbacks and material changes
in plain language; plot spectra instead of printing float vectors or inventories.

Refresh after sealed units and approximately every ten minutes. During
collection and feature preparation show meaningful count/time progress, not
empty alignment plots suggesting failure. A partial fitting curve is labeled
provisional and is never connected to final curves with a different denominator.
The notebook only reads artifacts and renders lightweight summaries; all
collection, model inference, fitting and numerical repair stay in Python.

Retain synchronized camera/top-down recordings with exact guidance, its
availability/age, executed controls and episode timing. Use a collapsed gallery
organized as **teacher initialization / student development / online training /
unassisted assessment -> initial / medium / final difficulty -> success /
failure**, targeting up to three available clips per group in stable episode
order. Initialization is Initial A only; do not invent medium/final collection
groups. Include a few preselected examples independent of outcome and delivered
left/right corrections. Link training footage near the learning plots. Do not
generate additional episodes merely to fill a missing gallery category.

### 9. Recovery, Tests And Immutable Delivery

Implement a separate campaign, provisionally
`cache/numerical_experiment/picar/phase3/alignment-coverage-fix10-v1`, with a new
producer archive and schema identity. Document its actual Python entry point
and commands after implementation. Provide `--resume`, status, reporting and
graceful-stop operations, and support a detached tmux launch when requested.
Read Fix 9 only through verified bounded receipts; neither startup nor reporting
should replay all earlier experiments or deserialize every historical payload.

Checkpoint new collection episodes and simulator state, guidance/action
ownership, seeds, observation IDs, pending scores/commands, feature cursors,
episode splits and nested-subset membership, fit optimizer/scheduler/RNG state,
critic/Fisher cursors, retirement transactions, replay state and evaluation
progress. Recover from unannounced interruption without changing the sampling
law, redrawing guidance, duplicating observations or repeating an archive
insertion. Completed units remain immutable. Only incomplete units can resume;
material prompt/feature/numerical changes version the producer and affected
descendants while preserving reusable upstream data.

Add focused tests for the compressor repair, prompt parity and causality,
instruction-sensitive cache identity, direct-vision token ordering and spatial
metadata, no generated-answer leakage, new model shapes, neutral STM, fixed
S128 and rank-64 configuration, nested whole-episode subsets, train/validation
separation, once-per-epoch visits, actor-preserving handoff, equal-weight Fisher,
finite three-step EWC/FD behavior, paired evaluation denominators, immutable
reuse and kill/resume equivalence. A tiny CPU smoke and representative GPU
profile are part of authorized execution, not this planning-only change.

Keep the existing **500 GB strict artifact ceiling**, check free space before
large writes, and target no more than **40 GB incremental artifacts**. Store
content-addressed pixels and raw frozen features once, with dtype/grid/identity
metadata. Keep latest recovery states, selected/best diagnostic fits and bounded
epoch summaries rather than every full optimizer state forever. A disk-space
guard must leave an actionable resumable state before exhaustion.

### 10. Wall-Clock Forecast And Sol's Authority

Fix 9 measured about 4,034 seconds (1.12 h) for 1,028 usable demonstrations
across 81 episodes and 1,260 physical acquisitions; frozen-feature preparation
took 1,687 seconds (.47 h). Its S128 fit took about 185 seconds on cached
features, and its completed online stream took 7,700 seconds (2.14 h), including
its scheduled assessments. These are actual stage measurements, not the earlier
14-hour ceiling. They motivate the forecast but do not establish the cost of
the new token-sequence student or longer teacher-matched prefill.

| Stage | Additional active wall-clock estimate | Included work |
| --- | ---: | --- |
| 10A--10B: implementation, numerical repair, input checks and resource pilot | 1.50--2.50 h | Tests, failure reproduction, causal feature audit and realistic timing |
| 10C: additional stationary teacher collection | 3.25--4.50 h | Approximately 3,100 new usable histories, task scoring and saved media |
| 10C: new frozen-feature preparation | 1.75--3.00 h | Re-encode reused observations and cache all new visual/contextual inputs |
| 10D: 1x/2x/4x fitting and bounded development | .75--1.75 h | Three S128 fits, convergence checks, one bounded common repair and inspection |
| 10E: accepted critic and Fisher initialization | .25--.50 h | Actor parity, fresh equal-weight archive and numerical diagnostics |
| 10F: one full online stream and paired evaluations | 2.25--3.50 h | 1,024 intervals plus episode completion, evaluation scores and recordings |
| Reporting, integrity verification and closeout | .50--.75 h | Protected closing work |
| **Total forecast** | **10.25--16.50 h** | **Additional work; assumes compatible Fix 9 data/model reuse** |
| **Proposed ceiling for review** | **18.00 h** | **Not authorized by this draft** |

Replace this forecast after the early profile, before large-scale collection.
Measure cached fitting with representative full visual-token histories, not
the old four pooled recurrent inputs. Fit on GPU when useful, using detached
feature batches and leaving Qwen frozen; keep cached storage on CPU/disk as
needed. Exact caching, batching and validation/reporting optimizations are
preferred ways to protect the budget. Do not silently reduce visual information,
the 4x data target, S128 width, EWC rank or the online trajectory to make the
forecast look favorable. Report model-download/startup time separately but
charge it if incurred; an explicit local model override may avoid downloading.

Charge implementation/support, unsuccessful attempts, scoring, feature rebuilds
and closing work once in an incremental active-time ledger. Exclude user pauses
and node borrowing. Protect 3.5 hours for the single online assessment and .75 h
for closeout; unused allocations may cover the agreed work, not extra arms.
If the measured scope cannot fit the subsequently accepted ceiling, report the
forecast and exact resumable remainder rather than silently dropping evidence.

Once execution is authorized, Sol may fix numerical/engineering defects, choose
equivalent efficient kernels, adjust cache/batch placement, and make the bounded
common offline-fitting repair without repeatedly blocking on user review.
Record materially significant changes in the notebook and producer identities.
Imperfect results do not require escalation or an unlimited rescue search:
give initialization its declared data and fitting opportunity, continue with
the best valid candidate, and report the remaining limitation honestly. Freeze
the representation, learning recipe, task and fresh evaluation specification
before the online assessment begins. Finish with a clear account of whether
additional initialization data helped, whether steering fidelity improved,
and whether those gains survived actual unassisted control.

### 11. Execution Opening (2026-12-02)

The user authorized Fix 10 in full, including the proposed 18-hour incremental
ceiling. The new package is `numerical_experiment.picar_alignment_coverage`;
default output is
`cache/numerical_experiment/picar/phase3/alignment-coverage-fix10-v1`.
Two bounded workers implement numerical archive tests/repair and artifact-only
reporting; the parent owns input architecture, data, likelihood integration,
campaign and device execution. No old scientific module is edited for this fix.

The implementation uses separate 64-channel visual/guidance projections,
spatial token/readout positions and a standard single-layer S128 LSTM. Vision
tokens and pre-answer canonical-prompt context are frozen and cached by content;
overlapping histories refer to shared tensor files. Offline fitting trains only
the projections, LSTM and actor; the accepted representation remains frozen
during online FD+TD fitting. Reused Fix 9 collection source hashes still match.

Run/status/report/stop commands are available through
`~/.venv/bin/python -m numerical_experiment.picar_alignment_coverage`.
Use `--resume --clear-stop --offline --stage all` to continue the same root.
The resolved ignored configuration retains the explicit model-path override
after the first invocation; fresh clones can use the pinned default download.
Use the `stop` command for a graceful checkpoint request; unannounced node
restarts are also supported. The first device invocation stops at
`--stage resource` so the actual costs can be inspected before full collection.

### 12. Numerical Acceptance Correction (2026-12-02)

The saved Fix 9 G2 retirement was reproduced on a disposable copy: the original
float32 SVD fails with two CPU threads but succeeds with one. Inputs are finite,
and the float64 QR/core-SVD succeeds without jitter or rank reduction. This is
evidence of a numerical/backend failure, not proof of learner divergence.

Fix 10 V1's populated resource pilot then caught an additional precision-boundary
check: promoting stored float32 factors and their rounded full diagonal to
float64 requires accounting for storage roundoff before applying strict float64
tolerances. V2 validates that boundary using the original storage tolerance,
shrinks only roundoff-excess factor rows while preserving the full diagonal,
and retains strict checks after compression. Realistic repeated Fisher
insertions and checkpoint promotion are regression-tested. V1 collected no new
initialization or online data and is preserved with its complete time charge.

The active default root is now
`cache/numerical_experiment/picar/phase3/alignment-coverage-fix10-v2`; its
`--prior-attempt` receipt carries V1's ledger. A separate numerical acceptance
unit verifies the saved retirement with the final numerical producer before
new collection. The 18-hour ceiling includes both attempts.

### 13. Resource Readiness And Main Launch (2026-12-02)

V2 sealed software, numerical acceptance, collection reuse and the new device
profile at .351 cumulative active hours. Eighty-six focused new/inherited tests
passed. The final repaired archive completes the saved failing retirement with
rank 64, finite residuals and approximately 1.1e-7 represented-diagonal error.
The original source checkpoint is unchanged.

The canonical teacher/student prefill hashes match. Contrasting left/right
guidance changes the contextual vector (difference norm 6.59) while direct
visual tokens stay identical. This verifies input plumbing, not semantic
mastery. The 320x240 camera produces an 8x11 grid of 88 direct visual tokens.
Single-image frozen feature extraction measured .252 seconds, a full four-frame
batch-64 fitting forward/backward .0795 seconds, and a populated FD+TD head
update .0342 seconds. Device use was about 7.31 GB. The new offline fitted
inventory is 399,367 parameters; online fitting remains 4,193 LTM and 455 STM
coordinates. S128 and EWC rank 64 are independently recorded.

The remaining forecast is 8--14 active hours, to be refined by actual collection
and feature preparation. Full execution resumes with `--resume --clear-stop
--offline --stage all` in detached tmux session `plan19-fix10`, protecting it
from VS Code window reloads. The log is
`cache/numerical_experiment/picar/phase3/alignment-coverage-fix10-v2-main.log`.
Notebook and status updates continue during the run.

### 14. Live Recovery Check (2026-12-02)

A deliberate graceful stop during the new collection preserved 49 acquired
physical intervals, two completed episodes, and 17 rows of an episode awaiting
reward labeling. The campaign exited at .428 cumulative active hours. The same
V2 root resumed in `plan19-fix10`, reused its four sealed units, finished the
pending labels and advanced beyond n=63. No collection seed, episode split or
curriculum clock was reset. Support/verification time remains in the same ledger.
A further tiny CPU handoff test passed through recurrent feature preparation,
actor-preserving critic fitting and equal-weight rank64 Fisher construction.
The complete focused acceptance suite now contains 87 passing tests.

### 15. Reporting During Incomplete Units (2026-12-02)

A reporting-only helper, `numerical_experiment.picar_alignment_live_report`,
refreshes the artifact reader every 30 seconds in tmux `plan19-report-fix10`.
Saved scalar video receipts now expose a small guidance gallery while collection
or learning is still incomplete. These links are explicitly provisional and do
not become sealed outcome estimates. No checkpoint deserialization, model
inference or media decoding occurs in the notebook. The helper is separately
recorded by its producer hash; numerical source identities remain unchanged.
It exits when the campaign stops, and `--once` performs a single refresh.
Reporting checks cover provisional links and their separation from paired
endpoint evidence. Focused acceptance coverage now comprises 88 passing tests.

### 16. User-Requested Pause (2026-12-02)

The user requested the node back. Fix 10 checkpointed normally during stationary
teacher collection; the experiment and reporting workers exited, and no
experiment GPU process remains. The recovery manifest and checkpoint hashes
were verified. No scientific settings, completed units or earlier artifacts
were changed by the pause.

The ledger is 7,213.809572 cumulative active seconds (2.003836 hours), including
V1 and support work. New collection has 1,797 raw physical intervals, 108
completed episodes and three rows in the unfinished episode. Its 1,226 usable
teacher histories contain 1,021 training and 205 validation histories. With the
reused Fix 9 corpus, there are 2,254 usable histories and 1,828 training histories
toward the unchanged minimum targets of 4,112 and 3,228. No Fix 10 student fit
or online learning trajectory has begun. Four readiness units remain sealed.

The canonical root remains `alignment-coverage-fix10-v2`. On a later user
instruction to resume, run from the repository root:

```bash
~/.venv/bin/python -u -m numerical_experiment.picar_alignment_coverage \
  --resume --clear-stop --offline --stage all
```

This continues the saved episode and collection streams. Do not reset the
ledger, re-add previously charged support work or count the node-borrowing
interval as compute. Exact recovery details are at the top of
`PLAN19_HANDOFF.md`; inspect actual processes before starting another worker.

### 17. Authorized Resumption (2026-12-02)

The user authorized resumption. The saved collection checkpoint and all frozen
scientific source hashes verified successfully. The V2 campaign restarted in
detached tmux `plan19-fix10`, appending to the existing main log and reusing its
four sealed readiness units. It continues the same episode and random streams;
the node-borrowing interval does not enter the active-time ledger. Dataset
targets, architecture, learning recipe and the 18-hour ceiling are unchanged.

The reporting-only V2 reader merges the active child's scalar preview with the
campaign heartbeat, which deliberately omits epoch curves. Only the matching
unit may supply these provisional curves; stale previews from other units must
not appear as active fitting. This does not change scientific artifacts,
checkpoint identities, fitted parameters or the separation of provisional and
sealed evidence. Focused reader tests cover both matching and unrelated units.

Startup verification observed continued collection through 1,837 new physical
intervals and 109 completed new episodes. At that checkpoint the combined corpus
had 2,261 usable teacher histories and 1,835 training histories, with 22 rows
awaiting labeling in the current episode. The new checkpoint hashes verified;
the campaign was running without an error at approximately 2.05 cumulative
active hours. The reporting reader's 25 focused tests passed. These running
counts are not final collection denominators or evidence of student learning.

### 18. Second User-Requested Pause (2026-12-02)

The user requested the node back. The ordinary stop command preserved the active
collection checkpoint and the worker exited normally. Its recovery manifest and
payload hashes verified, and the notebook refresher recorded the paused state.
No experiment GPU process remains. No student fit or online trajectory has begun;
the four completed readiness units remain immutable.

At this pause there are 5,670 new raw physical intervals, 289 complete new
episodes and 20 rows in the unfinished episode. New usable teacher histories
number 2,342, split into 1,930 training / 412 validation histories. Including
reused data, the corpus has **3,370 usable histories / 2,737 training histories**.
The targets remain at least 4,112 / 3,228. Raw physical intervals are not usable
teacher targets; invalid/fallback intervals remain in acquisition accounting.

The ledger is 23,033.168245 active seconds (6.398102 hours), including V1 and
support work. Keep the 18-hour ceiling and exclude node borrowing. On a later
resume instruction, continue the same V2 root with `--resume --clear-stop
--offline --stage all`; do not reset collection or re-add past support charges.
The exact transaction is recorded at the top of `PLAN19_HANDOFF.md`. Collection
has been slower than the initial forecast; reassess remaining costs once it
seals, without silently reducing the agreed data targets or protected online
assessment. This pause itself does not change experimental scope or settings.

### 19. Second Authorized Resumption (2026-12-02)

The user authorized continuing. The saved collection recovery manifest/payload
and frozen scientific source hashes verified. The V2 campaign restarted in
tmux `plan19-fix10`, reusing four sealed readiness units and loading the frozen
Qwen model. The notebook refresher restarted separately. The same configuration,
collection streams and unfinished episode continue; the preceding 6.398102-hour
ledger carries forward without charging node borrowing. Dataset targets,
protected assessment time and the 18-hour ceiling remain unchanged. No new
scientific or reporting code was introduced for this restart.

### 20. Interrupted-Run Forecast Review (2026-12-03)

The user borrowed the node, then requested a check-in and revised forecast
before any further execution. No worker remains. Root progress's `running`
value is the last saved heartbeat, not live process state. The latest collection
checkpoint verified at 8,606 raw intervals and 427 completed episodes, with 13
rows in the unfinished episode. It contains 2,710 new usable histories, or
**3,738 total usable / 3,046 training histories** including reuse. At least
374 further usable histories and 182 training histories are needed. Feature
preparation, all three student fits and the online assessment have not begun.
The saved ledger is **10.355684 active hours**; node borrowing is excluded.

The previous 8--14-hour resource forecast was an opening estimate and must not
be treated as a current countdown. The artifact-based replacement is:

| Remaining work | Additional active hours, unchanged implementation | Basis and qualification |
| --- | ---: | --- |
| Finish stationary teacher collection | 4.5--7 | 374 histories at approximately 57--83 usable histories/hour, assuming the rate stops deteriorating; finish the last episode |
| Frozen vision/context features | 2--3 | Measured .252s per uncached row; full current/next histories, cache reuse and I/O remain uncertain |
| Nested 1x/2x/4x fitting | 1--3 | Measured .0795s per representative full batch, with allowance for validation, tensor reads and checkpoints |
| Bounded development, critics and Fisher | .3--.8 | Eight development episodes and all unique initial training histories |
| One online G stream and scored tests | 2.25--3.5 | Earlier complete stream took 2.14h; new input architecture needs allowance |
| Integrity verification and closeout | .5--.75 | Protected reporting and completion work |
| **Rounded additional forecast** | **11--18** | **Planning range, not a confidence interval or guaranteed upper bound** |
| **Projected total, including prior work** | **Approximately 21--29** | **Exceeds the approved 18h ceiling** |

The remaining 18h allocation is about 7.64h, and the existing 13.75h preparation
guard leaves only 3.39h before online time is protected. The unchanged forecast
therefore does not fit either constraint. No limit was raised in this review.
The slowest recent rate may continue deteriorating; simply granting more time
without addressing the bottleneck is not the recommended next action.

**Why the slowdown is not just four times the data.** Joining saved parent
heartbeats to completed-episode record counts gives:

| Charged-hour interval | Usable teacher histories/hour | Physical intervals/hour |
| --- | ---: | ---: |
| 1.00--2.00 | 622 | 1,103 |
| 2.00--4.00 | 331 | 947 |
| 4.00--6.00 | 203 | 830 |
| 6.00--8.00 | 130 | 765 |
| 9.00--10.00 | 64 | 721 |
| 10.00--10.36 | 57 | 669 |

The collection has made 18,481 durable checkpoint commits. Latest recovery state
is 38.5MB; journal manifests account for 479GB cumulative state payloads written
and mostly pruned, while retained collection artifacts occupy about 5.2GB.
Three bounded, two-thread CPU probes serialized the same trusted state in
1.485/1.672/1.569s, excluding disk writes. Omitting only the accumulated
`initial_records` on a disposable in-memory copy reduced the median to .349s.
These probes did not change an artifact, invoke Qwen or run a learner.

Chronological probes of episodes 5--9, 195--199 and 420--424 found 64/70, 32/107
and 7/108 intervals with teacher actions, respectively. Their median completed
inference times were .658/.908/1.289s; the last crosses the one-second control
deadline. The late group had 47 inference-expired intervals. No schema recovery
appeared among these sampled delivered targets. Growing serialization and
real-time deadline misses are observed facts; their causal connection is a
strong engineering hypothesis, not yet isolated by a controlled profile.

**Recommended conditional route.** Before more collection, version a compact
recovery representation that refers to verified immutable completed-history
payloads rather than serializing every accumulated history at every physical
interval. Preserve current-episode state, pending labels/inference, RNGs,
simulator receipts and exact evidence identities. Do not disable checksums,
weaken crash consistency, pause physical clocks for inference or silently
change deadlines, teacher prompts, guidance, data targets or learning settings.
Verify recovery equivalence and measure end-to-end usable histories/hour before
committing the remaining collection. Existing observations remain preserved.

Allowing .5--1h for that repair/profile, a **conditional planning target is
8--13 additional active hours, approximately 18--24 total**, if collection
recovers to 200--400 usable histories/hour and cached fitting meets its allowance.
These rates have not been demonstrated by the repaired implementation. A
**24-hour total ceiling** is a recommendation for discussion, not authorization.
Failure to recover throughput requires another forecast, not an unlimited run.

This review changes reporting only. A bounded scalar JSON sidecar preserves the
checkpoint identity, throughput samples, probe timings and forecast assumptions.
The V3 notebook reader displays the revised stage table near progress without
mutating canonical progress, completed units or scientific source identities.
No GPU work, new observations or training were performed. Execution remains
stopped pending the user's next instruction.

### 21. Deferred Performance Debt And Reusable Initialization (2026-12-03)

The user prefers to document the checkpoint-performance issue as engineering
debt rather than spend the next implementation cycle repairing it. Section 20
and its measurements remain the historical diagnosis; its proposed performance
repair is **deferred**, not an execution prerequisite selected by the user.
Do not repeat the growing-full-state checkpoint design in future campaigns.
Prefer verified immutable payload references and bounded recovery state, and
profile usable-data throughput under realistic simultaneous inference,
checkpointing and scoring rather than an isolated GPU kernel. Preserve crash
recovery and the real-time physical clock when eventually addressing this debt.
No larger time ceiling or resumed run is authorized by this documentation step.

**The main investment to preserve is the post-initialization model:** after the
large stationary collection, distillation, critic initialization and initial
Fisher construction, but before any online distribution-shift tuning. The
current implementation already seals the following separate units before
entering the online trajectory:

| Retained unit | Reusable contents |
| --- | --- |
| Each `distillation-*` unit | Its final fit and selected best-KL / best-steering parameter states, optimizer/scheduler state and diagnostic curves, for 1x/2x/4x data |
| `selection-*` | Accepted 4x visual/guidance projections, S128 LSTM and actor parameters, with selected epoch and data-size identity |
| `initial_fit-*` | Actor-preserving initialized twin critics and selected full head state |
| `initial_archive-*` | Complete initialized learner vector, EWC anchor and rank64-plus-diagonal archive, target/moment state, likelihood recipe and named RNG states |
| Collection / feature units and run configuration | Original observations/targets, episode splits, feature references and frozen producer/configuration identities needed for reproduction |

Together, `selection-*` and `initial_archive-*`, with their resolved configuration
and frozen-backbone dependency, reconstruct the **full pre-online initialization**.
The actor/critics and archive can be restored into a new learner; online RNG
streams may deliberately be fresh and must be recorded. The frozen Qwen weights
need not be duplicated in every checkpoint, but their pinned identity and the
same preprocessing/prompt/input contract must be respected. Record the exact
accepted unit paths and receipts in the final handoff so future experiments do
not have to rediscover them or repeat initialization.

These units have their own final `CURRENT.json` checkpoint and `COMPLETED` seal.
Later online checkpoints live in a different unit and cannot overwrite or prune
them. Recovery pruning keeps the latest two ordinary state payloads **within
each incomplete unit**; it is not a promise to preserve every minibatch, epoch
or intermediate online model. Best fit candidates and each completed stage's
final state remain available even after the online run finishes or performs
poorly. Future archival must preserve this dependency closure, not merely the
last online checkpoint file.

At this check-in the new post-initialization model **does not exist yet**:
collection is still incomplete. More data is intended to improve initialization
quality, not proof that it will. Judge the resulting model by the planned
held-out imitation/steering diagnostics and unassisted development outcomes;
preserve the selected initialization regardless of subsequent online results.

An expanded tiny CPU handoff test seals the selected representation and initial
Fisher/learner, exercises later online recovery pruning, verifies the original
sealed files are unchanged, and restores the representation, actor, learner
vector, EWC anchor and diagonal from those saved artifacts. This retention check
changes no frozen scientific source, configuration, model or experiment data.

### 22. Authorized 30-Hour Budget And Resumption (2026-12-03)

The user requested resumption and explicitly authorized **up to 30 active hours
total**, including the 10.36 hours already charged. This supersedes the earlier
18-hour ceiling; it is not 30 additional hours. Checkpoint-performance repair
remains deferred debt, and the fixed scientific scope/data targets are unchanged.

The separately versioned `numerical_experiment.picar_alignment_budget` wrapper
preserves the canonical V2 directory, configuration hashes and all frozen
scientific files. A guarded Python AST transformation changes only the two
operational stop comparisons and progress's displayed ceiling. It requires the
exact original scope and matching frozen source hashes, and rejects structural
drift. The original resolved protocol remains at 18h for identity verification;
the separate authorization receipt is the authoritative operational extension.

| Operational limit | Approved charged-hour threshold |
| --- | ---: |
| Total ceiling, including prior attempts/support | 30.00 |
| Preparation guard, protecting online and closing work | 25.75 |
| Scientific stop, protecting closeout | 29.25 |
| Protected online allowance | 3.50 |
| Closeout reserve | .75 |

The wrapper archives itself, the transformed runner and a scalar protocol under
`reporting/budget-extension-v1`; publication is write-once and rejects different
provenance. It preserves the existing cumulative ledger, counts new support work
once and excludes node borrowing. Seven focused CPU tests passed before GPU
restart. The checkpoint and all original scientific source hashes verified.

The detached main session remains `plan19-fix10`, appending to the existing V2
main log. Future resume commands must use:

```bash
~/.venv/bin/python -u -m numerical_experiment.picar_alignment_budget \
  --resume --clear-stop --offline
```

The ordinary Fix10 `stop` command remains compatible. The reporting-only V4
reader displays the approved ceiling and records that the old 18h/preparation
warnings belong to the earlier forecast. No collection optimization, new arm,
changed reward, numerical estimator or model-selection rule was introduced.
Preserving the sealed post-initialization model described in section 21 remains
a priority before online tuning begins.

The restart advanced collection to n=8,620 and saved a verified new checkpoint
at approximately 10.461 cumulative charged hours. No error was reported; frozen
scientific hashes still match. Combined budget-wrapper, reader and initialized
model-retention checks passed 36/36, and the notebook displays the approved
30-hour ceiling. No student-fitting or online-learning result is implied by
these restart checks.

### 23. Recovery After Another Node Interruption (2026-12-03)

The user requested resumption. No experiment or tmux worker remained. The latest
checkpoint manifest/payload, frozen scientific sources, budget wrapper and
archived transformed runner verified. The saved collection contains 11,091 raw
physical intervals, 544 completed new episodes and two rows in the unfinished
episode. Combined with reuse, there are 3,892 usable histories and 3,175 training
histories toward the unchanged minimum targets of 4,112 and 3,228. No student
fitting or online assessment has begun.

The saved ledger is 14.132647 active hours; node borrowing is excluded. The same
V2 campaign resumes through `numerical_experiment.picar_alignment_budget` in
`plan19-fix10`, with the original append-only log and a separate notebook refresh
session. The approved total ceiling remains 30h. The performance repair stays
deferred; no scientific, configuration or numerical changes were made for this
restart. Recovery continues the same episode and named random streams.

Post-startup verification confirmed collection advanced beyond n=11,104 and
published a new manifest/payload-verified checkpoint at about14.183 charged hours.
Both detached workers remained live, with no reported error. These are recovery
checks, not new student-learning results.

### 24. Recovery Near The Collection Minimum (2026-12-04)

Another unannounced node interruption left no surviving experiment or tmux
worker. Before resumption, the saved collection manifest/payload and all frozen
scientific, budget-wrapper and transformed-runner hashes verified. Transaction
`5222337ec26d4204a61f7898b94a9b8d` contains 14,417 raw physical intervals,
699 complete new episodes and 21 rows in the unfinished episode. Including
reuse, the corpus has **4,059 usable / 3,314 training histories**, against
unchanged minimum targets 4,112 / 3,228. Collection still needs at least 53 more
usable histories, with whole-episode completion; the training minimum is met.
Student fitting and online learning have not begun.

The saved ledger is **19.514906 active hours**. The approved total ceiling
remains 30h, with the existing 25.75h preparation guard protecting online and
closing allocations. The same budget-wrapper command and detached main/report
sessions resumed the canonical V2 campaign. Startup journal replay precedes
fresh GPU work. Node borrowing is excluded, performance optimization remains
deferred, and no scientific source, setting or data target changed.

Recovery verification then confirmed a new manifest/payload-checked transaction
`c05401d81ff04514985654b015dc28c4`, containing 4,060 usable / 3,315 training
histories and 700 complete new episodes. Collection advanced to 14,426 raw
intervals at about 19.570 charged hours. Both detached workers remained live,
with GPU activity, notebook refresh and no reported error. These checks verify
resumption, not initialization quality or downstream learning.

### 25. Completed-Collection Reporting Repair (2026-12-04)

Collection sealed successfully after 753 new episodes and 15,538 physical
intervals, with 3,084 new usable histories (4,112 including reuse). Before any
student fit, the automatic report rebuild rejected its 33,016,575-byte summary
against an 8 MiB per-file guard. The same valid summary also contains 1,192,013
JSON values, above the inherited 500,000-value complexity guard. This was a
reporting-capacity defect, not a failed collection or oversized notebook.
Because report refresh runs between campaign stages, its exception stopped the
campaign at 21.622953 charged hours. The user authorized repair and resumption.

Reporting-only reader V5 permits **64 MiB / 2,000,000 JSON values for completed
collection summaries only**. Ordinary summaries retain 8 MiB / 500,000 values;
progress retains its 2 MiB byte limit, and the 64 MiB aggregate read budget,
nesting/array bounds, finite-number validation, schemas, path checks and
completed-only evidence rules remain enforced. Collection directory/operation
labels must agree. No frozen scientific source, immutable artifact, data target,
numerical method, scientific identity or 30-hour budget setting is changed.

Acceptance includes separate byte/complexity limits, rejection of oversized or
invalid inputs, compact notebook output, preservation of sealed collection
files, and the existing numerical/budget/recovery checks. Against the actual
saved corpus, notebook reconstruction took about 1.7 seconds and produced a
6.22 MiB notebook, preserving all historical cells and all 15 checked sealed
summary/manifest/completion-marker files across five units. Full episode detail
is not embedded in notebook output. Producer/protocol evidence is saved under
`reporting/summary-reader-v1`. Timed repair support is added once to the existing
active ledger; interruption and discussion downtime are not charged.

Resume uses the same approved budget wrapper and detached main/report workers.
It reuses the completed collection before feature preparation and nested
1x/2x/4x student fits. Initialization itself remains incomplete until the fitted
representation and initial learner/archive units are sealed.

The complete focused reporting, budget-wrapper and numerical test selection
passed **49/49**. The sealed collection's summary hash matches its completion
manifest; frozen scientific and operational-wrapper hashes still match. Timed
repair support of 168.589210 seconds is charged once (cumulative support
1,570.822266 seconds before normal wrapper bootstrap). Both detached workers
were restarted using the existing append-only logs and approved budget wrapper;
no new data collection is authorized or required by this repair.

Restart verification confirmed reuse of the sealed collection and advancement
to frozen visual/matched-language feature preparation: 16 / 4,112 histories at
about 21.715 charged hours. Feature checkpoint
`3c5df3e455974e07b378463441c999ed` passed manifest/payload verification and
all frozen scientific source hashes still match. Both detached workers are
live, with GPU activity and notebook refresh. Nested fitting and downstream
initialization quality remain to be assessed; this repair changes no estimand.

### 26. Graceful Pause During The 4x Fit (2026-12-04)

The user requested node borrowing. Fix10 checkpointed and exited normally with
status `paused`; the reporter refreshed the notebook's paused view and exited.
Collection and frozen-feature preparation are sealed, as are the 1x and 2x
distillation units. The common corpus is 4,112 histories, split into 3,361
training / 751 validation histories. The 1x fit selected epoch 63 (validation
KL .8740925); the 2x fit selected epoch 98 (validation KL .3707036). These are
development/selection diagnostics, not new downstream navigation results.

The 4x unit `distillation-6052d36268d0` remains incomplete at saved epoch 35,
cursor 320 and 117,955 exposures. Recovery transaction
`4c3b2a809f7d411eb63f1f580b955b64` passed manifest/payload verification and
contains model, optimizer, scheduler, curves and best candidates. Frozen
scientific and budget-producer hashes still match. Resume this checkpoint only
after the user requests it; the root `STOP` marker remains intentionally set.

The saved ledger is 25.420950 active hours. The 30h ceiling and 25.75h
preparation guard remain unchanged, leaving .329h before the preparation guard
and 4.579h under the total ceiling. Node borrowing is not charged. Review this
remaining preparation allowance on resumption; no permission was granted to
shorten the planned fit or reallocate the protected online allowance. The 4x
selection, initial learner/Fisher and online learning stream are not complete.

### 27. Resuming The Saved 4x Fit (2026-12-04)

The user requested resumption. No prior worker remained and the GPU was free.
The saved epoch-35/cursor-320 fit checkpoint and all frozen scientific,
operational-wrapper and V5 reporting-producer hashes verified. The same V2
campaign restarted in `plan19-fix10` using the approved budget wrapper and
append-only log. The sealed collection, frozen features and 1x/2x fits are
reused; no scientific setting or data target changed.

The restart ledger is 25.420950 active hours, leaving 19.743 minutes until the
unchanged 25.75h preparation guard and 4.579h under the 30h ceiling. This is not
authorization to shorten the fit, modify model selection or reallocate the
protected online/closing allowances. The campaign will checkpoint if its guard
is reached, with incomplete initialization reported as incomplete. Node
borrowing remains excluded and earlier support charges are not added again.

Recovery verification confirmed reuse of all completed preparation units and
fresh 4x fitting beyond the saved position: epoch 36 / cursor 3,361, with
124,357 exposures at about 25.487 charged hours. Transaction
`3204216a2bd74c72a37e5a6f027ddac4` passed manifest/payload verification;
frozen scientific hashes still match. Both detached main/report workers are
live, with GPU activity and refreshed notebook output. This is a recovery check,
not completion of the 4x fit or online initialization.

### 28. Authorized 33-Hour Total And Continued Initialization (2026-12-04)

The campaign stopped normally at the preparation guard after 25.752945 charged
hours, saving the incomplete 4x fit at epoch 68 / cursor zero and 228,548
exposures. Collection, frozen features and the 1x/2x fits remain sealed. The
4x fit's best validation KL was .3002193 at epoch 65; the existing patience-40
rule or maximum 240 epochs still determines completion. No early acceptance or
shortened fit is introduced. The remainder forecast is **3.5--6.5 additional
active hours**: .3--1.5h fitting, .5--1h remaining initialization/readiness,
2.25--3.5h online learning/evaluation and .25--.5h audit/reporting.

The user explicitly approved the recommended **33-hour total ceiling**, three
hours above the previous authorization, including all earlier attempts and
support. This is not 33 additional hours. Updated operational thresholds:

| Limit | Charged Hours |
| --- | ---: |
| Preparation guard | 28.75 |
| Scientific stop | 32.25 |
| Total ceiling | 33.00 |
| Protected online allowance | 3.50 |
| Protected closeout allowance | .75 |

The separately versioned `numerical_experiment.picar_alignment_budget33` entry
point preserves the earlier 30h launcher and `budget-extension-v1` receipt.
It uses the same guarded AST transformation of only two stop comparisons and
the progress display, preserving the original resolved configuration/18h
identity and every frozen scientific file. New producer, runner and protocol
are published write-once under `reporting/budget-extension-v2`. The new command
supersedes earlier resume commands:

```bash
~/.venv/bin/python -u -m numerical_experiment.picar_alignment_budget33 \
  --resume --clear-stop --offline
```

Reporting-only V6 validates both budget receipts and displays the later
authorization without modifying either. A malformed newer receipt fails rather
than silently falling back; a superseding receipt cannot reduce the ceiling.
Allocation-limited/paused views display the current stop message rather than
an inherited historical error. The larger-collection reader repair remains in
place. Focused operational, reporting and numerical tests passed **60/60**,
including preservation of the 30h producer/protocol and original run identity.
Reader provenance is recorded alongside the new budget receipt.

Resume the same V2 run, 4x model/optimizer/scheduler and named random streams.
Keep the append-only main log, refresh the notebook during execution, and seal
the selected post-initialization representation and learner/Fisher before online
tuning. No scientific condition, data target, fitting rule, reward, likelihood
or archive representation changes. Preserve cumulative active/support charges;
only newly timed implementation work is added once, and downtime is excluded.

The bounded operational/reporting update adds 206.978876 support seconds once
(cumulative support 1,777.925206 seconds before normal wrapper bootstrap), with
the charge and reader producer/protocol recorded alongside the new budget.
The main worker restarted in detached tmux and published the 33h ceiling;
the report helper is live and reads 28.75h as the new preparation guard while
preserving the historical 30h receipt. No prior active time was reset.

Post-startup verification confirmed fresh 4x fitting at saved epoch 69 / cursor
3,361 and 235,270 exposures, around25.865 charged hours. Transaction
`663023a733764ad3b700831964f34146` passed manifest/payload verification;
frozen scientific and new budget-producer hashes still match. Both detached
workers are live with GPU activity. Actual notebook output displays the 33h
ceiling and 28.75h preparation guard. These are recovery checks, not completion
of initialization or online learning.

### 29. Fix 10 Completion And Reusable Initialization (2026-12-04)

All 16 computational units and the root orchestration completed and sealed.
The 4x fit stopped by its existing patience rule at epoch 105, selecting epoch 65
with validation KL .3002193. Initial learner/Fisher preparation and the one
authorized online G trajectory completed, followed by a passed final audit.
The theory notebook is unchanged. Final charged time is **27.832064 active
hours**, below the approved 33h ceiling. Both detached workers exited and no GPU
compute worker remains. The final Fix10 notebook section reports completion.

The reusable pre-online snapshot is preserved separately from online tuning:
`selection-048588f4c49b` contains the accepted maps/LSTM/actor,
`initial_fit-024b721f3274` contains the initialized critics, and
`initial_archive-3c4c79b7bd2f` contains the full initial learner and rank64
Fisher. All paths are under the canonical V2 root's `units` directory. The
4x distillation unit and both best-candidate states remain sealed too. Exact
transactions and restoration dependencies are recorded at the top of
`PLAN19_HANDOFF.md`; preserve this dependency closure for future experiments.

Completion-manifest, final-file and checkpoint-payload hashes verified at
closeout for orchestration, selection, initial critics/archive, 4x distillation,
online trajectory and final audit. Old root progress error/message strings are
historical carryover, not a new failure. The completed initialization and
single-agent capability results must not be presented as replicated evidence
of FD superiority or a new sample-saving statistic.

## Phase 3 Fix 11: STM Shape And Retention-Calibrated Learning (Proposed, 2026-12-05)

**Status: planning only.** Astra authors this amendment; Sol owns implementation,
profiling, calibration, execution and closeout after a later execution request.
The working expectation is **18--21 additional active hours**, with a range
of **15--23.5 hours** to refine after profiling and a **proposed 24-hour ceiling**.
This does not restart Fix 10, authorize execution now, or include physical
robot operation. Preserve all earlier plan sections, artifacts and results.

### 1. Motivation And Scientific Question

The objective remains continual learning with limited new observations and
compute. Fix 10 made initialization substantially more credible, but did not
establish efficient navigation learning. On its common 751 validation histories,
the selected 1x, 2x and 4x fits had the following imitation quality:

| Initialization | Unique training histories | Teacher KL | Action agreement | Direction-balanced steering RMSE |
| --- | ---: | ---: | ---: | ---: |
| 1x | 807 | .8741 | 67.1% | 19.5 degrees |
| 2x | 1,615 | .3707 | 87.9% | 13.7 degrees |
| 4x | 3,361 | .3002 | 91.2% | 12.3 degrees |

These are selection-validation measurements, not untouched task evaluations.
Only the 4x model received subsequent online training. Its eight-layout paired
return changes were +5.494 for Initial A (95% interval -2.548 to +13.536) and
+0.183 for Final A (-12.331 to +12.697), with zero endpoint wins. Those intervals
condition on one trained agent. They neither establish a reliable task gain
nor identify the downstream effect of additional initialization data.

Fix 10 inherited its online recipe and gave all actor/critic linear maps
rank-one STM. Better initialization may need a different balance of temporary
flexibility and preservation. Small head-only STM was useful in earlier
controlled work, while flexible critics could help or destabilize Bellman
learning here. Both possibilities deserve a direct comparison.

The user considered freezing the initialized heads and adding new LTM LoRA.
The agreed design instead **keeps the existing dense LTM head coordinates
trainable**, preserving their initialized Fisher archive directly. Vary STM
shape and calibrate its influence. No new LTM adapter chart is introduced.

**Question:** from the same well-initialized model and retained-information
summary, which STM placement and size gives the best category-A learning per
new observation, at comparable Initial-A retention and acceptable compute?

### 2. Conditions And Fixed Scope

Existing LTM means the **4,193 actor/twin-critic head parameters**, including
biases. It does not mean unfreezing Qwen, the visual/guidance projections, or the
S128 LSTM. Those representations remain frozen and their features cacheable.
Every condition uses replay and rank-64-plus-diagonal EWC.

| ID | Reader label | STM placement | STM rank | STM parameters | Initial FD coefficient |
| --- | --- | --- | ---: | ---: | ---: |
| R | Replay/EWC | None | 0 | 0 | 0 |
| A1 | Actor r1 FD | Actor only | 1 | 135 | Calibrated |
| A2 | Actor r2 FD | Actor only | 2 | 270 | Calibrated |
| H1 | All r1 FD | Actor and both critics | 1 | 455 | 12.142951965332031 |
| H2 | All r2 FD | Actor and both critics | 2, capped at 1 for scalar outputs | 884 | Calibrated |

The actor matrix is 7 by 128. Each critic has a 12 by 135 input map and
a 1 by 12 output map. A rank-$r$ adapter contributes $r$ times the sum of the
matrix dimensions; no new STM bias is added. Verify this inventory in code.
LoRA rank is unrelated to EWC rank 64. H1 is the Fix 10 architecture.

After development, select one FD condition F and add **F-off**, with exactly
the same STM placement, rank, initial parameters and selected numerical recipe,
but FD coefficient zero. Its STM remains trainable through the data objective.
This is the matched FD ablation; R has no STM at all. Do not label either one
simply "Replay" without this distinction. The notebook needs one concise
sentence explaining that all learning conditions replay data.

The first survey covers R, A1, A2, H1 and H2. Fresh assessment covers **R, F
and F-off**, not another copy of the complete grid. F-off estimates removal of
FD at the selected recipe, not the performance of an independently optimized
FD-free method. The R-versus-F comparison estimates the calibrated complete
treatment, including its different parameter count.

Keep category A only, with the unchanged broad Initial-A layout distribution
continuously contracting to Final A's guaranteed initial-path blocking.
Preserve textures, steering, target placement, physical timing and episode
deadline. Training guidance starts at probability .5 per action and tapers to
zero on the existing acquisition clock, reaching zero at nominal interval 768.
Do not shorten or accelerate this curriculum to fit more configurations.
Evaluations have neither guidance nor exploration.

Keep the signed-square task reward and its divide-by-ten learning encoding,
frozen six-example Qwen evaluator, probability-weighted controls, AWAC/TD
likelihood, and actor/critic variances 16/16. Default recipe: replay capacity
256, batch 64 plus current, four replay rounds, three inner steps, learning
rate .001, temperature 1, exploration SD 2, target rate .05, ridge ratio .1,
pi .025, FD step .01, four integration draws and log-weight bound 5.
Only the bounded numerical/regularization calibration below may change these
defaults. No B, new initialization collection, representation tuning, EWC-rank
sweep, LFU, adaptive pi, reward redesign or replay-capacity factorial.

### 3. Initialization Reuse And Numerical Contract

Use the sealed source
`cache/numerical_experiment/picar/phase3/alignment-coverage-fix10-v2`.
Verify and record completion manifests, payload hashes, source identities,
model revision, feature/prompt contract and these pre-online units:

| Unit | Reused content |
| --- | --- |
| `selection-048588f4c49b` | Accepted 4x projections, S128 recurrent model and actor |
| `initial_fit-024b721f3274` | Actor-preserving initialized twin critics |
| `initial_archive-3c4c79b7bd2f` | Initial LTM anchor, target/moment state and rank-64 Fisher |

Reuse the selected epoch-65 model, not the best-steering diagnostic checkpoint
or the final online agent. Keep all 3,361 initialization training histories
equally represented in the initial archive. No initial pi decay, validation
insertion, repeat counting of optimization exposures, or new critic refit.
Report initialization cost separately from incremental online costs.

Restore LTM, target and optimizer state **by parameter name and shape**, not
by old flattened offsets: STM removal/resizing changes those offsets. Preserve
the same LTM coordinate order for the anchor, full diagonal and correlated
factor. Create neutral STM with random A and zero B; never zero both factors.
Reuse H1's original STM initialization. For shared modules, use the same
rank-one factors across conditions; rank two appends separately seeded rows/
columns with zero output. Keep the same adapter scaling convention, record it,
and seed by module/bank rather than by parameter iteration order.

At zero STM output the complete conditional model, its LTM derivatives and
its LTM Fisher block are unchanged. Thus the **same initial LTM archive is
valid for every condition**. Verify this on fixed training records using
identical model-label draws. Changing STM shape does not justify replacing
the initial archive with zeros, a diagonal approximation, or a smaller sample.
If a reuse check fails, investigate mapping/likelihood/state differences; do
not silently weaken the initial-information requirement.

For an adapted head, retain

$$
y=W_Lx+b_L+B_SA_Sx.
$$

The EWC term remains in the established LTM chart,

$$
R_{\mathrm{EWC}}(\theta_L)
=\frac{\omega}{2}(\theta_L-a)^T\widehat{\mathcal I}_L(\theta_L-a),
\qquad \omega=\frac{1-\pi}{\pi},\quad \pi=.025.
$$

Retain the corrected implicit EWC solve and float64 thin-QR/core-SVD archive
compressor. Keep anchors, archive and detached conditional targets/weights
fixed within each three-step local fit. Recenter only after an accepted fit;
admit each observation to the archive exactly once, on replay eviction.
An initially zero explicit EWC gradient must not remove the Fisher from the
implicit solve. Track its effect on the proposed step as well as post-step
penalty; a zero first-step penalty alone is not evidence of unused EWC.

For STM dimension $d_S>0$, preserve the existing age-weighted symmetric FD
penalty, with $\theta^\pm$ displaced only in STM:

$$
P_{\mathrm{FD}}=
\frac{\lambda}{|\mathcal B|\epsilon^2d_S}
\sum_{i\in\mathcal B} w_i^2
\frac{
D_{\mathrm{KL}}(p_{\theta^+,i}\Vert p_{\theta^-,i})
+D_{\mathrm{KL}}(p_{\theta^-,i}\Vert p_{\theta^+,i})
}{2},
\qquad
\theta^\pm=\theta\pm\frac{\epsilon}{2}u_S.
$$

Here $u_S$ contains the existing random signs, $\epsilon=.01$, and
$w_i=\min(1,\max(0,(n-n_i-1)/C))$ is the existing acquisition-age weight,
with arrival index $n_i$ and replay capacity $C=256$. Each $p_{\theta,i}$ is
the conditional model at record $i$'s inputs and detached reference design,
held common within the comparison. Integrate
over the same working likelihood used by the NLL/Fisher; numerical draws are
not new observations. Report $\lambda$, $d_S$, weighted/unweighted penalty and
gradient norms by LTM/STM block. For R, bypass the FD branch entirely: no
division by zero and no trainable dummy STM parameters.

**Actor-only nuance:** with frozen features, additive actor heads, fixed
conditional variances and detached design, actor-only perturbations can give
FD no direct LTM gradient. The critic conditional distributions are identical
at a common action in that KL comparison. This is a legitimate condition:
FD can constrain STM and thereby change how the shared data objective fits
LTM, without directly forcing a transfer gradient. Test this property and
report it; do not reinterpret a predicted zero gradient as a software failure
or claim that successful returns prove information transfer. All-head STM
can have different coupling through nonlinear critics.

### 4. Implementation, Resource Probe And Cached Calibration: 11A--11B

Implement a separate runner, provisionally
`numerical_experiment.picar_stm_shape`, and a new immutable root,
`cache/numerical_experiment/picar/phase3/stm-shape-fix11-v1`.
Reuse existing feature, likelihood, archive, simulator and reporting helpers.
Keep the old scientific producers runnable; do not modify their sealed runs
or silently reinterpret their schemas to support variable STM shapes.

Before long work, establish:

- Exact named LTM/state restoration; identical initial predictions, mapped
  controls and LTM Fisher factors across conditions; expected parameter counts.
- H1 agreement with the source on representative fits/retirements with restored
  RNGs; finite three-step R/A1/A2/H1/H2 fits and nontrivial EWC solve influence.
- FD gradients against finite differences, the actor-only property above,
  frozen conditional designs, and F/F-off parity when lambda is zero.
- No transformer/recurrent gradients; instruction-sensitive cache identity;
  equal initial weighting and once-only retirement; paired RNG isolation.
- Tiny CPU end-to-end and interrupted/resumed equivalence checks, immutable
  collision handling, and artifact-only partial/complete reporting.

Profile complete fits, factor generation/compression, feature inference,
reward scoring, recording and checkpointing. Report median/p90 latency and
end-to-end seconds per acquisition early in the notebook. Fix 10's online unit
took 5,356 seconds (1.49 h), of which recorded head fitting took only 33 seconds.
Collection, scoring and evaluation dominate; fewer STM parameters need not
yield proportionate end-to-end savings. Verify throughput rather than copying
the initialization-heavy 27.83-hour campaign forecast.

Use source **training** records and disposable learners for bounded numerical
calibration. No initialization-validation or assessment outcomes select
settings. Include several accepted updates before measuring FD influence;
zero-output initialization alone is not representative. Start at the inherited
learning rate and allow a shared check of .0003, .001 and .003 only if needed
for under-solving, instability or excessive policy movement. Keep one common
rate across shapes; log the diagnosis and selection rule.

For H1, retain $\lambda_0=12.142951965332031$ as the reference. For each other FD
shape, examine $\lambda\in\lambda_0\{1/4,1,4\}$ on the same ordered cached fits and
record predictive KL, physical steering change, FD/data gradient ratios and
accepted displacement. Choose the nearest numerically healthy influence to
H1, using log-distance of median FD/data STM-gradient ratio, with ties favoring
$\lambda_0$ and then smaller $\lambda$. A zero/near-zero denominator must be flagged,
not converted into a huge coefficient. If the reference is uninformative,
retain $\lambda_0$ provisionally and report why. This calibrates numerical scale,
not navigation quality or equal physical effects across different placements.
Freeze these provisional recipes before online development.

### 5. Complete Development Survey And Retention Calibration: 11C

Run **one complete 1,024-acquisition development trajectory per condition**,
finishing the last natural episode. Recommended order is R, H1, A1, A2, H2.
Use a new named development seed namespace disjoint from Fixes 5--10 and
fresh assessment. Each starts from the common pre-online snapshot with an
empty online replay and reset curriculum/guidance clocks. Do not carry trained
endpoints from one configuration into another.

Pair exogenous layout streams, guidance availability, exploration draws and
evaluation layouts wherever possible. RL actions change visited states,
episode lengths and subsequent rewards: paired seeds do not mean identical
realized training observations. Key random streams explicitly by their
meaningful clocks; new adapter/FD draws must not shift environment RNGs.

Evaluate unassisted Initial A and Final A at nominal acquisitions
0, 256, 512, 768 and 1,024, recording the actual episode-boundary acquisition
counts. Use four common layouts per environment throughout and eight at the
endpoint. All conditions have identical baseline predictions, so a verified
common baseline panel may be reused as one shared measurement. Expand that
baseline to eight for endpoint comparisons. Never connect four-layout and
eight-layout means into the same trajectory.

Use the eight-layout **development** Initial-A endpoint of R as the retention
reference. The proposed practical matching band is **one raw task-return
unit**:

$$
\left|J^{\mathrm{old}}_{m,\mathrm{end}}
-J^{\mathrm{old}}_{R,\mathrm{end}}\right|\le1.
$$

Here $J^{\mathrm{old}}_{m,\mathrm{end}}$ uses the eight-layout endpoint panel,
distinct from the common-four curves below. This is a descriptive tolerance,
not a confidence interval or equivalence test. Display the actual gaps and
their layout variability; do not widen the band after observing outcomes.
Also show retention throughout learning and relative to the frozen starting
policy, so matching a poorly retaining control cannot hide deterioration.

Reserve **at most one extra full development trajectory** for a targeted
regularization correction to a promising shape. Start with the existing ridge
ratio: .2 for worse retention, .05 for better retention accompanied by weaker
acquisition, versus .1 initially. If recorded FD diagnostics instead identify
the issue, try one adjacent FD-grid value while holding ridge fixed. Change
one quantity at a time, record the hypothesis first, and restart from the
common initialization. These are heuristics, not monotonicity guarantees.
Do not introduce another EWC multiplier or change pi, archive rank, replay
capacity or exploration in this correction.

Select F among retention-matched valid FD candidates by highest Final-A
budget-averaged return, defined below. Within .25 raw-return units, prefer fewer
STM parameters, then lower measured end-to-end cost. If none matches, choose
the smallest absolute retention gap, then the same return/tie criteria, and
label the later comparison an unmatched trade-off. Lack of a positive lead
does not automatically cancel fresh assessment. Preserve every candidate;
material numerical failures are repaired/versioned rather than ranked as
scientific losses. Seal recipes, selection rationale, uncertainty limitations
and fresh seed/layout identifiers before any fresh evaluation.

### 6. Bounded Fresh Comparison: 11D

Run R, selected F, and matched F-off on **two fresh online seeds** each:
six full learning trajectories, all sharing the same 4x initialization.
Balance condition execution order across seeds. Each gets 1,024 nominal
unique acquisitions plus last-episode completion. Use the same five evaluation
checkpoints, common-four longitudinal panels, and eight-layout pre/post panels
per environment. Freeze all settings before this stage; assessment outcomes
do not trigger new tuning, a new finalist or extra runs to obtain significance.

The two seeds measure online-training variability conditional on one saved
initialization; they are not two independently pretrained students. Publish
each seed's paired contrasts and their descriptive mean. Layout-paired
intervals describe evaluation uncertainty conditional on a trained agent.
Do not pool frames, checkpoints or layouts as independent trained replicas,
or promise agent-level significance from two seeds. Preserve inconclusive
and negative results alongside any encouraging trajectory.

R is the main sample-efficiency comparator. F versus F-off isolates the
penalty at a common architecture/recipe. Fresh F/R settings may differ through
the declared calibration, so their effect is that of the selected learning
recipes, not a pure coefficient-held architecture intervention. Final-A
performance is compared jointly with Initial-A retention, not hidden inside
a combined A score. Fix 10's completed online result is historical context,
not an extra matched replica.

F-off is intentionally not retention-retuned: that would change more than the
penalty. Display its retention gap explicitly. If removing FD changes retention,
the contrast describes that joint effect and does not establish superiority
at equal retention. Development matching likewise does not guarantee matched
retention on the fresh seeds.

### 7. Metrics And Interpretation

Define $n$ as unique acquired online physical intervals, separately reporting
optimizer-eligible transitions, episodes, replay visits and retirements.
Each observation is acquired once; repeated fitting and Bellman-target
refreshes do not increase sample counts. Keep the shared 3,361 initialization
training histories and their collection/compute cost visible separately.

Let $J_m^e(n)$ be mean unassisted raw task return for method $m$ on the fixed
common-four layout panel for environment $e$, evaluated at the actual checkpoint.
Use a succinct, descriptive efficiency summary,

$$
\overline J_m^e(N)=\frac{1}{N}\int_0^N J_m^e(n)\,dn,\qquad N=1024.
$$

Compute trapezoidal areas from actual acquisition counts, interpolating the
last episode-boundary segment to $N$ without extrapolation. The reader-facing
meaning is **average task performance while spending the same new-data
budget; higher is better**. Report paired differences versus R separately for
Initial A and Final A. This measures budget-averaged learning quality, not a
percentage of observations saved. Include baseline-relative gain so the
frozen initialized policy remains an explicit reference.

Report terminal return, paired pre/post return, success/collision/deadline
counts, steering/yaw and guidance use alongside these areas. With scarce
successes, keep return informative without mistaking surrogate loss reduction
for successful navigation. Save training and held-out conditional NLL and TD
components with detached-target/reference provenance; changing references mean
these are not automatically a common fixed-target predictive-risk comparison.

Record end-to-end time, inference/scoring/fitting/archive/write time, peak
VRAM/RAM, eligible transitions and optimizer exposures per acquisition.
Report the compute ratio to R at the same nominal acquisition budget.
Initialization amortization must not conceal its original cost.

Record replay age/saturation, visits, FD gradients by block, EWC step influence,
post-step penalty, target/weight ranges, Fisher spectrum and actor/critic
allocation, compressor residuals/fallbacks, and adapter effective-weight norms.
Inspect whether a shape changes retention, steering strength, critic quality
or numerical stability; raw FD magnitudes alone are not comparable influence.

Only add an **exploratory samples-to-equal-return** estimate if curves support
overlapping, sufficiently stable attainment with an appropriate retention
comparison. Select any target/model using development data, show fits against
fresh observed trajectories, and report nonattainment rather than extrapolate.
There is no required S statistic or forced linear trend. The primary complete
result remains the return-versus-observations comparison with compute and
retention, even if sample equivalence is unidentifiable.

### 8. Concise Live Notebook And Recordings

Append **Phase 3 Fix 11: STM Shape And Retention-Calibrated Learning** at the
bottom of `plan19_results.ipynb`. Preserve chronological sections and Fix 10's
conclusion. Lead with the motivation, five-row settings table, a small
frozen-representation -> dense-LTM-plus-STM-heads diagram, and a simple
Initial-A -> continuous deformation -> Final-A curriculum diagram.

Near the section top show completed/planned development and fresh trajectories,
current stage, current acquisitions, charged time, remaining forecast, ceiling
and latest refresh. Refresh after sealed units and about every ten minutes.
Show missing work as pending, not zero. Display early timing results before
the long survey; reporting failure must be visible and must not silently
discard a completed scientific unit.

Keep the main story to a small number of readable figures/tables:

- Development return curves in separate Initial-A/Final-A panels; a compact
  retention-versus-learning scatter identifying calibrated candidates.
- Fresh return trajectories, paired effects and budget-averaged return table
  with parameter counts and compute ratios; consistent condition colors.
- A small numerical-health panel for EWC influence, FD gradients and replay
  age; spectrum/allocation plots instead of JSON or arrays in table cells.
- A conclusion stating the chosen configuration, applied evidence,
  uncertainty, retention trade-offs and whether actual sample savings can
  be estimated. Distinguish parameter capacity from FD's incremental effect.

Link synchronized original camera/top-down videos with exact delivered
guidance, controls and timing. Use a collapsed hierarchy:
condition -> development/fresh seed -> training/unassisted evaluation ->
initial/medium/final difficulty -> success/failure. Include up to three
available clips per group, a few preselected clips, and useful left/right
training corrections. Empty outcome groups say no recorded examples;
do not acquire extra episodes to populate the gallery. Put the gallery beside
the behavioral plots, not in an enormous expanded recording list.

Machine detail belongs in linked artifacts. The notebook must remain
artifact-only, compact and bounded; it never trains, scores new images,
downloads models, repairs checkpoints or replays the full historical journal.

### 9. Runtime, Autonomy And Interruption Recovery: 11E

| Stage | Additional active hours | Deliverable |
| --- | ---: | --- |
| 11A: implementation, reuse and acceptance | 1--2 | Tested five-shape learner and resumable runner |
| 11B: resource and cached numerical calibration | .5--1 | Timings, provisional coefficients and revised forecast |
| 11C: five complete development trajectories | 5.5--8 | Shape comparison and selection evidence |
| 11C: optional one targeted correction | 0--1.5 | Recorded retention/FD correction |
| 11D: six fresh assessment trajectories | 7.5--10 | Two paired seeds for R/F/F-off |
| 11E: final audit and reporting | .5--1 | Sealed results and concise conclusion |
| **Total** | **15--23.5** | **Working expectation 18--21; proposed ceiling 24** |

These are forecasts, not guaranteed durations; initialization is reused, not
charged as another 27.83 hours. At the early pilot and after the first full
development path, update the estimate using actual end-to-end throughput,
including scoring, evaluation and writes. Count new implementation/testing
support and failed attempts once; exclude node borrowing and human discussion.
Reserve **ten hours for fresh assessment and one hour for closeout**.

Sol may correct software/numerical defects, improve serialization/reporting
without changing evidence, choose the declared calibration values, and proceed
with the best valid candidate despite weak outcomes. Record material changes
and affected versions in the notebook. Do not wait for user interpretation
between development and the already specified fresh assessment.

If projected scope exceeds the ceiling, omit the optional corrective rerun
first. Do not silently drop one of the five shape conditions, change the task,
truncate a learner's curriculum or select based on partial fresh returns.
Before starting fresh work, Sol may declare a reduced **one complete paired
seed across R/F/F-off** scope if two seeds no longer fit; document the forecast
and loss of replication before observing fresh outcomes. Preserve any later
incomplete seed as incomplete. Ask for an extension only when even this
bounded scope cannot fit or the scientific contract requires a substantive
change; publish the best valid completed evidence and a resumable remainder.

Implement `--resume`, status, report, and graceful-stop operations, with a
detached tmux launch supported when requested. A completed resume verifies/
skips completed units. Persist named RNGs, simulator/episode state, guidance
decisions, action deadlines, pending rewards, feature references, replay and
retirement IDs, optimizer/target/anchor/Fisher state, configuration selection,
evaluation cursors and the cumulative ledger. Atomic transactions must avoid
double scoring/admission/retirement after an unannounced interruption.

Preserve the initialized source read-only. Check and cache bounded manifest/
payload validation rather than repeatedly replaying every old transaction.
Keep large observations/features content-addressed and checkpoints separate
from metric tables; do not serialize an ever-growing episode/record list at
every physical interval, the documented Fix 10 performance debt. Test recovery
equivalence before relying on a serialization change.

Retain the **500 GB strict artifact ceiling**, target at most **40 GB new
artifacts**, and check free space before large writes. Reuse large source
assets rather than duplicate them. Preserve selected initialization, all
completed trajectory endpoints, useful recorded episodes and provenance;
prune only superseded incomplete recovery payloads through the existing
verified policy. External storage paths are runtime arguments, not personal
paths committed to source. Normal model loading still supports a pinned
project-cache download or an explicit offline reuse path.

The final audit checks condition identities/counts, shared initial predictions
and archive, train/development/assessment separation, unique acquisition and
retirement counts, pairing/denominators, resume integrity, storage/compute
ledgers, and reader reproducibility. Leave `mathematical_overview.ipynb`
unchanged. This planning amendment itself runs no experimental work.

### 10. Execution Authorization (2026-12-05)

The user authorized Sol to implement and execute Fix 11, with parallel Sol
agents, under the proposed **24-hour total active ceiling**. The preceding
planning-only status records the original drafting stage; this entry advances
the work to execution. Sol owns acceptance, bounded development calibration,
selection, fresh assessment, live reporting and closeout as specified above.
The completed Fix 10 artifacts remain immutable.

### 11. Acceptance And Resource Pilot (2026-12-05)

Five-shape initialization restoration verified the 4,193 unchanged LTM
coordinates, expected STM counts, initial predictions/derivatives within
dtype-aware tolerances, and identical copied initial Fisher diagonals. H1
preserves the source's update arithmetic and numerical RNG sequence exactly.
Compact checkpoint tests exercise failures before/after blob and pointer
publication; reporting remains artifact-only. The initial integrated suite
passed 131 tests.

The separately preserved V1 resource-only pilot measured warm frozen feature
inference about .26s, Qwen image scoring about 1.41s, complete head fits
.010--.045s, and retirement .010--.012s, with 6.95 GB peak allocated GPU memory.
Cached calibration admitted all shapes without numerical failure and selected
FD strengths A1=3.035738, A2/H1=12.142952 and H2=48.571808. These diagnose
numerical influence, not navigation performance; no assessment chose them.

Before online learning, final review found an operational resumption edge:
an already-admitted optional correction could be omitted from the in-memory
development list when resumed after its original budget-admission threshold.
The V2 producer fixes this and adds a regression test. Its canonical root is
`cache/numerical_experiment/picar/phase3/stm-shape-fix11-v2`. Preserve the V1
pilot and charge its actual work once through V2's cumulative support ledger.
No online data was collected in V1, and no learning equation, task or condition
changed. V2 repeats acceptance and the small calibration/profile before the
full development and fresh survey. The 24-hour total ceiling remains in force.

V2's complete software acceptance passed **137 tests**. The five preparation/
shared-baseline units sealed, and the R development path began online fitting.
Early updates have finite likelihood diagnostics and nonzero EWC step influence.
Both detached workers and the bounded report reader are healthy; this is
execution verification, not evidence of comparative learning effectiveness.

## Phase 3 Fix 12: Reliable Action Delivery And Renewed Learning Comparison (Proposed, 2026-12-07)

**Status: planning only.** Astra authors this amendment; Sol implements,
profiles, executes and closes it after a later execution request. Working
expectation: **18--22 additional active hours**; the provisional full-scope
range is **16--26.5 hours**, with a **proposed 24-hour ceiling** and a declared
one-paired-seed fallback if two will not fit. The timing repair must produce
an early revised forecast. No experiment is launched by this amendment.

### 1. Motivation: A Stalled Robot Is Not Necessarily A Learned Stop

The goal remains useful continual learning per new observation and unit of
compute. The user inspected Fix 11 recordings and repeatedly saw the robot
stop beside the blue barrier, accompanied by the overlay "Exact delivered
guidance: Startup / fallback action". This reasonably suggested that coaching
was teaching the student to wait rather than complete the route to the ball.

Inspection found a substantial execution defect and a misleading display.
That phrase is produced by `picar_coaching/video.py`; it is not an instruction
sent to either model. `picar/control.py` commands neutral drive when inference
is pending or its result missed the action deadline. In one saved F-off
episode, forward policy commands were followed by repeated `inference_pending`
and `inference_expired` stops. Its evaluation had no corrective guidance.

The initial artifact review covered 60 saved Fix 11 evaluation videos, 20 per
condition across two online seeds and several checkpoints:

| Condition | Non-startup fallback intervals / non-startup intervals | Fraction |
| --- | ---: | ---: |
| R | 274 / 387 | 70.8% |
| H2 | 285 / 398 | 71.6% |
| F-off | 312 / 417 | 74.8% |

These selected recordings are diagnostic evidence, not an unbiased estimate
for the full campaign. In the inspected training and evaluation recordings,
typical completed inference time rose from about .32 seconds early in the
episode to 1.03--1.05 seconds later, against a one-second deadline. Across the
54 inspected training videos, only three of 328 issued cues said to stop;
their recorded reason was predicted contact before command arrival. Issuing
a cue does not prove that a corresponding model action was accepted.

The four-frame sliding history is a leading explanation for the latency jump.
`CoverageEncoder.forward` evaluates history prefixes; moving the window can
change contextual inputs and defeat prefix-cache reuse. Warm or initial-frame
timing did not establish sustained full-history readiness. Measure the actual
cause rather than treating this explanation as already proved.

The old results remain observations of the complete system that actually ran.
They do not cleanly establish poor spatial reasoning, learned waiting, or the
relative value of FD under reliable action delivery. Automatic stops are
excluded as imitation actions, but their rewards and downstream states still
affect RL experience. Equal exposure to a defective runtime does not cancel
the problem: latency, visited states and useful actions can differ by policy.

**Questions:** can we restore timely, faithful action delivery; how much of
the apparent navigation failure disappears with weights held fixed; and which
STM/FD configuration learns best once the system can execute its decisions?
Actual coaching quality remains an independent question to audit.

Fix 11 is now completed and sealed at about **15.808 active hours**, including
all five development and six fresh learning trajectories. Earlier running
handoff entries are historical. Preserve those results and their producers;
this repair uses a new version and does not resume or rewrite Fix 11.

### 2. Scope And Order

Use this sequence, with the same diagram near the new notebook section's top:

```text
Saved action/reward audit -> faithful runtime repair -> sustained timing check
                                                        |
                          existing weights, new evaluation (no learning)
                                                        |
                    renewed development selection -> fresh paired learning
```

Keep category A's existing continuous curriculum, target and barrier laws,
textures, steering, 320x240 observations, one-second action period and
20-second episode deadline. Keep the signed-square task reward, learning
encoding, frozen six-example Qwen scorer and probability-weighted controls.
No category B, new reward design, LFUs, adaptive pi or replay-capacity survey.

Keep the accepted Fix 10 4x initialization, S128 representation, 4,193 dense
trainable LTM head coordinates and rank-64-plus-diagonal EWC. The existing
heads-only AWAC/TD recipe, frozen conditional likelihood within each local
fit, three-step implicit EWC solve, pi=.025, replay capacity 256, batch 64 plus
current and four replay rounds remain as specified in Fix 11. Initial Fisher
weighting remains uniform over all 3,361 initialization training histories;
archive admission remains exactly once on eviction. The online recipe does
not expand to the transformer, projections or recurrent weights.

Training advice starts at probability .5 per decision through acquisition
128, follows the existing smooth taper to zero at acquisition 768, and stays
off thereafter. Evaluations have no guidance, exploration or learning. Count
unique physical acquisitions, eligible decisions and replay visits separately.

Default to reusing the verified initialization, not assuming a full redo is
necessary. A material defect in its labels, feature contract or archived
likelihood requires an explicit initialization-repair decision before a large
learning survey. Low return alone is not evidence that the initialization
artifacts are mathematically invalid.

### 3. Saved Evidence And Attribution: 12A

Build a bounded artifact-only audit over the saved episode/metric summaries,
expanding beyond the selected videos where feasible. Include stationary
teacher collection, development and assessment as distinct groups. Record
the included episode IDs, selection rule, manifests and denominators.

Separate: startup neutral; waiting for inference; discarded late prediction;
command expiry; other backend safety intervention; actual policy stop; actual
coach stop; and ordinary moving policy commands. Keep wall-clock inference
latency separate from simulator time and command-execution duration. Do not
add overlapping pending/expired events as though they were distinct jobs.

Report by elapsed episode time, history length and environment, with condition
and learning checkpoint available for drill-down. Match an issued cue to the
inference job that saw it, its acceptance/discard status and actual executed
control. In particular, absence of an accepted policy decision must not be
interpreted as a learned decision to stop. Verify fallback intervals remain
physical observations without fabricated actor targets, and that their reward
and discount contributions are retained in the existing decision transitions.

Publish two concise plots early: inference latency against elapsed episode
time with the deadline marked, and time spent moving/policy-stopped/runtime-
stopped. Put detailed event traces in linked artifacts. This audit does not
infer geometric correctness merely from the text of an issued cue.

### 4. Faithful Runtime And Display Repair: 12B

Implement a separately versioned runner, provisionally
`numerical_experiment.picar_action_delivery`, with root
`cache/numerical_experiment/picar/phase3/action-delivery-fix12-v1`.
Reuse existing scientific components without changing their historical
behavior. New runtime/cache behavior must be explicit and versioned; retain
the legacy path for frozen-input comparisons and old-run reproducibility.

Instrument the entire capture -> coaching -> preprocessing -> feature
inference -> student -> dispatch -> acceptance path. Also measure cache hits,
backbone passes, lock/queue waits, simulator RPCs, journal/report interference,
scoring and fitting. A fast isolated head call is not the action latency.

Prefer optimizations that preserve the conditional model exactly:

- Batch independent prefix prefills where supported, with correct padding,
  positions and per-prefix final-token extraction; share identical vision work
  only through an equivalent supported computation.
- Cache by complete causal input and frozen-model identity. An old image's
  language feature can change when its action/instruction context changes;
  image identity alone cannot validate contextual-feature reuse.
- Remove measured redundant preprocessing, hashing, copying or serialization,
  and keep bounded reporting/journal work outside the control-critical path.
- Warm model kernels on development inputs before episodes and give action
  inference scheduling priority over deferrable work. Preserve the common
  startup convention and all actual episode time thereafter.

For fixed histories compare legacy and repaired processed inputs, visual and
language features, LSTM outputs, actor logits, critic predictions and mapped
controls with stated dtype-aware tolerances. Cover histories of lengths 1--4,
several window shifts, left/right/expired/no advice, camera changes and cold
versus warm caches. Use initialized and trained checkpoints. Compare offline
and online feature extraction; record maximum discrepancies, not just means.
Retain the existing LSTM's reconstruction from zero for each four-frame window.

Do not silently shorten context, change prompts/resolution/precision, retain
recurrent state across windows, reuse stale contextual embeddings, or accept
arbitrarily old commands to pass the timing check. Those change the behavior
being evaluated and need a documented alternative with initialization/Fisher
compatibility assessed. Keep the independent physical clock, command expiry
and safety stops. Lengthening the action period or freezing physics while
thinking is not part of the primary repaired experiment.

**Sustained readiness:** exercise at least 24 complete development episodes
spanning Initial/Medium/Final A, both barrier sides, varying target bearings,
guidance on/off and normal scoring/checkpoint activity. Include long-lived
four-frame histories, not only episodes that terminate during warmup. A saved
input replay stress test can cover long histories when live episodes end
early; it supplements rather than replaces the live clock test. Use the
teacher path as well if new teacher collection is contemplated.

Target p95 full decision service <=.8 seconds, p99 below the one-second
deadline, at most 1% non-startup fallback intervals, and no run of three
consecutive timing fallbacks. Report sample counts, maxima, longest streaks
and per-environment/condition values; these are engineering acceptance targets,
not population guarantees. Inspect at least one full video on each barrier
side showing a policy's accepted commands through the difficult portion.
Successful navigation is not required to pass runtime readiness.

Sol may iterate on the implementation within the budget. If the primary
contract cannot meet readiness, seal the diagnostic result and propose the
smallest measured alternative before expensive learning. During subsequent
runs, a sustained >5% miss rate over 200 non-startup intervals or three
consecutive timing fallbacks triggers a checkpoint and engineering review.
Preserve the affected path; after a material runtime change, start its
comparative trajectory under a new version rather than silently joining
different runtime regimes into one learning curve.

**Recording repair:** use separate lines for `Coach instruction`, `Policy
command`, and `Executed control / runtime status`. Say `No current guidance`
when appropriate. Show discarded/pending prediction, its age and exact stop
reason explicitly; never place a runtime placeholder under delivered advice.
Align instruction IDs and execution receipts causally, including guidance
that was issued but never acted on. Generate corrected historical overlays
only into new derived artifacts with original camera/state hashes preserved.
Do not regenerate videos during notebook rendering or overwrite original media.

Tests cover full-window cache invalidation, advice expiry, batched numerical
parity, late/stale/out-of-order jobs, preserved watchdog behavior, absence of
imitation labels for forced stops, and interruption with an in-flight action.
Use injected clocks/delays for deterministic CPU tests and the bounded live
GPU pilot for actual timing. Test that reports expose sustained failures.

### 5. Coaching Audit And Frozen-Checkpoint Evaluation: 12C

Audit the coach on both sides of the barrier, before/alongside/after passage,
with off-center balls, wall proximity and recovery maneuvers. Check the actual
inflated vehicle footprint and reachable route to the target. A point beside
the barrier is a waypoint, not the objective. A safe stop needs a concrete
hazard and a subsequent feasible recovery/replanning route; a repeated
stop/replan cycle with an available safe passage is a defect. Conversely, do
not force forward motion where geometry says that it will collide.

Trace geometric proposals, text delivered, teacher/student interpretation and
accepted physical controls separately. A diagnostic geometry-driven rollout
may execute coach proposals to validate the coach; it supplies neither hidden
student controls nor privileged reward/training features. If a coaching defect
is demonstrated, Sol may make a focused, tested correction and record its
before/after behavior before new collection. Freeze its version and schedule
for every later comparative trajectory.

Next, evaluate **existing weights without learning** using the repaired
runtime: the common pre-online 4x initialization and all six Fix 11 fresh
endpoints (R/H2/F-off, two online seeds). Use the original seed-specific eight
Initial-A and eight Final-A endpoint layouts, including the same initial
weights on each seed's panel: **128 episodes, seven distinct weight states**.
All guidance remains off, so any new coach cannot influence this comparison.
Do not choose the endpoint with the best historical return.

Compare with the sealed original evaluations on those same layouts. Report
return, success, collision, timeout, moving time, path progress and fallback
time. Show per-checkpoint/layout differences and paired-layout uncertainty.
Layout intervals condition on fixed trained weights; they are not uncertainty
over newly trained agents. This measures the behavior change caused by runtime
repair, including its changed closed-loop path, not new learning or samples
saved. Old assessment layouts become diagnosis data; never use them as the
new survey's untouched assessment panel.

Verify inference leaves model, optimizer, targets, archive, replay and training
RNG state unchanged. Any feature-semantic change breaks a pure runtime
comparison and must be identified before running this stage. Do not reuse the
old initial Fisher with a changed conditional representation by assumption.

The audit decides whether a full initialization repeat is justified. If inputs,
predictions, archive coordinates and actor-target admission are correct, retain
the accepted 4x initialization even if its navigation remains imperfect. If
material label/feature corruption requires refitting, publish the evidence,
reusable assets and a separately costed initialization branch; a repeat of the
27.83-hour initialization campaign is not hidden inside this repair's ceiling.
Weak task performance alone does not stop the valid learning comparison below.

### 6. Renewed Development: Select The FD-Free Base First: 12D

F-off previously inherited H2 from an FD-on survey. It was not independently
selected as the best FD-free configuration. With reliable execution, make this
selection explicit. This changes the selection question and should be stated
in the notebook, rather than presenting Fix 12 as an exact Fix 11 replication.

Run five development configurations from the same pre-online initialization:

| ID | STM placement / rank | STM parameters | FD coefficient |
| --- | --- | ---: | ---: |
| R | No STM | 0 | 0 |
| A1-off | Actor, rank 1 | 135 | 0 |
| A2-off | Actor, rank 2 | 270 | 0 |
| H1-off | Actor and both critics, rank 1 | 455 | 0 |
| H2-off | Actor and both critics, rank 2; scalar critic outputs rank 1 | 884 | 0 |

Every row has replay and the same rank-64 LTM EWC. FD-off STM is trainable
through the data objective. Keep named LTM/Fisher/state restoration and
neutral STM initialization checks from Fix 11; all five initial predictions
must agree. Do not initialize from a trained Fix 11 endpoint.

Each gets one full 1,024-acquisition development stream, completing its last
natural episode, with unassisted panels at 0/256/512/768/1,024. Use common-four
longitudinal layouts and eight-layout initial/final panels per environment.
Preserve pairing of exogenous streams, with independent named seeds for
layout, guidance availability, exploration and numerical probes. States and
episode boundaries can diverge because policies differ.

Choose the FD-free STM base O among A1-off/A2-off/H1-off/H2-off using Fix 11's
same development retention band: absolute Initial-A endpoint gap from R <=1
raw-return unit. Among eligible candidates maximize Final-A budget-averaged
return; within .25 units prefer fewer STM parameters, then lower compute.
If none matches, use the smallest absolute retention gap and clearly label
the unmatched trade-off. Show all candidates, including those excluded for
*better* retention by this two-sided matching convention. R remains a control
even if it is the strongest candidate overall.

Then develop **F: the selected O architecture with FD enabled**, from the same
initial state, as a sixth complete development path. Use the existing
training-only FD-gradient calibration: H1 coefficient 12.142951965332031 as
the reference, and .25/1/4 times that coefficient for the selected shape,
six cached fits per candidate with three discarded as warmup. Measure the
reference influence again; the historical ~13.4% FD/data STM-gradient ratio
is context, not an assumed constant or theoretically optimal target. Pick by
influence matching, never by fresh assessment return.

If F misses the development retention band and a numerical diagnostic supports
a correction, permit one additional full development path at one adjacent
FD coefficient. Record the direction and reason before running. Select using
retention proximity followed by Final-A budget-averaged return. Keep every
non-FD setting equal to O, so F versus O remains a penalty contrast. Do not
retune ridge, learning rate or replay concurrently to manufacture a match.
Retain an unmatched comparison transparently if this bounded adjustment fails.

Seal R/O/F recipes, runtime/coach versions, selection rationale, new assessment
seeds and panels before fresh work. Neither repaired evaluation of the old
endpoints nor an encouraging fresh result may trigger a new candidate search.

### 7. Fresh Learning Comparison: 12E

Run R, O and F on **two new paired online seeds**, six complete trajectories.
The same verified initialization is reused by all; these are online replicas
conditional on that initialization. Reverse or balance condition order across
seeds. Use the same acquisition budget, curriculum, guidance taper, evaluation
checkpoints and panel denominators as development, with disjoint layout seeds.

The primary comparison is learning quality versus new acquisitions at observed
Initial-A retention. F versus O tests adding the calibrated FD penalty to a
selected FD-free STM architecture; O versus R tests that selected STM recipe
without FD. This is not a new search for the globally best FD-enabled shape.
Report all three regardless of which wins. Development retention matching
does not guarantee matched retention on the fresh seeds.

If the measured full forecast exceeds the cap, omit the optional development
correction first. Before opening fresh outcomes, Sol may reduce to **one
complete paired R/O/F seed**; publish that allocation decision and its reason.
Do not truncate curricula, drop a control or add the second seed because the
first seed looks significant. If even one complete paired seed will not fit,
seal the engineering/development results and request a costed extension.

### 8. Metrics, Notebook And Videos

Append a compact chronological **Phase 3 Fix 12: Reliable Action Delivery And
Renewed Learning Comparison** section. Its opening must explain the misleading
overlay, the timing failure, what changed, and the distinction between
fixed-weight re-evaluation and new learning. Include the diagram above and
the actual condition definitions. Preserve earlier results with a short
cross-reference warning that Fix 12 diagnoses their execution limitations.

Near the top show current stage, completed/planned episodes or trajectories,
acquisitions within the active path, charged active hours, remaining forecast,
ceiling, readiness status and latest refresh. Refresh after sealed units and
about every ten minutes, including during implementation/readiness. Missing
measurements stay pending rather than zero. Detailed manifests/arrays belong
in artifacts, not visible notebook tables.

Keep the main evidence to these concise groups:

- Runtime: latency versus episode time with the deadline, and forced-stop
  time separated from policy-stop/moving time. Show warmup and full history.
- Existing weights: paired old/repaired return and execution-health plots,
  explicitly labeled **no additional learning**.
- Development: retention-versus-Final-A performance and a short selection table.
- Fresh learning: Initial-A/Final-A return trajectories, training and held-out
  conditional loss diagnostics, and a paired summary with actual denominators.

Retain the budget-averaged return statistic from Fix 11,
$\overline J_m^e(N)=N^{-1}\int_0^N J_m^e(n)\,dn$, using common-four panels
and actual episode-boundary counts. Reader explanation: **average performance
while spending the same new-data budget**. Report baseline-relative gains and
compute cost. It is not a samples-saved percentage. Add sample equivalence
only if the observed curves support it, with development-chosen analysis and
explicit retention/nonattainment limits. Do not force an S statistic.

Track unique physical intervals, accepted policy decisions, optimizer-eligible
transitions, discarded predictions, replay visits/ages and retirements. Report
return against physical acquisitions primarily and accepted decisions as a
diagnostic: removing runtime stops changes useful experience per acquisition.
Also report episode duration, contact/collision/timeout, steering, distance/path
progress and advice acceptance. Privileged geometry is diagnostic only.
Retain FD/EWC influence, Fisher spectrum, target/weight ranges and finite-update
checks in a small expandable numerical-health panel.

Place a visible **Recordings** gallery near the progress display, with a
collapsed hierarchy: audit/frozen-checkpoint/new-learning -> condition -> seed
-> training/unassisted evaluation -> Initial/Medium/Final difficulty ->
learning checkpoint -> success/failure. Include **up to three available
episodes per leaf**, with a deterministic preselected core and outcome-selected
examples. Distinguish task difficulty from before/mid/after learning. Capture
actual mid/final training episodes, left/right passage and issued-but-discarded
guidance; do not let early examples consume every recording slot. Empty groups
say no recorded examples; do not run extra episodes just to fill a gallery.
Use synchronized original camera/top-down footage and corrected overlays.

The conclusion must separate confirmed engineering defects, remaining coach
or learning failures, and treatment evidence. Two online seeds do not establish
population-level significance. Report layout-paired uncertainty conditional
on agents and each online seed's contrast without pooling frames as replicas.

### 9. Budget, Autonomy And Recovery: 12F

| Stage | Additional active hours | Deliverable |
| --- | ---: | --- |
| 12A: artifact audit and reporting groundwork | 1--2 | Attributed stops and concise live diagnostics |
| 12B: runtime repair, tests and sustained pilot | 1.5--3 | Faithful implementation and readiness evidence |
| 12C: coach audit and 128 frozen-policy evaluations | 1--2.5 | Runtime effects separated from new learning |
| 12D: six development paths, at most one correction | 6--9 | Independently selected O and calibrated F |
| 12E: six fresh learning paths | 6--9 | Two paired R/O/F seeds |
| 12F: final audit and reporting | .5--1 | Sealed results and reusable checkpoints |
| **Full-scope forecast** | **16--26.5** | **Working expectation 18--22; proposed cap 24** |

The full-range upper bound exceeds the proposed cap; the smaller fresh scope
above is intentional, not permission to overrun. Reforecast after sustained
readiness and the first complete new development path. Faster inference does
not necessarily shorten the study proportionally: more accepted actions also
create more eligible fitting/retirement work. Include image scoring, artifact
writes, reporting, failed attempts and support work once; exclude node borrowing.
Reserve one hour for closeout and admit fresh work only with a measured budget
for the complete paired set. Ask for more time only with a concrete remaining
scope and cost, not simply to chase a more favorable result.

After execution authorization Sol may implement, profile, fix documented
runtime/coach/numerical defects and choose within the specified development
rules without repeated user check-ins. Poor scientific outcomes are publishable
results, not readiness failures. A change to the likelihood, initialization
contract, task, action cadence or available information requires an explicit
amendment; record material software corrections and affected versions in the
notebook. No new long initialization campaign is authorized implicitly.

Provide `--resume`, status, report and graceful-stop operations, with optional
tmux execution. Checkpoint accepted/pending/discarded jobs and command IDs,
guidance ledger and RNGs, simulator state, observations, reward queues, replay,
once-only retirement, learner/targets/Fisher, selection and cumulative budget.
Reconstruct cache contents or restore them with verified identity; persist
enough runtime provenance to interpret restart warmup. Report interrupted
episodes explicitly; no reset/retry may silently become a fresh sample.

Use bounded compact checkpoints and incremental summaries, not replay of the
entire transaction journal at every report. A reporting exception must not
lose scientific work. Verify resume at an in-flight prediction, retirement and
evaluation boundary; compare logical state and exactly-once accounting with
an uninterrupted deterministic run. Live wall-clock timing need not be bitwise
identical, and that limitation must not be hidden by a physics pause.

Retain the strict **500 GB artifact ceiling**, target <=40 GB new data, verify
free space and reuse read-only source assets by verified references. Preserve
initialization and all completed endpoints. Archive/backup paths remain CLI
arguments; model loading retains pinned project-cache defaults with an explicit
offline override. No personal absolute path becomes a runtime dependency.

The final audit checks scientific/runtime versions, numerical parity,
readiness and ongoing fallback health, paired seeds/panels, sample/retirement
counts, selection independence, immutable sources, recovery and notebook links.
Leave `mathematical_overview.ipynb` unchanged. This is a proposed new experiment,
not a retroactive correction of Fix 11's measured outcomes.

### 10. Execution Authorization (2026-12-07)

The user authorized Sol to execute Fix 12, including parallel implementation
agents, under the proposed **24-hour total active ceiling** and its declared
scope-allocation rules. Implementation, artifact audit, sustained runtime
readiness and renewed evaluation/learning may proceed autonomously as above.
Preserve the completed Fix 10/11 artifacts and record measured timing and any
material correction before starting the expensive learning survey.

### 11. Implementation Probes (2026-12-07)

Initial CUDA probes confirmed that sliding the four-frame window changes all
four contextual inputs and removes the early-episode language-cache advantage.
The first independent-prefix batching candidate remained near the deadline
and changed quantized floating-point features. It is not the accepted runtime.

The serial shared-vision candidate retains the original language-prefix
arithmetic, computes each frozen image embedding once and reuses it without
using image identity to validate language context. On twelve saved histories,
its features matched the legacy producer bitwise. The problematic full-window
calls fell from about 1.03--1.08 seconds to .77--.82 seconds. These preliminary
measurements do not replace the full parity unit or sustained live readiness.

A separate preserved CPU coach diagnostic completed all 24 preselected
Initial/Medium/Final-A cases successfully, on both barrier sides, without
stops/replans/collisions/timeouts. This validates that geometric diagnostic
controller on this panel, not Qwen/student compliance or population success.
No geometric correction is justified by these cases. The canonical campaign
will retain its own sealed audit/provenance and the frozen-model evaluations.

### 12. Preserved V1 Readiness Failure And V2 Repair (2026-12-07)

V1 sealed software, saved-evidence, geometric-coach and 15-history/seven-weight-
state parity units. All measured feature, actor, critic and control differences
were zero. However, the first full live episode had 9/21 non-startup fallback
intervals: language prefill cost continued to rise with later context, and
snapshot quiescence could consume a completed prediction while preventing its
successor from being submitted. V1 was checkpointed cleanly at about .405
charged hours, with no online learning or new initialization collection.
Preserve it at `cache/numerical_experiment/picar/phase3/action-delivery-fix12-v1`.

V2 investigates concurrent independent, single-item language-prefix calls on
separate CUDA streams under one outer role/model lease; it retains the same
inputs, precision and unbatched arithmetic. This is distinct from the rejected
batched-GEMM candidate and requires the same strict parity checks. Checkpoint
capture now waits for in-flight inference before entering the brief quiescent
capture under the control-cycle lock, allowing normal successor submission
while waiting. A regression test covers that race. Live readiness is repeated
under the new version before learning; passing saved-input parity alone is
insufficient. The V2 root is
`cache/numerical_experiment/picar/phase3/action-delivery-fix12-v2`.

Carry all V1/probe/implementation work once into V2's support ledger, not as an
additional duplicate charge. The 24-hour total cap and scientific scope remain
unchanged. No claim of a repaired live runtime precedes its measured acceptance.

### 13. V3 Numerical Runtime Candidate (2026-12-07)

Further probes rejected concurrent independent prefills: they retained the
same outputs but did not provide useful timing margin. Memoizing frozen
bitsandbytes dequantized weights preserves its multi-token arithmetic exactly
and retains the original single-token generation kernel. That cache alone was
still too close to the deadline. Exact-shape CUDA graphs also lacked margin;
pruning the final pointwise MLP changed rounding and is not selected. These
are engineering probes, not additional learning conditions. No V2 learning
campaign was launched.

V3 tests causal-prefix KV reuse with the frozen-weight cache and checkpoint
race repair. It recomputes every changed suffix, checking token IDs, attention
mask, image identity and multimodal positions; it retains no recurrent student
state. This is the same mathematical conditional model and precision, but
different GEMM shapes can change BF16 rounding. It is not bitwise equivalent.
Do not mistake a cold-cache-only comparison for a test of this difference.

Before the broader V3 comparison, declare likelihood-aware acceptance limits:
actor and critic mean discrepancies at most .125 (=sigma/32, sigma=4), joint
Gaussian predictive KL at most .005 nats, mapped steering discrepancy at most
.005 radians and drive discrepancy at most .002 m/s. Feature relative L2 error
must be at most one BF16 machine epsilon; maximum feature error relative to
the reference's largest magnitude must be at most two epsilons. Retain raw
maximum errors too. Include the initialized and all six trained endpoints,
cold and populated KV caches, window shifts, advice changes and the preserved
V1 late-episode histories. These replace the preliminary implementation's
absolute 1e-5 feature criterion, which was an exact-arithmetic probe rather
than a BF16-aware predictive tolerance.

For initialization compatibility, compare the conditional Gaussian Fisher's
Jacobian factors and diagonal in the unchanged LTM chart on the same inputs;
each relative error must be <=2%. This is a local numerical compatibility
diagnostic, not a new population Fisher estimate or proof over all initial
data. No anchor, archived statistic, source weight, prompt, likelihood,
available information or compute precision is changed. Report this numerical
qualification explicitly in the notebook. A failed check seals the diagnostic
and prevents expensive learning; limits must not drift to admit its outcome.

The new canonical root is
`cache/numerical_experiment/picar/phase3/action-delivery-fix12-v3`. Preserve V1
and charge all earlier support/probes once. The original sustained readiness
thresholds, 24-hour ceiling, closing reserve and conditional scope rules stand.

### 14. V3 Rejection And Exact-Output V4 Candidate (2026-12-07)

V3 sealed its numerical comparison and correctly stopped before any live
episode or learning. Populated causal caches exceeded the declared predictive,
control and local-Fisher tolerances; for example, the largest actor difference
was .854 and the largest local diagonal-Fisher relative difference was .143.
Cold isolated calls matched the reference. Leaving a longer recomputed suffix
did not resolve the discrepancy. Do not weaken the limits or use this path in
the learning experiment. Preserve V3's sealed diagnostics and software.

V4 returns to full, independent language-prefix recomputation. It retains the
exact frozen-dequantization cache and snapshot-race repair, and introduces a
fixed-grid CUDA replay of the original frozen vision operations. Only static
integer geometry, positional constants and dispatch are cached; every new
image's pixels are overwritten before replay. Window order, attention chunks,
precision and weights are unchanged. Isolated comparisons on three saved
images matched bitwise; vision service fell to about .018 seconds. Full late-
history encoder probes were about .75--.80 seconds, before the complete live
capture/coaching/control path. This is not yet sustained readiness evidence.
The absolute 1e-5 feature check is reinstated in addition to the predictive,
control and local-Fisher checks. No language KV reuse or pruned final MLP is
used. Record input hashes for the saved parity corpus and test private replay
outputs, grid changes, immutable weights and original window ordering.

A bounded implementation review also found and repaired four pre-learning
workflow issues: completed campaigns must validate the requested scientific
identity; selected H1 receives the full three-coefficient calibration grid;
optional retention correction requires a healthy informative coefficient; and
fresh-set admission uses measured R + selected O + selected F costs, including
the shared initial panel and reporting allowance, rather than the average of
discarded architectures. Calibrate only after selecting the FD-free shape,
keeping H1/lambda0 as the separate training-only influence reference. These
implement the existing selection contract; they do not add outcome-driven
conditions or consume fresh assessment results.

The next root is
`cache/numerical_experiment/picar/phase3/action-delivery-fix12-v4`. Carry all
implementation and V1/V3 probe time once into its initial support ledger.
The 24-hour cap, 1-hour reserve, unchanged scientific recipe and strict live
readiness gate remain in force. Neither rejected version supplied online
training observations. Do not launch expensive learning if readiness fails.

### 15. Execution Outcome: Runtime Gate Not Met (2026-12-07)

V4 passed **276 unit/acceptance tests** and the 19-history,
seven-weight-state comparison: features, actor/critic predictions, controls
and local Fisher diagnostics all matched the original exactly. The geometric
diagnostic again completed its 24 preselected cases. These successes do not
establish sustained action delivery or student navigation quality.

The live attempt was stopped cleanly after **eight completed episodes**, with
the next partial episode checkpointed. It had **23/119 non-startup fallback
intervals (19.3%)**, service **p95=1.073 s**, **p99=1.142 s**, and an **11-interval
timing-fallback streak**. This already violates the consecutive-fallback stop
condition; completing the 24-episode positive-readiness panel is unnecessary
to justify holding learning. Do not describe the partial panel as completed.
Its early-failure reduction is a separate sealed `readiness_failure-*` unit;
original episode/checkpoint artifacts remain untouched and resumable.

No 128-episode existing-weight reevaluation, development selection, fresh
R/O/F learning, new initialization or new training observations were launched.
The calibration/scheduler implementation is tested but its scientific survey
has not run. This is an engineering gate failure, not a negative STM/FD result.
The proposed p95-margin allowance alone cannot admit this runtime because the
actual one-second deadline and fallback requirements also failed.

A final bounded batching probe reused the previously declared BF16-aware
predictive/Fisher limits rather than weakening them. It also failed (largest
actor difference .981; local diagonal-Fisher relative difference .215), and
did not provide reliable late-history margin. Its sealed artifact, including
the producer, is
`cache/numerical_experiment/picar/phase3/fix12-batched-probe-20261207T171331613241Z`.
Neither batched nor causal-KV inference is accepted for the scientific run.

**Recommended scope change for discussion:** retain all four direct visual
frames, but calculate the full **current** language/action-context vector once
per decision, instead of recomputing a different language prefill for every
history prefix. This retains current information rather than caching stale
language. An isolated timing probe on eight high-latency accepted-policy
histories took **.36--.57 s**, conservatively using cold visual work for all
four frames. It is not a full live-clock test and does not establish predictive
quality. The sealed latency-only artifact is
`cache/numerical_experiment/picar/phase3/fix12-latest-context-timing-20261207T172047399823Z`.

That change alters the student's conditional representation. It needs an
explicit amendment, renewed initialization fitting and a uniform initial
Fisher at the new accepted fit; do not reuse the old archive or describe the
old six endpoint weights as a pure runtime comparison. The recorded 4x data
and cached frozen token streams (`features_raw`) can support this repair
without automatically collecting another teacher dataset: retain each frame's
visual tokens and share the cached last-prefix context in the proposed new
representation, then refit the student/heads and verify it. No such refit is
authorized or performed by this closeout. All runtime work and failed probes
are charged once; unused budget does not authorize changing the model silently.

The results notebook now reports the failed readiness gate, a concise timing/
fallback figure and linked diagnostic recordings. Source initialization and
Fix 11 endpoints remain intact. The overall Fix 12 campaign is **not complete**;
its terminal working status is `engineering_review_required`, with no live
scientific worker and no automatic restart planned.

### 16. Conditional p95 Allowance (2026-12-07)

The user approved a service **p95 <= 0.95 s** allowance instead of the
conservative 0.8-second target, conditional on a complete 24-episode panel
passing every other readiness requirement. The **p99 < 1 s**, non-startup
fallback **<= 1%**, consecutive-fallback stop check and ongoing stop guards
remain unchanged, as do the model, precision, information, one-second action
cadence, scientific settings and budget.

This permission does not retroactively admit V4: its p99 was 1.142 s, fallback
was 19.3%, and longest fallback streak was 11. Preserve the original targets,
measurements and failed attempt. Learning remains held. The allowance does
not authorize the proposed conditional-representation change, initialization
refit or a new learning scope.

### 17. Deferred Recurrent-Memory And Replay Debt (2026-12-07)

**Recorded at the user's request; not authorized for implementation.** The
student reconstructs each four-frame window from zero hidden/cell state and
discards that state between decisions. `CoverageStudent._run` rejects an
incoming state. This bounded-context choice was explicit in Fix 10 and kept
for Fix 12, but does not provide the persistent controller memory the user
expected. It may limit instruction completion, navigation and longer-term
credit assignment; those effects have not been isolated experimentally.

This is not an absence of recurrence: the LSTM carries hidden/cell state
through the spatial-token stream and across all frames within the window.
Sharing one current language vector across those frames would still use
recurrence, but replace the distinct historical language vectors. It would
not itself introduce cross-decision memory. Transformer-feature caching,
language-conditioning design and persistent LSTM state are separate choices.

A future repair should consider processing each newly arriving observation
once while carrying `(h, c)` between actions, resetting at true episode starts
and checkpointing state with the accepted observation/action cursor. Define
causal instruction delivery, fallback handling and interruption recovery;
neither repeat nor skip recurrent inputs after a resume. Fit and evaluate the
same state convention, version all feature caches, and recompute the uniform
initial Fisher if its conditioning representation changes. Do not retrofit
old completed results or claim the old initialization is automatically valid.

**Replay need not become whole-episode training.** Distinguish two cases:

- With the current frozen transformer, projections and recurrent model,
  head-only online fitting can retain individual-transition sampling. Store
  causal current/next recurrent features with the frozen representation's
  version and episode/step IDs. Updating output heads does not invalidate
  those features. Nevertheless, refit/validate initialization using persistent
  states, and derive current/next features consistently; the new features are
  not interchangeable with the old four-frame summaries.
- If recurrent/input-projection parameters become trainable, behavior-time
  states may be stale. Sample target transitions with contiguous predecessor
  context, reconstruct state under the applicable weights, then apply loss
  only to designated eligible targets. Use bounded warmup plus truncated
  backpropagation or another explicitly qualified approximation; finite
  warmup need not exactly recover episode-long state. Preserve causal
  current/next and target-network conditioning. Do not join shuffled
  transitions as if they were chronological steps in one episode.

Keep acquisition counts unchanged by replay, warmup or state reconstruction.
Count any retained predecessor context against resource limits; do not fetch
retired raw observations for free warmup. Representation versions, episode
boundaries and recovery equivalence require tests. Reassess initialization,
runtime, retention calibration and training/evaluation consistency before a
fresh comparison. This debt does not authorize persistent-state training,
new data collection or resumption of the failed Fix 12 runtime.

### 18. Authorized Current-Context Runtime Repair (2026-12-07)

The user requested follow-through on the recommended smaller runtime repair.
Use `numerical_experiment.picar_current_context` and a new immutable campaign
root `cache/numerical_experiment/picar/phase3/current-context-fix12-v1`.
V4's failed readiness and all earlier results remain unchanged. Persistent
LSTM state remains deferred debt, not part of this repair.

**Representation:** retain all four direct visual-token frames, executed
controls, timing and spatial positions. Compute one current Qwen multimodal
context from the latest image and current causal instruction/action history,
and share that vector across the four-frame LSTM window. Keep the original
prompt, image resolution, frozen Qwen weights/precision and one-second action
cadence. The LSTM still reconstructs the window from zero. This is a changed
conditional model, not an exactly equivalent acceleration of historical
language features. Cached outputs require full causal-input identity.

**Initialization:** reuse all 3,361 training and 751 held-out histories from
the sealed Fix 10 fourfold dataset, preserving episode splits and teacher
labels. For each saved current/next history retain its visual rows and use
its final row's cached context for every frame; this must match live encoding.
Warm-start the accepted fourfold student, then refit projections, LSTM and
actor with the existing uniform-history distillation protocol and validation-KL
selection. Plot train/validation KL and directional agreement. Recompute
current/next head features, fit critics, and build a new equal-weight initial
rank-64-plus-diagonal Fisher over all training histories, without pi decay.
Never reuse the old archive with the new features. Preserve reusable sealed
post-initialization weights, features, optimizer recovery and provenance.

**Acceptance and continuation:** unit-test causal conditioning, single-prefill
execution, live/offline feature equivalence, cache invalidation and resumption.
Do not demand equality to the old representation's predictions. Require the
complete 24-episode live panel with p95 <= .95 s, p99 < 1 s, fallback <= 1%
and the unchanged streak/ongoing guards before admitting learning. Source
initialization labels remain development-only; fresh assessment is untouched.
Old-weight reevaluation is not a pure runtime contrast after representation
change, so omit that 128-episode block rather than relabel incompatible weights.
Then use the existing Fix 12 development selection and fresh R/O/F comparison,
with every condition sharing the newly fitted initialization/Fisher and the
unchanged heads-only AWAC/TD recipe and continuous category-A curriculum.

Keep the existing **24-hour total active ceiling and one-hour closing reserve**;
carry the prior 1.693 hours once, charge this repair/refit, and revise the
forecast from measured throughput before learning. Use the existing one-paired-
seed fallback only if a complete R/O/F set fits. Initial working estimate:
.5--2.5 hours for implementation, cached-data refitting and readiness, followed
by the measured development/fresh allocation; this is not a new compute grant.
No new teacher collection, longer action period, persistent recurrent memory,
new reward, category B or likelihood change is authorized. If sustained
readiness still fails, seal diagnostics and hold learning. Keep a concise new
notebook section with progress, initialization curves, runtime checks and
later comparative outcomes; do not overwrite the historical failure section.

### 19. Current-Context Acceptance And Continuation (2026-12-07)

The smaller repair passed **360 unit/acceptance tests** and was executed in
host tmux session `plan19-current-context`. No persistent LSTM state, new
teacher collection, precision change or slower action cadence was introduced.

The reused 3,361/751 episode-disjoint training/validation histories supported
60 refit epochs. Validation selected epoch 13: train forward KL .06965,
validation KL **.28325** (old representation's selected validation KL .30022).
Selected held-out left/right/straight agreement was .8182/.8453/.9517. These
are development-selection diagnostics, not an independent improvement test.
The new uniform initial Fisher used all 3,361 training histories, without pi
decay; its diagonal relative error against the raw equal-weight sum was
1.2543e-6. Student selection, current/next head features, fitted critics and
initial archive are separately sealed and reusable.

Cold/warm live encoding matched the specified cached-row transformation
exactly on 19 histories. The full **24-episode live panel passed** with
**0/264 non-startup fallback intervals**, **p95=.44729 s**, **p99=.52521 s**
and maximum timing-fallback streak zero. This is engineering acceptance, not
evidence of navigation competence, coaching benefit or FD sample efficiency.
Saved mirrored-layout recordings and raw accepted-action traces were checked.

At this milestone the cumulative charge was about **2.67 hours**, including
the earlier V4/probe ledger and the new implementation/refit. The campaign
then entered shared baseline evaluation; renewed development and fresh R/O/F
comparisons continue autonomously in tmux under the same 24-hour cap and
runtime guards. They are not complete at this entry. The new concise notebook
section reports progress and sealed evidence; preserve the earlier failed
runtime result and its producer.

### 20. User-Requested Pause And Measured Forecast (2026-12-07)

The campaign stopped cleanly for node borrowing after **3.8425 cumulative
active hours**. Initialization, readiness and the shared development baseline
are sealed. The first R (Replay/EWC) development trajectory is checkpointed
at **548/1,024 acquisitions**; no complete comparative learning trajectory
has finished. STOP remains in place and the GPU worker/report heartbeat have
exited. The latest parent and child recovery-state checksums were verified.

The partial trajectory took **1.027 active hours**. Simple acquisition-count
extrapolation suggests about **1.92 hours per full trajectory**, but later
evaluation panels and STM/FD costs are not yet fully measured. A reasonable
working forecast is **17--20 additional active hours with the previously
authorized one-fresh-replica R/O/F fallback**, versus **23--27 hours for the
original two-fresh-replica scope**. These are provisional ranges, not a new
compute allocation or evidence about scientific effects. Preserve the
**24-hour cap and one-hour closing reserve**: 20.16 active hours remain in
total, 19.16 before the reserve. Let the existing pre-assessment allocation
rule use completed development timings; the second replica may not fit.
Reforecast after the first full trajectory rather than treating this partial
extrapolation as a guarantee. Exact restart instructions and the pending
labeling stage are recorded at the top of `PLAN19_HANDOFF.md`.

### 21. Authorized 30-Hour Ceiling And Two Fresh Replicas (2026-12-07)

The user explicitly requested **two fresh paired R/O/F replicas** and increased
the **total cumulative active ceiling to 30 hours**, including time already
charged. This supersedes the one-replica fallback in sections 18 and 20.
Keep the original development selection, initial model/Fisher, seeds,
1,024-acquisition trajectory targets and every scientific treatment unchanged.
Do not spend the extra budget repeating sealed initialization or data collection.

Resume through `numerical_experiment.picar_current_context_budget`, a separately
versioned operational wrapper outside the frozen scientific source inventory.
It preserves the original resolved configuration, hashes and completed units;
only the actual closing guard (29 hours), budget display (30 hours) and
available fresh-allocation clock change. The existing measured-cost margin
remains, but allocation must now admit **two** complete paired seeds or leave
the run resumable; it cannot silently fall back to one. Preserve a one-hour
closing reserve and checkpoint if runtime or budget guards intervene.

Publish the wrapper, generated runner and authorization receipt write-once
under `reporting/budget30-two-replicas-v1`. The concise notebook progress
must show the authorized cap and mandatory two-replica scope while historical
configuration records remain unchanged. Frozen-source equality and 50 focused
wrapper/campaign/report tests passed before launch. Resume at the saved first
R development trajectory, 548/1,024 acquisitions. The two-replica forecast
remains provisionally **23--27 additional active hours**; refine it using
complete-trajectory measurements, without increasing the cap automatically.

### 22. Nontruncating Input-Token Allowance Repair (2026-12-08)

**Motivation:** the renewed study stopped on an infrastructure exception,
not a scientific failure or the compute cap. Its saved late-episode request
contains **2,056 tokens**, eight above the loader's 2,048-token allowance.
The causal history was character-bounded, but that bound does not include
the complete tokenized system prompt, user request and visual placeholders.
The user authorized increasing the input-token allowance and continuing.

Use the separately versioned launcher
`numerical_experiment.picar_current_context_tokens` with an input allowance
of **4,096 tokens**. Do not truncate or summarize instructions, remove images,
change prompts, or otherwise alter previously accepted model inputs. Retain
the newly fitted student, uniform initial Fisher, rank-64 archive, all
development/fresh settings, **30-hour cumulative cap**, one-hour closing
reserve and **two required fresh paired R/O/F replicas**. The increase changes
an application input guard, not the model's architecture or context contents.
No repeat initialization or completed-trajectory rerun is required.

Before renewed learning, seal a separate diagnostic over saved physical
histories, including the overflowing request. Verify exact processed-input
equality where the former allowance accepted a request, retain a strict upper
bound at 4,096, and measure cold full-encoder/student request latency with
unchanged p95 <= .95 s and p99 < 1 s limits. This is a targeted runtime
diagnostic, not another independent 24-episode readiness panel or an applied
performance claim. Ongoing live timing/fallback watchdogs remain in force.
Charge the diagnostic and resumed execution to the existing budget.

The saved session captured the known exception after harvesting all current
intervals, with no open command, pending command, pending inference or pending
interval. The command receipt high-water mark must reconcile exactly with the
next sequence ID and the saved episode's observation count must match its
harvested interval index. Only this exact, reconciled token-overflow boundary
may be recovered: preserve all earlier observations, parameters and RNG state;
re-infer at the current paused physical boundary, then resume with a new
sequence ID. Do not replay any acknowledged action, fabricate a terminal
outcome, discard an observed transition or clear unrelated failures. A retry
error must leave physics stopped. Record the recovery in the descendant
trajectory state while preserving the original failure checkpoint.

Keep the historical scientific sources/configuration untouched. Publish the
repair producer, generated runner and authorization receipt write-once under
`reporting/tokens4096-v1`; seal targeted acceptance under
`diagnostics/tokens4096-v1`. Expose a concise explanation and measured latency
in the current-context notebook section. New tests cover input identity,
nontruncation and strict bounds, structural isolation of wrapper changes,
ambiguous-boundary rejection, unknown-failure preservation, and a threaded
overflow/recovery exercise with nonduplicated control sequence IDs.

**Implementation correction, role-scoped V2:** the first targeted GPU audit
passed (2,056-token maximum, cold p95=.5800 s and p99=.5813 s), but the worker
then correctly rejected the frozen reward evaluator's changed global token
allowance. No online trajectory advanced in that attempt. Preserve the V1
producer and its separately sealed successful learner diagnostic unchanged.
Use `numerical_experiment.picar_current_context_tokens_v2` instead: the base
and frozen evaluator retain **2,048**, while learner encoding temporarily
uses **4,096 under the existing shared-model lock**, restoring the former
value even on an exception. The evaluator cannot observe the temporary
learner allowance. Do not alter the evaluator guard or its rubric.

V2 reuses the pinned V1 recovery and acceptance implementations, but publishes
its own producer/runner/protocol and reruns the targeted acceptance under
`reporting/tokens4096-v2` and `diagnostics/tokens4096-v2`. Both versions remain
auditable. The original failure snapshot's exact bytes are preserved in the
sealed diagnostic checkpoint before the rolling trajectory journal can prune
them. **82 focused tests passed**, including role-isolation/concurrency,
exception cleanup, AST-equivalence and threaded failure/recovery tests.
The same total compute cap, paired scope and live watchdogs apply.

**Saved-coaching recovery V3:** the role-scoped V2 acceptance passed again
(cold p95=.57554 s, p99=.57584 s). Its first recovery attempt exposed an
already-published advice decision at the saved physical clock; the coach's
duplicate-decision guard correctly rejected another availability draw. No
training observations or fits advanced. Preserve both attempted producers
and their diagnostics. Continue with
`numerical_experiment.picar_current_context_tokens_v3`: at this recognized
overflow boundary, synchronize history from the existing public coach ledger
instead of calling `advance` again at the same clock. Reuse the saved gate,
cue, status and RNG state. Once physical time advances, delegate to unchanged
normal per-action coaching. This is not a new advice schedule or a resampling
of an inconvenient decision. A real `ActionGuidance` regression verifies
unchanged state/RNG on repeated recovery submissions and ordinary advancement
at the next clock; **84 focused tests passed**. V3 pins V1/V2 helper hashes
and records its own write-once provenance, while retaining the sealed V2
inference acceptance because the numerical encoding is unchanged.

**Final boundary correction V4:** recovery can submit twice before physics
advances: first to retry inference, then while opening the accepted command.
Compare the current coach clock during the active token-recovery session,
not only its originally saved clock. Reuse an already-published decision at
that current clock; allow normal advancement at later clocks. V3's attempt
and traceback remain preserved; no new training transition was committed.
V4 is `numerical_experiment.picar_current_context_tokens_v4`, retaining the
exact V2 numerical runner and sealed latency acceptance. **86 focused tests
passed**, including a coupled threaded control/coach recovery. An explicitly
run CPU integration probe also restored the actual saved PyBullet boundary
and coach state, accepted the next sequence ID without repeating committed
commands, and completed successfully in 3.59 seconds. That probe uses a
lightweight test policy, does not fit or evaluate the experimental model,
and never writes the scientific source run. Failed startup simulator states
are disposable; continuation restores the committed physics snapshot rather
than treating uncommitted startup actions as scientific observations.

### 23. Authorized 35-Hour Ceiling For Fresh Confirmation (2026-12-09)

**Motivation:** all six development trajectories completed successfully,
including the selected H1 configuration with FD enabled. The campaign then
stopped cleanly at `allocation_limited`, not on an inference or numerical
exception. At **16.59 cumulative active hours**, the measured-cost forecast
could not fit both required fresh paired replicas inside the 30-hour cap
while preserving the one-hour closing reserve. The user authorized raising
the cumulative cap to **35 hours** and continuing.

This is an operational extension, not a new treatment or another development
search. Preserve the original scientific configuration, initialization,
uniform initial Fisher, selected recipes, paired seeds, trajectory lengths,
rank-64 EWC, V4 recovery and role-scoped token allowances. Reuse all sealed
development results and the completed training-only FD calibration. Do not
reset the elapsed-time ledger or charge paused downtime.

Resume with the separately versioned launcher:

```bash
~/.venv/bin/python -u -m numerical_experiment.picar_current_context_budget35 \
  --resume --clear-stop --offline
```

The wrapper retains the exact V4 numerical runner and changes only three
operational expressions: the learning stop at **34 cumulative active hours**,
the displayed ceiling of **35 hours**, and the clock available to the fresh
allocation guard. Two complete fresh R/O/F replicas remain mandatory; there
is no one-replica fallback. The existing **15% measured-cost safety margin**
and **one-hour closing reserve** remain unchanged. The measured forecast is
about **15.6 additional hours including the allocation margin**, placing
forecast total use near **33.2 hours including closeout**. The 35-hour cap
provides headroom, not a guarantee of statistical significance or completion.

Publish the new wrapper, generated runner and authorization receipt
write-once under `reporting/budget35-two-replicas-v1`. Preserve the old
30-hour receipt and all earlier producers. The artifact-only notebook reader
must display the new authorization without changing historical configuration
records, and must still reject a one-replica assessment. Before launch, test
AST equivalence after reversing only the three budget changes, unchanged
token/recovery factories, cumulative accounting, write-once provenance,
the 34-hour stop and mandatory paired allocation. Continue in `tmux` with
the 15-minute reporting heartbeat and immutable per-trajectory artifacts.

**Acceptance and continuation:** 76 focused tests passed and all 186 frozen
scientific source hashes remained unchanged. The allocation then admitted
both fresh paired replicas at a measured forecast of **7.813 hours per
paired seed**, including the safety margin. The first shared pre-learning
assessment panel is running; this is continuation, not a completed fresh
comparison or a scientific success claim.

### 24. Full-Study Reporting Quota Repair (2026-12-10)

At eleven sealed trajectories, the completed scalar summaries total about
**198 MiB**, exceeding the current-context notebook reader's 128 MiB aggregate
allowance. The reader correctly refused the oversized input and left an
operational `report-error.json`; this was a reporting failure, not a negative
scientific result. The final fresh R replica remained resumable at 641
acquisitions after the node interruption.

Use the existing shared scalar reader's finite **512 MiB aggregate quota**
for current-context reporting. Preserve all per-file byte limits, JSON
complexity/depth limits, schemas, completion checksums and artifact-only
behavior. Do not rewrite summaries, change numerical code, alter the
35-hour cap or repeat completed work. This increases supported reader input
volume, not notebook verbosity. Reporting remains outside the frozen
scientific source inventory. All **48 focused reporting/budget tests passed**,
including aggregate-quota enforcement, and all **186 frozen scientific
source hashes** matched before restarting the last trajectory.

**Fix12 completion, 2026-12-10:** all twelve trajectories completed,
including both fresh paired R/O/F replicas, and the final audit passed.
The parent completion seal is present. Final sealed cumulative compute is
**31.194 active hours**, within the authorized 35-hour ceiling. Independent
read-only verification passed for parent/audit/trajectory completion seals,
latest recovery-state checksums and all 186 frozen source hashes. The
artifact-only notebook reports a complete study with no pending units and
was refreshed successfully; no further experiment worker is needed.
