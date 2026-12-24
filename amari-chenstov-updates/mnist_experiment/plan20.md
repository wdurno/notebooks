# Implementation Plan 20: A Predictive-Variance Governor

**Motivation:** improve continual learning when new observations and compute
are scarce. Plans 15 and 18 established a useful STM result on blurred MNIST
grid registration, including substantial sample savings in favorable settings.
They did not resolve a recurring concern: permitting many weakly identified
parameter combinations to move may spend limited data on unstable adjustments.
The proposed governor reverses the usual question. Instead of fitting every
eligible parameter and then regularizing the result, first ask how much
adaptation the available information can support, select a temporary coordinate
subspace, and fit the original objective within it.

This is a variance--bias hypothesis, not a claim that dimension reduction must
help. A useful governor must preserve responsiveness and consolidation, not
merely make the model immobile. The applied question is whether it improves
new-data prediction at a comparable retention cost, after accounting for the
compute spent choosing coordinates.

**Status:** completed on 2026-12-18: fourteen development paths, twenty fresh
paths in four paired blocks, and four supplementary conditional audits.
Charged compute was 7.304 hours, within the ten-hour cap. No demonstrated
predictive or qualified sample-saving benefit from adding the current governor
to STM FD. The diagonal pilot and its numerical repair remain documented below.
See `PLAN20_HANDOFF.md` and the results notebook.
**Follow-up:** [Fix 1](#fix-1-stm-spectral-governance-and-ridge-competition)
completed on 2026-12-18 in approximately six additional charged hours. It found
a small predictive-risk gain, but not a qualified incremental sample-saving
result; its selected policy mostly froze STM. See the separate close-out below.
**Next:** [Fix 2: Relative Spectral Governance](#fix-2-relative-spectral-governance)
is authorized and running in `tmux`. See its execution record and live progress.
**Report:** `mnist_experiment/plan20_results.ipynb`.
**Operating model:** Astra authors the design; Sol implements, tests, calibrates,
executes, and records bounded repairs after execution is authorized.
**Preliminary allowance:** at most **10 active wall-clock compute hours**,
including initialization, pilots, failed attempts, audits, tests, and reporting.
Human pauses and code-authoring time are separate from active computation.
Report both elapsed project time and charged compute; do not hide CPU work or
recovery overhead behind a GPU-only clock. A longer study requires approval.
**Storage:** target below 50 GB; hard ceiling 100 GB of new Plan 20 artifacts,
with at least 10 GB of free space reserved on the artifact filesystem.

The mathematical proposal belongs in this plan until it earns stronger support.
Do not modify `mathematical_overview.ipynb` or completed historical experiments.

## Executive Summary

- Reuse the successful **blurred nine-digit grid-registration problem** from
  Plan 18 Phase 8, with its rank-64-plus-diagonal EWC and head-rank-one STM.
- Compare the existing Replay/EWC and FD-STM policies with governed copies.
  The principal contrast is **governed STM versus its unchanged STM parent**.
- Select coordinates **outside optimization**, freeze the selection for each
  local fit, and optimize the **complete original objective** in that subspace.
- Estimate conditional predictive variance by replaying the selection rule on
  synthetic Gaussian targets. Charge for searching among coordinates, rather
  than treating a selected mask as if it had been specified in advance.
- Use cheap local response forecasts, audit a few complete nonlinear fits,
  and calibrate the variance ceiling using development trajectories only.
- Keep a small dense-shrinkage diagnostic to distinguish selection benefits
  from benefits obtainable by reducing every coordinate's movement.
- Publish useful plots early. Weak calibration, poor efficacy, and uncertain
  intervals are reasons to explain the evidence and continue with best bets,
  not automatic reasons to stop the experiment.

## Scope And Deliberate Departures

The supplied *Variance-governed continual learning on MNIST* proposal motivates
this plan. The subsequent discussion made three important changes:

1. **True subspace fitting replaces incoming-gradient masking.** Both incoming
   and historical objective terms act through the selected coordinates during
   a fit. There is no separate unrestricted historical-gradient update.
2. **Gaussian grid regression replaces categorical MNIST as the main task.**
   The ten-label calculation remains a small correctness test, not another
   experimental family. Gaussian model-target sampling serves the same role
   in the actual regression experiment.
3. **Anticipated-update-weighted STM preparation is deferred.** First determine
   whether the governor helps existing isotropic FD preparation. Do not spend
   this preliminary allowance on a second feedback mechanism.

Fixed pi, replay capacity, the data law, model architecture, and EWC rank are
not factors in this study. No LFUs, adaptive pi, random subspace bases,
digit-9 mixtures, new rotation schedules, or large factorial search are
authorized by this plan. The classification defaults and earlier diagonal-only
restrictions in historical instructions do not replace the explicit regression
and rank-64 contract here.

## Task And Inherited Baselines

### Why This Problem

Plan 18 Phase 8 reproduced an FD-STM advantage on fresh blurred-grid trajectories
and found a larger advantage with blur than without it. This is a stronger
starting point than combining the governor with an already unsuccessful memory
configuration. Historical sample-saving estimates remain motivation, not
promised effects: some inverse-curve bootstrap draws were unsupported even in
that successful study. See [Plan 18, Phase 8](plan18.md#phase-8-reproduction-and-blur-dependence)
and [Plan 15](plan15.md).

### Frozen Task Contract

| Item | Plan 20 starting setting |
|---|---|
| Input | Two-channel 84-by-84 reference/query grids, nine 28-by-28 digit cells |
| Target | Three two-dimensional affine landmark displacements per digit; 54 outputs |
| Likelihood | Gaussian with fixed covariance $4I_{54}$; physical-pixel targets |
| Backbone | Existing smooth (4,6)-channel CNN and unrestricted 54-to-54 head |
| Parameters | 3,268 LTM plus 108 head-rank-one STM coordinates; 3,376 total |
| Initialization | 3,000 nominal grids, 200 validation grids, 45 epochs, batch 32, learning rate .001 |
| Initial Fisher | Uniformly averaged exact Gaussian label integration over 128 reference grids, extended to 256 by the inherited discrepancy check |
| Replay | FIFO capacity 32 grids; sample two replay grids per local fit |
| Incoming clock | Historical nominal four-grid groups and novel-count segmentation |
| Adaptation weight | Fixed $\pi=.025$; nominal four-grid eviction clock |
| EWC | LTM only, rank 64 plus residual diagonal, inherited audited compression |
| STM preparation | Symmetric finite-difference predictive KL; step .01, two fixed-within-fit Rademacher probes |
| Optimizer | Existing bounded L-BFGS local fit, up to 100 iterations / 150 objective evaluations |
| Endpoint | 100 designated novel grids, with every intervening nominal arrival retained |

Inherit the actual resolved historical values, not a newer module's readiness
defaults. The optional read-only artifact source is
`cache/mnist_experiment/plan18/stm_reproduction_v1`, with lineage to
`cache/mnist_experiment/plan15/stm_capacity_records_v2`. Source-control a small,
fully resolved Plan 20 configuration: downloading this repository and MNIST
must suffice to regenerate inputs and initialization. Old private cache files
may accelerate verified reuse but must not be a runtime prerequisite.

For clarity, this is **continuous distributional drift**, not one smooth
rotation path for every individual image. Each cell's affine transform is
sampled from the inherited distribution: rotation within 20 degrees of zero,
translations within two pixels, bounded scale/shear, and support rejection.
Only query images in the designated novel branch receive added blur. With
$s(z)=3z^2-2z^3$ and original group index $g\ge1$,

$$
p_g=.1\,s\!\left(\min\{(g-1)/39,1\}\right),\qquad
\sigma_g=2.4\left[.5+.5\,s\!\left(\min\{(g-1)/199,1\}\right)\right].
$$

Thus both the mixture law and novel-branch blur severity change continuously;
the affine law itself does not change. Individual branch draws are discrete.
Reference images and geometric targets are never blurred. Preserve the
existing rendering, source-role separation, and segmentation helpers. Show the
mixture/severity schedule and a few reference/query examples in the notebook.

One observation is **one grid**, containing nine digit pairs and 54 target
coordinates. Report novel grids, total grids, and constituent digit pairs
separately. Coordinates, optimizer evaluations, pseudo-targets, and replay
visits are not additional observations. Finite-pool source sampling and shared
evaluation panels do not create independent replications.

### Conditions And Meaning

All conditions retain the same head-rank-one STM parameterization, including
the controls without an aging penalty. Both STM factors and all LTM coordinates
are eligible before a mask is selected.

| ID | Notebook label | Parent | Ridge ratio | FD strength | Adaptation rule |
|---|---|---|---:|---:|---|
| A | Replay/EWC | Historical R1 | $\sqrt{10}$ | 0 | Full local fit |
| B | STM FD | Historical F1 | 1 | 3.34056320604949 | Full local fit |
| C | Replay + governor | A | $\sqrt{10}$ | 0 | Selected-subspace local fit |
| D | STM + governor | B | 1 | 3.34056320604949 | Selected-subspace local fit |
| Dense | STM dense budget control | B | 1 | 3.34056320604949 | Full fit, then forecast-based scalar contraction |

Dense is a bounded diagnostic, not a replacement for A--D. Use its full notebook
label and an unambiguous machine ID such as `stm_dense_budget`.

The primary comparison is D versus B. C versus A asks whether the governor
helps without FD aging. D versus C and B versus A compare complete memory
policies: historical ridge differs, so they do **not** isolate the FD term
alone. The factorial contrast

$$
\left(\mathcal A_B-\mathcal A_D\right)
-\left(\mathcal A_A-\mathcal A_C\right)
$$

describes whether governance helps the STM policy more than the Replay/EWC
policy, not an FD-only mechanistic interaction. Positive values favor a larger
governor benefit with the STM policy. Define $\mathcal A$ below.

Freeze inherited ridge/FD settings within each parent--governed pair. Calibrate
the governor's bound for predictive performance subject to retention checks;
do not quietly retune ridge to manufacture a governor win. A future separately
calibrated ridge comparison can follow if retention prevents interpretation.

## Mathematical Contract

### One Likelihood And The Original Objective

Write $\theta=(\theta_L,\theta_S)$, predictor $f_\theta(x)\in\mathbb R^{54}$,
and output Jacobian $J_x=\partial f_\theta(x)/\partial\theta$. The loss gradient
is the negative score:

$$
L(x,y;\theta)=\frac18\|f_\theta(x)-y\|^2+27\log(8\pi),\qquad
g=\nabla L=-s,\qquad F_x=\frac14J_x^TJ_x.
$$

$F_x$ is the conditional contribution to the same likelihood Fisher
$\mathcal I(\theta)=\mathbb E_\theta[ss^T]$, not an observed-residual outer
product or a new Fisher estimand. Input-cohort averages used for diagnostics
have explicitly stated cohorts. They do not introduce an independent drift
argument into $\mathcal I$.

At an arrival, freeze the pre-fit parameters $\theta^0$, LTM archive anchor
$a$, archive $G=UU^T+\operatorname{diag}(d)$, sampled replay set, and probe
draws. Let $\omega=(1-\pi)/\pi$, $s_G=\operatorname{tr}(G)/p_L$, and
$\kappa=c\,s_G$, where $c$ is the table's ridge ratio. With replay weight
$\beta=1/2$, preserve

$$
\begin{aligned}
\mathcal J_t(\theta)
={}&(1-\beta)\bar L_{\rm new}(\theta)
   +\beta\bar L_{\rm replay}(\theta)\\
 &+\frac{\omega}{2}(\theta_L-a)^TG(\theta_L-a)\\
 &+\frac{\omega\kappa}{2}
   \left(\|\theta_L-a\|^2+\|\theta_S-\theta_S^0\|^2\right)
   +\lambda_F\mathcal C_t(\theta).
\end{aligned}
$$

For empty replay use incoming mean NLL alone, with no replay or aging term.
For $b$ sampled replay grids, $p_S=108$, and inherited squared clipped ages
$a_i=\min\{1,(o_t-o_i)/32\}^2$, isotropic preparation targets

$$
\mathcal C_t(\theta)=\frac{1}{bp_S}\sum_{i=1}^b
a_i\operatorname{tr}(F_{SS,x_i}(\theta)).
$$

Here $o_t$ is the cumulative grid-arrival count after staging this batch and
$o_i$ is the stored insertion count for replay item $i$, not an optimizer or
replay-visit counter.

Use the existing finite-difference estimator, retaining its normalization:

$$
\widehat{\mathcal C}_t(\theta)=\frac{1}{bp_SK}
\sum_{i=1}^b\sum_{q=1}^K a_i
\frac{\|f_{\theta+h v_q/2}(x_i)-f_{\theta-h v_q/2}(x_i)\|^2}{4h^2},
\quad h=.01,\ K=2.
$$

The $v_q$ have Rademacher STM entries and zero LTM entries. Gradients through
both stencil branches reach both parameter blocks. Do not divide by the sum
of ages, replace $p_S$ by the number of selected STM coordinates, or mask the
probes: those would change the memory objective rather than restrict its fit.
Probe perturbations can involve inactive coordinates for evaluating sensitivity;
only the accepted parameter increment is restricted.

### Selection Is Not Optimization

For a selected coordinate set $A_t$, let $P_{A_t}$ insert its free coordinates
into the full parameter vector. The actual local update is a bounded numerical
approximation to

$$
z_t^\star=\arg\min_z\mathcal J_t(\theta^0+P_{A_t}z),\qquad
\theta^+=\theta^0+P_{A_t}z_t^\star.
$$

The optimizer recomputes
$\nabla_z\mathcal J_t=P_{A_t}^T\nabla_\theta\mathcal J_t$ at each iterate.
Selection gradients are not reused as a substitute. A reduced-coordinate
objective wrapper preserves meaningful line searches; merely zeroing selected
components of a full-space optimizer's gradient does not establish that parity.

Every objective term is optimized through the selected coordinates, including
replay, EWC, ridge, and STM preparation. This is a deliberate replacement of
the attachment's incoming-only mask. The latter generally does not optimize
the stated complete objective and would let an unselected observation bypass
the restriction as soon as it is replayed.

An all-open mask must reproduce the parent fit. An empty mask commits no
parameter movement, but the real observation still enters replay and the
normal eviction transaction still occurs. It does **not** mean historical-only
optimization. Unselected coordinates stay exactly unchanged; their gradients
may still be measured for selection or diagnostics. A fresh optimizer state
per fit avoids ambiguous momentum transport between changing masks.

Both blocks remain candidates; the first version imposes no hidden minimum
number of LTM or STM selections. Mask turnover, starvation, and consolidation
quality are outcomes to inspect. If they fail, disclose that failure before
introducing a new quota rule. Across many changing masks the union of updated
coordinates can be large: a local cap is not a global dimension bound.

### What The Governor Can Claim

In a scalar-response Gaussian linear model with $m$ observations and a
prespecified full-rank $k$-coordinate fit, average fitted-prediction variance
is $\sigma^2 k/m$. Selection changes this accounting. For standardized noise
$z$ and normalized prediction columns $u_j$,

$$
\mathbb E\max_j(u_j^Tz)^2
$$

can greatly exceed one although only one coordinate is selected. Parallel
columns give one; orthogonal columns grow approximately as $2\log p$. This
motivates accounting for search, not treating raw coordinate count as effective
dimension. See Tibshirani's
[Degrees of Freedom and Model Search](https://arxiv.org/abs/1402.1920).

Our governor is a **conditional local predictive-variance forecast**, not an
unbiased-MLE CRLB guarantee. It does not bound accumulated trajectory variance,
tracking bias, input-distribution uncertainty, or uncertainty already in the
current parameters. Neural-network symmetries and the additive LTM/STM chart
also invalidate a naive raw-parameter-count CRLB interpretation. Retain the
historical LoRA factor scale and initialization; do not rebalance factors
silently while ranking their coordinates.

Large Fisher diagonal entries alone do not exclude nearly null combinations:

$$
\begin{bmatrix}1&1-\epsilon\\1-\epsilon&1\end{bmatrix}
$$

has a small eigenvalue despite both diagonals being one. Therefore describe the
selector as a cheap coordinate ranking, not as an identified Fisher eigenbasis.
Correlated-curvature and complete-fit audits below assess this approximation.

### Cheap Local Response And Predictive Metric

Condition on the current state, incoming inputs, sampled replay with its
existing targets, and fixed probes. At $\theta^0$, separate the weighted
incoming gradient $g_n$ from all other objective gradients $g_h$.
Use a positive, label-independent curvature proxy

$$
H_0=(1-\beta)\bar F_{\rm new}+\beta\bar F_{\rm replay}
  +\omega\begin{bmatrix}G&0\\0&0\end{bmatrix}
  +\omega\kappa I.
$$

Apply the empty-replay weight convention here too. This Fisher/generalized
Gauss--Newton proxy omits residual-dependent likelihood curvature and the
possibly indefinite curvature of the FD penalty. The **actual fit omits
neither objective nor gradient**. Fisher-based curvature and damping as
optimization approximations are discussed by Martens in
[New Insights and Perspectives on the Natural Gradient Method](https://jmlr.org/papers/v21/17-678.html).

Start with $H=\operatorname{diag}(h)$, where $h$ is the diagonal of $H_0$ with
a documented numerical positive floor. This floor stabilizes only the forecast;
it is not an extra statistical ridge in the training objective. Record its
scale and activation frequency. For the observed labels rank coordinates by

$$
T_j=\frac{g_{n,j}^2}{h_j}.
$$

$T_j$ measures approximate incoming quadratic gain, not information alone.
The candidate sets are stable-index-tie-broken top-$k$ prefixes for

$$
\mathcal K=\{0,8,32,128,512,p_L+p_S\}.
$$

Clip/deduplicate this grid only in small smoke models. No combinatorial subset
search, significance gate, or per-layer hyperparameter sweep is required.

For any fixed mask define the restricted quadratic response

$$
Q_A=P_A(P_A^THP_A)^{-1}P_A^T,\qquad
d_A(y)=-Q_A\{g_h+g_n(y)\}.
$$

This is the response of a local quadratic **restricted fit**, not
$H^{-1}D_Ag$ for a general full curvature matrix. The distinction matters when
the audit retains correlations. No explicit matrix inverse is needed.
For a prespecified mask and $m$ independent model targets at fixed inputs,

$$
\Sigma_A=Q_A\operatorname{Cov}(g_n)Q_A^T,\qquad
\operatorname{Cov}(g_n)=\frac{(1-\beta)^2}{m^2}
\sum_{i=1}^m F_{x_i}.
$$

This finite-sample covariance is exact for the fixed quadratic surrogate,
not generally for the nonlinear bounded optimizer. Do not attach an arbitrary
learning-rate square to an optimum-based response. If a finite-step proxy is
used instead, derive its actual step response explicitly and version it.

Use a label-independent predictive metric

$$
M=\tfrac12\bar F_{\rm incoming}+\tfrac12\bar F_{\rm sampled\ replay},
$$

or just the incoming average when replay is empty. No holdout labels or future
observations enter it. The two cohorts prevent an incoming-only metric from
being the sole judge of old-input sensitivity, but do not cover every historical
direction. Keep ridge and independent retention measurements.

$V=\operatorname{tr}(M\Sigma)$ is dimensionless; locally $V/2$ is the
expected predictive KL contribution of **centered** parameter noise on this
panel. Do not divide by 54 unless changing and documenting all related units.
Compute quadratic forms from Jacobian products or cached rows, not a dense
parameter covariance. Report incoming and replay contributions separately.

### Include The Search In The Forecast

For Gaussian targets draw, independently of training randomness,

$$
y_i^{(q)}=f_{\theta^0}(x_i)+2\epsilon_i^{(q)},\qquad
\epsilon_i^{(q)}\sim N(0,I_{54}).
$$

For each draw and candidate $k$, rerank **all** eligible coordinates using that
draw, choose $A_k^{(q)}$, and calculate
$d_k^{(q)}=-Q_{A_k^{(q)}}(g_h+g_n^{(q)})$. Then

$$
\bar d_k=\frac1Q\sum_q d_k^{(q)},\qquad
\widehat V_k=\frac1{Q-1}\sum_q
(d_k^{(q)}-\bar d_k)^TM(d_k^{(q)}-\bar d_k).
$$

Keep $g_h$: its projected contribution varies when selection changes, even
though replay labels and archived history are fixed. Report
$\bar d_k^TM\bar d_k$ separately from centered variance. Do not apply a frozen
observed-label mask to all pseudo-targets and call that selection-aware.

The candidate pool, cap grid, metric, tie rule, variance ceiling, pseudo-target
seed, and safety multiplier are fixed before current labels determine their
ranking. Choose the largest tested $k$ whose guarded forecast fits the ceiling;
then select its actual mask using the observed labels. Do not assume variance
is monotone in $k$. Cap selection uses synthetic draws, not the observed
target. Any future label-dependent cap/threshold choice must be included in
the simulated procedure as well.

Start with $Q=32$ independent joint draws and reuse their Jacobian algebra
across caps. Use independent draws for audit; Monte Carlo error and selecting
among estimated variances prevent this from being an exact bound. A Gaussian
working likelihood is used even though rendered registration targets are
deterministic given the generative inputs. Its conditional target noise is a
model-based diagnostic, not newly measured physical label noise.

All synthetic branches are read-only and discardable. They may not change the
model, replay, archive, optimizer state, observation counts, or training RNG.
Actual gradients are recomputed for the selected real fit. Reusing detached
Jacobian rows for forecasting is allowed; replacing the real optimization
with those cached gradients is not.

### Memory Lifecycle

Initialization fits the nominal model before the governor is enabled. Build
its Fisher by an equal-weight average at the accepted initialized parameters,
not repeated pi-weighted admissions. Save and share this initial checkpoint
and archive within each replica. Record initialization train/validation curves
and the inherited 128-to-256 reference disagreement.

During online learning preserve the current learner's transaction order:
stage the arrival; sample pre-arrival replay and ages; freeze all local inputs;
select and fit; evaluate evictees at accepted parameters; atomically commit
parameters, FIFO, archive, anchors, counts, and RNG states. For $e$ evictees,

$$
\eta=1-(1-.025)^{e/4},\qquad
G^+=\operatorname{Compress}_{64}
\left((1-\eta)G+\eta\bar F_{LL,\rm evicted}(\theta^+)\right),
\qquad a^+=\theta_L^+.
$$

No eviction means no archive update or archive recentering. No recentering
occurs inside optimizer iterations. Compute evictee information on **all LTM
coordinates**, including inactive ones. Masking the archive would change the
memory mechanism. Replay revisits and pseudo-target branches never re-admit
observations or increment effective acquisition counts.

Keep the inherited compressor and its exact fallback; do not launch a separate
eigensolver comparison. Record compression diagnostics and cost before any
projection/clipping that could conceal instability.

## Implementation And Audit Strategy

### Numerical Checks Before Production

Use a new small package, provisionally `mnist_experiment/variance_governor/`,
with explicit configuration, selection/forecast, reduced-fit, campaign, and
reporting components. Reuse the grid data/model/curvature and bounded-solver
helpers without editing frozen historical scientific behavior. Avoid global
chart rebinding in concurrent threads; use isolated processes if needed.

Required fast tests and tiny acceptance runs:

1. Gaussian score sign, $J^TJ/4$ integration, output/grid normalization, and
   fixed-mask covariance against an analytic linear-Gaussian example.
2. Correlated two-coordinate example distinguishing restricted solves from
   full inverse followed by masking; diagonal-only and correlated forecasts
   must be named distinctly.
3. All-open parent value/gradient/accepted-step parity; empty-mask no movement;
   inactive coordinates unchanged; finite-difference checks of the reduced
   objective gradient, including FD gradients into both blocks.
4. Stable top-$k$ ties, finite checks, cap-zero behavior, nonmonotone cap
   variances, and deterministic independent pseudo-target streams.
5. Search-aware versus fixed-mask noise on orthogonal and correlated toy
   columns; exact ten-label enumeration on a tiny categorical case and
   Gaussian Monte Carlo convergence on a tiny regression case.
6. Pseudo-target isolation, identical pairing regardless of audit frequency,
   exactly-once eviction of inactive-coordinate information, and no pi in
   initialization averaging.
7. Actual interruptions during initialization, selection, mid-fit, and before
   the eviction commit; resumed scalar trajectories match uninterrupted smoke
   runs within declared numerical tolerances.
8. Notebook rendering with no data, partially complete data, and completed
   data; missing evidence must never appear as zero or as a completed unit.

Use the repository venv. Run fast tests and the deliberately tiny CPU/CUDA
integration configurations as implementation acceptance, not long integrations
as an incidental side effect. Check CUDA readiness before timing.

### Sparse Complete-Fit Audits

Preselect early, middle, and late development snapshots, including nonempty
replay and real FD activity. At these snapshots compare:

- the analytic prespecified-mask covariance with its Monte Carlo estimate;
- observed-mask and selection-aware forecasts;
- diagonal-response and correlated $H_0$ restricted-response forecasts;
- the selected policy's forecast with repeated **complete** reduced nonlinear
  fits on independent pseudo-target batches, from identical starting states;
- predictive mean movement, centered variance, and real objective decrease.

Start with 16 complete-fit draws at each of three snapshots, primarily on B/D;
use 128 cheap independent forecast draws there. Include one empty-FD A/C
snapshot if useful within the audit allowance. This is not a full nonlinear
fit for every cap at every arrival. At a fixed snapshot the production cap is
chosen using a separate fixed selection RNG, and audit targets rerun the
observed-target ranking and real optimizer at that cap. All label-dependent
production choices must also occur inside each audit branch.

Define centered predictive variability both locally through $M$ and directly
from the branch predictions on the same input panel. Their difference diagnoses
linearization error; neither includes systematic tracking bias. Separate
parameter-update variability from fresh-input variation using a small reserved
development input panel. Never train on the audit outputs.

For correlated audits use principal submatrices and Cholesky for small masks;
for large masks use diagonal-plus-low-rank Woodbury or preconditioned solves
with explicit residual checks. Output-Jacobian rows and the EWC factors define
the operator without per-sample Hessians. Do not pay for a fresh dense full
eigendecomposition per candidate mask.

The diagonal proxy is the first implementation, not an article of faith.
If it systematically underpredicts complete-fit variance, allow one bounded
development repair: upgrade the response proxy if timing permits, or apply a
documented multiplicative safety factor from $\{1,2,4\}$. Prefer the smallest
factor covering the observed audit underprediction, then recheck on a different
development snapshot. If four is inadequate, report the unresolved discrepancy;
continue only as an explicitly **uncalibrated heuristic** if finite valid fits
remain possible. Do not call that a demonstrated variance guarantee. Numerical
defects such as wrong gradients or nonfinite covariance are repaired, not
reclassified as merely scientific warnings.

### Refresh Cadence And Compute Control

Initially select a fresh mask for every arrival fit. Measure selection,
forecasting, real optimization, and archive maintenance separately. Selection
overhead above roughly 25% of parent online time warrants checking a four-fit
refresh cadence during development, not automatically assuming that it helps.

For a staggered version, keep the chosen coordinate order between refreshes;
all arriving and replay observations still enter their ordinary local fits.
At intervening fits a fixed-support variance check may contract the prefix
before observing its labels; only a scheduled refresh can admit new coordinates.
Recompute the local quantities needed by that check, and include its cost.
This gives conditional control given the earlier selection, not a bound on
the entire four-fit block's variance. If that check is omitted for cost, label
the version **refresh-time-only governance** and report ungoverned intervals;
do not silently claim a per-fit ceiling. Freeze the chosen cadence/version
before fresh comparisons and record mask age and turnover.

### Dense Budget Diagnostic

At the B recipe, estimate the all-open proxy variance at the same current state.
With D's chosen absolute ceiling $v$ and the same forecast safety factor $c_V$,
set, before observing labels,

$$
\alpha=\min\!\left(1,\sqrt{v/(c_V\widehat V_{\rm full})}\right).
$$

Set $\alpha=1$ for genuinely zero forecast variance. Run the ordinary complete
fit and contract its displacement by $\alpha$. Check the resulting original
objective for nonincrease; if needed use deterministic halving toward zero,
recording every fallback. The accepted contracted state, not the abandoned
full-fit state, supplies eviction Fisher and anchors.

This control roughly matches the **forecast ceiling**, not necessarily D's
realized variance or optimizer stationarity. Include its fallback rule in the
complete-fit audit. At $\alpha=1$ it must reproduce B. It intentionally tests
whether selecting coordinates offers anything beyond scalar damping; it is
not proposed as a new primary optimizer or an additional tuned learning rate.

## Calibration And Progression

### Variance-Budget Calibration

Use two named development replicas, separate from fresh assessment. First run
their unchanged A/B parents; a timed complete B development path may also
serve as the Phase 1 resource pilot. Never rerun identical completed work just
to satisfy two phase labels.

On the first B path, use predeclared checkpoint positions near novel counts
$\{1,10,25,50,75,100\}$ to obtain a median positive all-open forecast
$v_{\rm ref}$. Freeze this scale before testing governed candidates. If no
positive finite scale is available, diagnose the forecaster rather than invent
a favorable ceiling. The coarse absolute-ceiling grid is

$$
v\in\{.1,.3,1\}\,v_{\rm ref}.
$$

Report its numeric values and units. These are **absolute** ceilings after
calibration, not a fixed fraction of each arrival's own variance: making every
step shrink by a constant fraction would partly evade the intended adaptation
question. C and D use the same physical metric and candidate grid, but may
select different ceilings because their parent policies differ.

Run each candidate C/D policy on development replica 0. If the full candidate
set is too costly, screen all three on the same prefix through 30 novel grids,
then complete the best two per parent. Do not rank a completed path against
another's prefix. Test the selected candidate and, when feasible, its nearest
competitive neighbor on development replica 1. The default is a budget survey,
not a new search over ridge, FD strength, architecture, and replay.

At full development budgets, report two old-panel summaries: average RMS
deterioration from initialization over novel counts, and endpoint RMS
deterioration. Prefer candidates within .10 pixel of their own parent in both
summaries and below the inherited .50-pixel absolute deterioration ceiling.
Both stronger and weaker retention can complicate an equal-retention comparison;
show the signed gaps, not only whether a one-sided check passed. These are
development matching heuristics, not fresh equivalence tests.

Among candidates meeting these checks, choose lowest mean novel budget risk;
when effects are within development standard-error resolution, prefer lower
measured compute and simpler validated numerics. Do not select on a p-value.
If none match retention, choose the smallest maximum retention-tolerance
violation, then novel risk, and label the fresh comparison unmatched. Continue
with that best bet rather than stopping for a disappointing scientific result.
If all candidates are effectively all-open or frozen, allow at most one extra
grid point (3 or .03 times $v_{\rm ref}$ as indicated) within the phase budget.
Otherwise close calibration and preserve the evidence.

Save a selection manifest containing every candidate, reason for selection,
retention qualification, forecast version, safety factor, cadence, and actual
cost. No test-panel or fresh-replica results may change that decision.

### Phases And Time Allocation

These are planning ranges, not benchmarked promises. Plan 18 Phase 8 completed
43 reproduction/fresh paths in about 6.63 hours, but its cost does not predict
the extra Jacobian and selection work here. Phase 1 must replace this forecast
with measurements on the current machine.

| Phase | Deliverable | Expected active compute | Planning allocation |
|---|---|---:|---:|
| 0: Implementation | Reduced solver, selector, artifact/report pipeline, mathematical tests and smoke recovery | .25--.75 h | .75 h |
| 1: Readiness and timing | Parent parity, timed path, variance scale, bounded complete-fit audits | .5--1.25 h | 1.25 h |
| 2: Development | Coarse variance-bound survey, retention checks, frozen selections | 1.5--2.5 h | 2.5 h |
| 3: Fresh paired assessment | Aim for four complete A--D replica blocks; dense diagnostic as affordable | 3--5 h | 5 h |
| 4: Interpretation | Final integrity check, compact plots/tables and conclusion | .25--.5 h | .5 h |
| **Total** | **Preliminary evidence, not guaranteed significance** | **5.5--10 h** | **10 h** |

Sol may transfer unused time between phases, but must preserve a half-hour
closing reserve and avoid consuming all compute in calibration. The initial
target is **four fresh A--D blocks**, sixteen learning paths, plus the dense
diagnostic on the same blocks when feasible. Use a smaller fixed allocation,
or a clearly documented additional block, only from timing/resource evidence
before opening fresh outcomes. Do not add replicas to obtain significance.

If the projection is too expensive, reduce optional audit repetition and the
dense diagnostic first, then extra candidate refinement. Prefer complete
paired paths to many partial configurations. As a last timing-driven reduction,
prioritize fresh B/D pairs and report that C/A confirmation was deferred; never
omit completed contrary results. Do not shorten the drift horizon, reduce
initialization, replace the applied task, or alter the original objective just
to claim a ten-hour completion.

Execute one paired block at a time, with a recorded rotating condition order,
so interruption leaves useful contrasts. Publish the measured median and
upper-range minutes per path, remaining complete blocks, charged hours, and
forecast completion range. Hitting the cap yields a useful partial report and
resumable units, not permission to borrow compute without approval.

### Autonomy And Failure Handling

No review gate is required between phases after execution is authorized.
Sol may fix implementation errors, improve caching or chunking, choose the
documented numerical fallback, and reduce optional work to stay within budget.
Record material changes in the notebook and a new versioned decision artifact.

Weak initialization diagnostics, inaccurate-but-finite variance forecasts,
retention mismatch, no predictive gain, or wide intervals should trigger a
plain-language warning and a best-bet continuation. This study gives the idea
a fair opportunity; it is not an efficacy fast-fail pipeline. The validation
step is meant to improve the experiment, not leave it waiting for the user.

Wrong objective gradients, data leakage, corrupt artifacts, duplicated archive
admissions, and irrecoverable nonfinite fits are different. Repair within the
allowance, rerun affected checks, and fork affected trajectories under new
provenance. If still unresolved, stop only the invalid branch, continue valid
controls/analysis where useful, and report the actual limitation. Never blend
different scientific versions as if they were one fresh treatment. Safety,
storage, and explicit user pauses always take precedence.

## Metrics And Statistical Interpretation

### Predictive Performance And Retention

Use fixed, disjoint held-out nominal and blurred panels, paired across
conditions. Their labels are never used for gradients, selection, Fisher
updates, calibration of the fresh run, or online decisions. Development
evaluation uses its own partition. Clearly distinguish these from diagnostics
on retired training examples.

For condition $m$, let $R_m(n)$ be held-out novel squared pixel error per
landmark after the accepted batch containing the $n$th novel grid:

$$
R_m(n)=\frac{1}{27N_{\rm eval}}
\sum_{i=1}^{N_{\rm eval}}\|f_{\theta_m(n)}(x_i)-y_i\|^2,
\qquad
\mathcal A_m(N)=\frac1N\sum_{n=1}^N R_m(n),\quad N=100.
$$

Preserve exact novel-count segmentation and its logged total-grid clock; do
not interpolate evaluation through an unobserved optimizer state. For this
likelihood, mean NLL is $27R_m(n)/8+27\log(8\pi)$, so risk and NLL carry the
same ordering. Neither includes EWC, ridge, or FD penalties.

**Primary endpoint:** paired parent-minus-governed $\mathcal A$; positive is an
improvement in budget-averaged prediction. Its simple interpretation is
"better predictions across the same sequence of data budgets." Report endpoint
risk, RMS pixel error, fraction of landmarks within one pixel, and frozen
initial-model performance as complementary applied measures.

Show old-panel average and endpoint RMS deterioration alongside every main
contrast, plus separately labeled retired-training-cohort errors. Lack of a
significant retention difference is not proof of matching. With very few
replicas, report the gaps and intervals against the .10-pixel working tolerance;
qualify unequal-retention comparisons rather than invent an old/new composite
score that obscures the trade-off.

### Samples Saved And Compute

Attempt sample equivalence only after displaying the actual mean risk curves.
For a comparison against parent $b$, use $\tau=\bar R_b(100)$ and the inherited
last downward crossing sustained through the observed endpoint:

$$
f=1-\frac{n_m(\tau)}{100},\qquad
q=\frac{T_m(n_m(\tau))}{T_b(100)},\qquad
S=\frac{f}{q}.
$$

**Elevator pitch:** $f$ is the fraction of new grids saved to reach the parent's
quality; $S$ divides that saving by the relative compute needed to get there.
Always show $f$, $q$, and $S$ together. A smaller active mask is not evidence of
sample savings without a supported predictive comparison.

Keep D-versus-B and C-versus-A as the governor comparisons. Also show B and D
against A as a clearly labeled common Replay/EWC reference when their inverses
are supported. Do not select whichever denominator gives the largest saving.

Use unsmoothed mean curves and in-range interpolation, not extrapolated trend
fits. Preserve unsupported, already-met, and unstable targets in the output;
do not discard bootstrap draws without a valid inverse. Withhold a conventional
inverse interval when it would condition on selected successful crossings.
Require a meaningful parent improvement over initialization (the inherited
5% diagnostic) and report retention at both matched and full budgets before
claiming a qualified saving.

Online time $T$ includes selection, pseudo-target forecasting, fitting, replay,
input preparation, eviction, and compression. Show equal-budget online time
separately. Experimental audits, initialization, held-out evaluation, and
reporting are excluded from the online ratio but fully charged and disclosed.
This is the same form of $S$ used earlier, not a claim that effect sizes transfer
across changed baselines or tasks. A-only comparisons do not reproduce the old
R2 all-layer-rank-two headline denominator; do not add that arm just for a
historical percentage comparison.

### Estimator And Memory Health

Record the following compact diagnostics, with full scalar data downloadable
from artifacts rather than enormous notebook tables:

- Selected count and fraction, LTM/STM counts, block participation, turnover,
  mask age, all-open/empty rates, and repeated lack of LTM or STM movement.
- Search-aware versus prespecified-mask variance, ceiling, audit variance,
  squared mean motion, and separate incoming/replay predictive contributions.
- Projected-gradient norms and complete-objective decrease; full-gradient
  residual as a restriction diagnostic, not a demand for full-space stationarity.
- EWC/ridge/FD objective components, RMS parameter motion, archive trace,
  low-rank mass, and numerical fallback counts.
- Fresh, aging, and newly evicted cohort NLL; optional bounded STM-muting
  prediction/KL diagnostics at preselected checkpoints. Lower sensitivity is
  not a percentage of information transferred to LTM.
- Timing by operation, peak VRAM/RAM, selector branch count, optimizer closure
  count, replay presentations, and unique observations.

At the three audited states, repeat fits on independent targets to estimate
conditional variance and mean-update discrepancy from the surrogate. Across
fresh replicas, show dispersion of actual prediction risk. The inaccessible
true moving neural-network parameter means **true estimator bias is not
identified**; use tracking error and mean-response discrepancies as explicitly
labeled proxies, not pretend bias estimates from an inverse Fisher.

Use complete paired replicas as uncertainty units. Report per-replica gains,
favorable count, mean gain, and nominal 95% intervals; a paired Student interval
on trajectory summaries plus a whole-replica bootstrap sensitivity check is
adequate for this small exploratory run. Fewer than three complete pairs merit
individual results and a strong precision warning rather than a persuasive
interval graphic. Checkpoints, landmarks, or pseudo-target draws must not
inflate the trajectory sample size. No early significance stopping and no
familywise-confirmatory claim from this small multi-comparison study.

## Human-Readable Live Notebook

Follow Plan 13's compact reporting style and Plan 18's explicit provenance,
not Plan 14's long machine-oriented tables. Arrange sections in phase order,
oldest first, with the conclusion at the bottom. A reader should understand
the question, current progress, main comparison, and qualifications without
opening raw JSON.

1. **Progress:** current phase/unit, complete versus planned paired blocks,
   charged/remaining hours, updated forecast, last artifact time, and any
   scientific warning in a short status block.
2. **Question and settings:** motivation, one condition table with plain labels,
   a small data-schedule/example-image figure, and a brief glossary for the
   variance ceiling, selected coordinates, and sample-saving quantities.
3. **Readiness and calibration:** initialization train/validation curves,
   forecast-versus-audit plot, compact budget-versus-new/old-risk plot, and one
   timing breakdown. Selected settings and reasons fit in a small table.
4. **Fresh evidence:** paired mean novel/old risk curves with identical axes,
   a compact paired-effect table/plot, active LTM/STM counts, and the main
   forecast/budget trace. Mark partial evidence and contributing replica counts.
5. **Efficiency and conclusion:** supported sample-equivalence plots/table,
   compute and retention qualifications, what worked or failed, and the next
   scientifically motivated step. No success declaration based on mask size.

Use line styles as well as colors and spell out control meanings below the
settings table. Do not fill cells with parameter arrays, seed manifests,
unlimited per-step tables, or a stream of implementation notes. Link detailed
artifacts and keep technical qualifications concise but visible.

The notebook only reads artifacts and makes lightweight summaries/plots.
It must never train, download datasets, calculate large Fishers, or repair a
run. An intentional live partial view is allowed and explicitly labeled;
incompatible or corrupt schemas fail clearly. Update atomically after complete
units and at least every 15 active minutes from committed progress. Include a
generation timestamp so an editor's stale buffer is recognizable. Preserve
prior notebook sections and do not rebuild historical notebooks.

## Immutable Execution And Recovery

Store new units under
`cache/mnist_experiment/plan20/variance_governor_v1/<run-id>/`, with separate
shared initialization, development, fresh, audit, and derived-report artifacts.
Publish a small configuration and concise run/resume/status/stop/report commands
in the implementation handoff. A module entry point must support `--resume`;
no notebook cell may be the experiment launcher. Commands use the project
checkout and declared dependencies, not personal external code paths.

Each unit records configuration and source hashes, git commit/dirty status,
named component seeds, task/parameter mappings, parent provenance, Python/
PyTorch/CUDA/device/dtype information, schema versions, start/completion times,
counts, and checksums. Name RNG streams independently for initialization, data,
replay, FD probes, compressor, governor draws, audits, and statistical analysis.
Match compatible streams across conditions; extra calibration must not shift
actual training data or FD probes.

Checkpoint at every accepted arrival transaction, periodically during
initialization, and before expensive standalone audits. An incomplete local
solve can be deterministically replayed from the last committed state. Persist
mask/cadence state, frozen settings, RNG counters, replay IDs/ages, retirement
ledger, current parameters, archive/anchor, active-compute charge, and a
previous valid checkpoint. Stop requests must be checked between chunks and
optimizer evaluations. No completed unit may be modified by resumption.

Use temporary writes and atomic replacement for current checkpoints; write a
`COMPLETED` marker only after required immutable artifacts are flushed and
validated. Distinguish interrupted, invalid, completed, and scientifically
unpromising states. Charge repeated work after an unexpected halt; a restart
does not reset the allowance. Ensure only one campaign writer owns a run.

Keep initial and final model/archive checkpoints, sparse audit checkpoints,
and compact per-arrival scalar trajectories. Do not save every synthetic
branch or dense Jacobian. Temporary branch tensors may be recomputed from
their snapshot and seed. Enforce storage/free-space guards before starting
units, and do not delete unrelated historical data to make room.

Close with a short `PLAN20_HANDOFF.md` stating what completed, what remains,
selected settings and qualifications, compute remaining, exact resume command,
and whether any process still owns the run. Partial results remain valuable
even if the user repurposes the node without notice.

## Deferred Extensions

The preliminary study should answer whether selection-aware variance budgeting
is useful on a known successful STM task, whether it preserves memory behavior,
and whether its cost is justified. It need not resolve every mechanism.

Condition E from the attachment, weighted preparation for anticipated STM
movement, remains a possible follow-up. Under true subspace fitting, accepted
STM movement combines incoming, replay, and regularizer effects; it cannot
silently be relabeled an incoming-only increment. Define that attribution and
its lagged weighting rule before adding E. Fixed coordinate-budget controls,
rotated/eigendirection bases, wider task families, and larger replication are
also later decisions, motivated by this report rather than automatically run.

## References And Implementation Starting Points

- [Plan 18 Phase 8](plan18.md#phase-8-reproduction-and-blur-dependence): successful
  task, historical policy qualification, retention and sample-equivalence rules.
- [Grid learner](fisher_memory_grid_registration/learner.py),
  [curvature](fisher_memory_grid_registration/curvature.py), and
  [data](fisher_memory_grid_registration/data.py): original objective, Gaussian
  model-label integration, continuous branch law, and metric units.
- [STM-capacity configuration](fisher_memory_stm_capacity/config.py) and
  [reproduction recipes](combined_memory/reproduction/config.py): chart and
  executed parent identities. Verify resolved values, not only default names.
- [Memory learner](fisher_memory/learner.py): bounded solver, atomic arrival
  semantics, retirement gain, separate LTM/STM ridge anchors.
- Ryan J. Tibshirani, [Degrees of Freedom and Model Search](https://arxiv.org/abs/1402.1920):
  adaptive selection can add degrees of freedom beyond the selected dimension.
- James Martens, [New Insights and Perspectives on the Natural Gradient Method](https://jmlr.org/papers/v21/17-678.html):
  Fisher/generalized Gauss--Newton geometry, damping, and the distinction between
  curvature approximations and likelihood Fisher information.

These sources motivate components, not a published guarantee for this combined
nonlinear governor. The proposed algorithm and its empirical qualifications
are Plan 20's responsibility.

## Execution Record

### 2026-12-17: Implementation And Acceptance

The new `variance_governor` package reuses the historical grid engine through
explicit treatment wrappers. All-open fits reproduce the parent exactly on
CUDA; empty masks produce no parameter movement. Fast checks cover Gaussian
score/Fisher normalization, selection-aware variance, correlated restricted
solves, both-block FD gradients, and pseudo-target isolation.

Seventy-seven Plan 20 unit tests and thirty inherited STM-capacity tests pass.
The four CPU interruption patterns (initialization, mid-fit, accepted update,
and pre-eviction commit) reproduce uninterrupted predictive trajectories.
The eviction test was rerun after the final accounting repair. The final CUDA
smoke completed thirteen paths, conditional audits, notebook publication,
and a full artifact-integrity check. Smoke evidence is not efficacy evidence.

Earlier smoke versions are preserved. They exposed timing adjustments applied
after a shallow checkpoint copy and an evaluation time stamp advanced during
nominal-only arrivals. The correction now reaches both live and saved state
before copying; regression tests protect saved/resumed accounting. Dense
diagnostics now refer to the contracted accepted state, and the reference
variance uses six novel-count events rather than repeated count plateaus.

The production campaign starts in tmux session `plan20`, with sources frozen
under `cache/mnist_experiment/plan20/variance_governor_v1`. It will calibrate
and continue to fresh comparisons under the single ten-hour allowance without
a user review gate. Detailed timings and scientific qualifications will follow
in the live notebook and final execution record.

### Resource Pilot And Bounded Curvature Check

The first complete development paths took 493.0 seconds (A) and 571.2 seconds
(B), excluding shared initialization. Both paths completed without failed fits.
The complete-fit audits exposed substantial conservative error in the diagonal
response proxy: actual/forecast variance ratios were .0328, .0252, and .0685
on the three selected governed snapshots. A separate dense-control audit gave
.0851. The notebook records the warning; calibration continues with empirical
ceilings. The correlated 32-coordinate audit was much closer to the optimizer
response, motivating the already-authorized bounded numerical-repair option.

Before opening fresh outcomes, benchmark a correlated $H_0$ response against
the same saved states. Preserve the coordinate ranking, objective, and all
training rules. Use principal Cholesky solves for small masks and a
diagonal-plus-low-rank solve for the all-open case. Adopt this repair only if
analytic tests and solve-residual checks pass, all three matched-cap variance
forecasts are within a factor of four of the measured complete-fit variances,
and total forecast cost is approximately .5 seconds per arrival or less on
the current GPU, with the revised full scope still fitting ten hours. The
decision concerns forecast fidelity and resources, not which policy has the
best predictive result. If these conditions fail, retain the documented
diagonal heuristic and continue the original preliminary design.

Any adopted repair requires a separately versioned source/run identity,
preservation of existing development evidence, and fresh calibration before
confirmation. Verified unchanged initialization and A/B parent artifacts may
be reused with explicit checksum lineage; their observations and compute are
never counted twice. Audit the repaired forecast again before fresh execution.

### Correlated Repair Adopted

The probe passed before any fresh efficacy path was run. At the same three
states/caps, correlated forecasts were .0143523, .0122092, and .0149643, against
complete-fit variances .0145344, .0126573, and .0147797. Forecast/actual ratios
were .9875, .9646, and 1.0125. Total forecast times were .415, .113, and .077
seconds on the RTX 4070. Eighteen analytical tests verified the correlated
operator, restricted solves, search accounting, and numerical residuals.

Version 2 therefore uses $H=H_0$ in the response forecast while retaining the
same diagonal $g_{n,j}^2/h_j$ ranking and the unchanged nonlinear restricted
optimizer. Principal masks use batched Cholesky; the all-open structured solve
uses Woodbury with residual checks and bounded iterative refinement. No
eigendecomposition, pseudoinverse, or extra statistical ridge is introduced.

The new run is `cache/mnist_experiment/plan20/variance_governor_v2`. Its verified
nominal assets and unchanged A development path are imported with immutable
source lineage and correctly rebound checkpoint/parent seals. B is rerun to
measure the corrected reference variance; all governed calibration and fresh
paths use the new forecast. The old A/B paths and partial governed development
path remain under version 1, with the artifact-only archive notebook
`plan20_diagonal_pilot_results.ipynb`. They are not pooled with fresh evidence.

The repaired CUDA smoke completed all thirteen paths and final integrity
validation. Ninety-eight unit tests pass, including three reuse tests; the
correlated eviction/resumption comparison also reproduces the uninterrupted
predictive trajectory. All versions and verification share the original
ten-hour allowance. The repaired study continues autonomously in tmux.

### Frozen Assessment And Diagnostic Coverage

Both development replicas are complete. C and D selected the absolute ceiling
$v=.09446107576445228$ with safety factor 2; both met the development retention
tolerance. Before fresh outcomes, the timing-driven allocation was sealed at
four paired A/B/C/D/Dense blocks (twenty paths). No fresh result changes these
settings or the allocation.

A reporting-only restart on 2026-12-18 loaded the compact health/dispersion
tables and corrected two plotted accounting issues: Dense variance is already
contracted in its saved scalar, and compression is included in retirement
time. Frozen learning-source identity was verified unchanged; the accepted
checkpoint and all completed units were preserved.

The closing review identified limited secondary coverage. Nonempty restricted
fits save projected, not full-space, gradient residuals. Audit squared mean
norms do not by themselves measure the vector discrepancy between means.
A separate immutable, bounded post-run audit will measure both at the four
saved development states, without changing learning trajectories or adding
replicas. True estimator bias remains unidentified. Complete age-stratified
cohort NLL histories and per-update block-motion/full-gradient histories were
not recorded; selected-coordinate counts are not evidence of actual movement
in every block. These limits must remain explicit in the notebook rather than
being filled by invented diagnostics. All supplementary work remains within
the same ten-hour family allowance.

### Final Results And Close-Out

The fixed fresh allocation completed without a learning-solver failure or a
surrogate forecast-budget violation. All fifty-six main units and five
supplementary units passed full artifact verification. Four saved-state audits
added accepted-state full/projected gradient residuals, LTM/STM movement, and
the vector mean-response gap. The gap is on the scale of its Monte Carlo mean
sampling floor; it is not evidence of true estimator bias. The supplementary
GPU work took 26.7 seconds. Secondary recording limitations above remain.

| Fresh paired comparison | Mean novel budget-risk gain [nominal 95% CI] | Favorable replicas |
|---|---:|---:|
| STM FD -> STM + governor (B -> D) | -.001328 [-.004174, .001518] | 1/4 |
| Replay/EWC -> Replay + governor (A -> C) | .000404 [-.000975, .001783] | 2/4 |
| STM FD -> dense budget control | -.000233 [-.000721, .000256] | 1/4 |

Gains are parent minus treatment, in squared pixels per landmark; positive is
better. All intervals include zero. B/D's old average and endpoint RMS point
gaps were -.001322 and -.000728 pixels, within the working tolerance without
establishing retention equivalence. D cost 1.069x B's equal-budget online time.
The tighter development bounds impaired learning; the selected loose ceiling
often left the model all-open. The fourth B/D trajectory was exactly identical
in predictive risk, while the governor still incurred its forecasting cost.

The B/D endpoint match gives a **budget-relative** point saving of 2.97%, but
651/2,000 bootstrap inverse draws were unsupported: no ordinary inverse
interval or qualified saving is claimed. The report also preserves the common
Replay/EWC reference: B reaches its 100-grid endpoint quality at 38.43 grids
(f=61.6%, q=.4577, S=1.345), versus 39.35 for D. Those are exploratory complete-
policy comparisons, not isolation of the FD term, since ridge differs.

The prespecified f uses the reference's fixed 100-grid budget, not its own
minimum requirement. A reaches its own endpoint quality at 95.48 grids,
compared with C's 94.84; B's own crossing is 97.38, versus D's 97.03. These
descriptive self-checks prevent small budget-relative savings from being
mistaken for a clear incremental advantage. No target, formula, or fresh
allocation was changed after outcomes were seen.

Final accounting charges 7.304 active wall-clock hours, including all versions,
tests, repairs, and a conservative closing allowance. Elapsed time since the
first logged computation was about 7.56 hours at publication; earlier code
authoring was not timed. Artifacts occupy about 6.1 GiB. The concise notebook
contains the full paired effects, uncertainty, sample-budget qualifications,
conditional audit summaries, and bottom conclusion. No compute is left running.

## Follow-Up Discussion: STM Governance And Ridge Competition

This is a proposed extension under discussion, not an executable phase or an
authorization for another campaign. Preserve the completed study and its
conditions. The motivation is that the fresh D governor left all coordinates
eligible on 1,304 of 1,418 fits; on 113 of its 114 restricted fits it selected
no STM coordinates. Tighter development ceilings impaired prediction, so a
smaller ceiling alone is not an established repair. STM exclusion is a
plausible mechanism, not a demonstrated causal explanation.

The proposed next governor restricts STM while retaining the parent LTM fit,
EWC, replay lifecycle, and FD preparation. Compare information-based STM
selection with the previous incoming-gradient coordinate ranking before
settling the selector. Selecting coordinates by leading-eigenvector loadings
and fitting within a leading eigenspace are distinct algorithms. The latter
preserves the selected directions; the former requires checking the resulting
principal block. A proposed spectral basis must be frozen within each fit.
Mask turnover alone is not a failure criterion.

### Required Ridge Contrasts

Add an explicit test of ridge as the competing variance-control mechanism.
Keep all conditions below on the same STM FD architecture and objective,
apart from the specified STM restriction and STM ridge multiplier. Preserve
LTM EWC and the inherited LTM ridge so that removing historical protection
cannot silently become the treatment. For the follow-up, expose the two ridge
coefficients explicitly:

$$
\mathcal R_t=\frac{\omega s_G}{2}
\left[c_L\|\theta_L-a\|^2+
c_S\|\theta_S-\theta_S^0\|^2\right],
\qquad c_L=1.
$$

The completed STM parent has $c_L=c_S=1$. Proposed fresh conditions are:

| Condition | STM governor | STM ridge multiplier |
|---|---|---:|
| STM FD incumbent | Off | $c_S=1$ |
| STM FD, ridge alternative | Off | Development-selected $c_S=c_{\rm alt}$ |
| STM FD, STM-only governor | On | $c_S=1$ |
| STM FD, STM-only governor plus ridge alternative | On | The same $c_S=c_{\rm alt}$ |

Both weaker and stronger positive STM ridge values belong in the bounded
development comparison; the grid and selection rule remain to be agreed.
Freeze one common alternative and one common governor ceiling before fresh
assessment, using development data covering both ridge levels. Apply the established
retention-matching checks and report predictive quality, sample efficiency,
compute, STM movement, and actual governor activation. Retention differences
remain visible if matching is unsuccessful.

The first/third and second/fourth rows compare the governor at fixed ridge.
The first/second and third/fourth compare ridge within each governor policy.
The ridge-alternative parent versus governed incumbent asks whether ridge
alone achieves the apparent benefit; that is a complete-policy comparison,
not an isolated governor effect. The crossed comparisons can also reveal
whether strong ridge makes the governor redundant, or whether reduced ridge
and governance complement each other.

Remaining design work includes distinguishing unused but currently sensitive
STM directions from factor directions with zero local sensitivity, and
specifying the variance budget when LTM remains free. The conditional response
calculation must account for the jointly optimized LTM block; an empty STM
mask no longer implies zero total prediction variance. No optimizer overhaul
is required merely because the previous fits missed strict gradient tolerance;
escalate that issue only if a bounded accuracy check shows material predictive
or selection error. None of these proposals changes the archived results.

## Fix 1: STM Spectral Governance And Ridge Competition

**Motivation.** The first study did not demonstrate a governor benefit, but it
also rarely tested the intended mechanism. The governed STM condition was
all-open on 1,304 of 1,418 fresh fits; on 113 of the remaining 114 fits it
excluded STM entirely. Tightening the bound alone risks removing precisely
the short-term capacity that made the parent useful. This is a plausible
failure mechanism, not an established explanation of the negative result.

This repair leaves LTM available and governs only STM. It selects actual
high-information STM eigendirections, rather than ranking individual
coordinates by their incoming gradients. It also tests ridge explicitly:
perhaps ordinary shrinkage controls variance as well as, or better than,
subspace selection. The applied question is whether either approach needs
fewer new grids to reach a competitor's predictive quality, at comparable
retention and an acceptable compute cost.

**Status:** execution authorized on 2026-12-18; implementation and acceptance
passed, and development calibration is running. The new ten-hour allowance
applies independently of the first study.
Astra supplies this design; after authorization, Sol owns implementation,
calibration, execution, bounded repairs, and close-out without intermediate
user-review gates. The preceding discussion and completed study remain the
historical record. The specifications below settle the follow-up choices and
override the original coordinate-selector rules only for this new fix.

**Allowance:** a new **10 active wall-clock compute hours**, separate from the
original study's 7.304 hours. All Fix 1 versions, tests, pilots, audits,
reporting, and repeated work after interruptions share this allowance.
Code-authoring time and user pauses are reported separately. Retain the
Plan 20 storage limits and the artifact-only reporting notebook. No new task,
architecture, replay schedule, adaptive pi, LFU, or optimizer search is added.

### Conditions And Controlled Comparisons

Keep the frozen blurred-grid task above, including the 100-novel-grid horizon,
3,268 LTM coordinates, 108 head-rank-one STM coordinates, rank-64-plus-diagonal
EWC, FIFO 32, two replay grids per fit, and fixed $\pi=.025$. Use the inherited
initialization and equal-weight initial Fisher. All conditions retain both STM
factors; "Replay/EWC" does not mean that the STM parameters are absent.

Replace the single ridge ratio with explicit block coefficients:

$$
\mathcal R_t(\theta)=\frac{\omega s_G}{2}
\left[c_L\|\theta_L-a\|^2+
c_S\|\theta_S-\theta_S^0\|^2\right].
$$

Here $\theta_S^0$ is the pre-fit STM state, not the initialization checkpoint.
Keep the original likelihood, LTM EWC term, age weighting, and FD objective.

| Fix ID | Notebook label | FD strength | STM selection | $c_L$ | $c_S$ |
|---|---|---:|---|---:|---:|
| R | Replay/EWC reference | 0 | All open | $\sqrt{10}$ | $\sqrt{10}$ |
| F | STM FD incumbent | 3.34056320604949 | All open | 1 | 1 |
| F-ridge | STM FD + ridge alternative | Same as F | All open | 1 | $c_{\rm alt}$ |
| G | STM FD + STM governor | Same as F | Leading STM eigendirections | 1 | 1 |
| G-ridge | STM FD + governor + ridge alternative | Same as F | Same governor rule and ceiling | 1 | $c_{\rm alt}$ |

Use new machine IDs under the Fix 1 namespace, not the original C/D IDs.
Select one nondefault positive $c_{\rm alt}$ and one common absolute governor
ceiling on development data. Apply the same ceiling, safety multiplier,
dimension grid, and refresh rule to G and G-ridge; their realized subspaces
may differ because their parameter paths differ.

- **G versus F** is the primary governor contrast.
- **G-ridge versus F-ridge** tests governance at the alternative ridge.
- **F-ridge versus F**, and **G-ridge versus G**, test ridge without and with
  governance. Comparing G with F-ridge asks whether ridge alone is competitive.
- Compare all four FD policies with R for continuity with the historical
  sample-saving analysis. These are complete-policy comparisons: R has a
  different LTM ridge and no FD penalty, so they do not isolate FD alone.

For budget-averaged risk $\mathcal A$, the secondary interaction is
$(\mathcal A_F-\mathcal A_G)-
(\mathcal A_{F\text{-ridge}}-\mathcal A_{G\text{-ridge}})$.
Positive means a larger governor benefit at incumbent ridge. Report the
component effects; do not replace them with an interaction alone. There is no
new dense-shrinkage arm or coordinate-selector arm in the fresh allocation.

### Selection And True Subspace Fitting

At each pre-fit state, compute the STM block of the incoming-input model
Fisher, integrating Gaussian targets analytically:

$$
F_{SS}^{\rm new}=\frac{1}{4m}\sum_{i=1}^m
J_{S,x_i}^TJ_{S,x_i}
=U\operatorname{diag}(\lambda_1,\ldots,\lambda_{108})U^T,
\qquad \lambda_1\ge\cdots\ge\lambda_{108}\ge0.
$$

This is a conditional input-cohort estimate of the same likelihood Fisher,
not a second estimand. Use the data term, not ridge or EWC curvature, to rank
directions. A direction need not have been used before to be considered:
recompute sensitivity over **all 108 STM coordinates**, including those
excluded on the previous fit. No accumulated visitation count enters ranking.

For $k\in\{0,1,2,4,8,16,32,64,108\}$, let $U_k$ contain the leading columns
and fit the complete nonlinear objective in the chart

$$
\theta_L=\theta_L^0+u_L,\qquad
\theta_S=\theta_S^0+U_kz,\qquad
P_k=\operatorname{blockdiag}(I_{p_L},U_k).
$$

Freeze the chart during each local solve and start at $(u_L,z)=0$. Recompute
actual objective gradients inside the solve. This is not a masked
unrestricted update or independent movement of the largest eigenvector
loadings. Only STM displacement is restricted; the entire LTM remains
trainable. Previously acquired STM parameter values outside the chosen
subspace are retained, not zeroed.

At $k=0$, fit LTM with STM frozen. At $k=108$, call the unchanged parent solver
directly, so a rotated full chart cannot change the finite-iteration algorithm.
Every restricted fit retains all original objective terms. In particular,
FD probes still cover the full STM block with denominator 108 and the same
probe scale; projecting probes into $U_k$ would introduce another treatment.

Refresh the basis before every fit initially. Use a symmetrized float64
108-by-108 matrix and a deterministic eigenvalue-tie convention. Near-tied
modes are equally informative under this metric; do not call arbitrary
within-cluster rotation evidence of newly discovered information. Record
eigenvalue gaps and compare projectors for turnover diagnostics. Preserve
LoRA factor scaling; no silent factor rebalancing. STM Fisher eigenvectors
with LTM held fixed are candidate directions, not necessarily the optimal
directions after jointly fitting LTM. The coupled forecast below handles that
distinction without claiming a globally optimal selector.

**Cold directions.** For a LoRA branch $BAh$, zero-initialized $B$ can make
$A$ locally invisible while $B$ remains sensitive. An informative $B$ update
can expose $A$ at the next refresh. Do not interpret a zero local eigenvalue
as proof of permanently useless capacity, and do not force a minimum number
of selected modes merely to make the governor appear active. Log both factor
norms, sensitivities, and accepted motion. If a valid policy remains frozen,
use one bounded development diagnostic with a joint-factor finite perturbation
to distinguish local blindness from genuinely weak response. That diagnostic
does not authorize random exploration updates, a new main arm, or fresh-data
tuning. Persistent blindness is a reported limitation, not a reason to stall.

### Joint Response And An Honest Variance Ceiling

Use the corrected **correlated** forecast from the completed v2 study, now
with separate block ridge coefficients:

$$
H_0=w_n\bar F_{\rm new}+w_r\bar F_{\rm replay}
+\omega\operatorname{blockdiag}(G,0)
+\omega s_G\operatorname{blockdiag}(c_LI,c_SI).
$$

Here $(w_n,w_r)=(1/2,1/2)$ with replay and $(1,0)$ without it. The historical
positive Fisher proxy still omits residual-dependent and FD curvature; the
real nonlinear fit omits neither objective nor gradient. With loss gradients
$g_n(y)$ and $g_h$ as defined above, forecast

$$
d_k(y)=-P_k(P_k^TH_0P_k)^{-1}P_k^T\{g_h+g_n(y)\},
\qquad V_k=\operatorname{tr}\{M\operatorname{Cov}(d_k)\}.
$$

Retain $M=(\bar F_{\rm new}+\bar F_{\rm sampled\ replay})/2$ and its
empty-replay convention. Include the **joint LTM and STM response**, including
cross terms, in $V_k$. Restricting STM must not make uncertainty that moves
through LTM disappear from the accounting. In particular, $V_0$ generally is
not zero; it is the forecast for the LTM-only fit, not a universal lower bound
over all candidate fits.

The basis and cap decision are independent of the current observed targets,
conditional on the pre-fit state and incoming inputs. Therefore use the same
basis across synthetic target draws; the original label-dependent reranking
rule does not apply to this selector. Use 32 joint Gaussian draws initially,
shared across candidate dimensions through a separate named RNG. Keep the
centered variance and squared mean motion distinct. Analytic Gaussian
contraction is an allowed equivalent implementation if tests and timing favor
it; it must reproduce the same conditional covariance. Audit draws remain
independent. No observed-label choice may be added without updating the
selection-aware forecast and scientific version.

Choose the largest tested $k$ with $\gamma\widehat V_k\le v$, without assuming
monotonicity in $k$. If none qualifies, take the candidate with smallest
forecast variance, breaking ties toward larger $k$, and record an
**unattainable ceiling**. Do not label that fit budget-compliant, force LTM
closed, introduce extra ridge, or silently substitute zero variance. Frequent
infeasibility is a calibration warning. This is conditional predictive-noise
governance, not a bound on total tracking error or accumulated trajectory
variance.

Avoid a dense 3,376-dimensional decomposition. For the reduced curvature
blocks $A=H_{LL}$, $B_k=H_{LS}U_k$, and $C_k=U_k^TH_{SS}U_k$, solve using
$C_k-B_k^TA^{-1}B_k$ and the corresponding back-substitution, or an equivalent
tested operator solve. Reuse diagonal-plus-low-rank factorizations for $A$
across candidates and draws. Check residuals; do not form explicit inverses.
The only new routine full spectral decomposition is the 108-dimensional STM
one; retain the inherited archive compressor and account for its cost separately.

### Fix 1A: Implementation, Parity And Resource Pilot

Implement a separately versioned Fix 1 entry point and configuration, reusing
unchanged task, model, archive, and objective helpers where their contracts
match. Do not modify the original execution paths to reinterpret their saved
results. Add the following focused tests before a production trajectory:

1. STM eigenpairs against Gaussian Jacobian integration; orthonormality,
   deterministic ties, inactive-direction reconsideration, and LoRA cold start.
2. Joint restricted covariance against dense linear-Gaussian calculations,
   including a coupled example where STM-only variance would be misleading.
3. Reduced gradients of every objective term, unchanged orthogonal STM
   displacement, LTM motion at $k=0$, and exact parent parity at $k=108$.
4. Separated ridge coefficients reproduce the parent when equal; changing
   $c_S$ leaves the LTM regularizer unchanged. FD normalization/probes remain
   independent of selected dimension.
5. Nonmonotone candidate variance, infeasible ceilings, isolated synthetic RNG,
   and exactly-once full-LTM eviction updates and initialization averaging.
6. Interrupted-versus-uninterrupted smoke trajectories, including interruption
   before selection, during a fit, and before the joint archive commit.
7. Sample-equivalence analysis of identical curves, unavailable crossings,
   invalid bootstrap draws, and partial notebook reports without fabricated zeros.

Run tiny CPU/CUDA acceptance and time an ungoverned development path plus
representative restricted fits. Reuse these computations in calibration; do
not rerun a completed path just to satisfy a phase label. Publish timings
early: basis construction, response forecast, real fit, and archive maintenance.

At three preselected development states spanning early/middle/late learning,
compare the forecast with 16 complete nonlinear fits on independent synthetic
targets and 128 cheap forecast draws. Cover at least two nontrivial dimensions
across these states, both ridge levels once selected, and nonempty aged replay.
Begin these audits in 1A and finish alternative-ridge coverage during 1B before
freezing the shared safety multiplier; this does not require an extra campaign.
Compare centered predictive variance, mean-response discrepancy, objective
decrease, and accepted LTM/STM motion. Evaluate sensitivity on a broader
development diagnostic input panel too, without putting it into the online
selector or treating it as extra training data.

Choose the smallest safety multiplier in $\{1,2,4\}$ reasonably covering the
development underprediction and check it at a different state. Start with 2
while collecting these checks. If none calibrates, report an uncalibrated
heuristic and continue valid best-bet fits. Repair wrong gradients or covariance
algebra first. Missing a stringent optimizer tolerance alone is not a new
research factor: spend at most one bounded tighter-solve check on whether it
materially changes predictions or cap choices, then document the result.

### Fix 1B: Development Calibration

Use two development replicas with independently named stream/evaluation seeds.
Verified original development initialization assets may be reused with lineage;
all new treatment paths receive new identities. Fresh assessment uses new,
previously unexamined replica seeds, disjoint from both rounds of development
and the original fresh outcomes.

**First select ridge.** Survey $c_S\in\{.1,1,10\}$ in the ungoverned FD parent,
keeping $c_L=1$. Screen on identical prefixes through 30 novel grids if needed,
then compare complete paths through 100 novel grids. Select $c_{\rm alt}$ from
$\{.1,10\}$ using the retention and prediction rule below. The incumbent 1
remains in the comparison. If it is best, say so: the nondefault alternative
still supplies a mechanistic contrast, not a claimed improved baseline.
Do not tune FD strength, EWC rank, replay, or the LTM ridge in this survey.

**Then select one governor ceiling.** Gather cheap frozen-state forecasts from
both development replicas and both chosen ridge levels. Cover early, middle,
and late progression and the observed incoming batch sizes (one through four
grids); report missing strata. Avoid the first study's scale calibration being
dominated by a few early singleton batches. Let $v_{\rm ref}$ be the median of
the positive guarded all-open forecasts after equal weighting of populated
progression/batch-size strata, replicas, and the two ridge levels. Use novel
counts 1--33, 34--66, and 67--100 for the three progression strata. If no
positive finite scale exists, repair or explicitly flag the forecaster rather
than inventing a bound. Freeze this scale before governed trajectory comparisons.
Start with absolute ceilings

$$
v\in\{.1,.3,1,3\}\,v_{\rm ref}.
$$

Show actual numeric bounds and their predicted occupancy: all-open, partial,
STM-frozen, and infeasible. If no point exercises moderate STM restrictions,
permit one additional ceiling derived from the saved candidate forecasts to
target a median selected dimension between 8 and 64. This is a bounded
development refinement, not permission to search until prediction improves.
Do not rescale the ceiling to each arrival's own all-open variance.

Screen candidate ceilings on identical replica-0 prefixes at **both** ridge
levels. Complete at most two competitive ceiling finalists, with both ridge
levels, on both development replicas. If timing requires only one finalist,
declare that reduction from resource evidence. Reassess activation on the
actual governed paths; a snapshot forecast does not establish their occupancy.

**Selection rule.** Require, provisionally, absolute average and endpoint old
RMS gaps within .10 pixel of the corresponding ungoverned parent, and absolute
old deterioration below .50 pixel. For ridge selection the parent is F; for
governor selection each ridge level has its own ungoverned parent. Among
matching candidates minimize mean novel budget risk, averaging the two ridge
levels equally for the common ceiling. Within development standard-error
resolution prefer lower compute, then simpler validated implementation.
Do not select on significance or on an attractive inverse-curve percentage.

If no candidate matches retention, minimize the largest tolerance violation,
then novel risk, and continue with an explicit unmatched warning. Stronger
retention also changes the comparison; show signed gaps. If all-open or nearly
frozen behavior is predictively best, preserve that outcome rather than force
a visually impressive active-dimension plot. A common ceiling is deliberate:
the fresh interaction tests these frozen policies, not separately optimized
governors for each ridge level.

If selection overhead exceeds roughly 25% of parent online time, allow one
development timing check of refreshing the basis every four fits. Recompute
current coupled forecasts and allow prefix contraction between refreshes;
admit new directions only at refresh. Include all costs and basis age, and
freeze the chosen cadence before fresh assessment. Do not omit intermediate
checks while claiming a per-fit ceiling. Full refresh remains the default.

Seal a selection manifest containing all tried settings, costs, warnings,
$c_{\rm alt}$, $v$, $\gamma$, numerical version, and cadence. Calibration is
development-only; no held-out fresh outcomes influence this decision.

### Fix 1C: Fresh Paired Assessment

Target **four fresh paired replicas of all five conditions**, twenty paths.
Share initialization, initial Fisher, incoming grids, replay/probe streams,
held-out panels, and unrelated optimizer settings within each replica. Store
every condition's complete trajectory independently. Run complete paired
blocks with a fixed rotating condition order, so an interruption leaves useful
comparisons instead of many unmatched paths.

Freeze the affordable number of blocks using measured timing **before opening
fresh outcomes**. Prefer fewer complete five-condition blocks to dropping the
ridge contrasts. Three blocks are a useful fallback; two or fewer require a
strong precision warning. Do not promise significance, extend allocation after
a favorable p-value, or tune a second ceiling on fresh data. Initialization,
drift duration, and the 100-grid endpoint are not timing-reduction knobs.

Retain per-arrival metrics for selected STM dimension, factor motion, spectral
trace/gaps, forecast and ceiling, infeasible/all-open/frozen fractions, real
objective components, optimizer residual/closure counts, archive health, and
operation timings. Inactive dimensions need not remain inactive over time;
turnover is diagnostic, not a failure criterion. No raw full covariance or
per-arrival dense eigenbasis dump is required for reporting.

### Efficiency, Retention And Uncertainty

**Primary applied question:** how many new grids does the method need to reach
the competitor's held-out loss? Keep the original $R_m(n)$ and $\mathcal A_m$
definitions: fixed disjoint novel-panel squared pixel error per landmark and
its average over data budgets. A post-batch checkpoint is the accepted model
after fitting the incoming batch containing novel grid $n$; the evaluation
images are not that training batch. Neither predictive loss includes penalties.

For reference $b$, fix $\tau=\bar R_b(100)$ and obtain $n_m(\tau)$ from the
unsmoothed mean novel-risk curve using the inherited last downward crossing
sustained through the observed endpoint. Use only in-range interpolation.
Report the original quantities, without changing their denominators:

$$
f=1-\frac{n_m(\tau)}{100},\qquad
q=\frac{T_m(n_m(\tau))}{T_b(100)},\qquad S=\frac{f}{q}.
$$

**Plain-language summary:** reach the reference's final prediction quality
using fewer new examples; $f$ is the fraction saved, and $S$ discounts that
saving by relative compute. Show the examples required, $f$, $q$, and $S$
together. Novel grids are the headline sample unit; each contains nine digit
pairs. Also show total arrivals. Replay visits, labels' coordinate count,
synthetic targets, and optimization iterations do not increase sample size.

The fixed 100-grid reference budget is not necessarily its minimum required
budget. Show its own crossing $n_b(\tau)$ alongside $n_m(\tau)$ and the
descriptive difference $n_b(\tau)-n_m(\tau)$. This prevents identical or nearly
identical curves from appearing to demonstrate incremental sample savings.
Do not call the inverse of a mean curve the mean of individual hitting times.

Predeclare G/F and G-ridge/F-ridge as the governor sample comparisons. Also
show F, F-ridge, G, and G-ridge against the common R reference in a separate
compact table. Keep ridge-only risk comparisons visible even when their
sample-equivalence inverses are unsupported. Do not choose the most flattering
reference or replace a failed crossing with extrapolation.

Bootstrap whole paired replicas, recomputing the reference endpoint target
and both curves on each of 2,000 draws. Report nominal 95% intervals when
supported, the unsupported-draw count/fraction, and multiple-crossing warnings.
Do not drop unsuccessful inverse draws and present a conditional interval as
an ordinary one; retain the original interval-withholding rule. Already-met
initial targets are not zero-sample wins. Keep the inherited 5% reference
improvement diagnostic and mark small or unsupported targets explicitly.

For stable inference alongside inverse curves, report paired parent-minus-
treatment $\mathcal A$ gains, their nominal 95% Student intervals, bootstrap
sensitivity, and favorable-replica counts. Loss-curve comparisons remain
useful when sample equivalence fails. The small multi-contrast study is
exploratory, not familywise-confirmatory. Repeated checkpoints are not replicas.

Show old-panel average and endpoint RMS gaps with intervals, plus retention
at matched-quality sample budgets. Nonsignificance does not establish retention
equivalence; matching is a development heuristic, not a guaranteed fresh
property. Keep $T$'s full online-cost definition, including selection and
archive maintenance, and report equal-budget compute separately. Initialization,
evaluation, and audits remain excluded from $q$ but charged to the experiment.

### Fix 1D: Concise Live Report And Close-Out

Append the new section to `plan20_results.ipynb` **after** the original study's
conclusion. Do not rewrite the original result as if it used the repaired
selector. Update the notebook's top progress panel with the active fix,
completed/planned paired blocks, charged hours, forecast, warnings, and
generation timestamp. Refresh atomically after complete units and at least
every 15 active minutes using committed artifacts.

The new section should contain, in this order:

1. The motivation above in a short paragraph and the five-condition table,
   explaining that only the governor's scope is STM-only, not model training.
2. A compact development figure: novel risk versus retention, marked ridge/
   ceiling choices, plus occupancy and measured timing. Show failed candidates
   without long per-step tables.
3. Fresh mean novel/old risk curves and a small paired-effect table. Use line
   styles as well as colors; display the number of complete pairs.
4. One health figure with selected STM dimension, joint variance versus bound,
   and STM/LTM motion. State whether the governor actually restricted STM and
   whether most bounds were feasible. Link detailed spectra and diagnostics.
5. A sample-equivalence figure with the actual curves, reference target and
   crossings; compact samples/$f$/$q$/$S$ tables with intervals or explicit
   unsupported status. Keep the matched-parent and historical-reference
   comparisons visually separate.
6. A short conclusion answering whether governance helped beyond ridge,
   whether any gain was retention-matched, and what the sample/compute evidence
   supports. Include unfavorable or inconclusive findings plainly.

No JSON-in-table cells, exhaustive parameter arrays, or machine-log narration.
The notebook only loads artifacts and performs lightweight analysis. Incomplete
live results are labeled partial; missing observations are not zeros.

### Compute Allocation, Autonomy And Recovery

These are provisional compute estimates informed by the original 7.304-hour
study, not a measured forecast for spectral governance. Replace them with the
Fix 1A timing results before committing the fresh allocation.

| Sub-phase | Expected active compute | Planning allocation |
|---|---:|---:|
| 1A: Implementation acceptance, timing, bounded response audits | .5--1.5 h | 1 h |
| 1B: Ridge and common-ceiling development | 2--3 h | 3 h |
| 1C: Fresh five-condition paired blocks | 3.5--5 h | 5 h |
| 1D: Final verification and concise report | .25--.5 h | .5 h |
| Recovery/closing reserve | Up to .5 h | .5 h |
| **Total** | **Approximately 6.25--10.5 h before timing adjustments** | **Hard cap 10 h** |

The upper forecast exceeds the ceiling slightly; it is not an extension.
Sol must size the allocation to fit ten hours. Transfer unused phase time,
but protect the closing reserve and avoid spending the fresh-assessment budget
on an ever-expanding calibration grid. Reduce optional audit repetitions and
second-finalist refinement first, then fresh block count before outcomes.
Report human elapsed time and charged active compute separately, including
CPU-only work and replay after a restart.

Use a new root such as
`cache/mnist_experiment/plan20/fix1_stm_spectral_v1/`, with separate shared,
development, fresh, audit, and report units. All Fix 1 repair versions share
the new ten-hour ledger; original study directories remain read-only. Verified
asset reuse needs hashes and lineage, not destructive copying or relabeling
old outcomes as fresh. A new clone must still be able to generate its own
initialization rather than require an old private cache.

Require `--resume`, status, graceful-stop, and report commands before expensive
execution. Checkpoint every accepted arrival transaction and preserve the
last valid state, parameters, EWC/anchor, replay/retirement ledger, selected
basis and refresh age, all named RNG states, sealed calibration, and active
compute ledger. Interrupted fits replay from the last commit; eviction occurs
exactly once. Write completion markers only after flushed validated artifacts.
Save sparse model/audit checkpoints, not every synthetic branch. Test that
resumption cannot overwrite a completed unit or reset the budget.

After execution is authorized, Sol may fix numerical defects, improve caching,
use the specified factored solver, perform the bounded development refinement,
and choose the affordable paired allocation. Record material changes with a
new scientific version and a brief notebook note. Unmatched retention,
unhelpful ridge, all-open governance, finite forecast mismatch, and weak
efficacy are warnings followed by best-bet continuation, not review gates.
Wrong gradients, leakage, corruption, or duplicated data admissions require
repair or isolation of the invalid branch. Preserve valid controls and publish
partial evidence if necessary. No unapproved budget extension, task change,
or silent scientific change after fresh outcomes. An explicit user pause
always takes precedence.

### Fix 1 Execution Record

Execution began on 2026-12-18 in the new `variance_governor_stm` package.
The original scientific modules and sealed runs remain unchanged. CPU and
CUDA smoke campaigns completed the development/assessment/report pipeline;
the final CUDA smoke also exercised immutable calibration-prefix continuation.
Saved-state CUDA checks showed exact incumbent/parent and all-open/parent
accepted-parameter and objective parity. Joint response tests agree with dense
restricted linear-Gaussian calculations, including nonzero LTM-only variance.

Pretraining, accepted-arrival, mid-solve, and pre-eviction interruption checks
reproduced the uninterrupted CPU predictive path. One initial recovery check
correctly refused a resume because source authoring changed its fingerprint
between invocations; it passed when repeated against stable sources. Early
smoke bookkeeping and artifact-selection errors were repaired before production.
All acceptance, repair, and reporting time is charged to the Fix 1 family.

The new live notebook section preserves all 25 original cells and appends Fix 1
after the previous conclusion, with a current progress panel at the top.
Production settings and fresh allocation will be sealed after development;
smoke outcomes are implementation checks, not efficacy evidence.

Before any governed development or fresh assessment, the first full parent
path exposed a calibration subtlety: closing STM often changed total joint
forecast variance only slightly. A median selected dimension could therefore
conceal a mixture of all-open and STM-frozen decisions. Version 2 records the
actual partial/moderate/open/frozen/infeasible fractions. Its one allowed extra
development ceiling is chosen from saved forecast boundaries to maximize
genuinely moderate restrictions, then evaluated through the same bounded
development screen. This does not promise that frequent partial fits exist.

The learner and response calculation are unchanged. The cleanly paused v1
parent work is preserved and imported into
`cache/mnist_experiment/plan20/fix1_stm_spectral_v2` with verified learner hashes,
task/seeds, dataset identity, checkpoint checksums, and rebound artifact seals.
An accepted incomplete parent checkpoint can continue in v2; initialization
and completed parent fitting are not repeated. All versions share the same
Fix 1 ten-hour allowance. This is a calibration repair, not a new efficacy arm.

Version 3 completes that transition after correcting an importer metadata
collision for incomplete units. Incomplete requests retain their exact original
metadata; import lineage is recorded at the root. Production continues under
`fix1_stm_spectral_v3`, retaining the accepted v1 parent state. Version 2's
failed import remains archived. No governed or fresh efficacy results preceded
this calibration correction.

The authorized exact-Gaussian covariance option was then selected before any
governed production outcomes. A 1.7-second read-only probe at novel counts 1,
30, and 100 found MC32 relative standard deviations of 3.0%, 4.4%, and 3.2%.
The corresponding full-STM versus frozen-STM changes in exact total variance
were only .734%, .222%, and .0083%. Monte Carlo error was larger than the
STM-selection effect being measured. Exact contraction added about .024--.079
seconds at those states, an affordable correction within the allowance.

For the same restricted response operator $Q_k$, write the incoming-gradient
covariance as $B^TB$, where $B=w_nJ_{\rm new}/(2m)$ stacks output-Jacobian rows.
Then $V_k=\sum_j (Q_k B_j^T)^T M(Q_k B_j^T)$ is an exact finite sum for the
working Gaussian surrogate. These rows are covariance factors, not additional
observations; there is no sample-variance divisor. The existing Monte Carlo
routine remains an independent check and mean-response diagnostic.

Version 4 uses this contraction for governed fits and conditional audits.
It imports unchanged ungoverned parent learning, then regenerates exact
calibration measurements from saved parent states. Sparse/missing progression
and batch-size strata remain explicit; no unavailable checkpoints are invented.
The same fixed-ceiling survey, single extra point, retention checks, and fresh
allocation rules apply. Exact-versus-dense covariance and seed-independence
tests pass. This removes avoidable forecast noise; it does not establish that
STM restriction can materially reduce the total variance when LTM stays free.

#### Fix 1 Close-Out

Completed on 2026-12-18 in `fix1_stm_spectral_v4`, within the new ten-hour
allowance (approximately **6.0 charged hours**, including repairs, acceptance
and reporting). The GPU worker exited normally. Preserve all earlier roots.
Six ridge-parent paths, ten 30-grid ceiling screens and four full governed
development paths preceded **four fresh five-condition replica blocks**.
The full governed paths extend saved prefixes; they are not extra independent
replicas. Selection and the twenty-path fresh allocation were sealed before
fresh outcomes. The selected settings were $c_{\rm alt}=10$, absolute ceiling
$v=.0062888703306721834$, safety multiplier 2, per-fit basis refresh and exact
Gaussian covariance contraction. Development retention met the working rule.

All **159 focused unit tests** pass. The CPU interruption patterns, exact
governed recovery, tiny CPU/CUDA pipelines and all-open CUDA parity checks
passed. Final independent checksum validation passed **70 completed units**,
including the campaign's own audit record. Learning source hashes remained
unchanged throughout production. The report preserves all 25 original notebook
cells and appends the new findings. The final root is about 1.7 GiB; the entire
Plan 20 artifact family is about 9.9 GiB, below the storage limits.

Fresh gains below are parent minus policy in mean novel budget risk, squared
pixels per landmark. Intervals are nominal paired Student 95%, with four
replicas, not familywise-confirmatory evidence.

| Parent -> policy | Mean gain [95% CI] | Favorable replicas |
| --- | --- | --- |
| F -> G | .007288 [.000995, .013581] | 4/4 |
| F-ridge -> G-ridge | .006950 [.000734, .013166] | 4/4 |
| F -> F-ridge | .000677 [-.000303, .001658] | 3/4 |
| F-ridge -> G | .006611 [.000341, .012881] | 4/4 |

Thus both governor policies have a small consistent predictive advantage,
including over the selected ridge-only competitor. The G/F risk reduction is
about .35% of F's mean risk. Mean old-panel average/endpoint RMS gaps are
.00027/.00047 pixel for G/F and .00051/.00045 pixel for G-ridge/F-ridge, well
inside the working tolerance; this is not a formal equivalence claim. The
governor-by-ridge interaction interval includes zero.

The sample-equivalence point estimates are **92.98 versus 100 grids** for G/F
and **95.03 versus 100** for G-ridge/F-ridge. Ordinary inverse intervals are
withheld under the predeclared rule: respectively 5 and 7 of 2,000 whole-pair
bootstrap draws failed to reach their reference endpoint targets. These are
promising point matches, not established incremental sample savings. The
equal-budget online cost ratios are **1.132** and **1.134**, including selection
and forecasting.

The common Replay/EWC reference still shows the stronger inherited FD result:
F matches its endpoint at **53.16 grids** [42.46, 67.15], while G matches at
**50.66** [38.85, 63.03]. Their fixed-budget saving fractions are 46.84% and
49.34%; matched-quality $q$ is .692 and .748, giving $S=.677$ and $.660$.
These inverses have no unsupported bootstrap draws. The slightly lower G point
$S$ does not establish a difference in efficiency, but there is no demonstrated
incremental compute-discounted saving advantage from governance.
R also uses a different ridge, so these are complete-policy comparisons,
not isolated estimates of the FD term's causal effect.

**Mechanism qualification:** G freezes STM on 99.29% of fits, G-ridge on
98.90%, and each selects a genuinely partial STM space on only .075%.
The total joint-noise ceiling is infeasible on 99.93% of fits in both policies;
the logged fallback is not compliance. LTM remains trainable and dominates
the remaining response. This is evidence for the selected, nearly STM-frozen
procedure, not for successful graduated variance-budget control. A static STM
freeze control was not run, so its benefits cannot be separated from the
adaptive calculation. Keep this limitation beside the positive risk result.

The notebook contains the fresh curves, paired intervals, occupancy/cost
diagnostics, sample-equivalence plots and conclusion. No further compute is
running or automatically allocated; no resume is needed for this completed fix.

## Fix 2: Relative Spectral Governance

**Motivation.** Fix 1's G beat the unrestricted STM FD incumbent F in all four
fresh replicas. The mean gain in novel budget risk was small (.00729 squared
pixels per landmark, about .35%), and the inferred seven-grid saving did not
support an ordinary inverse interval. More importantly, G froze STM on about
99% of fits. A policy that almost always freezes STM cannot tell us whether
opening a few well-informed directions as data arrive is useful. Perhaps a
permanent freeze works just as well. Perhaps the right number is simply eight.

**Question.** Can we keep a small STM subspace available through most of a
continually changing stream and reach a competitor's held-out prediction
quality with fewer new grids, at comparable old-data retention and acceptable
compute cost? Separate the value of allowing STM to move, choosing leading
directions, and adapting their count. The goal is learning, not occupancy.

**Status:** execution authorized 2026-12-20. Astra supplied the design. Sol
implements, validates, calibrates, runs and closes the fix
autonomously in `tmux`. New allowance: **10 cumulative active wall-clock compute
hours**, independent of the original study and Fix 1. Preserve both.

### Why Change The Budget?

Fix 1 governed the joint predictive variance of LTM and STM but could restrict
only STM. Across G's 1,376 fresh fits, median guarded variance with STM frozen
was .03551, versus .03686 fully open. The median *within-fit* increase was
1.93%. Meanwhile the frozen-STM forecast's 10th and 90th percentiles were
.01287 and .17760. The background moves much more than the part we control.
The selected ceiling was .00629.

Even in hindsight, no single absolute ceiling could select a **feasible**
partial space on more than 43 of those fits. For each saved state, the eligible
interval runs from the smallest guarded forecast over partial candidates
(inclusive) to the full forecast (exclusive), if nonempty. The maximum
overlap of these intervals gives that count. A better estimate of a single
constant during burn-in cannot remove this problem on the recorded states.

Replaying alternative decisions against those **same saved G states** gives:

| Rule | Frozen | Partial | All open | 2--16 directions |
|---|---:|---:|---:|---:|
| Fix 1 absolute, including fallbacks | 99.27% | .07% | .65% | 0% |
| Relative $\rho=.10$ | 6.69% | 92.66% | .65% | 91.57% |
| Relative $\rho=.20$ | 3.56% | 95.78% | .65% | 95.49% |
| Relative $\rho=.30$ | 2.25% | 97.09% | .65% | 97.02% |

These are pooled decisions, not the equal-replica averages in the Fix 1
close-out. At .20 the rule chose exactly eight directions on 1,254 fits.
Changing a fit changes later states: this is a design diagnostic, **not** a
simulated learning trajectory or new efficacy evidence. Fix 1's fresh data
have informed this design and cannot serve as fresh Fix 2 evidence.

### Relative Rule

Keep Fix 1's pre-fit, input-only STM Fisher basis and joint restricted response.
For each candidate $k\in\{0,1,2,4,8,16,32,64,108\}$, let
$V_t(k)=\operatorname{tr}\{M_t\operatorname{Cov}(d_{t,k})\}$ be the **unguarded**
conditional predictive variance from the v4 exact Gaussian contraction. Keep
LTM/STM coupling, replay, archive, ridge and the same metric. This is exact
for the working quadratic response, not for the nonlinear optimizer. Do not
replace it with an STM block trace or a new Fisher estimand.

Use the LTM-only response as a moving reference. Permit a fraction $\rho$
of the increase in joint variance between freezing and fully opening STM:

$$
\begin{aligned}
\Delta V_t &= \max\{0,V_t(108)-V_t(0)\}, \\
v_{\max,t} &= V_t(0)+\rho\,\Delta V_t, \qquad 0\leq\rho\leq 1,\\
k_t &= \max\{k: V_t(k)\leq v_{\max,t}\}.
\end{aligned}
$$

This controls a **change in total forecast variance**, not the variance of
$d_{t,k}-d_{t,0}$, a separately identifiable STM contribution, or an absolute
safety guarantee. A common positive guard $\gamma$ multiplying both sides
cancels. Do not apply it to just one side or tune it. Report raw variances
and the raw ceiling in the same units. A noisy LTM-only fit can still be noisy.

- Test every candidate; do not assume monotonicity. $V_t(0)$ is a reference,
  not necessarily the minimum. Zero is always feasible under valid arithmetic.
  At $\rho=0$ allow variance-neutral or reducing motion; this is **not** the
  Frozen control. At $\rho=1$ the full parent must be selected.
- If $V_t(108)\leq V_t(0)$, full STM qualifies even at zero allowance. Record
  these events separately. Do not divide by a vanishing spread or force a
  minimum dimension. Use float64, exact endpoint handling and a documented
  roundoff tolerance tested on near-flat cases. Report sensitivity to ties at
  the boundary. Nonfinite forecasts, material negative variance or an empty
  feasible set are defects, not reasons to silently freeze STM.
- Recompute before **each** fit from the pre-fit state and available inputs,
  without using current target values for selection. Freeze the chart inside
  the fit. Recompute true objective gradients and retain the full nonlinear
  FD penalty, including the original probes and normalization at every $k$.
  No mandatory all-open online burn-in; nominal initialization is unchanged.

### Deterministic Ties And Effective Dimension

**Use the same deterministic tie-breaking for K8 and Relative G.** Reuse
Fix 1's symmetrized float64 eigenvalue clustering, canonical projected-coordinate
basis, pivot order and sign convention. Pin the parameter and output ordering.
No random rotation, cycling through tied modes, or new tie-breaking RNG.
Refresh over all 108 coordinates each fit; deterministic does not mean a
permanently fixed basis.

This choice is substantive. For the rank-one head $BAh$ with $B=0$, the
input-cohort Fisher block is

$$
F_{BB}^{\rm new}=\frac{1}{4m}\sum_{i=1}^m (Ah_i)^2 I_{54}.
$$

At that point $A$ is locally invisible and the 54 output directions tie.
In all 1,376 saved G spectra, the eighth and ninth eigenvalues tied within the
recorded tolerance. Reusing directions can concentrate learning in fewer
dimensions across time. It can also favor particular outputs by their order;
the Fisher alone does not rank tied directions. Test the intended concentration
without claiming deterministic ties beat random ones.

For each trajectory accumulate $P_t=U_{k_t}U_{k_t}^T$ and $C=\sum_t P_t$
in the common STM parameter order, with $P_t=0$ when frozen. Record

$$
d_{\rm eff}=\frac{(\operatorname{tr} C)^2}{\operatorname{tr}(C^2)}.
$$

Report zero by convention if no mode ever opens. Repeatedly using the same
eight directions gives eight; spreading exposure evenly across all directions
gives 108. This measures concentration of **opportunity to move**, not eight
permanent parameters or realized learning. Show it beside selected $k$, actual
STM motion and a compact output-coverage diagnostic (e.g. the 54 $B$ entries
of $\operatorname{diag} C$ grouped by grid cell). Record tie-at-cutoff rate,
factor motion and first nonzero $B$ update. Keep the small accumulator in
checkpoints; avoid a dense basis history.

### Conditions And Pairing

Retain the Fix 1 blurred nine-digit registration stream through **100 novel
grids**, all nominal arrivals, identical initialization and initial Fisher
procedure, 3,268 free LTM coordinates, 108 head-rank-one STM coordinates,
rank-64-plus-diagonal EWC, FIFO 32, two replay grids per fit, fixed $\pi=.025$,
eviction-only archive admission and the same optimizer. All FD conditions use
strength 3.34056320604949 and $c_L=c_S=1$. No stronger-ridge survey, new task,
adaptive pi or LFU. Only the STM displacement chart changes among FD policies.

| ID | Condition | STM choice on each online fit |
|---|---|---|
| R | Replay/EWC reference | All open, no FD, $c_L=c_S=\sqrt{10}$ |
| F | Unrestricted STM FD incumbent | All 108, unchanged parent solver |
| Frozen | FD with permanently frozen STM | $k=0$ from the common initialized state; fit all LTM |
| K8 | Fixed-count spectral FD | Leading eight directions, recomputed each fit |
| Relative G | Relative spectral governor | Largest feasible prefix at the development-selected $\rho$ |
| Absolute G | Historical Fix 1 G | Archived absolute rule, historical context only |

The first five rows form each **new** paired block. Frozen retains both
initialized STM factors and FD's dependence on the model; do not remove the
branch, zero its parameters or drop the penalty. K8 pays for basis selection
but not a variance forecast. Neither Frozen nor F should pay for an unused
selector. Charge Relative G for its complete online decision. Separate
diagnostic-only timings. R comparisons concern the complete policy, not FD alone.

Use new named development and fresh seed families, disjoint from each other
and earlier studies. Within a replica share initialization, archive, stream,
replay/probe randomness, holdouts and unrelated settings. Keep Absolute G
beside its original paired F and R results, with source identities and the
historical label. Do not subtract unmatched paths, pool prior outcomes, or
silently add a sixth fresh arm. A new checkout must run without prior caches.

**Primary contrast:** Relative G versus F. **Mechanism checks:** Relative G
versus Frozen and K8, and K8 versus Frozen and F. Also compare Frozen with F.
If K8 matches Relative G, there is no demonstrated need to compute adaptive
counts; if Frozen is competitive, there is no demonstrated need for online
STM movement here. Neither inference establishes equivalence. When the
selected rule usually chooses a count other than eight, the K8 contrast also
changes typical capacity. It is not a pure test of timing or of the ordering
of eigenvectors. Report all four FD policies against common R separately.

### Fix 2A: Implementation And Acceptance

Build a versioned entry point reusing the verified Fix 1 helpers without
changing archived scientific source identities. Before expensive runs:

1. Check restricted response and exact variance against tiny dense examples,
   including nonmonotone and flat curves, decreasing full variance, $\rho=0,1$,
   guard cancellation, tiny positive spreads and invalid inputs. Changing
   current labels alone must not change the basis, forecasts used or decision.
2. Verify reproducible projectors under changes of eigenvector signs and
   equivalent rotations of tied input eigenbases. Test the rank-one cold
   start, stable tie order, reconsideration of excluded modes, and $d_{\rm eff}$
   on fixed, rotating and empty subspaces. No fresh randomness for ties.
3. Demonstrate all-open parity with F, unchanged STM under Frozen, LTM
   learning at $k=0$, K8 displacement in its chart, and parity of K8 and
   Relative G when both choose eight at the same starting state. Check FD,
   archive, retirement and full objective gradients in these cases.
4. Run tiny CPU/CUDA smoke paths and interruption tests, including mid-fit
   and before eviction. Verify paired streams, immutable completion, exact
   resume of counters/accumulators, and reporting of unsupported inverses.
   Time real development fits and publish the revised budget early.

At three preselected early/middle/late **development** states compare the
quadratic forecast to complete nonlinear solves for $k=0,8,108$ and the
selected count if distinct. Reuse the same 16 independent Gaussian target
draws across candidates at a state. Compare centered total variance **and
paired differences** versus $k=0$; small differences can be unresolved even
when total variance agrees. Show uncertainty or dispersion, not ratios with
near-zero denominators. This is a fidelity check, not extra training data or
a new multiplier search. Flag noisy audits and continue valid best bets.

### Fix 2B: Development Calibration

Survey $\rho\in\{.05,.10,.20,.30,.50\}$ on the same two development replicas
as the new development F, Frozen and K8 controls. Aim for complete 100-grid
paths. First finish F and screen all five values through 30 novel grids on
replica 0. Save continuable prefixes. If measured time cannot cover the full
survey while protecting the fresh allocation, retain two finalists by the
rule below on horizon-matched prefixes, then complete both on both replicas.
Use the timing decision before opening fresh outcomes. Do not count prefixes
twice or compare prefix risk to a parent's full-horizon risk.

Compare retention to F using Fix 1's .10-pixel average and endpoint old RMS
gap tolerances and .50-pixel old deterioration safeguard. Prefer matching
candidates; otherwise minimize the largest violation and flag the mismatch.
Within that set minimize mean novel budget risk. Among candidates within one
paired development standard error of the best, prefer more fits with 2--16
active directions, then lower inclusive online cost, then smaller $\rho$.
On one-replica screens use the point estimate, not a checkpoint-based standard
error. Give each trajectory equal weight. Show the full survey, including
unfavorable choices. Frequent partial use is a design aim, not proof of success
or a per-fit floor. Do not optimize on apparent sample savings or significance.

Seal the setting, tie policy, costs, diagnostics, qualifications, seed manifest
and affordable fresh block count before fresh outcomes. If all candidates act
like fixed-count policies or suppress STM, document it and continue.

### Fix 2C: Fresh Assessment And Efficiency

Target **four fresh replicas of five conditions** (20 paths), in rotating
order within complete paired blocks. Reduce block count for measured cost
only, before seeing fresh performance. Preserve all five treatments and the
100-grid horizon. No efficacy stopping, fresh retuning or significance-driven
extension. Use new paired trajectories for all Fix 2 inference.

Keep Fix 1's held-out risk $R_m(n)$ and budget average $\mathcal A_m(100)$.
Report reference-minus-policy gains, nominal paired Student 95% intervals,
bootstrap sensitivity and favorable counts. Show signed policy-minus-reference
old RMS gaps at average, endpoint and matched quality, plus retirement and
solver health. With fewer than three pairs withhold ordinary paired intervals
and flag weak precision. This is an exploratory multi-contrast experiment.

**How many new grids buy the same quality?** For Relative G against F, Frozen
and K8, and each FD policy against R, match the reference's mean held-out
novel loss at 100 grids. Use the unsmoothed last downward crossing sustained
to the observed endpoint, in-range interpolation only. Include the reference's
own crossing, incremental difference, total arrivals and the inherited

$$
f=1-n_m/100,\qquad q=T_m(n_m)/T_b(100),\qquad S=f/q.
$$

Show grids required, fraction saved, matched-quality compute and $S$ together;
also report equal-budget online time. Do not count replay, probes, coordinates
or optimizer iterations as samples. Repeat target estimation and inversion
on 2,000 whole-paired-replica bootstrap draws. Preserve the 5% meaningful-target
check, multiple crossings, initially met targets and unsupported draws. Do not
extrapolate; withhold ordinary inverse intervals if any draw is unsupported.
Keep the working retention checks and distinguish point matches from qualified
savings. A better risk interval need not imply a supported sample saving.

### Fix 2D: Live Report And Close-Out

Append after Fix 1 in `plan20_results.ipynb`, preserving historical sections.
Refresh the top progress panel atomically after each completed unit and at
least every 15 active minutes: phase, counts, charged hours, remaining forecast,
warnings, timestamp and run location. Use committed artifacts only; mark
partial results. No notebook training, large matrix work or artifact repair.

Keep the main story short: motivation and controls; development risk,
retention and occupancy versus $\rho$; fresh novel/old curves and paired gains;
one health figure showing selected counts, effective dimension and actual
motion; sample-equivalence curves and compact tables; then a conclusion.
Show the distribution of individual counts (especially 0, 8 and 108) rather
than only average $k$. Include the fraction of 2--16 fits, the spread
$V_t(108)-V_t(0)$, nonpositive-spread frequency and forecast cost. Put
detailed audits and output exposure in a collapsible diagnostic. End with
whether letting STM move helped, whether adapting its count earned its cost,
and how many grids were saved at comparable retention, if supported.

### Compute And Remote Recovery

Fix 1 took about six hours. Its fresh paths cost roughly 7--10 minutes each;
the new survey changes how those costs are distributed. Replace this initial
forecast with measured timings in 2A.

| Sub-phase | Expected active compute |
|---|---:|
| 2A: Tests, pilot and bounded audits | .5--1 h |
| 2B: Paired development and five-value survey | 2--3.5 h |
| 2C: Four fresh five-condition blocks | 3--4.5 h |
| 2D: Inference, verification and report | .25--.5 h |
| **Expected total before recovery** | **5.75--9.5 h** |

Protect .5 h for recovery and close-out inside the **10-hour hard cap**.
Charge all Fix 2 versions, CPU/GPU tests, audits, failed attempts, repeated
work and reports to one ledger; report authoring time and user pauses
separately. Preserve Plan 20's storage and free-space limits. Trim optional
audit repetitions and refinement first, then affordable fresh blocks. Never
silently extend the cap. Publish useful partial evidence if necessary.

**Remote execution is required.** After explicit authorization, run the
campaign on the compute node in a detached `tmux` session named
`plan20-fix2`, from the checkout root with the project's virtual environment.
Keep a persistent log alongside a new root such as
`cache/mnist_experiment/plan20/fix2_relative_spectral_v1/`. Check for an existing
session and writer before launch. Verify CUDA, an advancing heartbeat and
accepted checkpoints before declaring it safe to disconnect. The process
must advance through calibration, fresh assessment and reporting without an
attached editor or further approval gates. Record the tested launch, attach,
status, graceful-stop, resume and report-only commands in `PLAN20_HANDOFF.md`.

`tmux` survives an SSH disconnect, not a reboot. Require `--resume` with a
single writer, atomic per-arrival commits, initialization checkpoints,
sealed decisions, all RNG and replay/retirement state, projector accumulator,
budget and previous valid checkpoint. Replay interrupted fits from the last
commit; never double-admit retired data, overwrite completed units or reset
charged time. Verify configuration, source identity, pairing and checksums.
After a reboot, resume in a new detached session only after checking ownership.
On explicit pause, halt cleanly and leave recovery notes. Weak results or
calibration warnings go in the live report; repair or isolate mathematical
errors, leakage and corruption under a new version before proceeding.

### Fix 2 Execution Record

The implementation lives in `variance_governor_relative/`. The relative
forecast contracts the same joint Gaussian covariance without the extra Monte
Carlo pass. K8 uses the same deterministic input basis without computing a
variance forecast. The real model, FD objective and archive are unchanged.
The 108-by-108 exposure accumulator is stored with the accepted arrival, not
with an uncommitted fit. Absolute G remains historical only.

The focused CPU suite passed 44 tests, with four additional resume checks
(pretraining, mid-solve, accepted fit, and pre-eviction). The resumed paths
matched weights, held-out trajectories, retired IDs, and cumulative STM
exposure. The CUDA smoke completed a prefix continuation, all five paired
conditions, audits, and integrity checks. Those outcomes are not evidence.

Production uses `fix2_relative_spectral_v1` with master seed 2026122022 and
stage-specific named streams. The first detached launch correctly rejected
the restart-only clear-stop flag before a run identity existed; the initial
launch uses no restart flags. Subsequent resumes use the verified instructions
in `PLAN20_HANDOFF.md`. The report retains all 41 prior notebook cells.
