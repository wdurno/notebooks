# Implementation Plan 21: Elfving-Inspired Representations

**Motivation.** Can we teach a neural network to need fewer new observations
by changing what its encoder learns **before** the distribution starts moving?
The practical aim is better continual learning under scarce data and compute,
ultimately for a robot that cannot afford to repeat every decision.

[Plan 20, Fix 2](plan20.md#fix-2-relative-spectral-governance) varied how much
of short-term memory (STM) could move. The governor did select small nonempty
subspaces frequently. Yet across four fresh blocks its mean improvement over
unrestricted STM with finite-difference (FD) preparation was about **-0.00004
squared pixels per landmark**, with a nominal paired 95% interval of
[-0.00291, 0.00282]. Even frozen STM was competitive there. This is not evidence
that all representations are equally useful. Instead of asking which parameters
the available information permits us to move, ask whether the encoder can make
that information more useful to a small-sample estimator.

**Two independent questions.**

1. **Representation invariance:** can we suppress the effect of changing the
   handwriting when the correct motion is unchanged?
2. **Decision precision:** can we learn to estimate a genuine, nonzero change
   in motion accurately without unnecessarily amplifying estimation noise?

Test **both** on MNIST. The second does not depend on success of the first.
**Robotic decision precision is still outstanding.** Estimating differences
in known landmark motions is a controlled precursor, not evidence that a robot
can choose the better action. Comparing action returns under a common
continuation policy will still be necessary before claiming transfer. State
this distinction in the notebook introduction and conclusion, even if both
MNIST results are favorable.

**Status:** execution authorized. See the [execution record](#execution-record)
and the live notebook. Astra specified the study; Sol implements, tests,
calibrates, runs and closes it out autonomously within the limits below.
Keep this draft theory here, not in `mathematical_overview.ipynb`.

| Commitment | Plan |
|---|---|
| Report | `mnist_experiment/plan21_results.ipynb`, live and artifact-only |
| Task | Plan 18 Phase 8 / Plan 20 blurred nine-digit registration |
| Intervention | Initialization only; seven conditions, one common online learner |
| Development | Two paired replicas, three strengths per nonbaseline condition |
| Fresh assessment | Eight paired replicas (56 paths); six (42 paths) if required by measured cost before opening fresh results |
| Compute | Forecast 13.9--18.5 active hours; **20-hour hard ceiling** including tests and recovery |
| Storage | Aim below 50 GB; at most 100 GB new artifacts; reserve at least 10 GB free |
| Remote operation | Detached `tmux`, atomic progress, graceful stop and `--resume` |

## Experiment At A Glance

Start from identical random weights within each replica. During nominal
initialization, add **one** encoder penalty to ordinary supervised learning.
Afterward, remove the penalty and build each model's own initial Fisher.
Send all seven learners through exactly the same changing stream.

| ID | Initialization | What it tests |
|---|---|---|
| A | Ordinary supervised training | Unrestricted STM FD incumbent (Plan 20 Fix 2 **F**, not its R) |
| B | Feature decorrelation | Reducing linear redundancy |
| C | Scale-controlled D-optimal criterion | Encouraging broad feature coverage |
| D | Ordinary paired consistency | Suppressing handwriting differences without inverse-information weighting |
| E | Elfving invariance | Weighting those differences by the information available |
| F | Elfving decision precision | Matching efficient observation weights for nonzero geometric gaps |
| G | Supervised gap prediction | The reconstruction component of F alone |

**Primary comparisons:** E versus A and F versus A measure downstream benefit.
E versus D tests information weighting for invariance. F versus G tests the
additional efficiency term for decision precision. Compare E and F with B and
C secondarily to see whether a generic regularizer suffices. Keep all results
visible; do not select a favorable denominator after the fact.

No combined E + F penalty, online feature regularizer, variance governor,
adaptive $\pi$, LFU, new architecture, second replay policy or robotics run.
These would complicate attribution. The unrestricted online **encoder remains
trainable**; a frozen-encoder probe below is diagnostic only.

## Task And Paired Data

### Continual Learning Problem

Inherit [Plan 20's task](plan20.md#frozen-task-contract) and
[the grid renderer](fisher_memory_grid_registration/data.py). Freeze a small,
fully resolved configuration in this checkout rather than relying on personal
paths, historical cache contents or changing defaults.

| Item | Specification |
|---|---|
| Input | Two-channel $84\times84$ reference/query mosaic; nine $28\times28$ digit cells |
| Geometry | Independent supported affine transforms per cell: rotations within 20 degrees, translations within two pixels, inherited scale, shear and support rejection |
| Target | Three 2D landmark displacements per cell, 54 coordinates in physical pixels |
| Model | Smooth (4,6)-channel CNN; 54 features; unrestricted affine 54-output head, rank-one head STM |
| Parameters | 3,268 long-term memory (LTM) and 108 STM coordinates |
| Nominal initialization | 3,000 grids, 200 validation grids, Adam at .001, 45 epochs, ordinary task batch 32, STM fixed with zero initial contribution |
| Evaluation | Fixed nominal and blurred panels of 128 held-out grids each, distinct from each other and training |
| Horizon | 100 novel training grids plus all intervening nominal arrivals |

For original four-grid group $j\ge1$, let $s(u)=3u^2-2u^3$ and use

$$
p_j=.1\,s(\min\{(j-1)/39,1\}),\qquad
\sigma_j=2.4[.5+.5\,s(\min\{(j-1)/199,1\})].
$$

With probability $p_j$ a grid is novel: blur each query cell at the same
$\sigma_j$. Never blur the reference or change the target. Both mixture and
severity evolve smoothly in distribution, not along a deterministic rotation
path. Preserve inherited segmentation at novel arrivals. Holdout severities
are generated once by the inherited panel sampler, not changed with training.

### Constructing The Two Contrasts

Write $x(T,H)$ for a complete reference/query grid, where $T$ specifies all
nine transformations and $H$ specifies the ordered source digits, including
identity and handwriting. Its target is $y(T)$. "Handwriting" below includes
digit identity; invariance concerns the **answer**, not the claim that visual
identity is useless for estimating a transformation.

Retain all 3,000 original transformation sets and their original task labels.
Use a seeded random matching of distinct initialization rows $i,j$. Generate
the two crossed views with the same renderer:

| | Handwriting $H_i$ | Handwriting $H_j$ |
|---|---|---|
| Geometry $T_i$ | Original $x_{ii}$ | Crossed $x_{ij}$ |
| Geometry $T_j$ | Crossed $x_{ji}$ | Original $x_{jj}$ |

- Compare **within each row** (same $T$, different $H$)
  for D/E: the true gap is zero. Use both horizontal pairs.
- Compare **within each column** (same $H$, different $T$) for F/G: the true gap is
  $y(T_i)-y(T_j)$. Use both vertical pairs with consistent orientation.
- Match the same rows and corners for all conditions. Fix the matching within
  a replica. Do not rearrange landmarks, redraw transformations, choose only
  large gaps or add future blur. Show a rendered example with its true gaps.
- Ordinary NLL, including A's, always uses the same original 3,000 grids in
  the same order. Crossed views are training-side auxiliary data, not extra
  task-loss updates. Make the same bank available to all conditions and use
  both pair types in every condition's diagnostics. D/E and F/G respectively
  see identical auxiliary inputs. Comparisons with A include the benefit
  and cost of paired augmentation; A need not compute unused gradients.

This yields 1,500 matched rectangles and 3,000 additional renderings, not
another 3,000 independent draws of handwriting or motion. Log distinct source
images, transformation sets, renderings, pair visits and optimizer exposures
separately. Do not halve the original diversity or invade other source pools.

For each auxiliary step draw an ordinary **support** of $m=256$ initialization
rows and **queries** from 16 matched rectangles (32 pairs per objective).
Exclude both constituent rows of each query rectangle from its support.
Use distinct support rows, no repeated rectangles within a query batch, and
a seeded balanced schedule across updates. Query means "contrast to estimate"
here, not the held-out test panel. The same rows may recur across steps.
Re-encode support and queried views at current weights. Never use validation,
Fisher reference, stream, development evaluation or fresh test observations
to form training moments, pairs or gradients.

## Mathematical Contract

### One Likelihood, Two Uses Of Information

For the inherited working model $Y\mid x\sim N(f_\theta(x),4I_{54})$,

$$
L(x,y;\theta)=\tfrac18\|f_\theta(x)-y\|^2+27\log(8\pi),\qquad
\nabla_\theta L=-s_\theta,\qquad F_x=\tfrac14 J_x^\top J_x .
$$

The initialization criterion is mean NLL plus an encoder regularizer.
The regularizer is **not** data likelihood. Do not include it in prediction
loss, scores or the initial or subsequent EWC information. The feature moment
below describes a linear head with an intercept, conditional on the encoder;
it is not a second full-network Fisher estimand.

Classical [Elfving geometry and c-optimal design](https://www.sciencedirect.com/science/article/pii/S0167947308003320)
vary the allocation of observations for a fixed contrast and regression map.
Here allocations are paired and fixed; the encoder changes both the map and
the contrast. The following is a proposed representation-learning objective,
not an optimality theorem about training deep networks.

### One Objective For Both Types Of Pair

Let $Z\in\mathbb R^{m\times d}$ stack centered support features and
$Y\in\mathbb R^{m\times p}$ stack centered **known geometric targets**,
$d=p=54$. Center columns over support rows to handle the head intercept.
For two query grids define

$$
c=\phi_\omega(x_1)-\phi_\omega(x_2),\quad
g=y_1-y_2,\quad S_Z=Z^\top Z/m .
$$

Here $g$ denotes a target gap, not a loss gradient. Begin with full column
rank and no damping. The auxiliary least-squares head predicts a difference

$$
\widehat g=Y^\top w,\qquad w=Z(Z^\top Z)^{-1}c.
$$

Thus $w$ tells us how the linear head combines the support observations.
It is the minimum-norm solution of $Z^\top w=c$ and sums to zero. For a fixed
encoder and design, a correctly specified linear mean and independent
homoscedastic errors of variance $\sigma^2$ per coordinate, the conditional
variance of one estimated gap coordinate is

$$
\sigma^2\|w\|^2=\frac{\sigma^2}{m}c^\top S_Z^{-1}c.
$$

The simulator also supplies the correct difference. Define the minimum-norm
weights reproducing it from the noiseless target matrix:

$$
w^\star=\arg\min_{v:Y^\top v=g}\|v\|^2=Y(Y^\top Y)^{-1}g,\qquad
\boxed{\mathcal R=m\,\mathbb E_{\rm pairs}\|w-w^\star\|^2.}
$$

$w^\star$ is a **training oracle**. It need not satisfy the feature constraint
$Z^\top w^\star=c$. It is neither an available deployment estimator nor a
universal lower bound on neural-network risk. Actual MNIST targets are
deterministic given the simulator state. Interpret the noise calculation as
a fixed-design working model, not measured variance over changing encoders,
input draws, replay histories or real robots.

### E: Why Invariance Stays Simple

For matched motion, $g=0$, so $w^\star=0$ and

$$
\mathcal R_E=\mathbb E[c^\top S_Z^{-1}c].
$$

For the population interpretation let $S$ be feature covariance,
$S_W=\mathbb E[\operatorname{Cov}(\phi\mid T)]$ and
$S_B=\operatorname{Cov}(\mathbb E[\phi\mid T])$. Under independent handwriting
draws conditional on the same $T$ and nonsingular $S=S_W+S_B$,

$$
\mathbb E[cc^\top]=2S_W,\qquad
\mathcal R_E^{\rm pop}=2\operatorname{tr}(S^{-1}S_W)
=2d-2\operatorname{tr}(S^{-1}S_B).
$$

In words: discourage variation unrelated to motion in whitened feature
coordinates. Arbitrarily pairing independent grids from the full population
would instead give the constant $2d$. These population identities are checks,
not exact expectations of a finite, without-replacement, damped sample solve.
This is related to [learning invariances under whitening](https://www.rctn.org/cadieu/pdf/WiskottSejnowski-SlowFeature.pdf).

### F Versus G: Preserve The Difference That Matters

Do **not** minimize the E penalty on genuine motion differences. For
independent centered unit-variance $T,H$, scalar feature $T+\alpha H$, target
$T$ and a unit motion gap at fixed handwriting, that raw penalty is
$1/(1+\alpha^2)$. It rewards adding nuisance variation as the fitted gap
shrinks. The proposed population weight-matching penalty instead gives
$\alpha^2/(1+\alpha^2)$.

Write $P_Y=Y(Y^\top Y)^{-1}Y^\top$. Since $w^\star$ lies in the column
space of $Y$, orthogonal projection gives, for each pair,

$$
\underbrace{m\|w-w^\star\|^2}_{F}
=
\underbrace{m(\widehat g-g)^\top(Y^\top Y)^{-1}(\widehat g-g)}_{G}
+\underbrace{m\|(I-P_Y)w\|^2}_{\text{additional term}}.
$$

Average over pairs. G is **target-whitened gap reconstruction by the same
auxiliary head**, not raw pixel MSE or a loss on the network's fitted output
head. F adds weight energy that does not help reconstruct the target.
If $Y^\top w=g$, then $\|w-w^\star\|^2=\|w\|^2-\|w^\star\|^2$ by
orthogonality. Only in that case is the difference directly interpretable
as excess conditional prediction variance after multiplication by $\sigma^2$.
Always show both terms. No tunable relative coefficient is inserted between them.

A useful limiting check: if centered features are an invertible linear remix
of the true targets and the same relation holds on queries, $w=w^\star$.
All such coordinate systems tie. We are trying to change what is represented,
not claim that merely rotating the features creates information.

### Numerical Implementation And Controls

For each support compute $s_Z^2=\operatorname{tr}(S_Z)/d$ and use
$\widetilde Z=Z/s_Z$, $\widetilde c=c/s_Z$,
$\widetilde S=\widetilde Z^\top\widetilde Z/m$. Normalize **only** the
auxiliary calculation. Differentiate through centering, scale, both query
branches, support features and solves. Preserve gradients to the CNN; the
task NLL alone directly fits the actual output head. No stop-gradient or
stale feature cache. Detect vanishing scale before any safety floor.

| Condition | Per-support penalty before multiplying by strength |
|---|---|
| A | Zero; parity with the inherited unregularized initialization |
| B | Mean squared off-diagonal entries of the centered feature correlation matrix; use a recorded variance floor and count floor hits |
| C | $-\log\det(\widetilde S+\epsilon I)/d$ |
| D | Mean $\lVert\widetilde c\rVert^2/d$ on horizontal pairs |
| E | Mean $m\lVert w_\epsilon\rVert^2$ on horizontal pairs |
| F | Mean $m\lVert w_\epsilon-w^\star\rVert^2$ on vertical pairs |
| G | Mean $m\lVert P_Y w_\epsilon-w^\star\rVert^2$ on those same vertical pairs |

Symmetrize and factor the damped moment in float64. Solve all pair
right-hand sides together; for C use twice the sum of log Cholesky
diagonals for the log determinant. For E/F/G use

$$
w_\epsilon=\frac1m\widetilde Z
(\widetilde S+\epsilon I)^{-1}\widetilde c .
$$

This is a stabilized head, **not** the undamped variance identity:
$m\|w_\epsilon\|^2$ is generally not
$\widetilde c^\top(\widetilde S+\epsilon I)^{-1}\widetilde c$.
The F/G decomposition remains exact for the same $w_\epsilon$. Fixed
isotropic damping does not preserve general invertible coordinate changes.

Use a thin QR of full-rank centered $Y=QR$; compute $w^\star=Q R^{-\top}g$
by triangular solve and $P_Y w=Q(Q^\top w)$. Do not form a dense projector
or inverse. The target side can be precomputed for a fixed support. Do not
damp $Y$ and call the result an orthogonal projection. Check target rank and
gap estimability before training. Replace a deficient training support using
a shared, seeded, bounded reserve, recording the cause; if persistent, enlarge
support for all conditions during the pilot. Never redraw unfavorable queries.
For diagnostic singular cases use a rank-revealing SVD and explicitly mark
unsupported gaps. In particular, a pseudoinverse ignoring a missing direction
is not evidence of precision.

Record raw feature scale, effective and numerical ranks, condition numbers,
small feature variances, fraction of $c$ outside the empirical feature span,
solve residuals, damping sensitivity and both F/G terms before averaging.
Define rank with a recorded relative singular-value tolerance and report
sensitivity to a tenfold change. Flag collapse, weak geometric sensitivity
and an apparent reduction in proxy variance accompanied by worse predictions.
A good auxiliary score is not a successful experiment.

## Learning And Pairing Contract

### Initialization Is The Treatment

Use the same task minibatches, initial CNN/head weights, STM factors,
parameter order, transformations, support/query schedule, number of Adam
steps and training seeds within each block. No initial STM fitting or aging.
At each scheduled step add $\lambda_m\mathcal R_m$ to the ordinary mean task
NLL before one backward pass and Adam step. Default to every step; the
resource pilot may lock a common less frequent cadence before calibration.
There are no extra optimizer steps on the crossed views.

The auxiliary solve is a differentiable training calculation, not a
replacement for the real head; see [Bertinetto et al.](https://arxiv.org/abs/1805.08136)
for precedent. Independently measure performance of the fitted head and of
a newly fitted linear head on frozen representations. Never install this
probe in the continuing learner.

**Share the random start, not the fitted result.** Unlike Plan 20, different
initial predictions, fitted weights, Fisher matrices and archive anchors are
expected. Key each fitted asset by condition, strength, block, data, numerical
settings and source identity. Do not let a previous asset cache, common
initial-Fisher check or a pairing validator accidentally make the arms
identical. Assert equality of the inputs to initialization, not the outputs.

At each accepted epoch-45 solution, integrate the Gaussian label analytically
and average the full LTM Fisher equally over a common, independent nominal
reference sequence. Start at 128 grids; retain the inherited nested 64/128
relative Frobenius check and extend to 256 if disagreement exceeds .10.
Record sample counts, trace, rank-64 compression health and residual diagonal.
No $\pi$ weighting or replay admissions during initialization. Seal the
reusable post-initialization model, layout, archive, anchor and empty FIFO.

### One Online Learner

Use [Plan 20's original objective](plan20.md#one-likelihood-and-the-original-objective)
and [memory lifecycle](plan20.md#memory-lifecycle), with **all** coordinates
open and no representation loss or observation-weight oracle after initialization.

- FIFO capacity 32 grids; two pre-arrival replay samples when available.
  Use the inherited .5 new/.5 replay mean-NLL weighting and empty convention.
- LTM-only rank-64-plus-diagonal EWC, fixed $\pi=.025$, unit LTM and STM
  ridge ratios. Preserve the inherited trace scaling, odds and anchors.
- FD preparation strength 3.34056320604949, squared clipped ages over 32
  arrivals, step .01, two fixed-within-fit Rademacher probes, 108-coordinate
  normalization. Both stencil branches backpropagate through both blocks.
- Bounded L-BFGS, up to 100 iterations / 150 evaluations. Freeze local data,
  probes and anchors during the solve. Commit accepted parameters, FIFO,
  RNG and archive atomically. Admit each eviction exactly once at accepted
  parameters, with $\eta=1-(1-.025)^{e/4}$ for $e$ evictions. No eviction,
  no archive update or recentering.

Within a block pair the arrival order, replay IDs, FD draws, compressor seeds,
holdouts, segmentation and clocks, not the learned numerical states. Track
actual steps, failures, cap hits, replay/retirement reconciliation, parameter
movement, conditioning and compression time. No condition pays online for
an unused governor, auxiliary batch or representation solve.

## Execution Phases

### Phase 0: Implementation And Mathematical Acceptance

Create a separate `mnist_experiment/elfving_representations/` package, small
resolved production and CPU smoke configurations, CLI, tests and artifact-only
reporter. Reuse the [grid runner](fisher_memory_grid_registration/runner.py),
[head-only chart](fisher_memory_stm_capacity/model.py), proven trajectory
and checkpoint helpers and [Plan 20 analysis](variance_governor/analysis.py)
where compatible. Leave historical runners, notebooks and sealed roots intact.
Keep the decision and invariance calculations distinct in tests and reports.

Before production, test:

1. Grid target orientation, identical targets along rows, identical ordered
   handwriting down columns, disjoint support/query sources, untouched task
   samples, data roles and equal arm-wise schedules. Assert no holdout leakage.
2. Small full-rank matrix examples against direct least squares, minimum-norm
   weights, centering/intercept and pair reversal. Verify E at zero gap,
   F = G plus orthogonal energy, the exact-fit excess identity, and zero F
   for an invertible target remix without damping.
3. The scalar nuisance counterexample, independent-pair constant and a
   genuinely useful feature whose removal hurts prediction. Check singular
   support, impossible gaps, collapse and near-zero scales. Verify undamped
   invariance and the distinction between damped weight norm and leverage.
4. Float64 directional finite differences through the *whole* encoder loss
   for B--G, including feature scale, support matrix and queries. Verify no
   auxiliary gradient to the actual dense head or STM. Compare F, G and
   residual gradients as well as objective values.
5. Condition A and zero-strength parity with the incumbent on a tiny paired
   stream, including accepted states, likelihood, initial Fisher, FD,
   retirements and checkpoints. Exercise all seven arms on CPU and then CUDA.
6. Reject swapped arms, reused fitted assets and duplicate admissions.
   Test interruptions during auxiliary training, Fisher construction, a
   local fit, prefix extension and reporting. Compare resumed and uninterrupted
   trajectories, including the next support and replay draws.
7. Analytical examples for different initial errors, matched retention,
   self-crossings, unsupported inverse draws and an advantage entirely
   present at initialization. Verify report-only mode cannot train or mutate
   completed artifacts.

### Phase 1: Resource And Numerical Pilot

Use distinct pilot seeds. Profile actual unit wall time including I/O, archive
compression, checkpoints and report generation. Time ordinary initialization
and F/G with gradients and all diagnostic overhead, not just the linear solves.
Run a representative full path and short paired prefixes as affordable.
Publish the revised forecast and numerical checks early.

Start with 256 support grids and 32 query pairs, normalized damping $10^{-6}$.
Check $10^{-8},10^{-6},10^{-4}$ on fixed pilot batches against float64
references. Choose the smallest tested value with reliable factorization,
finite gradients and acceptably small solve residuals (target relative
residual below $10^{-8}$). Inspect stability of the **loss and gradient**,
not only the linear solve. Freeze one choice for C/E/F/G before development;
record any repair and repeat the relevant acceptance tests. Check smaller
diagnostic batches only for sensitivity; do not estimate a 54-feature
covariance from two online replay grids.

Use every initialization step if affordable. If not, first batch the solves
and cache fixed training-only target quantities; then profile auxiliary
cadences of every second or fourth step. Keep the same cadence across active
conditions and recalibrate strengths at that cadence. Do not trade away
task steps, shorten the drift horizon or change the representation width.

### Phase 2: Development-Only Calibration

Use two named development replicas, disjoint from pilot and fresh seed
families. Determine three positive strengths per regularizer before opening
development outcomes. Because the losses have different units, use a
common pilot A trajectory at fixed early/middle/late initialization checkpoints
to estimate the median ratio of auxiliary to task **encoder** gradient norms.
Scale each grid to target approximate ratios .01, .1 and 1 on auxiliary
steps. Publish raw coefficients, realized ratios and gradient cosines.
For F/G use the same pilot batches and a **common coefficient grid** based
on F's scale, so equal-strength comparisons remove only the orthogonal term.
Flag a negligible G gradient rather than silently dividing by zero. If a
pilot penalty is numerically constant, diagnose before locking the grid.

1. Run A and the 18 candidates on both replicas through **30 novel grids**:
   38 continuable prefixes. Compare only equal horizons. Save every result.
2. Select one candidate per regularizer on the paired prefixes. Continue
   those six and A from the same checkpoints to **100 novel grids** on both
   replicas: 14 extensions, not 14 new starts. Show whether the early ranking
   against A held up. No new strength search on the fresh data.
3. Rank candidates by matching A on retention, then lowest mean novel budget
   risk. At the screening horizon require absolute paired mean gaps within
   .10 pixel in average and endpoint old RMS deterioration and the candidate's
   average and endpoint deterioration no worse than .50 pixel on either
   replica. Also show **absolute** old RMS gaps: a poor initialization can
   make deterioration deceptively small. If none match, minimize the largest
   threshold excess first and label unmatched. Break numerical ties by lower
   initialization cost, then lower strength. Use equal replica weights.
4. Record equal-strength F/G development contrasts. If selected coefficients
   differ, their fresh comparison is between **calibrated policies**, not an
   isolated ablation at fixed coefficient. Likewise D/E test complete,
   calibrated methods. Report warnings at 100; do not discard a method
   merely for poor performance or apparent collapse.
5. Seal settings, warnings, planned contrast directions, seeds, clocks,
   analysis rules, measured costs and affordable fresh block count before
   opening any fresh outcomes. Do not tune on apparent significance or
   inverse sample savings.

### Phase 3: Fresh Paired Assessment

Target eight independent seed blocks of A--G, rotating execution order within
blocks. Use six only when the revised forecast cannot support eight inside
the cap with closing reserve. Lock the count for cost alone before fresh
assessment; no stopping for success, futility or significance. Complete one
block before starting another. If the cap interrupts a block, retain every
valid path, show paired counts and distinguish partial from complete evidence.

Use new streams and test panels from the inherited confirmation partition.
Record finite MNIST pool reuse across replicas. One independent training
history, not a checkpoint, matched rectangle or landmark, is the replication
unit. Never pool pilot, development or archived Plan 20 outcomes into fresh
inference.

### Phase 4: Analysis, Interpretation And Close-Out

#### Did The Model Start Better Or Learn Faster?

Use fixed held-out **novel** (blurred queries) and **old** (nominal queries)
panels, not replay or training examples. At $n=0$ evaluate the fitted
initialization. At $n=1,\ldots,100$ evaluate the accepted model after the
batch containing the $n$th novel grid. The x-axis counts novel **training**
grids on both panels. Log total arrivals too. One grid is nine digit pairs,
not 54 independent observations. Replay visits and solver calls add none.

For method $a$, panel $P$ of size $N_P$ and horizon $N$, use

$$
R_a^P(n)=\frac{1}{27N_P}\sum_{i\in P}
\|f_{\theta_a(n)}(x_i)-y_i\|^2,\qquad
\mathcal A_a^P(N)=\frac1N\sum_{n=1}^N R_a^P(n).
$$

Both measure **squared pixels per landmark**, summing the two coordinate
errors. Use the same units and terminology on every curve and contrast.
Average over nominal or blurred holdout grids, then equally over replicas.
No regularization terms. Report RMS in pixels and fraction of landmarks
within one pixel as supporting interpretations.

The primary stable endpoint is paired **reference minus treatment** novel
$\mathcal A(100)$: positive means more accurate predictions across the same
sequence of available data budgets. Display initial and endpoint losses
separately. For reference $b$ and treatment $a$, decompose the novel gain:

$$
\mathcal A_b-\mathcal A_a
=\underbrace{R_b(0)-R_a(0)}_{\text{initial transfer}}
+\underbrace{[R_a(0)-\mathcal A_a]-[R_b(0)-\mathcal A_b]}_{
\text{difference in improvement from each start}} .
$$

Show both terms and raw curves. An advantage already present at zero novel
grids is useful transfer, not evidence of faster adaptation. Different
headroom, especially near an error floor, also limits causal interpretation
of the second term.

For retention, record absolute old-panel RMS and
$H_a(n)=\sqrt{R_a^{old}(n)}-\sqrt{R_a^{old}(0)}$ **within each replica**.
Show average and endpoint $H$, signed treatment-minus-reference gaps and
their intervals alongside novel gains. Apply the .10/.50 pixel working
checks to fresh results; flag absolute old errors differing by more than
.10 pixel too. Nonsignificance is not equivalence. Never use the reference
initialization as the treatment's zero point in inherited matching code.

#### How Many Novel Grids Buy The Same Quality?

Show E/A, F/A, E/D and F/G with the first method as treatment. Show B, C,
D and G against A in a compact secondary table. Use Plan 20's unsmoothed
mean novel curves, target $\tau=\bar R_b^{novel}(100)$ and last downward
crossing $n_a(\tau)$ sustained through the observed endpoint. Interpolate
only between recorded checkpoints. Include the reference's own crossing
$n_b(\tau)$ and incremental difference $n_b(\tau)-n_a(\tau)$; do not imply
that every reference needed all 100. This is inversion of a mean curve,
not mean individual hitting time.

$$
f=1-\frac{n_a(\tau)}{100},\qquad
q=\frac{T_a(n_a(\tau))}{T_b(100)},\qquad S=f/q .
$$

**Elevator pitch:** $f$ is the fraction of new grids saved to reach the
reference's final quality. $S$ discounts that saving by relative compute.
Show grids required, total arrivals, $f$, $q$ and $S$ together.

$T$ is mean cumulative online learning time including input preparation,
fitting, replay, retirement and compression. Report equal-budget online
time too. Initialization is now the intervention: **also** report measured
one-time initialization and archive cost $I_a$, and the single-deployment
ratio $(I_a+T_a(n_a))/(I_b+T_b(100))$. Account for auxiliary rendering and
precomputation even when physically shared. Distinguish deployment cost
from total research cost; do not silently change the historical $S$.

For all primary gains give favorable counts, paired mean and nominal 95%
Student intervals with whole-block bootstrap sensitivity. Resample complete
paired histories 2,000 times; recompute targets, crossings and timings on
each draw. With fewer than three pairs withhold ordinary paired intervals.
Label the multi-contrast evidence exploratory, not familywise-confirmatory.

Preserve Plan 20's 5% reference-improvement check, multiple-crossing warnings,
already-met, below-first-observation and unsupported statuses. Do not
extrapolate or discard failed draws; withhold ordinary inverse intervals if
any draw is unsupported. Display point matches separately from qualified
savings. Require supported inverses, meaningful target, positive saving and
comparable old performance at matched and full budgets, including the
treatment's own-start deterioration safeguard. Flag a nonpositive incremental
difference even when $f>0$. A target met at initialization is a transfer
result, not a zero-cost or infinite-efficiency claim.

#### Did The Representation Change As Intended?

Evaluate **all seven** on both pair populations, not just the one optimized.
Use reserved diagnostic sources and independent transformations, with no
training gradients or feedback to the learner. Compare nominal and blurred
views at initialization and the endpoint; collect lighter checks at epochs
15/30/45 and novel counts 30/60 when affordable.

- Report same-motion output disagreement, nonzero-gap prediction error in
  squared pixels per landmark, signed bias and predicted-versus-true gap
  magnitude. Include a small-gap and a large-gap breakdown with fixed bins.
  Low sensitivity to *both* populations is a warning, not a victory.
- Plot the two terms of F, effective feature rank (participation ratio),
  scale, out-of-span residuals and the observed encoder gradient ratio.
  Include numerical warnings and raw values in the artifacts.
- Freeze each encoder at the audit checkpoint; fit fresh affine heads on the
  same nested nominal training prefixes (e.g. 128, 512, 3,000 originals) and
  score on disjoint panels. Use the same solver and rank convention. Compare
  with the actual fitted head; these are read-only probes of decodability,
  not smaller encoder training budgets. A gain disappearing after refitting
  weakens a representation-specific explanation.
- Inspect initialization train/validation NLL, initial Fisher health,
  online convergence, FD and EWC utilization, peak memory and wall time.
  Do not interpret a proxy improvement alone as sample savings.

## Human-Readable Live Notebook

Generate `mnist_experiment/plan21_results.ipynb` from committed artifacts only.
Update atomically after each completed unit and at least every 15 active
minutes. The top shows phase, completed/planned units and paired blocks,
charged hours, revised remaining forecast, heartbeat, warnings and run root.
Show partial panels as partial, with denominators; reject incompatible or
corrupt inputs clearly. No notebook-side fitting, downloads, Fisher work,
bootstrap campaigns or repairs.

Keep the rest short and chronological:

1. Motivation, the two distinct questions, robotic work still outstanding,
   a labeled four-corner example and a plain-language A--G key.
2. Pilot timing and a compact calibration figure, with retention mismatches
   and the selected strengths clearly marked.
3. A two-population representation diagnostic and the F/G decomposition.
4. Paired fresh novel/old curves starting at zero, common axes and readable
   line styles, followed by a small table separating transfer from adaptation.
5. Annotated sample-equivalence curves and a compact savings/compute table
   with unsupported targets visible. Explain $S$ directly beside it.
6. Conclusion: what helped, against which control, whether better starting
   quality explains the gain, what it cost, and what remains untested.

Put long sweeps, individual paths and detailed numerical checks in collapsible
diagnostics or linked artifacts. No JSON cells or walls of per-fit numbers.
Record material repairs near the affected result. Report negative findings
as clearly as positive ones.

## Wall-Clock Budget And Autonomy

Plan 20 Fix 2's four fresh unrestricted FD paths averaged about 9.4 wall-clock
minutes each. The first 30 novel grids cost roughly one third of online
learning time. Ordinary fitting during initialization averaged 12 seconds,
reference Fisher computation 6.6 seconds, but complete asset preparation
about 78 seconds. These are planning inputs, not measurements of Plan 21.

| Work | Active hours |
|---|---:|
| Phase 0: numerical verification and smoke tests | 0.3--0.6 |
| Phase 1: timing and stabilization pilot | 0.3--0.6 |
| Initialization assets and auxiliary training across Phases 2--3 | 1.5--3.0 |
| Phase 2: 38 prefixes and 14 continuations, online only | 3.2--4.0 |
| Phase 3: eight fresh seven-condition blocks, online only | 8.3--9.5 |
| Phase 4: statistical analysis, integrity and close-out | 0.3--0.8 |
| **Expected total before recovery** | **13.9--18.5** |

Up to 94 production initializations (38 development + 56 fresh), not a
single shared fit per replica. Reuse verified rendering and fixed target
work, not treatment-specific states. Reforecast using inclusive timings.
Protect at least .5 hour for closing inside the **20-hour cap**. Charge
tests, audits, CPU and GPU work, failed versions, retries, reporting and
recovery to one persistent active wall-clock ledger. Count concurrent work
once in elapsed time. Exclude authoring and user pauses; disclose separately.

Sol may optimize batching and storage, trim optional diagnostics first,
repair defects under a new identity and use the predeclared six-block fallback.
No further review gate for weak calibration, warnings or disappointing
results. Continue with best valid settings and explain limitations. Never
hide leakage, an invalid solve, a compromised comparison or a broken resume.
Quarantine affected units, fix and revalidate; if necessary publish valid
partial evidence instead of exceeding the cap, dropping controls or silently
changing the estimand. Substantive redesign or more compute needs approval.

## Remote Execution And Immutable Recovery

After authorization, use a detached `tmux` session named `plan21` from the
checkout root with the project virtual environment. Verify PyTorch CUDA,
single ownership, persistent logging, heartbeat, first committed checkpoint
and unattended phase transitions. `tmux` survives SSH disconnects, not reboots.
Publish tested launch, attach, status, graceful-stop, `--resume` and report-only
commands in `mnist_experiment/PLAN21_HANDOFF.md`. Do not require an editor,
an external project or a prior private cache.

- Store versioned units under `cache/mnist_experiment/plan21/`. Separate
  common data manifests, fitted assets, paths, audit products and sealed
  decisions. Record resolved configuration, source and data hashes, git
  commit/dirty status, Python/PyTorch/CUDA/device/dtype, schema versions,
  timestamps, replica/condition identifiers, parent checksums and named seeds.
- Isolate RNG streams for model and STM initialization, source roles, motion,
  crossed views, auxiliary schedules, minibatches, reference panels, arrival
  law, replay, probes, compression, diagnostics and statistical resampling.
  Extra diagnostics must never shift training randomness.
- Checkpoint during initialization (including Adam, minibatch offset,
  auxiliary cursor and RNG), during reference accumulation and after each
  accepted arrival. Persist current and previous valid checkpoints, FIFO
  and ages, archive and anchor, retired IDs, clocks, paired inputs and budget.
  Seal prefixes as immutable parents of continuations. Verify exact counts
  when joining; never refit the first 30 or admit an observation twice.
- Use a single writer, temporary files, flush/validate then atomic publication.
  A `COMPLETED` unit is immutable. Verify identities and checksums on resume;
  restart interrupted fits from the last atomic state and charge repeated
  work. Check stop and storage guards between bounded chunks and optimizer
  evaluations. Leave current phase, next action, budget and ownership in
  the handoff on pause, interruption or completion.

## What Would Still Be Needed For Robotics?

**Decision precision on MNIST is included now. Robotic decision precision is
deferred, not dropped.** A favorable E result alone does not establish F.
A favorable F result on known motion gaps still does not establish lower
action regret. Conversely, an unsuccessful E does not invalidate F.

A later, separately authorized study must address how to obtain reliable
nonzero action-return gaps without leaking the evaluation oracle into
training. Start with fixed logged experience, action-conditioned features,
competing actions at the same state and a fixed continuation policy. Branch
held-out simulator states to estimate both returns with paired randomness
and uncertainty. Compare regret and gap calibration before attributing any
closed-loop effect to the representation. A single logged action does not
supply the counterfactual. The present plan makes no change to the PiCar
agent, coach or reward model.

Related precedents: [Chang et al.](https://proceedings.mlr.press/v162/chang22b.html)
study learned feature coverage for offline policy evaluation;
[Lee et al.](https://proceedings.mlr.press/v202/lee23l.html) study feature
decorrelation in reinforcement learning. They motivate controls and future
work, not the proposed oracle-weight loss or an expected effect size here.

## Execution Record

### 2026-12-21: Acceptance And Launch

- Implemented the initialization-only A--G comparison under
  `mnist_experiment.elfving_representations` using the inherited head-rank-one
  online learner. The unregularized control reproduced the inherited fitted
  weights and initial Fisher in the parity check.
- The focused CPU tests passed, including B--G finite differences and
  checkpoint interruptions in initialization, initial Fisher construction,
  the local solve, before eviction and after an accepted arrival. Resumed
  prefixes reproduced the uninterrupted predictions and retirements.
- A tiny CUDA campaign completed 24 paths, including all seven fresh arms,
  and sealed its final analysis and integrity result. Rebuilt the notebook
  from its snapshot after the reporter landed. The production ledger includes
  a conservative 330-second charge for implementation acceptance compute.
- Started production in detached `tmux` session `plan21` under the
  20-hour cap. The live notebook and first initialization checkpoints are
  present. No production effect estimates or measured full-run forecast
  are available at launch. See [recovery commands](PLAN21_HANDOFF.md).
