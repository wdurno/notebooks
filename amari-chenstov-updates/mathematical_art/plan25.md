# Plan 25: Crosswind | Fisher Geometry in Motion

**Motivation.** What does it look like when a neural network changes its mind?
We usually show a loss curve. Instead, follow a glider through a field of
falling rings and watch the policy that steers it move across a surface.
Distance along that surface measures how much its predictions change. A
viewer should be able to enjoy the flight without knowing the mathematics,
then pause, turn the surface and discover what the picture means.

**Art first, science always, research second.** Make two short, silent films,
their teaching editions and a camera the viewer can control. The first film
has a surface we can prove is faithful. The second asks how much of a real
network's training we can see through a single three-dimensional window.
An attractive trajectory is not evidence for a learning algorithm. No
positive finding about gains, LFUs or game scores is required for the art.

**Design for review, 2026-12-30.** Astra designs; Sol implements, operates
and publishes after kickoff. One RTX 4070, no robot, Qwen or external
service. Proposed production budget: **3-9 active wall-clock hours**, with
a **10-hour planning ceiling** including recovery. Expect an inspectable
moving study after **0.9-2.9 hours** of compute. These are unprofiled
estimates, not deadlines for coding or promises of visual quality.
Phase 6 is a separate, optional research decision.

## What the Viewer Gets

| Work | What moves | What the viewer can conclude |
|---|---|---|
| **Film 1: The Chase** | A gold learner follows a white teacher across an exact Fisher surface. Other learners leave faint cyan trails. | Different observations produce different paths even when everyone follows the same teacher. |
| **Film 2: Free Flight** | All policy layers learn from rewards. The trajectory approaches, crosses or leaves a translucent sheet near the final network. | The picture preserves some changes in predictions and discards others. The sheet is a local reference, not a constraint. |

Make each public cut about **20 seconds** (15-25 acceptable), portrait,
readable muted on a phone. Each gets a poster, a high-resolution master
and a fixed-camera teaching version. Film 1's teaching edition has three
individually playable chapters: **A. simulated noise**, **B. tracking a
teacher** and **C. learning from rewards**. B is the public cut's source.
C bridges to Film 2 without changing the game. Do not splice trajectories
from different experiments into a seemingly continuous path.

**Interactive edition.** Supply the same scenes and recorded gameplay in
a local Three.js viewer. Orbit by dragging, zoom by wheel or pinch, pan,
scrub, pause, step between observations or accepted updates as appropriate,
and reset to the authored camera. Offer a locked scientific view, a replay
of the cinematic move and a free camera. Toggling labels, replicas, the
local contour or the sheet must never change the path or rerun learning.
Make the downloadable scene bundle sufficient for offline playback via a
documented local server. No GPU training environment or private cache paths
should be required by the viewer.

### Visual direction

Open in motion. A warm gold glider makes a correction in a gust. Its wake
continues as the gold track on a dark blue, finely ruled teal surface.
Use the same gold tip, ring shape and direction of light in both worlds.
Let the mesh recede behind the trajectory; give the far side a quieter
line weight. Keep occlusion intelligible when the path goes behind a fold.
Leave the last composition still long enough to see the whole trace.

For **The Chase**, try 0-3 s of flight and reveal, 3-14 s of pursuit as
the replicas separate, 14-18 s of approach and 2 s of stillness. For
**Free Flight**, start wider and let a brief change of camera angle reveal
the separation between the path and the sheet. Only the camera moves
during the reveal if the learning clock has stopped. No narration, score,
rapid cuts, artificial path smoothing or simulated camera shake. Keep the
essential path identities visible, even in the public cuts. Reserve
equations, numerical checks and most labels for the teaching editions.

Use a gentle orthographic orbit with equal world units on every axis.
Compare it against a completely fixed view before choosing the final move.
Compose for 9:16 from the first test, leaving room for player controls and
subtitles. Check actual phone-sized frames, not just the desktop canvas.

## What the Lines Mean

| Scene | White | Gold | Other marks |
|---|---|---|---|
| 1A | Deterministic fluid solution | One **simulated** stochastic path | Cyan: coupled comparison or independent replicas, clearly distinguished |
| 1B | External teacher | Accepted likelihood fits | Cyan: independent learners; lavender: optional population update |
| 1C and 2 | No prescribed teacher | Accepted reward-driven updates | Selected game replays and optional independent runs, identified by seed |

An external teacher is not a fluid limit. A population update replaces the
batch loss by its expectation; it is not generally the mean noisy learner.
Do not add a fictitious moving optimum to a stationary game. Distinguish
game time, update or observation count, controlled SDE time and film time.
Keep this key in the notebook and in the scene metadata.

## Phase 0: Build a Short Moving Proof

First deliver an end-to-end **technical** preview, not the final look.
Keep the project together under this directory:

~~~text
mathematical_art/
    plan25.md                 plan25_results.ipynb
    crosswind/                game, policies, episodes and replay
    fisher_geometry/          probe law, lifts, trajectories and diagnostics
    rendering/                Three.js viewer, camera, export and media checks
    configs/                  smoke, development, art and comparison settings
cache/mathematical_art/plan25/
    runs/                     immutable numerics, checkpoints and replays
    scenes/                   portable, versioned render inputs
    renders/                  exports, posters, contact sheets and manifests
~~~

1. Follow the [repository contract](../AGENTS.md). Before implementation,
   record the art-specific invariants locally. Reuse portable utilities
   from [src](../src/) where they fit. Keep the project independent of
   PiCar, MNIST data and the original attachment paths. Pin Python and
   viewer dependencies; document a clean-checkout install including the
   browser and FFmpeg. No implicit global Node installation or live CDN.
2. Port the useful assertions from the supplied NumPy check into fast
   repository tests. The supplied check passed 150 gain systems, 100,000
   Gaussian draws and 24 synthetic categorical points (worst relative
   metric discrepancy about $4.42\times10^{-11}$). These are mathematical
   fixtures, **not Crosswind results**. Use a tiny categorical policy as
   the first mesh fixture. Do not resurrect the retired Gaussian study.
3. Exercise one short game, one update, a signed surface lift, a scene
   export and a two-second render. Test pause, resume, stale-input rejection
   and regeneration without a learner. Inspect a decoded contact sheet.
   Verify hardware versus software rasterization, render throughput and
   memory before committing to high-resolution exports.
4. Publish a first camera and palette comparison in the notebook. Ask:
   can a viewer distinguish motion of the learner from motion of the
   camera, and see the fold without having to read a label? Continue with
   the clearest version unless the owner intervenes.

## Phase 1: Teach a Glider to Fly

**Crosswind** is an original, stationary game. Rings descend toward a
glider that can thrust left, coast or thrust right. A visible wind cue
and the next two openings give the player a chance to anticipate a turn.
Make successful crossings visually distinct from misses without relying
on color alone. The game should be worth watching on its own.

### 1A. Freeze the game

Start with a fixed simulation tick, six evenly timed crossings per episode
and 24 ticks between crossings. Use bounded lateral position, damped
velocity, symmetric thrust and seeded, temporally correlated gusts. Score
+1 for a clean crossing and -1 for a miss; finish the horizon either way.
Specify ring clearance, boundary behavior and crossing interpolation.
Sample feasible sequences with turns in both directions. Use a simple
look-ahead controller to detect impossible or trivial layouts in development;
do not filter validation cases by observed wins.

Observe lateral position and velocity, the next two centers and times to
crossing, wind and remaining time, with an explicit end-of-course convention.
Freeze physics, action order, observation scaling, temperature, scoring,
reset law, wind and layout sampler before production. Test mirrored controls,
crossing edge cases, fixed-step independence from display FPS and exact
replay. No curriculum, moving difficulty or hidden assistance.

### 1B. Establish a capable base

Start with three hidden layers of 64 tanh units and three categorical
logits. Use a small episodic actor-critic with an action-independent value
baseline. Prefer existing tested components when compatible. Collect
complete episodes under one frozen acting policy per batch; start with
32 episodes and one accepted policy update per batch. Save action
probabilities and executed actions. No mid-episode weight changes.
The critic and the composite RL objective do not define the policy Fisher.

Budget a first pass of 1,000 batches (about 4.6 million game ticks at
these defaults), profiling CPU vectorization against GPU batching. Check
random, scripted and learned play on the same independent layouts, winds
and reset states. Report clean crossings, episodic return, action mix and
entropy. Aim to recover at least 75% of the positive scripted-minus-random
crossing gap on 128 development episodes. Inspect near misses, turns and
gust recovery. If the scripted gap is negligible, repair the game before
locking it. If learning falls short, try a bounded training repair and
report the result. Never label an unqualified policy competent.

### 1C. One fixed measuring instrument

From separate random, scripted and competent rollouts, freeze about 512
probe states balanced over source and early, middle and late approach.
Define three nonempty groups by time to the next crossing, with the same
deterministic boundaries on live states. Save states, group labels, order,
normalization, source episode IDs, positive weights summing to one and
a hash. Make an independent diagnostic bank by episode. Separate game
training, development, probes, final evaluation and art seeds.

For fixed probe weights $\rho_s$ and categorical probabilities $p_\theta$
define the one conditional experiment

$$
P_\theta(s,a)=\rho_s p_\theta(a\mid s),\qquad
Z_{sa}(\theta)=2\sqrt{\rho_s p_\theta(a\mid s)},\qquad
F_\rho(\theta)=DZ(\theta)^\top DZ(\theta).
$$

Indeed $dZ_{sa}=\sqrt{P_\theta(s,a)}\,d\log p_\theta(a\mid s)$.
Sum all three actions exactly in deterministic evaluation mode. The
fixed law makes policy changes comparable even while game occupancy
changes. Report actual returns separately. Never substitute observed
action gradient outer products, critic curvature or a ridge for this
geometry. Reserve $\pi_t$ for the adaptation weight.

## Phase 2: Find the Surface

Freeze the base policy, including its effective logits $f(s)$ after any
temperature scaling. Write $x=(a,b)$, choose $\kappa=0.9$ initially and
use the same adapter on probes and in flight:

$$
u(x)=(a,b,\kappa ab),\qquad
p_x(\cdot\mid s)=\operatorname{softmax}
\big[f(s)+u_{j(s)}(x)h(s)\big],\qquad h=(-1,0,1).
$$

The glider now has two steering adjustments. The third phase of approach
uses their product. This coupling is designed, not discovered in an
unconstrained network. The contrast need not be constant across states,
but once chosen it cannot depend on $x$.

### Why three dimensions suffice

The offset score at a state is its selected contrast minus its conditional
mean. Distinct phase offsets have disjoint support, so the unrestricted
three-offset Fisher is diagonal. Set

$$
w_j(v)=\sum_{s:j(s)=j}\rho_s
\operatorname{Var}_{A\sim\operatorname{softmax}(f(s)+v h(s))}[h_A(s)],
\qquad X_j(x)=\int_0^{u_j(x)}\sqrt{w_j(v)}\,dv .
$$

Keep the original weights inside each sum; never renormalize by phase.
The chain rule gives

$$
DX^\top DX=Du^\top\operatorname{diag}(w_j(u_j))Du=F_\rho(x).
$$

Positive $w_1,w_2$ make the first two coordinates strictly increasing in
$a,b$ respectively, so the lift is one-to-one and regular on the patch.
At the origin the graph over $(X_1,X_2)$ has zero slope, zero pure second
derivatives and mixed derivative $\kappa\sqrt{w_3(0)/(w_1(0)w_2(0))}$.
Its Gaussian curvature is therefore

$$
\mathcal K(0,0)=-\frac{\kappa^2 w_3(0)}{w_1(0)w_2(0)}.
$$

The saddle is real. The exact statement concerns **intrinsic lengths and
angles**, not straight chords, screen distances or an entire deep network.
Show the finite patch actually covered.

### Geometry and art checks

- Tabulate the three signed integrals in float64. Lift every vertex and
  every sample through the same map. Extend the domain if a path escapes;
  do not flatten, clip, stretch one axis or discard a difficult seed.
- On independent points, endpoints and sampled path positions compare
  numerical derivatives of the **interpolated** lift with both the
  action-summed score Fisher and $DZ^\top DZ$. Target maximum relative
  Frobenius error below $10^{-5}$ on the advertised patch. Check negative
  offsets, the origin, minimum eigenvalues, saturation and mesh refinement.
  Refine or use direct quadrature before calling a rendering faithful.
- Compare a small contact sheet of development candidates, not a factorial
  study. Start with the default; if nearly deterministic logits compress
  the patch, vary contrast strength, coupling or the base entropy one at a
  time. Check that steering behavior still changes. A different temperature
  or probe law is a different version; requalify and freeze before use.
  Choose a legible patch and camera before viewing comparison outcomes.

**The moving contour.** Let a parameter-space ellipse become a circle
in the local tangent plane. For the teaching view draw
$\delta^\top F_\rho(x)\delta=c^2$, using $DX\,\delta$ for the tangent
circle or $X(x+\delta)$ for the finite curve on the surface. The latter
is only approximately circular; camera foreshortening is expected.
Default label: **equal local change in predictions**. For an illustrative
efficient, independent, asymptotically normal fresh fit only, one can use
$c^2=\chi^2_{2,0.95}/m$. This is not a 95% band for an EWC learner, an
entire stochastic path or an RL policy. Use measured replica spread for
claims about these paths.

## Phase 3: The Chase

Use the same locked surface, coordinate scale and scientific camera in
all three chapters. Publish a watchable draft after 3A and a first cut
of Film 1 after 3B. Do not wait for full-network training or gain studies.

### 3A. How much does noise move the glider?

Write $J(a,b)=(-b,a)$, $\omega=2\pi(1.68)$ and
$b_{\rm flow}(x)=-2.15x+\omega Jx$. Start at
$x_0=1.37(\cos 3.68,\sin 3.68)$ and set the adaptation weight
$\pi_t=0.8$ on $[0,1.25]$. The white curve solves
$\dot x=\pi_t b_{\rm flow}(x)$ exactly: at $s=0.8t$ its radius is
$1.37e^{-2.15s}$ and angle $3.68+\omega s$. This is choreography, not
a learned policy gradient. For gold and cyan use the stipulated Itô
equation in the adapter chart from the fixed-batch model in Appendix A:

$$
d\Theta_t^{(m)}
=\pi_t b_{\rm flow}(\Theta_t^{(m)})\,dt
+m^{-1/4}\pi_t F_\rho(\Theta_t^{(m)})^{-1/2}\,dW_t.
$$

At a fixed state the frozen-coefficient covariance for a statistical
interval $h=m^{-1/2}$ is $\pi_t^2 F_\rho^{-1}/m$, not the Bernoulli
composition law. **Do not use $h$ as the numerical time step.** At
$m=64$ the drift-only Euler radius multiplier would be 1.315 rather
than the exact 0.807. Start with 1,920 integration substeps, double
with coupled Brownian increments and compare path and endpoint errors.
Use a symmetric inverse square root on a regular patch; diagnose tiny
eigenvalues before solving. Report stopped paths and any modifications.
If needed, rescale the authored motion and patch together in development.

Use $m=64,1024,16384$ with common Brownian realizations across sizes,
one art seed and 12 faint independent companions per size. Toggle or
replay sizes with the same camera rather than drawing 39 paths together.
Each factor of 16 halves the **local** noise amplitude. Check one-step
moments at fixed points and spread on a separate ensemble (start with
256 paths per size). Do not promise that endpoint spread halves, or
that these dynamics approximate the training in the next two chapters.

### 3B. Can a learner follow a moving teacher?

Prescribe one teacher on the same spiral, now indexed by $s=k/420$.
Initialize the learner at its starting point. The teacher moves
independently of the learner's adaptation weight. Each tick freeze the
next teacher and draw **32 independent state-action pairs** from
$\rho_s p_{x^\star_{k+1}}(a\mid s)$. These are supervised observations,
not a flight. Keep 13 art paths and a separate population update using
the exact expected loss at its own anchor with the same fixed schedule.

Start with exact pre-batch $G_k=F_\rho(x_k)$ and fixed $\pi_k$ (try
0.05 first). For the mean fresh negative log likelihood $\ell_k$, accept
one numerical solution of

$$
\min_\delta\ \ell_k(x_k+\delta)
+\frac{1-\pi_k}{2\pi_k}\delta^\top G_k\delta,\qquad
x_{k+1}=x_k+\widehat\delta .
$$

Hold for $\pi_k=0$. Do not scale the accepted solution again. Use a
warm-started, safeguarded two-variable solve; record objective decrease,
stationarity, failed steps and any regularization. Check a subset against
an independent tighter solve. Keep accepted points, including holds.

Then pair the exact reference with a rolling **full LFU** baseline.
Start from exact $G_0$; at tick $k>0$, use the previous accepted
$v=x_k-x_{k-1}$ and the current model, not teacher labels, to form

$$
G_k=(1-\pi_k)\{G_{k-1}+DF_\rho(x_k)[v]\}
       +\pi_k F_\rho(x_k).
$$

Here the tiny model permits exact action and probe sums. Differentiate
the metric, including both $C$ and $R$; check against finite differences.
This isolates linearization error, not Monte Carlo LFU noise. Symmetrize,
record the pre-projection spectrum, any floors and error against the exact
field. Freeze the archive and weight **before** drawing the batch they
penalize. Log the learner and auxiliary processes separately. Use common
observations for paired runs. Name which archive and seed are in the film.
Show teacher-relative predictive KL and lag separately from game return.

### 3C. What does the glider learn without a teacher?

Start from a deliberately displaced, unsaturated adapter. Select the
displacement on development episodes for an observable steering handicap,
not for the shape of a later trajectory. Keep the trunk frozen and update
only $a,b$ in the actor by the episodic reward protocol of Phase 1.
Any fitted baseline is separate. Include the unmodified base and the
untrained displaced policy as fixed comparisons. Show paired held-out
crossings and return before and after, plus the actual route taken.
The origin need not maximize reward. A stalled or non-spiraling path is
a valid result. Never substitute 3A or 3B for failed reward learning.

### Synchronizing flight and geometry

For 3B, 3C and Film 2, record evaluation flights at selected frozen
checkpoints under common held-out layouts and gusts. Save the actual
states, actions, crossings, rewards, policy ID and timing. A small
gameplay inset can hold the learning clock while a glider flies, or
explicitly name the pinned checkpoint while the curve advances. Never
suggest the teacher's independent samples came from the inset or switch
acting policies halfway through a flight. Replay must require no inference.

## Phase 4: Free Flight

Train a **fresh** full actor from an independent initialization in the
same locked game. Do not start from the trained trunk used for Film 1.
Use the Phase 1 protocol, initially one featured run and a second
independent run to test the view. Do not make a method comparison from
two seeds. Save $Z_t$ in float32 at initialization and every accepted
update, plus probe hash, update, cumulative episodes and observations,
method, return, timestamps and checkpoint IDs. Save resumable state
sparsely and at the endpoint. No historical full Fisher matrices.

### A fixed view chosen at the end

1. At the primary endpoint compute a truncated SVD
   $DZ_T\simeq U\Sigma V^\top$ using Jacobian and transpose-Jacobian
   products. Start at rank 32, check rank 64 and drop numerically
   unsupported modes. Test adjoints, singular residuals, rank and
   sensitivity. Rank loss is data, not a request to invent curvature.
2. In the last 20% of updates form rows $D_t=Z_t-Z_T$ and
   $E_t=Z_{t+1}-Z_t$. Stack the two blocks, each divided by its own
   Frobenius norm, to form $H$. Report zero blocks and omit them.
   Let $R$ be the first two right singular vectors of $HU$; put
   $A=UR$ and $B=V\Sigma^{-1}R$. Verify $DZ_T B\simeq A$.
   This favors sensitivity **and** observed movement. Check that two
   directions are supported before drawing a sheet.
3. Evaluate $Z(\theta_T+Bv)$ on a small centered grid. Choose a third
   axis $c_3$ from the leading residual grid variation orthogonal to $A$.
   If negligible, show a plane and label any third viewing direction
   chosen from the path. Save the basis, signs, limits, grid and origin
   once. With $C=[A,c_3]$, draw $C^\top(Z-Z_T)$ for **both** grid and
   trajectory. Reuse this prediction-space view for the other seed.
   Do not project the trajectory onto the sheet.
4. Show the label **3D projection of policy predictions**. An orbit
   changes only the camera, never $C$. A third axis can still be tangent
   to the full model. Do not infer intrinsic curvature from this picture.

**How much are we hiding?** Report retained squared offsets
$\|DC\|_F^2/\|D\|_F^2$ and the corresponding step fraction for $E$,
separately for the full run and late window, without the block scaling.
Give projected-to-original local length ratios and full prediction-space
distances to the nearest grid point, checking mesh refinement and edge
hits. Distinguish distance from the sheet from loss under projection.
Check prediction changes on the independent probe bank. Mark undefined
ratios explicitly. If the early run collapses visually, provide a separate
whole-run prediction PCA view and a clearly labeled endpoint close-up.
Cut between fixed views; never quietly rotate the fitted basis with time.

## Phase 5: Publish and Replay

**One scene, several cuts.** Store numerical tracks, mesh, annotation
anchors, clocks, inset data, optional contour and style independently
of camera keyframes. The viewer and exporter share a scene and timing
implementation. A new edit of the camera creates a new render, not a
new numerical experiment. Use a fixed export clock, not screen capture
at whatever frame rate the browser happens to achieve.

- Deliver two silent portrait H.264 baseline MP4s at 720 x 1280, 30 fps,
  yuv420p and fast start. Render 1080 x 1920 or better masters and posters
  from scene data, not upscaled previews. Deliver the four fixed-camera
  teaching clips (1A, 1B, 1C, 2) and the offline interactive bundle.
- Preserve raw unsmoothed paths. Interpolate for display only, through
  accepted samples. For the exact surface interpolate in chart coordinates
  then lift; keep a discrete-step option. When samples outnumber frames,
  include every intervening vertex in the revealed trail. No fictitious
  updates or smoothing across a stop, reset or invalid segment.
- Use Playwright at desktop and phone sizes to check nonblank canvas
  pixels, changing frames, camera movement, reset, scrub, labels, touch
  targets and inset framing. Inspect stills over the whole orbit for
  occlusions and overlapping text. Test a static frame with camera motion
  disabled so an orbit cannot disguise a stalled animation.
- Decode the actual exports. Check frame count, dimensions, duration,
  silent tracks, color format, poster, changing frames, final hold and
  checkpoint synchronization. Show a contact sheet and links in the
  notebook. Rerender a complete cut with training disabled and no model
  files available. Compare scene hashes, sampled geometry, event times
  and decoded frames within recorded rendering tolerance.
- Package the bundle with attribution, dependency versions, reproducible
  launch and export commands, and seed, probe, method, clock, camera and
  source identifiers. Verify it outside the working cache. Do not require
  the original attachments, a personal path or an online account.

**Completion** means a viewer can watch both stories, discover which
parts were simulated or fitted, explore the camera and reproduce a cut
without training. Publish partial work honestly if one scene cannot meet
its mathematical or visual checks. Artistic approval belongs to the owner.

## Phase 6: Optional Research After the Films

**Not part of production or its budget.** Once the films work, decide
separately whether to test directional adaptation. The question is whether
a predictable axis of movement lets us admit more new information along
that axis without paying for fresh noise in every other direction.
Begin in the identifiable two-dimensional adapter, not the full network.

### Fixed-anchor risk

Let $a$ be the old estimate, $z$ an independent fresh proposal and
$\theta^+$ the next target. Write $x=a-\theta^+$, $y=z-\theta^+$,
$A=\mathbb E[xx^\top]$, $B=\mathbb E[yy^\top]$. These are second
moments about the target under the stated pre-decision conditioning,
not just centered covariances. For zero cross moment, $S=A+B\succ0$,
the blend $a+K(z-a)$ has error second moment

$$
P(K)=A-AS^{-1}A+(K-K^\star)S(K-K^\star)^\top,\qquad
K^\star=AS^{-1}.
$$

Thus the same gain minimizes every fixed positive-definite quadratic
risk. Solve $SK^\top=A$; do not force $K$ to be symmetric. Restricting
to $K=\pi I$ gives $\pi^\star=\operatorname{tr}(MA)/\operatorname{tr}(MS)$
for metric $M$. If $C=\mathbb E[xy^\top]\ne0$, the gain instead solves
$K(S-C-C^\top)=A-C$. Check support before any solve. A known next
target and realized anchor give $A=xx^\top$; **do not add old variance
again**. A free forecast changes the problem and needs its own control.

In the matched model $A=qF^{-1}+dd^\top$, $B=\beta F^{-1}$,
$\beta=1/m$, $s=d^\top Fd$, $c=q+\beta$, the gains across and along
the movement are $q/c$ and $(q+s)/(c+s)$. No movement means no
directional advantage. For $q>0$ the corresponding old precision inside
a mean-loss EWC solve with local fresh Hessian $F$ is

$$
G_{\mathrm{eff}}=\frac{\beta}{q}
\left(F-\frac{(Fd)(Fd)^\top}{q+s}\right).
$$

Use this penalty **or** an explicit proposal blend, not both. The
equivalence is local and quadratic. Do not use this inverse formula
for a rank-one realized-anchor oracle with $q=0$.

### First ask whether the direction is knowable

Under those matched shapes with correct positive signal power, beating
the best Fisher-risk scalar in dimension $r>1$ requires squared
Fisher-cosine alignment

$$
\frac{(\widehat d^\top Fd)^2}
{(\widehat d^\top F\widehat d)(d^\top Fd)}
>1-\frac{(r-1)c(c+s)}{(rc+s)(2c+s)} .
$$

At $q=\beta=1/32$ and $s=1/8$ the threshold is **0.8125** for this
surface, versus **0.375** in the supplied 16-dimensional example.
Verify both in tests. With misspecified power or curvature, use the
general risk difference instead. An artistic spiral is not evidence
that a causal learner can infer its axis.

1. First use exact Fisher and paired, common-anchor one-step trials.
   Estimate the uncentered innovation moment from **past** proposals
   $z-a$, subtract a calibrated fresh moment $B$ in whitened coordinates
   and log eigenvalues before clipping. Test on future innovations and
   independent seeds. An accepted EWC step is not a fresh proposal.
2. If justified, run matched closed loops: development-tuned scalar,
   scalar recommendation, matrix oracle, causal matrix, shuffled axis
   and forecast-then-correct. Separate conditional and marginal oracles.
   Freeze gains before the batch. Keep the scalar archive rule common;
   a matrix gain does not specify a matrix LFU. Track anisotropic error
   history separately from curvature, not by assuming scalar $q$ stays
   calibrated. Count all extra batches and numerical solves.
3. Report paired uncertainty across independent trajectories for Fisher
   risk, held-out predictive KL, return, axis alignment and compute. Keep
   a separate oracle ledger. Only estimate sample savings at a prespecified
   matched-quality target; no performance inference from the art seeds.
   A discrete-to-SDE comparison would need a separate oracle-recentered
   local experiment, not the shared teacher of 3B.

## Wall-Clock Forecast

Single local tower: Ryzen 7 5800X3D, RTX 4070 (12,282 MiB), SSD.
**Provisional active compute**, including evaluations, exports, validation
and publication. Exclude code authoring, owner review and deliberate pauses.
Count elapsed active intervals once across concurrent workers; resume the
same ledger after a restart.

| Phase | Expected hours | First thing to inspect |
|---|---:|---|
| 0. Smoke, preview and throughput | 0.15-0.40 | Two-second technical render |
| 1. Crosswind training and probes | 0.35-1.25 | Flight, controller comparison and probe coverage |
| 2. Geometry calibration | 0.25-0.75 | Saddle contact sheet and metric error |
| 3A. SDE and convergence | 0.15-0.50 | First moving surface study |
| 3B. Teacher and real likelihood fits | 0.20-0.60 | First cut of The Chase |
| 3C. Reward-only adapter | 0.35-1.00 | Same surface, no white path |
| 4. Full training and endpoint view | 0.75-2.00 | Free Flight draft and retained movement |
| 5. Viewer checks, masters, exports and replay | 0.80-2.50 | Final gallery and portable bundle |
| **Production total** | **3.00-9.00** | **First Film 1 cut after 1.10-3.50 hours** |
| 6. Optional gain pilot, separately authorized | 1.00-3.00 | One-step alignment and paired risk; reforecast before extending |

The main uncertainties are batched game speed, the cost of many small
optimizer steps and browser capture at master resolution. Time a full
batch with environment, checkpoint and evaluation overhead, a batch of
teacher fits, an endpoint Jacobian block and 60 representative frames
at each resolution. At 20 seconds and 30 fps, six clips plus two
masters cost about 4,800 frames before retries and the replay check.
Forecast these at **measured seconds per exported frame**, not the
interactive frame rate. Update the notebook after Phase 0, first real
training and first render. Publish a revised range if assumptions fail.

Use a proposed **10 active hours maximum** for production with at least
one hour protected for closeout. Prefer batched rollouts, vectorized
two-parameter algebra, short proof clips and reusing scene data over
reducing fidelity. Drop extra style variants first. If the required
exports no longer fit, publish drafts, the shortfall and a restart point;
do not quietly skip verification or charge Phase 6 to this allowance.

Expect a few GiB of persistent outputs; reserve **20 GiB working space**
initially and recheck free space before each master. One float32 path with
512 probes, three actions and 10,001 snapshots is about 58.6 MiB. Raw
frames can dominate: stream to the encoder or use bounded temporary
chunks, not a permanent full frame dump. Preserve the numerical inputs
and sealed exports. Report measured peak VRAM, storage and wall time.

## Recovery and the Notebook

Use Python entry points for simulation, fits, analysis and publishing.
Provide tested commands for smoke, start, status, graceful pause,
explicit `--resume`, report-only, serve, export and training-disabled
replay. Support detached `tmux` after the smoke test. Keep one writer
per unit, named independent seeds, resolved configuration, source and
environment identity, schema versions, checksums, timestamps and status.
Seal validated units atomically; never overwrite completed runs or
renders. Version numerical changes separately from changes in appearance.

Checkpoint at episode-batch or fit boundaries and at least every five
active minutes. Include model, optimizer, RNGs, archive, previous move,
clock, pending work and budget as applicable. Resume exports by verified
clip or chunk. Test an interrupted run against an uninterrupted small run.
Allow bounded development repairs, recording what changed and why.
Continue independent work after warnings. Invalid geometry, corrupt
provenance or an unreplayable flight blocks its dependent claims, not
unrelated scenes. Honor explicit pauses and leave a short restart note.

Publish **mathematical_art/plan25_results.ipynb** atomically at milestones,
warnings and at least every five minutes while active. Keep it small,
readable without running cells and independent of the editor:

1. **Now showing:** best available poster, replay and viewer links, a
   one-sentence verdict, progress, next preview, elapsed/remaining time,
   disk, peak VRAM and warnings. Label previews and final cuts.
2. **How to read the films:** line key, clocks and the exact-versus-
   projected distinction. Then show each phase in order, with a compact
   visual comparison and the answer in plain language.
3. **What survived the checks:** game competence, geometry error, local
   spread, teacher lag, full versus late retained movement, projection
   limitations and actual costs. Link detailed diagnostics rather than
   printing logs. End with the gallery, reproduction commands and a
   concise conclusion. Put any later gain results in a separate section.

The notebook may read validated artifacts and lightweight summaries
only. Mark pending, invalid and unavailable data explicitly. Preserve
owner edits and the last good notebook on publication failure.

## Mathematical Provenance

The supplied *Fisher geometry in motion* brief and its NumPy checks
motivate this design. The local [mathematical overview](../mathematical_overview.ipynb)
at design commit `359d5f31cbe1eeb317b8ad6417c097cb5a47bb28` is the
reference for stochastic control, the lagged LFU and Appendices A-C.
Record the actual implementation commit and notebook hash at launch.
Leave the overview unchanged. For context see the [Kalman update](https://web.stanford.edu/class/cs231a/lectures/lecture13_optimal_estimation.pdf),
[Ollivier on natural gradients and filtering](https://arxiv.org/abs/1703.00209)
and [Kunstner, Hennig and Balles on the empirical Fisher](https://papers.nips.cc/paper/2019/hash/46a558d97954d0692411c861cf78ef79-Abstract.html).

## Production Closeout

Phases 0-5 completed in run `production-v1`. The
[gallery and results](plan25_results.ipynb) link both 20-second portrait
films, their 1080p portrait masters, four fixed-camera teaching cuts, and
the offline camera viewer. Production charged **23.0 active minutes**
(excluding coding and the separate smoke runs). Roughly four minutes
were numerical work; frame capture dominated. A short hardware check
measured about 51 ms/update on one CPU thread and 52 ms on CUDA for
this rollout implementation. The production learner used CPU; Chrome
used SwiftShader. See the [run and export guide](README.md) for reuse.

The base cleared **99.6%** of held-out rings. On the exact chart,
the interpolated lift agreed with the action-summed Fisher to about
**2.5e-9** maximum relative error on the calibration patch. The
reward-only adapter recovered from **46.9% to 99.2%** clean crossings.
The full-network view retained **63.1%** of squared update lengths
over the whole trajectory and **65.4%** in the last fifth. These are
observations about the displayed runs, not method rankings.

The fresh training-disabled export of *The Chase* was byte-for-byte
identical to the public MP4. The viewer ZIP was verified on an isolated
loopback origin at phone and desktop sizes. Phase 6 was not run.
