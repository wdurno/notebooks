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
Phase 6 is a separately budgeted [directional adaptation study](#phase-6-directional-adaptation)
specified after the films and Phases 7-8.
For the path-following ribbon see
[Phase 7: Free Flight: The Landscape](#phase-7-free-flight-the-landscape).
For a broad surface fitted independently of traversal order see
[Phase 8: Free Flight: The Terrain](#phase-8-free-flight-the-terrain).
For adjustable surface detail and a reference learning flow see
[Phase 9: Free Flight: The Living Terrain](#phase-9-free-flight-the-living-terrain).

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

## Phase 6: Directional Adaptation

**Motivation.** Can we learn faster along a predictable axis without
paying for fresh noise in every other direction? A glider can reverse
course without changing the axis on which it travels. Even when velocity
is difficult to predict, knowing that axis might be useful. Earlier
experiments had to estimate both the direction of change and a large
Fisher matrix. Crosswind lets us remove the second difficulty.

Separate three questions: **How much could a perfect direction help?
Can we recover it from past observations? Does acting on it save data?**
Use the exact two-parameter saddle of *The Chase*, not the full network
or the surfaces fitted for *Free Flight*. This is supervised tracking of
a moving policy, not a claim about optimal control of the game.

**Handoff after Phase 8.** The original films and both later exhibits
are complete. The derivation below motivates the study; 6A-6G specify
the execution, superseding the original optional pilot outline. Sol owns
implementation, operation and publication after kickoff. Use a new run
and **ten active wall-clock hours maximum**, separate from production.

### Fixed-anchor risk

Let $a$ be the old estimate, $z$ a proposal from a fresh batch and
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

### 6A. Lock the measuring instrument and the motion

Verify the `production-v1` foundation, trained logits, probe IDs, weights,
groups, contrast, coupling and Phase 3B clock against the sealed manifests.
Reuse the fixed 512-state law and exact three-action sums throughout. Keep
the independent probe bank for a generalization check. Reuse the teacher
sampler, not its art labels, fitted paths or seeds. Provide a tiny CPU run
that exercises every condition, interruption, inference and publication.

Use 420 transitions, initially $m=32$ independent pairs per transition.
At tick $k$ the target is $\theta^\star_{k+1}$, fixed independently of the
learner. Use the same target, states and action uniforms for every method
in a replica. No policy sees the generating path, future observations,
schedule identity, angle, frequency or evaluation scores. Only the two
explicit oracles may see the next target.

| Teacher | Definition at $k=0,\ldots,420$ | Purpose |
|---|---|---|
| Stationary | Origin throughout | Detect noise chasing in the absence of drift |
| Reversing line | $R e\sin(4\pi k/420)$, unit axis $e$ drawn uniformly in chart angle per replica | Persistent axis, two smooth cycles, changing velocity sign |
| Spiral | Unchanged Phase 3B spiral at $k/420$ | Rotating direction and decreasing speed |

Start the line at $R=1.35$. Before fitting, check patch coverage and
dimensionless motion $\sqrt{32\,d^\top F_\rho(\theta^\star_k)d}$ for
$d=\theta^\star_{k+h}-\theta^\star_k$, $h=1,8,16,32$. The existing
spiral's medians are about .027, .218, .432 and .835. These are distances
in nominal one-batch noise units, **not** learner discrepancies. Aim for
a line median around one at 16 ticks. Fix one amplitude across axes on
geometry alone, never using which method wins. Keep the paths identical
when varying $m$.

Give every learner the same noisy initial estimate: offline, take one
Fisher-scoring step from the initial truth with 512 independent initial
labels from that law. Pass only the resulting point and nominal initial
mass to the learners. This deliberately simulates an accurate inherited
anchor, not a deployable initializer. Check its error; never give the
learner the true initial point. Separate initialization, online,
development, diagnostic, fresh confirmation, game and exhibit seeds.
Charge the 512 labels separately and also show totals including them.

### 6B. Verify the fresh proposal and the oracle

At accepted anchor $a_k$, set $F=F_\rho(a_k)$ and **freeze the gain
before revealing this batch**. For mean fresh NLL $\bar\ell_k$ use

$$
\nu_k=z_k-a_k=F^{-1}\bar s_k(a_k)=-F^{-1}\nabla\bar\ell_k(a_k),
\qquad u_k=K_k\nu_k,\qquad a_{k+1}=a_k+u_k .
$$

Use float64 solves, no second EWC penalty, post-scaling, critic or LFU.
Recompute the exact Fisher at each new anchor. Only after the decision
may this proposal enter the observer for tick $k+1$. Record both the
innovation $\nu_k$ and the accepted move $u_k$. A fresh **batch** is independent of history given
the teacher; the proposal evaluated at the old anchor need not be
unbiased or marginally independent of it.

**Exact check available here.** At fixed $a,\theta^+$ sum the score
evaluated at $a$ under $\rho_s p_{\theta^+}(a_{\rm act}\mid s)$.
With $w=F^{-1}s_a$, let $\mu=\mathbb E[w]$ and
$V=\operatorname{Cov}(w)/m$. Then

$$
T=\mathbb E[\nu\nu^\top]=V+\mu\mu^\top,\qquad
P(K)=V_K+(x+K\mu)(x+K\mu)^\top,\qquad V_K=KVK^\top .
$$

The exact conditional matrix oracle solves $KT=-x\mu^\top$; its
scalar counterpart for metric $M=F$ uses
$\pi=-\mu^\top Mx/\operatorname{tr}(MT)$. These formulas retain proposal
bias $x+\mu$ and the cross moment automatically. Report unrestricted
optima and the effect of restricting scalar weights to $[0,1]$; use
the unrestricted pair for the theoretical gap. These are optima among
one-step blends, not free forecasts or optimal closed-loop policies.
For a separate marginal diagnostic, average $T$ and $-x\mu^\top$
across A's development histories at each regime and tick before solving,
not the realized gains. Use a fixed metric $F_\rho(0)$ and evaluate
these frozen gains on 6D reference histories in that metric. This is
a finite-sample, schedule-informed benchmark, not an eighth learner.

Test the matched-shape identities and both alignment thresholds above,
score sign, $a=\theta^+$ ($\mu=0$, $V=F^{-1}/m$), nonzero bias,
anisotropic and singular examples, coordinate changes and direct risk
minimization. Check analytic moments against independent sampled batches
at the center, turns and outer patch. On a fixed subset also compare
the proposal with an independently solved **unpenalized** fresh MLE
where finite and identifiable; report nonexistence, conditioning,
stationarity and failures. Do not reuse the penalized Phase 3B solution.

Log spectra before repairs. Verify support, including $T$ on its range;
flag unsupported null components. Use a common, documented safety hold
on invalid learner solves and report its rate and impact separately
from ideal risks. Never silently clip a trajectory to the display patch.
Check actual bias and noise mismatch versus displacement before treating
$F^{-1}/m$ as an adequate approximation away from the anchor.

### 6C. Freeze seven rules and calibrate on development data

| ID | Gain | What it tests |
|---|---|---|
| A | Development-tuned fixed $\pi I$ | Strong simple control |
| B | Adaptive scalar from the estimated innovation moment | Timing without direction |
| C | Velocity Kalman scalar | Plan 17's movement-based alternative |
| D | Causal matrix from the same estimator as B | Timing plus direction |
| E | D's eigenvalues with a random axis | Whether orientation matters |
| F | Conditional scalar oracle | Best scalar blend at this anchor |
| G | Conditional matrix oracle | Available one-step directional benefit |

**B, D and E.** Track uncentered past proposal outer products, not
accepted steps or mean-subtracted trends. In the fixed adapter coordinates
take a normalized exponential average of $\nu_i\nu_i^\top-B_i$ for $i<k$,
where $B_i=F_\rho(a_i)^{-1}/m$ is the local noise model checked in 6B.
Subtracting this model estimates old error only to the extent that local
bias, cross moments and changing error laws permit. Compare with actual
future innovations and oracle moments offline; no oracle corrections
online. Do not average vectors expressed in changing whitened frames.

At decision time transform this average by congruence with $W=F^{1/2}$.
Record its two raw eigenvalues, negative mass and axis stability. Replace
negative eigenvalues by zero to obtain $H$; let $\beta=1/m$. Use

$$
\pi_B=\frac{\operatorname{tr}H}{\operatorname{tr}H+2\beta},
\qquad L_D=H(H+\beta I)^{-1},\qquad K_D=W^{-1}L_D W .
$$

Here B uses the trace of the same PSD estimate, not the average of
D's gains. D is symmetric in whitened coordinates, not necessarily in the original
chart. For E rotate its own whitened eigensystem by an independent
uniform angle modulo $\pi$ each tick, preserving eigenvalues. Pair
D and E exactly at common anchors; in closed loops each has its own
history. Use the same estimator settings for B, D and E. No extra
scalar $q$ term in this discrepancy estimate.

**C.** Adapt [Plan 17's velocity policy](../mnist_experiment/plan17.md)
to the two chart coordinates. Observe $z_k$ as a noisy level with
covariance $B_k$ after acting. Use the full level/velocity covariance,
constant-velocity transition, Joseph update and integrated acceleration
noise $Q=\eta\begin{pmatrix}1/3&1/2\\1/2&1\end{pmatrix}\otimes B_0$.
Initialize level at the inherited estimate, zero velocity,
block covariance $\operatorname{diag}(F_0^{-1}/512,B_0)$, $q_0=1/512$.
From the previous posterior use

$$
S_v=\hat v^\top F\hat v+\operatorname{tr}\{F(P_{vv}+Q_{zz})\},\qquad
\pi_C=\frac{S_v+2q_k}{S_v+2q_k+2/m},\qquad
q_{k+1}=(1-\pi_{\rm used})^2q_k+\pi_{\rm used}^2/m .
$$

Here $Q_{zz}$ is the level block of process noise. Keep the uncertainty
contribution visible. This is a movement rule, not a forecast added to
the learner or a claim that $q$ measures its actual covariance. Track
the full realized error moments across replicas separately. Defer a
forecast-then-correct controller and any SDE comparison to another study.

**Development only.** Start with 16 paired paths per regime. Try fixed
weights .005, .01, .025, .05, .1, .2, .4; EMA half-lives 8, 16, 32, 64
ticks; $\eta=10^{-5},10^{-4},10^{-3},10^{-2}$. Use A's selected weight
for the first 16 actions of B-E while collecting history, including C's
$q$ updates. Rank by mean post-update predictive KL, equally weighting
regimes. Select one shared half-life by the mean of B and D, one fixed
weight and one Kalman scale. Resolve ties deterministically by grid
order. Permit one recorded grid extension at a boundary on development
only. Freeze all settings, comparisons, seeds and resource allocations
before fresh outcomes. No online use of future schedule labels and no
retuning from confirmation results.

### 6D. Measure opportunity at the same anchor

On independent pilot seeds, drive a reference history with A. Evaluate
all seven rules as shadow decisions at the **same** pre-batch anchor
using the same past proposals. Update C's weight bookkeeping with the
actual reference actions. After gains are fixed, use 6B to measure
conditional Fisher risk and verify with the same fresh observations.
Only A advances the reference. Start with 32 independent paths per
regime. Retain post-warm-up and whole-path summaries.

- **Opportunity:** F minus G risk at identical anchors. Separate the
  realized discrepancy axis $\theta^+-a$ from teacher velocity. Even a
  stationary teacher can leave a realized estimation error that a
  clairvoyant oracle can exploit. Stationarity tests *causal* noise
  chasing, not equality of the conditional oracles.
- **Estimation:** compare D to B and E. Measure squared Fisher cosine
  of the estimated principal axis with the discrepancy and separately
  with teacher motion. Flag ties, zero vectors and missing axes as
  undefined; show coverage. Check future prediction of innovation
  energy along both axes. Use exact risk, not the .8125 illustration,
  as the verdict when its assumptions fail.
- **Calibration:** show gain spectra, signal versus fresh noise,
  proposal bias, raw negative eigenvalues and realized paired gains
  around reversals. Distinguish poor orientation, noisy power estimates
  and negligible headroom. Test that replacing the current or any future
  batch cannot change a pre-batch decision.

Continue to a bounded closed-loop comparison even with weak results.
An invalid score, timing leak or failed oracle identity requires repair
and a versioned rerun of affected units, not another tuning search.
Publish the pilot and revised forecast before scaling up.

### 6E. Follow the learners through time

Run A-G on fresh paired streams, now allowing each path to use **only
its own** accepted anchors, moments and filter state. Start with 64
independent replicas per regime at $m=32$, in paired blocks of eight.
Size the final panel from measured cost before opening it. No stopping
on favorable significance. F and G receive oracle information separately
at their own points; their closed-loop difference is not the exact
common-anchor bound. Never select a deployable policy from F or G.

For each accepted update (including holds), sum the teacher-to-learner
predictive KL over all states and actions of the fixed law. This is an
exact population score for that experiment, not a rescore of sampled
training labels. The primary outcome per replica is

$$
\bar R_m=\frac1{420}\sum_{k=0}^{419}
\sum_s\rho_s\,D_{\rm KL}\!\left(
p_{\theta^\star_{k+1}}(\cdot\mid s)\,\Vert\,
p_{a_{k+1}}(\cdot\mid s)\right).
$$

Lower is better. Show trajectories and paired differences with a zero
line. Primary contrast **D minus B on the reversing line** isolates
directional adaptation; D minus A/C tests practical value, D minus E
orientation. Report every regime, including adverse outcomes. Use paired
95% intervals resampling whole independent trajectories (at least 2,000
bootstrap draws), not ticks or probe rows. Label secondary intervals
nominal. Report separately the common-target Fisher error
$(a_{k+1}-\theta^+)^\top F_\rho(\theta^+)(a_{k+1}-\theta^+)$,
independent-bank KL, and paired game returns/crossings at ticks
0, 52, 157, 210 and 420 on 32 independent common layouts. Include
52 and 157 because the reversing line returns to the origin at both
midpoint and end. A closer imitation need not win more rings.
Account for learner time, scoring, oracle work,
game tests and rendering separately.

### 6F. How many observations buy the same quality?

Changing the number of ticks also changes the teacher. Instead replay
the same 420-tick clock at $m=8,16,24,32,48,64$, using nested prefixes
of the same per-tick draws, not a single variable-length random stream.
Reuse the $m=32$ fresh units. On both moving regimes run A-D only;
freeze the 6C settings,
varying the known batch-size terms, not the path or the estimator's
memory in ticks. This is efficiency for the locked policies, not a
fully retuned optimum at every budget.

Prespecify the target in each moving regime as **A's mean $\bar R_{32}$**
on the same paired replicas. Show mean KL versus $420m$ new labels and
the target line with an explicit legend. Report the smallest tested
budget meeting or beating it, the adjacent bracket and, only for a
clear monotone crossing, a descriptive linear interpolation in labels.
At crossing $m_{\rm eq}$, online savings are $1-m_{\rm eq}/32$; include
negative savings and show the effect of counting initialization. Also
show elapsed learning time to matched quality. Do not extrapolate or
force a fit: distinguish below-grid, not reached and ambiguous crossings.
Recompute the target and crossings inside each paired bootstrap draw;
report unresolved fractions, not a good-looking interval conditional
on success. A shared point at $m=32$ is not independent evidence.
Retain the fixed-budget results even if savings cannot be determined.

### 6G. Exhibit, report and closeout

Add one interactive **directional adaptation** exhibit on the exact
saddle. Start with the reversing line and a prespecified independent
illustration seed. Show the white teacher and actual scalar B and matrix
D paths with clear labels, a common clock and independent trail toggles.
Compare their responses to the same small Fisher-unit circle: at each
anchor draw $DX(a)K F^{-1/2}v$ in the tangent plane for unit $v$, with
a common display scale. B gives a circle and D can give an ellipse, line
or point. Show the ungained reference and explain that this is a local
response, **not** a confidence region. Never manufacture anisotropy.
Permit pause, single-step, scrub and free camera. Check offline desktop
and phone rendering, clock, ellipse axes, recorded paths and all earlier
scenes. Publish a new portable bundle without changing any old release.
No new film series required.

Append a short, human-readable Phase 6 research section to
`plan25_results.ipynb` without disturbing the art or owner edits. Date
the earlier "not run" note to its original release. Lead with progress,
budget, warnings and the A-G key. Show the three motion laws, pilot
headroom versus recovered advantage, a paired effect plot, sample curves
and a link to the exhibit. End with three plain-language answers to
the opening questions and the cost. Keep diagnostics in linked files.
Update on milestones, warnings and every five active minutes. A neutral
or negative answer is a complete result.

### Phase 6 budget and recovery

| Stage | Provisional active minutes | First inspection |
|---|---:|---|
| 6A. Inputs, smoke, timing and recovery | 20-30 | Motion and checkpoint parity |
| 6B. Proposal and oracle checks | 40-65 | Bias, covariance and risk |
| 6C. Development | 60-90 | Locked settings and warnings |
| 6D. Common anchors | 40-65 | Recoverable directional advantage |
| 6E. Paired closed loops | 80-125 | Fresh tracking contrasts |
| 6F. Sample equivalence | 60-95 | Matched-quality brackets |
| 6G. Exhibit and publication | 60-90 | Portable viewer and conclusion |
| **Working forecast** | **360-560** | **6 h to 9 h 20 min; 40 min reserve at the upper end** |

This replaces the pilot-only estimate for a full execution. Profile
batched float64 computation, exact moment sums, artifact I/O and viewer
validation. Reforecast after smoke and 6D. Do not fill spare hours for
their own sake. Keep **600 active minutes total across restarts**,
excluding coding and downtime. Reserve closeout time before starting
each block. If necessary reduce extra game checks, then thin the budget
grid symmetrically around 32, then use fewer complete paired blocks
(prefer at least 32 fresh replicas per regime). Preserve all regimes,
controls, numerical checks and uncertainty reporting. Decide reductions
by throughput alone, record omissions, and leave unfinished work
resumable rather than silently exceeding the ceiling.

**Assume the tower can lose power between any two writes.** Follow
[Recovery and the Notebook](#recovery-and-the-notebook) with a separate
Phase 6 ledger. Provide `start --resume`, status, graceful pause and
report-only commands with exact examples in the run guide. Resume must
not depend on a live terminal, editor, notebook state or graceful exit.

- Seed by panel, regime, replica, tick and randomness source, never worker
  order. The 6E and 6F fresh panel shares one namespace, including initial
  labels and motion. Use separate prefixes for states and action uniforms
  so neither a new method nor a different $m$ shifts subsequent draws.
  Persist the resolved config, input hashes, frozen development
  decisions, paired block manifest, tick cursor and named RNG states or
  deterministic keys. Include every learner, EMA numerator and mass,
  Kalman means/covariances, $q$, accumulated metrics and budget.
- Commit a consistent paired snapshot at least once per minute or use
  shorter deterministic replayable units. Flush and atomically publish
  on the same filesystem, retaining the previous valid generation.
  Heartbeat the active-time ledger separately; bound and charge any
  unrecorded tail conservatively, never the whole offline interval.
- On restart acquire an exclusive writer lock, validate inputs and
  sealed units, ignore torn temporaries and restore the last verified
  boundary. Replay only missing work. Never double-count labels or
  metrics, overwrite a sealed result or mix numerical versions. Rebuild
  the notebook from validated outputs, not vice versa.
- Before scaling, hard-stop a smoke worker mid-block and interrupt
  publication, then resume. Compare paired draws, gains, observer state,
  trajectories, selections and final summaries against uninterrupted
  execution; test repeated resume and mismatched-input rejection. Leave
  a short restart note with the exact command and remaining allowance.

### Phase 6 closeout

The separate `gain-v1` run completed in **15.1 active minutes** on CPU,
including the game checks, isolated rule timing and browser validation.
It retained all planned conditions, all six label budgets and 64 fresh
paired streams per regime. No phases of the original production were
recomputed. The forced-stop smoke restored the matched trajectories
exactly. See the [results notebook](plan25_results.ipynb) for the full
paired comparisons, sample curves and offline exhibit.

**An exploitable axis existed, but the matrix learner did not win.**
At the same anchors on the reversing line, the matrix oracle reduced
conditional risk by .00203 versus the scalar oracle. The causal matrix
recovered about 19% of that gap over its causal scalar comparator and
beat its shuffled-axis match. On fresh learner trajectories, however,
its primary D-B contrast was **+.00099 predictive KL**
(paired 95% interval **[+.00075, +.00122]**); positive is worse.
The D-E difference on the line still favored D, so the orientation
helped without making the whole gain rule better than B. At the
eight-label budget, some causal paths took very large steps before
their Fisher solves became unsupported. Those failures were retained,
not clipped out of the comparison. No 32-label confirmation path held
because of an invalid solve.

At matched quality against fixed $\pi$ at 32 labels per update, the
adaptive scalar saved about **15.4% [12.6%, 18.7%]** on the reversing
line and velocity Kalman saved **8.0% [6.8%, 9.5%]** on the spiral.
Their isolated learning time ratios were about 1.08 and 1.12 at those
equivalent budgets. These are separate regime-specific interpolations,
not evidence of a single selector that knows the regime. For D, the
line savings interval included zero and the spiral required about
76% more labels. The EMA and Kalman settings landed at the high ends
of their development grids, so conclusions are about the locked rules
and tested settings. The new offline bundle verifies the response
ellipses on desktop and phone and preserves all 19 earlier scene
packets byte-for-byte.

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
| 6. Original pilot only (superseded) | 1.00-3.00 | See the separate [full study budget](#phase-6-budget-and-recovery) |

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

## Phase 7: Free Flight: The Landscape

**Motivation.** In *Free Flight* we see a little of the landscape at the
end of learning. What did the glider travel through to get there? In
production-v1, the nearest point on the endpoint grid was on its boundary
for **835 of 1,001** featured policies, measured before projection. That
is a reason to explore beyond the patch, not evidence that a larger
grid would explain the journey.

Make a **new exhibit**, not a replacement. Follow a fresh gold path from
its first decision to its last update. At many positions ask the network
how it would fly if its weights changed a little *sideways* as well as
forward along training. Join these measurements into a ribbon. Compare a
window onto the predictions with a surface shaped to reproduce their local
distances. Let the viewer switch between the actual route and a smoother
reference landscape without ever rewriting the learner's history.

**Separate scope.** This phase depends on Phases 1 and 4, not the optional
Phase 6. Sol owns implementation, numerical choices within the design,
execution and publication after kickoff. Use a new run, scene and bundle
version. Keep the seven earlier demonstrations, their descriptions,
films and original sealed packages intact. No gain study or change to
the learning algorithm.

### 7A. Record the entire journey

- Repeat the locked Phase 4 full-actor protocol with new, named seeds:
  one featured learner and one independent cyan comparison, 1,000 updates
  of 32 complete episodes each. Choose roles before seeing the paths.
  Retain the Phase 1C film and diagnostic banks with verified identities,
  or regenerate them through the documented foundation on a fresh checkout.
  Keep a single fixed film bank for all four views.
- Save the ordered actor weights at initialization and **every** accepted
  update, plus both banks' predictions, clocks, training summaries and
  selected frozen-policy flights. Use the existing update callback and
  sparse resumable trainer checkpoints; no optimizer copy per vertex.
  Verify re-evaluated predictions, uninterrupted versus resumed traces,
  and that observing the weights does not change the run.
- First show the new recorded paths in a fixed view, their crossing rates
  and the cost of sampling a short strip near the beginning, middle and
  end. Profile both rendering strategies before scaling the mesh.

### 7B. Measure a surface along the path

The Phase 1C coordinates satisfy $\|Z_s\|^2=4\rho_s$ separately for
each state. The 512 triples live in the positive parts of 512 spheres,
coupled by the shared network. One trajectory does **not** identify a
unique surrounding surface. We choose a two-parameter family of nearby
policies and measure its geometry where regular. Neither the full policy
family nor the visible shape of a fold is the object whose curvature we
report.

Let $q(t)$ be a centerline in actor weights, $b(t)$ a transverse weight
direction and $u$ a signed offset. Define

$$
\Phi(t,u)=q(t)+u b(t),\qquad S(t,u)=Z(\Phi(t,u)),
\qquad J(\theta)=DZ(\theta).
$$

Use the **induced Fisher metric** throughout:

$$
D\Phi=[\,\dot q+u\dot b,\ b\,],\qquad
g=D\Phi^\top F_\rho(\Phi)D\Phi=(DS)^\top DS,\qquad
DS=J(\Phi)D\Phi .
$$

Evaluate the network at the displaced weights, including off the
centerline. Use two Jacobian-vector products per metric evaluation,
not stored full Fishers. The $u\dot b$ term matters when the frame turns.
Seek $b^\top F_\rho(q)b=1$ and $\dot q^\top F_\rho(q)b=0$. With
Fisher arc length along the centerline these give $g(t,0)=I_2$ on
regular, differentiable segments. The playback clock remains accepted
update number; save the map between clocks. Equal $u$ means equal
**local** transverse scale, not equal finite distance.

**Two centerlines, one recorded history.**

| Toggle | Construction | What remains gold |
|---|---|---|
| Observed | Pass through every saved weight vector in order. Start with piecewise linear segments, using one-sided derivatives at corners. | The actual policies lie on the centerline at their recorded updates. |
| Smoothed | Smooth the weights of this one run locally, pin the endpoints, then re-evaluate the network and construct a new frame and metric. | The original policies, which may now leave the surface. The trend is not an observed learner or a population mean. |

Sol may use direct adaptive sampling, local polynomial fits or splines.
Prefer the simplest stable option. Choose a smoothing span by comparing
a few scales for removal of short reversals versus displacement in full
prediction space. Record the rule, span, length change and residuals.
Do not smooth a rendered path or join unrelated 3D patches. Retain
holds in the clock; never infer a unit tangent from a zero step.

**Build the transverse field.** Recompute Phase 4's truncated Jacobian
factorization $J(q)\simeq U\Sigma V^\top$ at sampled anchors. Choose a
unit vector $r$ in the supported modes perpendicular to
$U^\top J(q)\dot q$ and lift $b=V\Sigma^{-1}r$. At a sharp corner
use both one-sided tangents as constraints for a shared cross-section
when supported. Favor nearby prediction movement and continuity of
$Ur$ with the previous transverse vector in the common prediction
coordinates, especially near singular-value ties. Align signs there.
Recheck both constraints with the actual Jacobian after interpolation.
This is a choice of frame, not a claim of parallel transport. Log
support, angle changes, lift norms and residuals. Refine where the frame
turns quickly; use a smaller strip or an explicit break where support
fails, not a ridge masquerading as information.

Start with a symmetric strip including $u=0$, about 17 stations across
and one row per update. Pilot several half-widths up to the Phase 4
scale of 0.18. Refine longitudinally and transversely where metric
variation, frame rotation or coarse/fine disagreement warrants it.
Use a common width where possible; disclose any taper, gap or discarded
area. Keep the raw trail visible in projection even across missing mesh.

### 7C. Two ways to see the same measurements

Build **both** strategies for **both** centerlines. For each centerline
share the sampled policies, connectivity and metric between strategies.
Switching views changes neither learning progress nor the probe law.

**Prediction projection.** Start with one whole-run orthonormal PCA
frame fitted to the featured recorded predictions. Freeze origin, basis,
signs and scale for both ribbons, gold and cyan. If the transverse
dimension disappears, compare a fixed frame also informed by the sampled
strip; document the choice. Report Phase 4 retention of squared offsets
and steps and the fraction of transverse motion retained. Never snap
either path onto the mesh.

**Metric reconstruction.** For a mesh edge with straight chart segment
$c_{ij}(s)$, measure its length on the chosen surface:

$$
d_{ij}=\int_0^1
\sqrt{\dot c_{ij}^\top g(c_{ij})\dot c_{ij}}\,ds.
$$

This is a prescribed edge length, not necessarily the shortest path.
Fit positions $x_i\in\mathbb R^3$ to reproduce these lengths, for example
by minimizing

$$
\sum_{ij}w_{ij}\left(\frac{\|x_i-x_j\|}{d_{ij}}-1\right)^2
+\lambda R_{\rm bend}(x).
$$

Start coarse, remove rigid-motion freedom, fit both axial directions
and one diagonal per cell, then refine. Hold the opposite diagonals
out for validation. Exclude zero-length edges from
ratios. Try a projected and an unfolded initialization if necessary.
Use a weak bending preference to resolve ambiguity, not to create
scenery. Check the trade against the unpenalized fit. A finite 3D chord
only approximates a short surface arc. An exact, globally nonintersecting
or unique reconstruction is **not** promised.

The observed reconstruction can carry gold at its recorded centerline
vertices. In the smoothed reconstruction give the trend a distinct,
neutral line and show the synchronized gold path in a small, separately
labeled projection or linked companion view. Cyan likewise belongs only
in prediction space. Do not invent 3D positions for off-surface policies.

### 7D. What survived the rendering?

1. Check $DS$ in float64 against direct differences of $S$ and $g$
   against the exact action-summed score calculation at independent
   regular points, including nonzero $u$ and a rotating-frame fixture.
   Target relative metric error below $10^{-5}$ away from singularities.
   Test a flat strip and the known Phase 2 saddle before interpreting
   learned geometry. Repeat selected measurements on the diagnostic
   bank with the same weight displacements.
2. For each view compare rendered versus measured local lengths and
   angles **before camera projection**. Include unused cell diagonals,
   interior directions and mesh refinement, not just fitted edges.
   Show median, 95th percentile and a spatial error map; flag degeneracy,
   sharp creases and self-intersections. Aim for under 5% median and
   15% 95th-percentile absolute relative length error on independent
   reconstruction checks. These are visual fidelity targets, not a
   theorem. If missed, refine or reduce width, then label remaining
   distortion and retain the projection as the reference.
3. Color by intrinsic Gaussian curvature only where stable. Estimate it
   from the measured surface in full prediction space, **never** the
   displayed mesh's apparent bends. For example, on smooth patches use
   the normal components $N_{ij}$ of $\partial_{ij}S$ orthogonal to
   both tangents and
   $K=(\langle N_{tt},N_{uu}\rangle-\|N_{tu}\|^2)/\det g$.
   Check sign and scale on the saddle and under refinement. Mask corners,
   rank loss and unstable regions. Prefer neutral shading to speculative
   color; a narrow or nearly flat landscape is a valid outcome.

### 7E. Exhibit and publication

Reveal the finely ruled surface with the gold learner, then pull back
slowly to show the journey in full. Preserve the dark Crosswind palette,
legible depth and a final still hold. Use a restrained, keyed diverging
scale for reliable signed curvature. Let the viewer reveal the complete
surface early and inspect it from a free camera.

- Add **Observed / Smoothed** and **Projection / Metric reconstruction**
  controls to this exhibit only. Preserve update, play/pause and camera
  mode on changes. Reframe incompatible coordinates without animating
  a fictitious transition. Keep a fixed-camera option, scrub and step.
- Open the exhibit notes in ordinary language: what the trail records,
  what a sideways step asks of the glider, and how to read this view.
  Follow with the chosen slice, induced metric, smoothing and measured
  display limitations. Adapt the text to the toggles. Do not repeat the
  original *Free Flight* game description.
- Package all four views for offline playback. Make one silent portrait
  cut of about 20 seconds, master and poster from the clearest qualified
  view, plus a fixed-camera comparison. Follow Phase 5's export, isolated
  replay and desktop/phone checks, including all toggles mid-playback
  and the original exhibits. If a reconstruction fails, show the
  diagnostic and available views rather than silently substituting one.
- Append to the existing notebook in phase order. Lead with the visual
  comparison, a short answer to **what shape can we trust?** and links
  to the viewer and films. Keep detailed diagnostics in linked artifacts.

### Additional active wall-clock forecast

The original production run took 23 active minutes. Repeated local
Jacobian analyses, mesh refinement and fitting the 3D metric are new;
they dominate the uncertainty, not another game simulation.

| Stage | Provisional minutes | First inspection |
|---|---:|---|
| 7A. Capture, smoke and profiling | 5-15 | Recorded path and pilot costs |
| 7B. Both measured strips | 10-40 | Alternate centerlines and frame stability |
| 7C. Projection and reconstruction | 10-60 | Four synchronized previews |
| 7D. Fidelity and curvature checks | 10-35 | Distortion maps and reliable color coverage |
| 7E. Viewer, films and replay | 10-30 | Portable exhibit and decoded cut |
| **Total, excluding coding and pauses** | **45-180** | **Reforecast after the first measured strips** |

Use a separate ledger and the existing recovery and live-notebook rules.
Profile a representative Jacobian block, strip, solver iteration and
export before committing to fine resolution. Report measured time,
memory and disk. Keep resumable chunks and preserve the last valid
viewer. Prioritize both strategies and verification over extra camera
edits. Record bounded repairs and continue independent work after a
warning. This forecast is not a charge against the closed production
budget or an instruction to run Phase 6.

### Phase 7 Closeout

`landscape-v1` completed in **22.9 active minutes**. It saved 1,001
accepted-weight positions per learner, including initialization, and
sampled two 1,001 by 17 ribbons. Their transverse half-width is 0.07 in
local Fisher units. The smoothed reference uses a Gaussian spread of
three updates in weight space with the endpoints pinned. The gold
learner went from 15.4% to 99.6% clean held-out crossings; this is an
art trajectory, not an algorithm comparison.

| Ribbon | Projection median / p95 | Final reconstruction median / p95 |
|---|---:|---:|
| Observed | 25.9% / 70.6% | 1.2% / 4.8% |
| Smoothed | 23.5% / 74.4% | 0.8% / 5.1% |

The errors are absolute relative length errors on the diagonal excluded
from the fit, before the camera. Unpenalized reconstruction missed the
p95 target at 16.9% and 18.1%. The separately preserved final fit uses a
weak bending penalty (0.005) on the same measured lengths. The withheld
diagonals guided this display choice; they are not a fresh confirmation.
The fold screen found nonadjacent intersections, so the figures describe
local distances, not a unique or globally faithful 3D shape. Curvature
passed refinement on 97.9% of the smoothed grid and was left uncolored
at the observed knots.

See the [notebook](plan25_results.ipynb) for the portable four-view
viewer, 20-second portrait cut, 1080p master, fixed-camera study and
diagnostics. The final viewer carries the earlier seven exhibits and was
checked on an isolated offline origin at desktop and phone sizes.
Training-disabled replay reproduced the public cut byte-for-byte.
The earlier runs, films and viewer release are unchanged. Phase 6
remains unrun.

## Phase 8: Free Flight: The Terrain

**Motivation.** Can we see the landscape even with the learner hidden?
Phase 7 preserved short distances surprisingly well, yet each reversal
of the learner made another turn in the ribbon. Smoothing the route
left much of that tangle intact. This time, fit **one broad surface to
the cloud of policies**, without asking it to follow the route. Then
put the recorded journey back into the picture. A return to a familiar
neighborhood should not create a second copy of the terrain.

Start with the part of the story where the glider learns to fly. In
the featured Phase 7 run, clean crossings averaged 15.6% over training
updates 1-25, 96.5% over 76-100 and 98.9% over 176-200. These are
**training** summaries, not new held-out evaluations. Make updates
**0-200** the main exhibit and let the viewer explore **0-1,000** too.
The longer view asks how much the learner keeps changing after it plays
well. Neither window is a stopping rule for training.

**Direction for Sol.** Make a new, separately versioned exhibit. Start
with **Acquisition / Quadratic / Projection** and a visible gold trail.
Keep the affine alternative, the complete run and both rendering
strategies. Preserve the earlier works and their sealed artifacts. This
phase reuses Phase 7; it does not require the optional Phase 6 study,
a new seed search or another learning experiment.

### 8A. Recover and check the cloud

Verify the manifests for the Phase 7 capture, actor definition, parameter
ordering, clocks, probe identities and normalization. Reproduce selected
stored predictions from the recorded weights, including updates 0, 200
and 1,000. Use the featured gold actor for fitting. Keep cyan independent;
never average or interpolate weights from separately initialized networks.
On a fresh checkout document how to regenerate the prerequisite capture
and both banks without rendering the previous films. Do not silently
substitute another trajectory for a missing or incompatible capture.

**Preliminary evidence, to reproduce.** A read-only diagnostic omitted
contiguous 20-update blocks, fitted each surface on the remaining points
and evaluated the network at the reconstructed weights. The percentages
are reductions in squared prediction error relative to the fit-set
mean prediction coordinates:

| Weight surface | Acquisition | Complete run |
|---|---:|---:|
| Affine | 89.1% | 66.8% |
| Quadratic | 91.8% | 69.9% |

These results motivate trying a much simpler shape. They do not measure
how much curvature is preserved, and they do not settle which picture is
better. Show a first contact sheet **without trails** before spending
time on cinematic exports.

### 8B. Fit one surface in two coordinates

For each period independently, let $Z_i=Z(\theta_i)$ be the Phase 1C
square-root predictions at each recorded position, including initialization.
Use equally weighted snapshots, their mean $\bar Z$ and the leading two
orthonormal principal directions $U$ of the centered predictions. Define

$$
c_i=(x_i,y_i)^\top=U^\top(Z_i-\bar Z),\qquad
h(x,y)=(1,x,y,x^2,xy,y^2)^\top .
$$

The affine fit uses just the first three entries of $h$. For each model
solve in float64 by QR or SVD, not normal equations:

$$
\widehat B=\arg\min_B\sum_i\|\theta_i-Bh(c_i)\|_2^2,\qquad
\Phi(c)=\widehat B h(c),\qquad S(c)=Z(\Phi(c)).
$$

Center and scale the design for conditioning if needed; save and apply
the same convention to derivatives. Save the basis, signs, singular
values, regression coefficients, rank and conditioning. Reuse the same
coordinates and domain across degrees within a period. Test invariance
to reordering snapshots up to basis conventions. Flag an effectively
one-dimensional cloud or an unsupported quadratic fit; prefer the
simpler qualified picture rather than inventing a second direction.

This regression minimizes **weight** error in the recorded network's
parameterization. Judge the result in **prediction** space. Even the
affine weight plane can be intrinsically curved after the network maps
it to policies. Conversely, six coefficients per weight do not guarantee
a useful fit. This is a chosen family of realizable policies, not a
unique recovery of the network's manifold. In general
$U^\top(S(c_i)-\bar Z)\ne c_i$: never force the fitted surface through
the observed predictions.

**Check the approximation.** For each period ending at $T$, withhold
updates $10+20j$ through $29+20j$ for each complete block (9 or 49
folds). Refit the mean, PCA and regression inside each fold. Encode
each withheld policy using its actual predictions in that fold's basis,
then decode it through the fitted weights and the real actor. Report

$$
R_{\rm rec}^2=1-
\frac{\sum_f\sum_{i\in H_f}\|Z_i-S_f(c_{if})\|^2}
     {\sum_f\sum_{i\in H_f}\|Z_i-\bar Z_{-f}\|^2}.
$$

Pool the sums, not the fold percentages. Show error over updates as well
as the pooled number; a few large early changes can dominate it. Repeat
the prediction check on the diagnostic bank using the **same decoded
weights**, not a new chart. This measures reconstruction given two
coordinates, not forecasting or generalization to independent learners.
Refit on the entire chosen period for display.

### 8C. Measure a broad patch

- Use a genuine two-dimensional grid, not time by transverse displacement.
  Start at 41 by 41 over the coordinate cloud's bounding box with about
  10% margin per side. Compare a wider frame and a refined mesh on the
  same patch. Keep original coordinate units; do not inflate a thin axis
  to fill the screen. Choose a legible extent with two supported tangent
  directions, not the extent that gives the most dramatic curvature.
- Mark where the data stop. Show the convex hull of recorded coordinates
  as a subtle optional boundary and fade the extrapolated margin. Inspect
  nearest-sample distances inside the hull too: interior holes are not
  evidence of visits. Distinguish extrapolation from invalid geometry.
  Evaluate the actual network even outside the hull. Mask rank loss,
  saturation that defeats the numerical checks and unresolved cells;
  do not bridge gaps or silently discard inconvenient observations.
- With $J=DZ$, use the Phase 7 metric and curvature checks on the new
  chart:

$$
D\Phi=\widehat B\,Dh,\qquad
g=D\Phi^\top F_\rho(\Phi)D\Phi
  =(J(\Phi)D\Phi)^\top(J(\Phi)D\Phi).
$$

Use analytic polynomial derivatives and two Jacobian-vector products;
include the second derivatives of the quadratic map when estimating
curvature. Cross-check off-grid points with direct differences and the
exact action-summed score metric. Retain the Phase 7 relative metric
target of $10^{-5}$ at regular points. Test a flat fixture, the Phase 2
saddle, a deliberately rank-deficient map and agreement under refinement.
Calculate Gaussian curvature on the measured prediction surface only.
Use a shared, restrained signed color scale with a key, masking unstable
estimates. Let a nearly flat surface look nearly flat.

### 8D. Trade some detail for clarity

**Projection.** Begin with the two prediction PCs and a third orthogonal
direction capturing the broad out-of-plane variation. Compare PC3 with
the leading residual direction of the sampled surfaces if useful. Fix
one frame per period for **both** degrees and all paths. Apply it to
actual $S(c)$ and recorded $Z_i$ alike. Do not replace the first two
projected surface coordinates with the input grid coordinates. Measure
retained movement, local distortion and folds. A visible separation
between gold and the terrain is part of the story.

**Metric reconstruction.** Reuse the Phase 7 edge integration and 3D
solver on the same mesh, with one cell diagonal held out. Compare the
unpenalized fit and the prior 0.005 weight with stronger bending
preferences (start at 0.05 and 0.5). Keep the penalty definition and
mesh resolution fixed within each comparison; check sensitivity on a
finer grid. Try a broad unfolded initialization as well as the prediction
projection. Avoid extra folds, not genuine broad changes in geometry.

Select the clearest view on a small contact sheet paired with measured
length and angle errors, crease counts and nonadjacent intersections.
Show median and 95th-percentile absolute relative length error on unused
diagonals. Keep Phase 7's 5% / 15% targets as **reference marks**, not
hard gates. A cleaner, more distorted rendering is welcome if labeled
as such. Record what was traded away versus the best local fit. Check
additional interior directions after selection; do not present tuning
checks as independent evidence. Keep the projection available if a
reconstruction is unusable.

**Do not confuse the two errors.** A surface may summarize the learner
well but display poorly in 3D, or display beautifully while missing much
of the learner. Report the blocked policy reconstruction and the 3D
metric distortion separately.

### 8E. Let the terrain stand on its own

Compose around the **whole surface**, visible from the start. Open with
a quiet, untraced view; bring in the gold journey, then leave time to
inspect the terrain again. Use fine, sparse rulings and a slow change
of angle. Keep the title, legend and controls clear of the mesh and
trail throughout the orbit, especially on a phone. Avoid an inset by
default. If showing game footage, identify its actual frozen checkpoint;
do not label the final Phase 7 flight as update 200.

| Viewer control | Behavior |
|---|---|
| **Acquisition / Complete run** | Switch between separately fitted 0-200 and 0-1,000 exhibits. Keep the accepted update when in range; otherwise stop at 200 and show the new clock. |
| **Affine / Quadratic** | Compare degrees on the same domain and recorded history, without moving the learner to improve the fit. |
| **Projection / Metric reconstruction** | Reframe the new coordinates without animating a fictitious deformation. Keep playback state and the selected update. |
| **Trail on / off** | Show or hide the trace, head and trail-specific labels without changing the surface. Cyan is optional and off by default. |

In projection, gold is always the actual recorded path. In metric
reconstruction the recorded policies generally have **no exact 3D
location**. Use a distinct neutral, explicitly labeled **fitted route**
through the chart at $c_i$, with a link back to the gold projection.
Evaluate the route on the same triangulation, breaking at invalid cells.
Do not draw cyan on that surface. Never smooth the actual gold trail to
make a demonstration look cleaner.

Provide all eight combinations in the offline viewer, with free and
fixed cameras, scrub, step and reset. Begin the exhibit notes with what a
lay viewer can see and why the learner may leave the terrain. Then give
the construction, the meaning of the faded boundary and the limitations
specific to this view. No repeat of the game tutorial. Deliver a silent
portrait cut of about 20 seconds, master, poster and a fixed-camera
companion showing the other rendering strategy. Use Phase 5's isolated
replay, decoded film and desktop/phone checks, including trail-off frames,
the 200-update boundary and preservation of earlier exhibits.

### Phase 8 forecast and handoff

| Stage | Provisional active minutes | First inspection |
|---|---:|---|
| 8A. Verify capture and profile | 2-5 | Input identity and recorded clocks |
| 8B. Fit surfaces and check omitted blocks | 2-8 | Approximation table and errors over time |
| 8C. Measure patches and refine | 5-25 | Trail-free geometry and support boundary |
| 8D. Compare both renderings | 5-20 | Clarity versus distortion contact sheet |
| 8E. Viewer, films and verification | 6-17 | Portable gallery and replay |
| **Total, excluding programming and pauses** | **20-75** | **Reforecast after the first complete patch** |

These estimates assume reuse of the sealed Phase 7 capture. The main
uncertainties are curvature refinement and sparse solves on wider grids.
Profile those before scaling up. Use a fresh ledger, named inputs,
verified resumable units and the existing recovery and live-notebook
rules. Give Sol latitude to adjust mesh density, margins, camera,
bending candidates and numerical methods with documented reasons. Do
not change the recorded path, probe law or acquisition window to rescue
a picture. Continue independent work after warnings.

Append a compact Phase 8 section to the results notebook. Lead with a
trail-free image beside the same view with gold, then the two separate
fidelity checks, links, measured costs and a plain-language conclusion.
Keep the full comparison gallery available without making the reader
scroll through every fit. Record any missing view explicitly. The final
artistic decision belongs to the owner.

### Phase 8 Closeout

`terrain-v1` finished in **11.2 active minutes**, reusing the Phase 7
policies and both probe banks. The blocked errors reproduced the
preliminary table above. On the independent diagnostic bank the
quadratic surface reduced squared prediction error relative to the
fit-set mean by **91.2%** in acquisition and **69.1%** across the complete
run. No weights were updated, and the gold trajectory was not smoothed.

For the acquisition quadratic sheet, the selected bend weight **0.05**
removed the intersections found in the unpenalized 41 by 41 fit. The
selected fit and its 61 by 61 reproduction had no detected nonadjacent
intersections. Their median / p95 absolute relative errors on unused
diagonals were **1.23% / 7.35%** and **1.26% / 7.42%** respectively.
The fixed prediction projection, by comparison, had **31.39% / 83.05%**
error on the base grid. These are mesh checks, not a claim of global
isometry. The fixed-camera reconstruction's fade to the final quiet
hold required moving the decoder's hold samples inside that interval;
the original encode passed without modification.

The [results notebook](plan25_results.ipynb) puts the trail-free and
traced views side by side and links the eight-mode offline gallery,
public projection film, 1080p master and fixed-camera reconstruction.
The isolated desktop and phone checks passed, the public film replay
was byte-identical, and all 11 prior scene packets were carried into the
new gallery byte-for-byte. The prior releases remain sealed.

## Phase 9: Free Flight: The Living Terrain

**Motivation.** How much of the landscape is really there? How much of
the journey is the particular luck of one learner? Let the viewer ask
both questions independently. Reveal finer structure in the fitted
family of policies while keeping the learner still. Then hold the terrain
fixed and watch the recorded learner and a low-noise reference leave
the same starting point. Their separation is a result, not a visual
target. Do not force them to meet, diverge or stay on the sheet.

The owner's preferred **Acquisition / Quadratic / Projection** is a
scientifically useful starting point. The Phase 8 acquisition quadratic
reduced blocked prediction error by 91.8% versus the fit-set mean. The
three-axis frame retained 95.1% of squared gold offsets from the endpoint
and 76.9% of squared steps. Neither statistic measures local isometry.
Even on the 704 of 1,600 cells with all four corners inside the coordinate
hull, median / p95 length errors on the unused diagonals were **14.5% /
61.7%** in projection and **1.1% / 6.5%** in metric reconstruction. Give
the reader a way to see that trade-off as the surface changes.

**Handoff.** Sol implements and supervises a separately versioned
interactive exhibit after kickoff. **Five active wall-clock hours total**
including validation and publication. Reuse the sealed inputs; do not
replace *The Terrain*, the Phase 6 gallery or any prior release.
This is an illustration of the locked reward learner, not a new gain,
LFU or performance comparison. Leave the mathematical overview unchanged.

### 9A. Recover the scene and time the expensive work

- Verify Phase 7's gold initial checkpoint (actor, critic, both Adam
  states and clock), recorded weights and predictions, frozen game,
  32-episode batch law, and both Phase 1C banks. Verify Phase 8's two
  windows, fitted coordinates, domains, frames, mesh conventions and
  affine/quadratic packets. Reproduce selected gold positions and the
  quadratic reference numbers above. Use named seeds for all new work.
- Keep **one** gold trajectory and **one** reference started at update
  zero. Acquisition is their prefix through 200; Complete runs through
  1,000. The two windows have different gold-fitted charts, not different
  initializations. No restarting white at a later gold checkpoint.
- Smoke-test a short reference, a smooth endpoint, an intermediate fit
  and a detailed fit through both displays. Profile real rollouts,
  gradient accumulation, one mesh and one reconstruction. Compare CPU
  batching with GPU only if useful. Publish measured cost and an updated
  allocation before scaling. Continue the geometry work independently
  if the reference needs repair.

### 9B. Estimate the learner's fluid dynamics

**Which flow?** The optimization objective does not uniquely prescribe a
path. The recorded actor and critic each took one clipped Adam step per
32 complete episodes, not a converged minimization at every update.
Use a small-step limit of **that training routine**, not natural gradient
flow, the authored Phase 3A spiral, an average of trained networks, or a
smoothed gold path. This is not the controlled LAN limit in the overview.

Let $Y$ contain actor and critic parameters and each optimizer's first
and second moments. At fixed $Y$, draw independent on-policy batches
$\xi$ from the locked game. For each parameter block $w$, let $g_w(Y,\xi)$
be its **loss gradient after clipping that block separately**, exactly
as in `crosswind/training.py`. Keep the original discount, time weights,
entropy term, detached pre-update baseline, critic targets, reductions
and clipping thresholds. The critic influences training, not the policy
Fisher. Define the conditional moments

$$
G_w(Y)=\mathbb E[g_w\mid Y],\qquad
H_w(Y)=\mathbb E[g_w^{\odot 2}\mid Y].
$$

Estimate both from the same $J$ independent **32-episode** batches at
the same frozen joint state. Vectorization is welcome; averaging the
unclipped gradients first, squaring their average, or stepping Adam
between batches changes the process. Preserve the within-batch noise
contribution to $H_w$. The drift of the moment state, not the mean of
separately normalized finite Adam steps, defines this reference.

Measure $t$ in original update units. For each block take the recorded
learning rate $\alpha$, Adam coefficients $\beta_i$, denominator
$\epsilon$ and rates $\gamma_i=-\log\beta_i$. With zero initial moments
the proposed joint deterministic limit is, componentwise,

$$
\begin{aligned}
\dot m &= \gamma_1(G_w(Y)-m), &
\dot v &= \gamma_2(H_w(Y)-v),\\
\widehat m(t)&=m(t)/(1-e^{-\gamma_1t}), &
\widehat v(t)&=v(t)/(1-e^{-\gamma_2t}),\\
\dot w &=-\alpha\,\widehat m(t)/
                 \big(\sqrt{\widehat v(t)}+\epsilon\big).
\end{aligned}
$$

This specifies the scaling: for step $h$ use $h\alpha$ and $\beta_i^h$
so both learning and memory have the same physical clock as $h$ falls.
With locally regular drift and bounded conditional noise, moment
increments have variance of order $h^2/J$ away from the initial boundary.
Treat this as a numerical fluid approximation, not a convergence theorem
about arbitrary neural training or the expected finite-step trajectory.

**Integrator.** Start with exponential moment updates at frozen $Y$,
e.g. $m^+=\beta_1^h m+(1-\beta_1^h)\widehat G_w$, analogously for
$v^+$ using the raw second moment. Update both parameter blocks using
the new moments bias-corrected at $t+h$. Use stable exponential differences,
never divide by zero at $t=0$, and keep epsilon outside the square root.
Accumulate moments in float64. At $h=1,J=1$ check against the existing
trainer on identical batches, including the first step, later updates,
clipping, bias correction and optimizer state. Test a known constant
gradient and a zero-mean noisy gradient with nonzero second moment.

**Qualify the white curve.** Profile first on acquisition. Start with
$J=8,16$ at $h=1$ and compare $h=1,1/2$ at fixed $J$. Use nested
draws and coupled episode randomness where possible, preserving
independence within each integration. Check an independent repeat of
the candidate reference. Increase $J$ or halve $h$ again if warranted
by the larger discrepancy and measured time. Record the effective
episode count, numerical steps and original update clock separately.
A finer solver uses more simulated data; white is not a matched-budget
competitor to gold.

At identical integer times compare paths in **full** $Z$ space, before
projection. Report RMS, p95 and endpoint differences, separately for
batch refinement, step refinement and independent replication. Normalize
by the window's RMS gold displacement from initialization; retain raw
units and flag a vanishing denominator. Check the diagnostic bank too.
Use RMS below 5% and p95 below 10% of that scale for each check as
provisional exhibit tolerances, not confidence bounds. Inspect early
transients and convergence trends; qualify each window separately.
Reserve **Estimated fluid flow** for a stable, checked approximation.
Otherwise label a numerically valid path **Estimated mean-dynamics
reference**, give its $J,h$ and unresolved checks, and do not attribute
gold-white separation solely to sampling noise. Prefer a qualified
acquisition reference to an unverified long one. End a partial reference
at its last valid tick; never extend it with gold.

### 9C. Reveal detail without changing the journey

For each window keep the Phase 8 gold-only coordinates $c_i$, chart
domain, signs, prediction-space frame and fixed probes. Neither white
nor cyan participates in fitting, projection selection or tuning the
surface. A different detail level changes the family of weights, not
the coordinate system, camera, data or clock.

Use one fixed, sufficiently smooth bivariate spline space containing all
total-degree-two polynomials. Fit the recorded **weights** by

$$
\widehat\Phi_\lambda=\arg\min_{\Phi}
\left\{\frac1n\sum_i\|\theta_i-\Phi(c_i)\|_2^2+
\frac{\lambda}{|\Omega|}\int_\Omega\|D^3\Phi(c)\|_F^2\,dc\right\},
\qquad S_\lambda(c)=Z(\widehat\Phi_\lambda(c)).
$$

Use the full third derivative tensor: squared contributions from
$xxx,xxy,xyy,yyy$ have weights $1,3,3,1$. Penalizing only the two pure
derivatives leaves unwanted mixed polynomials unpenalized. On a connected
rectangle the intended null space consists exactly of the six quadratic
terms from 8B. Verify this numerically. Use the sealed quadratic fit at
the smooth endpoint ($\lambda\to\infty$), **not** an ill-conditioned
huge penalty. Retain affine as a separate, inexpensive reference outside
the slider, remembering the last spline setting when switching back.

- Start with a modest tensor-product cubic B-spline basis with simple
  interior knots and continuous second derivatives. Freeze knots within
  a sweep. Document coordinate normalization, derivative units and
  penalty quadrature. Use a common chart scale or transform derivatives
  back to the original units. Factor the augmented least-squares system
  once per design/penalty and solve all weight columns in blocks by
  stable QR/SVD or equivalent. Log rank, conditioning and effective
  degrees of freedom. Test quadratic reproduction and mixed derivatives.
- Begin with about **16 measured stops** from quadratic to detailed,
  spaced by effective degrees of freedom or log penalty, not raw
  $\lambda$. Pilot the range on training geometry, ending before
  numerically unsupported interpolation. More detail need not be
  better. Keep levels with similar effective complexity comparable
  across windows, without implying equal raw penalties have that meaning.
- Repeat 8B's blocked reconstruction procedure per stop: refit mean,
  PCA, scaling, spline design and regression on the retained snapshots;
  never leak the omitted block into a fold. Evaluate through the real
  network and check the same decoded weights on the diagnostic bank.
  This is reconstruction from observed coordinates, not prediction of
  the next policy. Show the full curve, not just its maximum.

### 9D. Measure what each picture preserves

For every measured stop use 8C's grid, support convention, derivative
checks, curvature qualification and mesh validation. Recompute
$g_\lambda=(DS_\lambda)^\top DS_\lambda$ with the exact action-summed
policy Fisher. Include the spline's second derivatives. Check the
quadratic limit, representative knot neighborhoods and roughest stop
under refinement. Keep a shared signed curvature scale, marking unstable
or saturated regions. Color describes the measured policy surface, not
the apparent bends in the 3D rendering.

1. **Projection:** apply the unchanged three-axis map to the evaluated
   surface and to both actual prediction paths. It is legitimate for
   white or gold to leave the terrain. Report retained motion for each
   independently. Changing detail must leave both projected paths fixed.
2. **Metric reconstruction:** reuse 8D's solver and diagnostics. Align
   neighboring meshes by rigid pose for visual continuity, without
   stretching. Check folds, creases and intersections at every stop.
   Hold out the same diagonal orientation from fitting and candidate
   choice. If a level cannot be qualified, flag it explicitly and
   offer projection rather than silently substituting another surface.

**Geometry fidelity.** Place three compact, legible values beside the
detail slider, updated atomically with the displayed mesh:

| Readout | Definition |
|---|---|
| Prediction reconstruction | Phase 8B pooled blocked $R_{\rm rec}^2$, as a percentage, including negative results |
| Median length distortion | Median absolute relative 3D length error on unused diagonals in supported cells |
| 95th-percentile distortion | p95 of those same errors; lower is better |

Here **supported** means a regular cell with all four corners inside
the convex hull of that window's gold coordinates. Compare the 3D
diagonal chord to the integrated Fisher length along the corresponding
chart diagonal. Show valid / eligible counts and excluded regions;
never improve apparent fidelity by silently dropping cells. Give
whole-grid results and common-valid-cell comparisons in the report.
The hull can contain unvisited holes. Keep the faded extrapolation,
optional support boundary and nearest-sample diagnostic. A missing
number reads **Unavailable**, not zero. Switching rendering changes
distortion, not prediction reconstruction. Check the opening numerical
example against the sealed quadratic data before releasing the slider.

### 9E. The interactive exhibit

Open on **Acquisition / Projection**. Use the existing quadratic as
the visual baseline and safe default. Inspect a contact sheet with and
without trails at the same camera and scale. Prefer a nearby qualified
detail level only if it reveals coherent additional features while
preserving a clean silhouette, readable depth and credible fidelity.
Record the choice and its diagnostics. Do not chase peak reconstruction,
maximum roughness or dramatic separation of the two learners.

- Give **Gold: Recorded learner** and **White: Reference** independent
  visibility controls, both initially on when available. White's key
  must use the earned label from 9B. Allow a truly bare surface. Keep
  cyan optional and off. Preserve scrub position, playback and the
  free camera while adjusting detail. Keep Phase 8's window clamp,
  orbit, zoom, fixed view, single-step and reset.
- In metric mode neither learner generally has a unique location on the
  reconstructed sheet. Retain independent switches but explicitly
  label their distinct neutral traces **Fitted learner route** and
  **Fitted reference route**. Map each path's own encoded coordinates
  onto the displayed triangulation. Break outside the mesh and at invalid
  cells, distinguish extrapolation and report coverage. No snapping to
  the boundary, invented continuation or unmarked gold/white overlays.
- Precompute meshes, colors, masks, paths and readouts offline. Load
  adjacent stops on demand with a bounded cache. Prefer responsive
  measured stops to a heavy continuous morph. Any tween is presentation
  only: never interpolate scientific readouts, bridge invalid geometry
  or present an intermediate frame as a measured fit. Test rapid slider
  reversals for stale loads, memory growth, label overlap and dropped
  input on desktop and phone.
- Open the exhibit description in ordinary language, then explain the
  reference clock, why Adam matters, what the spline changes, and the
  difference between reconstruction and distortion. Publish a new
  portable gallery, preserving earlier packets, with a poster and
  comparison stills. Check isolated offline playback, camera, independent
  toggles, both windows and displays, every detail stop and legacy
  scenes. The interactive piece is the deliverable; no new film series
  is required.

### Phase 9 forecast and handoff

| Stage | Active minutes | First inspection |
|---|---:|---|
| 9A. Verify, smoke and profile | 5-15 | Reproduced positions, baseline readout and measured forecast |
| 9B. Joint reference and convergence | 55-140 | Gold and white at equal update times; refinement errors |
| 9C. Spline ladder and blocked checks | 5-20 | Detail versus reconstruction |
| 9D. Fisher geometry and both displays | 35-75 | Contact sheet, folds and distortion versus detail |
| 9E. Viewer, verification and report | 15-30 | Portable gallery and conclusion |
| **Working total** | **115-280** | **300-minute ceiling, including recovery and at least 20 minutes of contingency at the high estimate** |

These are planning estimates, excluding authoring and deliberate pauses.
Phase 7 captured two 1,000-update learners in about 110 seconds; a
Phase 8 coarse patch took about a minute. Neither measures a refined
joint flow or a spline ladder. Reforecast after the first acquisition
comparison and paired mesh. Protect publication time. If pressed, drop
extra solver candidates, reduce the number of intermediate stops and
prioritize acquisition convergence over extending white through 1,000.
Keep both windows of terrain, the affine and quadratic endpoints as
separate choices, both rendering strategies, honest qualification and
independent trail controls. Do not spend unused hours by default.

Follow [Recovery and the Notebook](#recovery-and-the-notebook). Use one
active-time ledger across restarts, verified immutable units per path
refinement and mesh, and explicit `--resume`. Save the joint state,
physical time, accepted samples, integration grid and named random
streams at atomic boundaries. Check interrupted versus uninterrupted
smoke results, including a lost worker during batch accumulation.
Allow Sol to repair numerical or viewer defects, change integration
and spline implementations within the defined estimands, and adapt
resolution to measured cost. Record consequential changes. Do not
alter the gold trajectory, game or probe law to rescue a picture.

Append a concise, live Phase 9 notebook section after the existing
exhibits. Start with a visual comparison and progress; show the two
convergence checks, the fidelity curves, recommended default, supporting
coverage, measured time and offline viewer link. End with what we can
trust about the terrain and reference separately. Leave a usable,
clearly labeled partial exhibit if a harder numerical check fails.

### Phase 9 closeout

`living-v1` completed in **80.1 active minutes**, including recovery,
concurrent mesh measurement, and final browser checks. No prior run,
game setting, or gold path was changed. The reference resumed cleanly
after a terminated worker and continued from its sealed physical-time
checkpoints. No GPU training or browser-side fitting was needed.

**White earns the estimated fluid-flow label in both windows.** At
16 original-size batches per state, the acquisition repeat exceeded
the tolerance, though step refinement passed. The production path uses
64 independent 32-episode batches per drift estimate and a half-update
integration step. The worst bank/check RMS and p95 errors were
**4.34% / 7.97%** for Acquisition and **4.37% / 6.36%** for Complete,
relative to gold's window-specific RMS displacement. These are
numerical agreement checks, not a confidence band or a LAN limit
for the recorded learner.

**Detail earned its place mainly in Complete.** The primary-bank
blocked reconstruction score increased from **69.9% to 74.5%** over
the Complete spline ladder; the diagnostic bank increased from 69.1%
to 73.5%. Acquisition remained near 92%. Retain
**Acquisition / Quadratic / Projection** as the opening view after the
fixed-camera comparison: the original silhouette is legible, leaves
room for both paths, and reduces blocked squared prediction error by
91.8% relative to the fit-set mean. The same quadratic had p95 supported
length distortion of 61.7% in projection and 6.5% in reconstruction.
The roughest Acquisition metric view failed its finer-grid check and
is explicitly unavailable; its projection remains available.

The [results notebook](plan25_results.ipynb) links the offline gallery,
fidelity curves, fixed-camera contact sheet and audit records. The
final ZIP has 16 measured stops per window plus separate Affine
references, 67 new scene packets, and all 20 earlier packets
byte-for-byte. The isolated desktop and phone checks passed.
