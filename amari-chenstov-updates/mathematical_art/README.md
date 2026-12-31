# Crosswind

Two silent short films about how a glider's policy changes. Start with
[the results notebook](plan25_results.ipynb) for the current gallery or
[Plan 25](plan25.md) for the geometry and the experimental design.

## On a fresh checkout

Use Python 3.12 or a compatible project environment with NumPy, SciPy,
PyTorch, Matplotlib, Pillow and nbformat. Install FFmpeg (with libx264)
and a recent Chromium or Chrome. Install the pinned export dependencies
and stage the pinned Three.js and Lucide assets once:

```sh
python -m pip install -r mathematical_art/rendering/requirements.txt
python -m mathematical_art.rendering.render setup
```

For an offline install pass the downloaded archives with `--three-archive`
and `--lucide-archive`; setup verifies their digests. The browser only
loads local files at playback. Pass `--browser /path/to/chromium` when
Chrome is not on the command path; without an explicit or discovered
browser the exporter uses Playwright's installed Chromium.

From the repository root:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m mathematical_art.run start --smoke
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m mathematical_art.run start
python -m mathematical_art.run status
python -m mathematical_art.run pause
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m mathematical_art.run start --resume
python -m mathematical_art.run report
python -m mathematical_art.run serve
```

`serve` prints a loopback URL for the viewer. The portable zip also has
instructions; it has no dependency on the Python experiment or any model.
A custom campaign uses `--run-id` and optionally `--cache` and `--config`;
use the same options when reopening it. `--numerics-only` runs through
scene serialization without a browser. Resume without that flag to
decode and publish video. Sealed video and numerical units are verified
before reuse, and phase-specific failures remain in their partial units.

`python -m mathematical_art.run package-viewer` publishes the current
viewer edition from sealed scenes without fitting, rendering video or
changing the original run ledger. Run `report` to link it in the notebook.

## Render a sealed scene without a model

Pick a `scene.json` under the campaign's `scenes` directory. For a new
export use a fresh destination; existing exports will not be overwritten.

```sh
python -m mathematical_art.rendering.render export path/to/scene.json path/to/new-export \
  --width 720 --camera fixed --burn-captions
```

Add `--expected-scene-sha256` with the recorded hash to make the exporter
reject stale inputs. Use `--camera cinematic` for the slow orbit and
`--no-contour` for a simpler public cut. The capture manifest records the
camera, scene hash, frame clock, encoder and browser.

The exact-surface paths use fixed-probe policy Fisher geometry. The
whole-network film uses a 3D projection of predictions, not a map of
all weights or a claim of intrinsic curvature. The directional adaptation
study is not invoked by the production command.

## Directional Adaptation

Phase 6 reuses the sealed `production-v1` base policy and probe banks.
It uses CPU float64 calculations and writes an independent run. From the
repository root, in the project Python environment:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m mathematical_art.gain_run start --smoke
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m mathematical_art.gain_run start
python -m mathematical_art.gain_run status
python -m mathematical_art.gain_run pause
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m mathematical_art.gain_run start --resume
python -m mathematical_art.gain_run report
python -m mathematical_art.gain_run serve
```

Use the same `--run-id`, `--cache`, and `--foundation-run` after a reboot.
`--through 6A` through `--through 6G` stop at completed milestones.
Resume verifies the sealed units and matched-stream cursor, then replays
only unfinished work. The report does not train models or repair artifacts.
Phase 6G reuses the sealed Phase 8 gallery to make a new offline bundle;
its adaptation ellipses show local response, not confidence regions.
To profile each rule separately, run through `--through 6F`, invoke
`python -m mathematical_art.gain_timing` with the same run and foundation
arguments, then resume through 6G. The profiling charges the same ledger
and does not modify the confirmation samples.

## Free Flight: The Landscape

Plan 25 Phase 7 is a separate campaign. It measures two ribbons around a
fresh full-network training run and makes both a fixed prediction
projection and a 3D fit to the ribbons' Fisher lengths. The gold trail
always refers to recorded weights. In Smoothed / Metric reconstruction,
use Projection to see the gold trail against that reference ribbon.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m mathematical_art.landscape_run start --smoke
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m mathematical_art.landscape_run start
python -m mathematical_art.landscape_run status
python -m mathematical_art.landscape_run pause
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m mathematical_art.landscape_run start --resume
python -m mathematical_art.landscape_run serve
```

The Landscape viewer defaults to loopback port 8767. It can also be
unpacked and served on its own using the instructions in the ZIP.
No model or learning code is needed for playback. For an early numerical
inspection, use `start --through geometry`, then `start --resume` to
resume. Use the same run ID, config and foundation run when resuming.
The launch reuses the verified Plan 25 probe banks when present and
otherwise regenerates them. Earlier exhibits are included in the new ZIP
when their sealed scenes are present; their original ZIP is unchanged.

## Free Flight: The Terrain

Phase 8 uses the sealed Phase 7 policy capture to fit a broad, smooth
surface. It does not run learning again. Use the same numerical thread
settings as above, and keep the actor and probe identities fixed:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m mathematical_art.terrain_run start
python -m mathematical_art.terrain_run status
python -m mathematical_art.terrain_run pause
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m mathematical_art.terrain_run start --resume
python -m mathematical_art.terrain_run serve
```

Use `start --through geometry` or `start --through viewer` for an
inspectable milestone. The Terrain viewer uses port 8768 by default.
Its ZIP works offline, including any earlier sealed scenes present.

On a fresh checkout, recreate the two numerical prerequisites with
the original defaults, without exporting any previous work:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m mathematical_art.run start --numerics-only --through foundation
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m mathematical_art.landscape_run start --through capture
```

For existing campaigns pass `--resume` instead of starting a new
campaign with the same ID. `--foundation-run` and `--landscape-run`
can name other sealed inputs; incompatible banks and actors are
rejected before fitting.

## Free Flight: The Living Terrain

Phase 9 adds a measured spline detail dial and an Adam-aware learning
reference on the same gold trajectory. It requires the sealed Phase 7
capture, Phase 8 terrain, and the Phase 6 gallery (which carries the
earlier exhibits). The new release does not alter any of them.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m mathematical_art.living_run start --smoke --through acquisition
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m mathematical_art.living_run start
python -m mathematical_art.living_run status
python -m mathematical_art.living_run pause
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m mathematical_art.living_run start --resume
python -m mathematical_art.living_run report
python -m mathematical_art.living_run serve
```

Use the same run ID and input campaign IDs on restart. Flow workers
checkpoint the joint optimizer at numerical-step boundaries and
resume from the last verified step. Terrain workers reuse sealed
meshes; an interrupted mesh restarts at that mesh, not the sweep.
`--through scenes` stops before browser verification. The viewer uses
port 8770 by default; its ZIP contains the measured stops and assets for
offline playback. White's label reports the qualified convergence level
for the selected window, not a claim that gold's variation is only noise.
The interactive desktop view is wider; mobile and export retain the
portrait layout. Living Terrain opens with **On-surface trails** checked.
In Projection, uncheck it to see the original paths. Metric reconstruction
only shows fitted routes. For a sealed run,
`python -m mathematical_art.living_run package-viewer` publishes the
trails from the existing meshes and coordinates without refitting.
