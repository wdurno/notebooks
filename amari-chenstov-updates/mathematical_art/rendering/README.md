# Crosswind renderer

Playback needs only a scene JSON, the bundled web assets, and a local HTTP
server. Export needs Python 3.11+, Playwright Chromium, and FFmpeg/FFprobe
with `libx264`. No model, dataset, audio, CDN, or Node runtime is used.

From the repository root:

```bash
python -m mathematical_art.rendering.render setup
python -m pip install -r mathematical_art/rendering/requirements.txt
python -m playwright install chromium
python -m mathematical_art.rendering.render serve path/to/scene.json
```

Open `http://127.0.0.1:8765/`. The server reads the scene once and serves a
short allowlist of files on loopback only. Use `--port` to select another
port. The first setup downloads checksum-pinned Three.js 0.180.0 (MIT) and
Lucide 0.544.0 (ISC and MIT); reuse the exact tarballs via `--three-archive`
and `--lucide-archive` for an offline install. Licenses are in `vendor/`.

Play, scrub, or step through accepted samples. Free camera supports drag,
wheel, right-drag, or one-finger orbit and two-finger pinch/pan. Fixed and
Cinema replay the authored view. Reset restores the authored camera. The
sliders menu independently toggles layers and sample-step display.

## Film export

```bash
python -m mathematical_art.rendering.render export path/to/scene.json path/to/new-output
python -m mathematical_art.rendering.render export path/to/scene.json path/to/new-teaching-output \
  --camera fixed --width 1080 --burn-captions --whitelabel
```

Default: portrait 720 x 1280, 30 fps, silent H.264 baseline with yuv420p
and fast start. Use `--browser /path/to/chrome` for a system-browser
override, `--software` for SwiftShader, and `--start`/`--frames` for a short
proof. `--whitelabel` hides the collection/brand masthead and replay bug,
not the work's title, path legend or projection qualification. Captions
are always supplied as a sidecar when present; `--burn-captions` includes
them in the picture. No export overwrites an existing directory. Pass
`--expected-scene-sha256` to reject a changed bundle before rendering.

Each completed export contains `film.mp4`, `poster.png`, `contact.png`
(decoded video frames), optional `captions.srt`, and `manifest.json` with
the scene hash, browser/rasterizer, export settings and sampled state.
The last `hold` seconds freeze both the gameplay and geometry clocks, as
well as the camera. A caption can still change over that interval if its
authored clock calls for it.

## Scene version 1

- Required: `schema:1`, `title`, `projection`, `duration` in seconds,
  row-major `vertices` (`[x,y,z]`), `shape:[rows,cols]`, and `tracks`.
  Optional: `subtitle`, `description`, `up` (default `+z`), `meta`, `intro`
  and `hold` in seconds. All axes use one world scale.
- Tracks: `label`, `role`, `points`, strictly increasing `times` in
  `[0,1]`, optional CSS `color`, `opacity` (`[0,1]`) and `width` (CSS px).
  Roles include `learner`, `teacher` or `fluid`, `replica`, and `population`.
  Optional `breaks` lists zero-based indices that start a new segment.
  `sampleTimes` is an optional subset of `times` for stepping across only
  accepted observations when additional lifted display samples are supplied.
  Exact tracks should be pre-lifted in the chart by the producer. The
  renderer adds no points to those tracks. Set `interpolate:true` only
  when linear display interpolation in the released coordinates is valid.
- `contour`: `times` and `points`, where each point array describes one
  closed loop. Every loop is supplied by the producer and held until the
  next supplied contour. No covariance is estimated by the viewer.
- `inset`: `label` naming the recorded checkpoint and `frames` with
  `tick`, `x`, `velocity`, `wind`, `score`, and `rings` entries of
  `[center,ticks_remaining,half_width]`. `bounds` defaults to `[-1,1]`.
  Optional `times` gives a nonuniform normalized frame clock; otherwise
  recorded ticks set the spacing. `clock:"track"` links replay to track
  progress instead of the active film clock. This is playback, not a new
  rollout or an inference about which data trained the model.
- Optional `captions` entries `{start,end,text}` use normalized *film*
  time and must not overlap. They replace the subtitle while visible.

An offline static package may put `index.html` and `scene.json` together
under each scene directory, with shared `assets/` and `vendor/` at the HTTP
root. Include the two vendor licenses. Serve the whole package root with
`python -m http.server --bind 127.0.0.1 --directory path/to/package`.

## Acceptance checks

```bash
python -m pytest -q mathematical_art/rendering/tests/test_rendering.py
```

Use `CROSSWIND_BROWSER=/path/to/chrome` for an alternate browser and set
`CROSSWIND_TEST_STILLS` to an existing directory to keep desktop and phone
screenshots. Browser tests require the pinned dependencies and local assets;
the export test also requires FFmpeg and FFprobe.
