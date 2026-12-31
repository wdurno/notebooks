import {createSurface, roleColor} from './surface.js';
import {createFlight} from './flight.js';
import {clamp, filmClock, landscapeKeys, sampleIndex, sceneClock, sceneSampleTimes, terrainDefault, terrainKeys,
  validateLandscapeScene, validateScene, validateTerrainScene} from './scene.js';

const $ = id => document.getElementById(id);
const query = new URLSearchParams(location.search);
const isExport = query.get('export') === '1';
const set = (id, value) => { $(id).textContent = value ?? ''; };
const icon = (element, name) => {
  const img = document.createElement('img');
  img.src = new URL(`../vendor/lucide/icons/${name}.svg`, import.meta.url);
  img.alt = '';
  element.replaceChildren(img);
};

const periodKey = key => key.split('-')[1];
const landscapeLabel = key => key.includes('-smoothed-') ? 'Smoothed' : 'Observed';
const terrainLabel = key => {
  const [, period, degree] = key.split('-');
  return `${period === 'complete' ? 'Complete run' : 'Acquisition'} / ${degree === 'affine' ? 'Affine' : 'Quadratic'}`;
};
const viewLabel = key => `${terrainKeys.includes(key) ? terrainLabel(key) : landscapeLabel(key)} / ${key.endsWith('-metric') ?
  'Metric reconstruction' : 'Projection'}`;
const projectionKey = key => key.replace(/-metric$/, '-projection');
const viewURL = key => new URL(`../${key}/`, location.href);
const sameClock = (a, b) => a.length === b.length && a.every((t, i) => t === b[i]);
const secondsAt = (scene, time) => (scene.intro ?? 0) + time * (scene.duration - (scene.intro ?? 0) - (scene.hold ?? 0));

async function loadScene(url, key) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`Cannot load scene JSON (${response.status})`);
  const scene = validateScene(await response.json());
  const view = key ?? scene.meta?.sceneKey;
  if (terrainKeys.includes(view)) return validateTerrainScene(scene, view);
  return landscapeKeys.includes(view) ? validateLandscapeScene(scene, view) : scene;
}

async function loadViews(requested) {
  const terrain = terrainKeys.includes(requested);
  const keys = terrain ? terrainKeys : landscapeKeys;
  const unavailable = terrain ? 'terrainUnavailable' : 'landscapeUnavailable';
  const scenes = new Map(), failures = new Map();
  async function load(key) {
    const reason = scenes.get(requested)?.meta?.[unavailable]?.[key];
    if (reason) { failures.set(key, reason); return; }
    try {
      scenes.set(key, await loadScene(new URL('scene.json', viewURL(key)), key));
    } catch (error) {
      failures.set(key, error.message);
    }
  }
  await load(requested);
  await Promise.all(keys.filter(key => key !== requested).map(load));
  const active = [requested, projectionKey(requested), ...(terrain ? [terrainDefault] : []), ...keys]
    .find(key => scenes.has(key));
  if (!active) throw new Error(`${viewLabel(requested)} unavailable: ${failures.get(requested)}. No other views could be loaded.`);
  const reference = scenes.get(active);
  const groups = terrain ? ['acquisition', 'complete'] : [null];
  for (const period of groups) {
    const group = keys.filter(key => scenes.has(key) && (!period || periodKey(key) === period));
    const readClock = terrain ? sceneSampleTimes : sceneClock;
    const clock = readClock(scenes.get(group.includes(active) ? active : group[0]) ?? reference);
    for (const key of group) {
      if (!sameClock(clock, readClock(scenes.get(key)))) {
        scenes.delete(key);
        failures.set(key, 'The accepted-update clock differs from this exhibit.');
      }
    }
  }
  for (const [key, reason] of Object.entries(reference.meta?.[unavailable] ?? {})) {
    if (!scenes.has(key)) failures.set(key, reason);
  }
  return {scenes, failures, active};
}

function showDescription(input) {
  const description = $('description');
  description.replaceChildren();
  if (input.descriptionSections?.length) {
    for (const {heading, text} of input.descriptionSections) {
      const title = document.createElement('h2');
      title.textContent = heading;
      const paragraph = document.createElement('p');
      paragraph.textContent = text;
      description.append(title, paragraph);
    }
  } else {
    description.textContent = input.description ?? '';
  }
}

function showLegend(input, landscape) {
  const legend = $('legend');
  legend.replaceChildren();
  const keys = new Set();
  for (const track of input.tracks) {
    const label = track.role === 'replica' ? (input.replicaLabel ?? (landscape ? track.label : 'Replicas')) : track.label;
    if (keys.has(label)) continue;
    keys.add(label);
    const item = document.createElement('span');
    item.dataset.role = track.role;
    const swatch = document.createElement('i');
    swatch.style.setProperty('--ink', track.color ?? roleColor[track.role] ?? '#a6bbd5');
    item.append(swatch, label);
    legend.append(item);
  }
}

async function mount() {
  const dir = location.pathname.replace(/(?:\/index\.html|\/)$/, '').split('/').at(-1);
  const collection = !isExport && (landscapeKeys.includes(dir) || terrainKeys.includes(dir)) ? await loadViews(dir) : null;
  let input = collection ? collection.scenes.get(collection.active) : await loadScene('./scene.json');
  let view = collection?.active ?? input.meta?.sceneKey;
  const terrain = terrainKeys.includes(view), landscape = landscapeKeys.includes(view);
  if (!terrain && !landscape) view = null;
  // Give a standalone Terrain film a quiet opening and a final terrain-only hold.
  const quietIntro = terrain && isExport ? Math.min(1, input.duration / 4) : 0;
  const quietOutro = terrain && isExport ? Math.min(.5, input.duration / 4) : 0;
  if (terrain && isExport && quietIntro + quietOutro < input.duration) {
    const intro = Math.max(input.intro ?? 0, quietIntro), hold = Math.max(input.hold ?? 0, quietOutro);
    if (intro + hold < input.duration) input = {...input, intro, hold};
  }
  document.body.classList.toggle('export', isExport);
  document.body.classList.toggle('whitelabel', query.get('whitelabel') === '1');
  document.body.classList.toggle('landscape', landscape);
  document.body.classList.toggle('terrain', terrain);
  const layers = {sheet: true, replicas: true, contour: query.get('contour') !== '0',
    labels: query.get('labels') !== '0', captions: query.get('captions') !== '0', samples: query.get('samples') === '1',
    fullSurface: false, trail: true, cyan: false};
  let sampleTimes, flight;
  const cameraButtons = document.querySelectorAll('[data-camera]');
  let elapsed = 0, start = 0, origin = 0, playing = false, animation = 0, drawRequest = 0;
  let lastState;
  const surface = createSurface($('world'), () => {
    if (!playing && !drawRequest) drawRequest = requestAnimationFrame(() => { drawRequest = 0; draw(); });
  }, {exportMode: isExport});

  function showScene() {
    surface.setScene(input, filmClock(input, elapsed).progress, view);
    sampleTimes = sceneSampleTimes(input);
    document.title = input.title;
    set('title', input.title);
    set('subtitle', input.subtitle);
    set('projection', input.projection);
    const clock = input.meta?.clock;
    set('foot-label', (typeof clock === 'string' ? clock : clock?.label) ?? 'Policy trajectories');
    $('flight').hidden = !input.inset;
    $('portrait').classList.toggle('flight-on', Boolean(input.inset));
    set('flight-label', input.inset?.label);
    flight = input.inset && createFlight($('inset'), $('flight-score'), input.inset);
    showDescription(input);
    showLegend(input, Boolean(view));
    $('reveal').hidden = terrain || !input.surfaceReveal;
    $('support-key').hidden = !terrain || !input.surfaceSupport?.some(row => row.includes(false));
    $('terrain-layers').hidden = !terrain;
    $('cyan-trail').hidden = !terrain || !input.tracks.some(track => track.role === 'replica');
    if (terrain) {
      $('scrub').max = sampleTimes.length - 1;
      $('scrub').setAttribute('aria-label', 'Scrub updates');
      $('curvature').hidden = surface.curvatureRange === null || !layers.labels;
    }
    if (surface.curvatureRange !== null) {
      const range = surface.curvatureRange;
      const notation = range < .001 || range >= 1e4 ? 'scientific' : 'standard';
      const limit = new Intl.NumberFormat('en', {maximumSignificantDigits: 3, notation}).format(range);
      set('curvature-low', `−${limit}`);
      set('curvature-high', `+${limit}`);
    }
  }

  function report(message) {
    $('view-status').hidden = !message;
    set('view-status', message);
  }
  const variants = document.querySelectorAll(terrain ? '[data-period], [data-degree], [data-strategy]' :
    '[data-centerline], [data-strategy]');
  function variantKey({period, degree, centerline, strategy}) {
    const parts = view.split('-');
    return terrain ? `terrain-${period ?? parts[1]}-${degree ?? parts[2]}-${strategy ?? parts[3]}` :
      `landscape-${centerline ?? parts[1]}-${strategy ?? parts[2]}`;
  }
  function updateVariants() {
    for (const button of variants) {
      const key = variantKey(button.dataset);
      button.setAttribute('aria-pressed', String(key === view));
      button.toggleAttribute('data-unavailable', !collection.scenes.has(key));
      button.title = collection.failures.get(key) ?? '';
    }
    $('projection-trail').hidden = !view.endsWith('-metric') || (terrain && !layers.trail);
  }
  function replaceURL(key) {
    const url = viewURL(key);
    url.search = location.search;
    url.hash = location.hash;
    history.replaceState(null, '', url);
  }
  function switchView(key) {
    const scene = collection.scenes.get(key);
    if (!scene) {
      report(`${viewLabel(key)} unavailable: ${collection.failures.get(key)}`);
      return lastState;
    }
    if (key !== view) {
      if (terrain && (periodKey(key) !== periodKey(view) || !sameClock(sceneClock(input), sceneClock(scene)))) {
        const times = sceneSampleTimes(scene);
        const update = clamp(lastState.index, 0, times.length - 1);
        elapsed = secondsAt(scene, times[update]);
        if (playing) { origin = elapsed; start = performance.now(); }
      }
      input = scene;
      view = key;
      showScene();
      updateVariants();
      replaceURL(key);
    }
    report('');
    return draw();
  }

  function draw() {
    const duration = input.duration;
    const {film, progress} = filmClock(input, elapsed);
    const trail = layers.trail && (!isExport || (elapsed >= quietIntro && elapsed < duration - quietOutro));
    const insetProgress = input.inset?.clock === 'track' ? progress : clamp(elapsed / (duration - (input.hold ?? 0)));
    const tick = flight ? flight(insetProgress, layers.samples) : null;
    const caption = layers.captions && input.captions?.find(c => c.start <= film && (film < c.end || c.end === 1));
    if (caption) set('caption', caption.text);
    $('caption').hidden = !caption;
    $('portrait').classList.toggle('caption-on', Boolean(caption));
    document.body.classList.toggle('labels-off', !layers.labels);
    if (terrain) {
      for (const item of $('legend').children) {
        item.classList.toggle('trail-off', !trail || (item.dataset.role === 'replica' && !layers.cyan));
      }
      $('projection-trail').hidden = !collection || !view.endsWith('-metric') || !trail;
    }
    surface.draw(progress, terrain ? {...layers, trail} : layers);
    $('curvature').hidden = !surface.curvatureVisible || !layers.labels;
    const index = sampleIndex(sampleTimes, progress + 1e-12);
    const position = view ? `Update ${Math.max(0, index)}` : `Sample ${Math.max(0, index + 1)}`;
    set('film-time', `${position} / ${sampleTimes.length - (view ? 1 : 0)}`);
    $('scrub').value = terrain ? Math.max(0, index) : Math.round(10000 * film);
    set('position', `${elapsed.toFixed(1)} s`);
    $('scrub').setAttribute('aria-valuetext', `${elapsed.toFixed(1)} seconds, ${position.toLowerCase()}`);
    lastState = {elapsed, progress, index, tick, playing, mode: surface.mode,
      camera: surface.cameraPosition(), heads: surface.heads(), segments: surface.segments()};
    if (input.surfaceReveal || view) Object.assign(lastState, {view, cameraZoom: surface.cameraZoom(),
      surfaceTriangles: surface.surfaceTriangles});
    return lastState;
  }

  function seek(seconds) {
    if (!Number.isFinite(seconds)) throw new Error('Playback time must be finite');
    elapsed = clamp(seconds, 0, input.duration);
    if (playing) { origin = elapsed; start = performance.now(); }
    return draw();
  }
  function setPlaying(value) {
    playing = value;
    const control = $('play');
    const label = value ? 'Pause' : 'Play';
    control.title = label;
    control.setAttribute('aria-label', label);
    icon(control, label.toLowerCase());
    cancelAnimationFrame(animation);
    if (value) {
      if (elapsed === input.duration) elapsed = 0;
      origin = elapsed;
      start = performance.now();
      const loop = now => {
        elapsed = clamp(origin + (now - start) / 1000, 0, input.duration);
        if (elapsed === input.duration) setPlaying(false);
        else { draw(); animation = requestAnimationFrame(loop); }
      };
      animation = requestAnimationFrame(loop);
    }
    draw();
  }
  function setCamera(mode) {
    surface.setMode(mode);
    cameraButtons.forEach(b => b.setAttribute('aria-pressed', String(b.dataset.camera === surface.mode)));
    draw();
  }
  function step(direction) {
    setPlaying(false);
    const p = filmClock(input, elapsed).progress;
    const times = sampleTimes;
    const index = sampleIndex(times, p + 1e-12);
    const exact = Math.abs(times[index] - p) < 1e-12;
    const next = clamp(index + (direction > 0 ? 1 : exact ? -1 : 0), 0, times.length - 1);
    seek(secondsAt(input, times[next]));
  }

  $('play').addEventListener('click', () => setPlaying(!playing));
  function scrub(e) {
    const value = Number(e.target.value);
    const seconds = terrain ? secondsAt(input, sampleTimes[value]) : input.duration * value / 10000;
    if (playing) setPlaying(false);
    seek(seconds);
  }
  $('scrub').addEventListener('input', scrub);
  $('scrub').addEventListener('change', scrub);
  $('prev').addEventListener('click', () => step(-1));
  $('next').addEventListener('click', () => step(1));
  $('reset').addEventListener('click', () => { surface.reset(); draw(); });
  cameraButtons.forEach(b => b.addEventListener('click', () => setCamera(b.dataset.camera)));
  document.querySelectorAll('[data-layer]').forEach(control => {
    control.checked = layers[control.dataset.layer];
    control.addEventListener('change', () => { layers[control.dataset.layer] = control.checked; draw(); });
  });
  icon($('prev'), 'skip-back');
  icon($('next'), 'skip-forward');
  icon($('reset'), 'rotate-ccw');
  icon($('layers').querySelector('summary'), 'sliders-horizontal');
  showScene();
  if (collection) {
    $('variants').hidden = false;
    $('terrain-period').hidden = $('terrain-degree').hidden = !terrain;
    $('centerlines').hidden = terrain;
    updateVariants();
    for (const button of variants) button.addEventListener('click', () => switchView(variantKey(button.dataset)));
    $('projection-trail').addEventListener('click', () => {
      const state = switchView(projectionKey(view));
      if (state.view.endsWith('-projection')) document.querySelector('[data-strategy="projection"]').focus();
    });
    if (view !== dir) {
      report(`${viewLabel(dir)} unavailable: ${collection.failures.get(dir)} Showing ${viewLabel(view)}.`);
      replaceURL(view);
    }
  }
  setCamera(query.get('camera') ?? (terrain && !isExport ? 'free' : 'cinematic'));
  setPlaying(false);
  window.crosswind = {ready: true, seek, setCamera, state: () => lastState,
    get duration() { return input.duration; }, gpu: surface.gpu, get title() { return input.title; }};
}

mount().catch(error => {
  window.crosswind = {ready: false, error: String(error)};
  $('error').hidden = false;
  set('error', error.message);
  console.error(error);
});
