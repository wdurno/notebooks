import {createSurface, roleColor} from './surface.js';
import {createFlight} from './flight.js';
import {bindLiving, livingRoute, loadLiving, showFidelity} from './living.js';
import {clamp, filmClock, gainKey, landscapeKeys, sampleIndex, sceneClock, sceneSampleTimes, terrainDefault, terrainKeys,
  livingKey, validateLandscapeScene, validateScene, validateTerrainScene} from './scene.js';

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
  const living = livingRoute(location.pathname) ? await loadLiving(query.get('scene')) : null;
  const collection = !isExport && (landscapeKeys.includes(dir) || terrainKeys.includes(dir)) ? await loadViews(dir) : null;
  let input = living?.packet ?? (collection ? collection.scenes.get(collection.active) : await loadScene('./scene.json'));
  let view = living?.active ?? collection?.active ?? input.meta?.sceneKey;
  const terrain = Boolean(living) || terrainKeys.includes(view), landscape = landscapeKeys.includes(view), gain = input.kind === gainKey;
  const discrete = terrain || gain;
  if (!discrete && !landscape) view = null;
  // Give a standalone Terrain film a quiet opening and a final terrain-only hold.
  const quietIntro = terrain && !living && isExport ? Math.min(1, input.duration / 4) : 0;
  const quietOutro = terrain && !living && isExport ? Math.min(.5, input.duration / 4) : 0;
  if (terrain && !living && isExport && quietIntro + quietOutro < input.duration) {
    const intro = Math.max(input.intro ?? 0, quietIntro), hold = Math.max(input.hold ?? 0, quietOutro);
    if (intro + hold < input.duration) input = {...input, intro, hold};
  }
  document.body.classList.toggle('export', isExport);
  document.body.classList.toggle('whitelabel', query.get('whitelabel') === '1');
  document.body.classList.toggle('landscape', landscape);
  document.body.classList.toggle('terrain', terrain);
  document.body.classList.toggle('living', Boolean(living));
  document.body.classList.toggle('gain', gain);
  const layers = {sheet: true, replicas: true, contour: query.get('contour') !== '0',
    labels: query.get('labels') !== '0', captions: query.get('captions') !== '0', samples: query.get('samples') === '1',
    fullSurface: false, trail: true, cyan: false, gold: true, white: true,
    teacherTrail: true, scalarTrail: true, matrixTrail: true, responses: true};
  let sampleTimes, flight;
  let preferSurfaceTrails = true, onSurface = false;
  const cameraButtons = document.querySelectorAll('[data-camera]');
  let elapsed = 0, start = 0, origin = 0, playing = false, animation = 0, drawRequest = 0;
  let lastState;
  const surface = createSurface($('world'), () => {
    if (!playing && !drawRequest) drawRequest = requestAnimationFrame(() => { drawRequest = 0; draw(); });
  }, {exportMode: isExport});

  function showScene(preserveCamera = false) {
    const projectedTrails = living && !isExport && input.surfaceTracks;
    onSurface = Boolean(projectedTrails && (input.meta.rendering === 'metric' || preferSurfaceTrails));
    const displayed = onSurface ? {...input, tracks: projectedTrails} : input;
    surface.setScene(displayed, filmClock(input, elapsed).progress, living ? `${livingKey}-${view}` : view, {preserveCamera});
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
    const surfaceNote = {heading: 'On-surface trails', text: "These trails follow the measured triangles in the fitted coordinates, " +
      "not the policies’ original locations. They break at unresolved cells and fade outside the observed support."};
    showDescription(projectedTrails ? {...input, descriptionSections: [...input.descriptionSections, surfaceNote]} : input);
    showLegend(displayed, Boolean(view));
    $('reveal').hidden = terrain || !input.surfaceReveal;
    $('support-key').hidden = !terrain || !(input.surfaceSupport?.some(row => row.includes(false)) ||
      (living && displayed.tracks.some(track => track.extrapolated?.includes(true))));
    $('terrain-layers').hidden = !terrain || Boolean(living);
    $('cyan-trail').hidden = !terrain || !input.tracks.some(track => track.role === 'replica');
    $('gain-key').hidden = $('gain-layers').hidden = !gain;
    if (living) {
      $('living-layers').hidden = false;
      const toggle = $('living-surface-trails');
      toggle.hidden = !projectedTrails || input.meta.rendering !== 'projection';
      toggle.querySelector('input').checked = preferSurfaceTrails;
      for (const [control, role] of [['gold', 'learner'], ['white', 'fluid'], ['cyan', 'replica']]) {
        const label = $(`living-${control}`);
        const track = displayed.tracks.find(t => t.role === role);
        label.hidden = !track;
        if (!track) continue;
        label.querySelector('span').textContent = track.label;
        label.style.setProperty('--trail-ink', track.color ?? roleColor[role]);
      }
      const reference = input.tracks.find(track => track.role === 'fluid');
      const end = reference?.hideAfterEnd ? sampleIndex(sampleTimes, reference.times.at(-1) + 1e-12) : sampleTimes.length - 1;
      $('living-reference-end').hidden = end >= sampleTimes.length - 1;
      if (!$('living-reference-end').hidden) set('living-reference-end', `Reference available through update ${end}.`);
      showFidelity(displayed);
    }
    if (discrete) {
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
        const role = item.dataset.role;
        item.classList.toggle('trail-off', living ? !(role === 'replica' ? layers.cyan : role === 'fluid' ? layers.white :
          layers.gold) : !trail || (role === 'replica' && !layers.cyan));
      }
      $('projection-trail').hidden = !collection || !view.endsWith('-metric') || !trail;
    }
    surface.draw(progress, terrain ? {...layers, trail} : layers);
    $('curvature').hidden = !surface.curvatureVisible || !layers.labels;
    const index = sampleIndex(sampleTimes, progress + 1e-12);
    if (gain) {
      const axes = role => input.gainResponse[role][index]?.semiaxes
        .map(value => new Intl.NumberFormat('en', {maximumSignificantDigits: 3}).format(value)).join(' / ');
      set('gain-axes', index === sampleTimes.length - 1 ? 'Final checkpoint · No next update' :
        `B: ${axes('scalar')} · D: ${axes('matrix')}`);
      $('gain-key').hidden = !layers.responses || !layers.labels;
    }
    const position = view ? `Update ${Math.max(0, index)}` : `Sample ${Math.max(0, index + 1)}`;
    set('film-time', `${position} / ${sampleTimes.length - (view ? 1 : 0)}`);
    $('scrub').value = discrete ? Math.max(0, index) : Math.round(10000 * film);
    set('position', `${elapsed.toFixed(1)} s`);
    $('scrub').setAttribute('aria-valuetext', `${elapsed.toFixed(1)} seconds, ${position.toLowerCase()}`);
    lastState = {elapsed, progress, index, tick, playing, mode: surface.mode,
      camera: surface.cameraPosition(), heads: surface.heads(), segments: surface.segments()};
    if (input.surfaceReveal || view) Object.assign(lastState, {view, cameraZoom: surface.cameraZoom(),
      surfaceTriangles: surface.surfaceTriangles});
    if (gain) lastState.responses = surface.responses();
    if (living) Object.assign(lastState, {
      cameraTarget: surface.cameraTarget(), sceneCache: living.stats(), detail: input.meta.detail,
      fidelity: {...input.fidelity}, onSurface,
    });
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
    const seconds = discrete ? secondsAt(input, sampleTimes[value]) : input.duration * value / 10000;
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
  if (living) {
    $('variants').hidden = $('terrain-period').hidden = $('living-controls').hidden = false;
    $('centerlines').hidden = true;
    $('living-surface-trails').querySelector('input').addEventListener('change', event => {
      preferSurfaceTrails = event.target.checked;
      showScene(true);
      draw();
    });
    const clocks = new Map([[input.meta.period, sceneClock(input)]]);
    bindLiving(living, (packet, entry) => {
      const clock = sceneClock(packet);
      if (clocks.has(entry.period) && !sameClock(clocks.get(entry.period), clock)) {
        throw new Error('The accepted-update clock differs from other stops in this window');
      }
      clocks.set(entry.period, clock);
      if (input.meta.period !== entry.period) {
        const times = sceneSampleTimes(packet);
        const update = clamp(lastState.index, 0, times.length - 1);
        elapsed = secondsAt(packet, times[update]);
        if (playing) { origin = elapsed; start = performance.now(); }
      }
      input = packet;
      view = entry.id;
      showScene(true);
      draw();
    }, report);
  }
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
  setCamera(query.get('camera') ?? (discrete && !isExport ? 'free' : 'cinematic'));
  setPlaying(false);
  window.crosswind = {ready: true, seek, setCamera, state: () => lastState,
    get duration() { return input.duration; }, gpu: surface.gpu, get title() { return input.title; },
    ...(living && {cache: living.stats})};
}

mount().catch(error => {
  window.crosswind = {ready: false, error: String(error)};
  $('error').hidden = false;
  set('error', error.message);
  console.error(error);
});
