import {createSurface, roleColor} from './surface.js';
import {createFlight} from './flight.js';
import {clamp, filmClock, sampleIndex, validateScene} from './scene.js';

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

async function mount() {
  const response = await fetch('./scene.json');
  if (!response.ok) throw new Error(`Cannot load scene JSON (${response.status})`);
  const input = validateScene(await response.json());
  document.title = input.title;
  document.body.classList.toggle('export', isExport);
  document.body.classList.toggle('whitelabel', query.get('whitelabel') === '1');
  set('title', input.title);
  set('subtitle', input.subtitle);
  set('projection', input.projection);
  const description = $('description');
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
  const clockName = typeof input.meta?.clock === 'string' ? input.meta.clock : input.meta?.clock?.label;
  if (clockName) set('foot-label', clockName);
  if (input.inset) set('flight-label', input.inset.label);
  else $('flight').hidden = true;
  const flight = input.inset && createFlight($('inset'), $('flight-score'), input.inset);

  const keys = new Set();
  for (const track of input.tracks) {
    const label = track.role === 'replica' ? (input.replicaLabel ?? 'Replicas') : track.label;
    if (keys.has(label)) continue;
    keys.add(label);
    const item = document.createElement('span');
    const swatch = document.createElement('i');
    swatch.style.setProperty('--ink', track.color ?? roleColor[track.role] ?? '#a6bbd5');
    item.append(swatch, label);
    $('legend').append(item);
  }
  const layers = {sheet: true, replicas: true, contour: query.get('contour') !== '0',
    labels: query.get('labels') !== '0', captions: query.get('captions') !== '0', samples: query.get('samples') === '1'};
  const sampleTrack = input.tracks.find(t => t.role === 'learner') ?? input.tracks[0];
  const sampleTimes = sampleTrack.sampleTimes ?? sampleTrack.times;
  const duration = input.duration, intro = input.intro ?? 0;
  const activeDuration = duration - intro - (input.hold ?? 0);
  const cameraButtons = document.querySelectorAll('[data-camera]');
  let elapsed = 0, start = 0, origin = 0, playing = false, animation = 0, drawRequest = 0;
  let lastState;
  const surface = createSurface($('world'), input, () => {
    if (!playing && !drawRequest) drawRequest = requestAnimationFrame(() => { drawRequest = 0; draw(); });
  }, {exportMode: isExport});

  function draw() {
    const {film, progress} = filmClock(input, elapsed);
    surface.draw(progress, layers);
    const insetProgress = input.inset?.clock === 'track' ? progress : clamp(elapsed / (duration - (input.hold ?? 0)));
    const tick = flight ? flight(insetProgress, layers.samples) : null;
    const caption = layers.captions && input.captions?.find(c => c.start <= film && (film < c.end || c.end === 1));
    if (caption) set('caption', caption.text);
    $('caption').hidden = !caption;
    $('portrait').classList.toggle('caption-on', Boolean(caption));
    document.body.classList.toggle('labels-off', !layers.labels);
    const index = sampleIndex(sampleTimes, progress + 1e-12);
    set('film-time', `Sample ${Math.max(0, index + 1)} / ${sampleTimes.length}`);
    $('scrub').value = Math.round(10000 * film);
    set('position', `${elapsed.toFixed(1)} s`);
    $('scrub').setAttribute('aria-valuetext', `${elapsed.toFixed(1)} seconds, sample ${Math.max(0, index + 1)}`);
    lastState = {elapsed, progress, index, tick, playing, mode: surface.mode,
      camera: surface.cameraPosition(), heads: surface.heads(), segments: surface.segments()};
    return lastState;
  }

  function seek(seconds) {
    if (!Number.isFinite(seconds)) throw new Error('Playback time must be finite');
    elapsed = clamp(seconds, 0, duration);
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
      if (elapsed === duration) elapsed = 0;
      origin = elapsed;
      start = performance.now();
      const loop = now => {
        elapsed = clamp(origin + (now - start) / 1000, 0, duration);
        if (elapsed === duration) setPlaying(false);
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
    seek(intro + times[next] * activeDuration);
  }

  $('play').addEventListener('click', () => setPlaying(!playing));
  function scrub(e) {
    const seconds = duration * Number(e.target.value) / 10000;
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
  setCamera(query.get('camera') ?? 'cinematic');
  setPlaying(false);
  window.crosswind = {ready: true, seek, setCamera, state: () => lastState,
    duration, gpu: surface.gpu, title: input.title};
}

mount().catch(error => {
  window.crosswind = {ready: false, error: String(error)};
  $('error').hidden = false;
  set('error', error.message);
  console.error(error);
});
