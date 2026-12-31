export const clamp = (v, low = 0, high = 1) => Math.max(low, Math.min(high, v));
export const lerp = (a, b, t) => a + (b - a) * t;
export const landscapeKeys = [
  'landscape-observed-projection', 'landscape-smoothed-projection',
  'landscape-observed-metric', 'landscape-smoothed-metric',
];
export const terrainDefault = 'terrain-acquisition-quadratic-projection';
export const terrainKeys = ['acquisition', 'complete'].flatMap(period =>
  ['affine', 'quadratic'].flatMap(degree =>
    ['projection', 'metric'].map(strategy => `terrain-${period}-${degree}-${strategy}`)));
export const terrainEnd = key => key.split('-')[1] === 'acquisition' ? 200 : 1000;
export const primaryTrack = scene => scene.tracks.find(t => t.role === 'learner') ?? scene.tracks[0];
export function sceneSampleTimes(scene) {
  if (scene.clockTimes) return scene.clockTimes;
  const track = primaryTrack(scene);
  return track.sampleTimes ?? track.times;
}
export const sceneClock = scene => [scene.duration, scene.intro ?? 0, scene.hold ?? 0, ...sceneSampleTimes(scene)];

export function sampleIndex(times, position) {
  let lo = 0, hi = times.length;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (times[mid] <= position) lo = mid + 1;
    else hi = mid;
  }
  return lo - 1;
}

export function filmClock(scene, seconds) {
  const intro = scene.intro ?? 0, hold = scene.hold ?? 0;
  const film = clamp(seconds / scene.duration);
  return {film, progress: clamp((seconds - intro) / (scene.duration - intro - hold))};
}

export function validateScene(scene) {
  const require = (ok, field) => { if (!ok) throw new Error(`Invalid scene: ${field}`); };
  const numeric = (x, len) => Array.isArray(x) && x.length === len && x.every(Number.isFinite);
  const vector = x => numeric(x, 3);
  const points = x => Array.isArray(x) && x.length && x.every(vector);
  const text = x => typeof x === 'string' && x.trim().length > 0;
  const times = (x, len) => numeric(x, len) && x[0] >= 0 && x.at(-1) <= 1 &&
    x.every((value, i) => !i || value > x[i - 1]);
  require(scene?.schema === 1, 'unsupported schema (expected 1)');
  require(scene.descriptionSections === undefined || (Array.isArray(scene.descriptionSections) &&
    scene.descriptionSections.every(section => section && text(section.heading) && text(section.text))),
    'description sections');
  require(text(scene.title) && text(scene.projection), 'title / projection');
  require(Number.isFinite(scene.duration) && scene.duration > 0, 'duration');
  require([scene.intro ?? 0, scene.hold ?? 0].every(v => Number.isFinite(v) && v >= 0) &&
    (scene.intro ?? 0) + (scene.hold ?? 0) < scene.duration, 'intro / hold');
  require(scene.up === undefined || (vector(scene.up) && Math.hypot(...scene.up) > 0), 'up');
  require(numeric(scene.shape, 2) && scene.shape.every(n => Number.isInteger(n) && n >= 2) &&
    points(scene.vertices) && scene.vertices.length === scene.shape[0] * scene.shape[1], 'mesh dimensions / vertices');
  const [rows, cols] = scene.shape;
  const grid = (x, r, c, test) => Array.isArray(x) && x.length === r &&
    x.every(row => Array.isArray(row) && row.length === c && row.every(test));
  const boolean = v => typeof v === 'boolean';
  require(scene.surfaceMask === undefined || grid(scene.surfaceMask, rows, cols, boolean), 'surfaceMask');
  require(scene.surfaceCellMask === undefined || grid(scene.surfaceCellMask, rows - 1, cols - 1, boolean), 'surfaceCellMask');
  require(scene.surfaceSupport === undefined || grid(scene.surfaceSupport, rows, cols, boolean), 'surfaceSupport');
  require(scene.surfaceCurvature === undefined || grid(scene.surfaceCurvature, rows, cols, v => v === null || Number.isFinite(v)),
    'surfaceCurvature');
  require(scene.clockTimes === undefined ||
    (Array.isArray(scene.clockTimes) && scene.clockTimes.length > 0 && times(scene.clockTimes, scene.clockTimes.length)), 'clockTimes');
  const range = scene.meta?.surfaceCurvatureRange;
  require(range === undefined || (Number.isFinite(range) && range > 0), 'meta.surfaceCurvatureRange');
  for (const [field, keys] of [['landscapeUnavailable', landscapeKeys], ['terrainUnavailable', terrainKeys]]) {
    const unavailable = scene.meta?.[field];
    require(unavailable === undefined || (unavailable && typeof unavailable === 'object' && !Array.isArray(unavailable) &&
      Object.entries(unavailable).every(([key, reason]) => keys.includes(key) && text(reason))), `meta.${field}`);
  }
  require(Array.isArray(scene.tracks) && scene.tracks.length, 'tracks');
  scene.tracks.forEach((track, i) => {
    require(text(track.label) && text(track.role) && points(track.points) && times(track.times, track.points.length), `track ${i}`);
    require(track.sampleTimes === undefined || (Array.isArray(track.sampleTimes) && track.sampleTimes.length > 0 &&
      times(track.sampleTimes, track.sampleTimes.length) && track.sampleTimes.every(t => track.times.includes(t))), `track ${i} sampleTimes`);
    require(track.breaks === undefined || (Array.isArray(track.breaks) && track.breaks.every(v =>
      Number.isInteger(v) && v > 0 && v < track.points.length)), `track ${i} breaks`);
    require(track.width === undefined || (Number.isFinite(track.width) && track.width > 0), `track ${i} width`);
    require(track.opacity === undefined || (Number.isFinite(track.opacity) && track.opacity >= 0 && track.opacity <= 1), `track ${i} opacity`);
  });
  if (scene.surfaceReveal !== undefined) {
    const samples = sceneSampleTimes(scene).length;
    const reveal = scene.surfaceReveal;
    require(numeric(reveal, rows) && reveal.every((v, i) =>
      Number.isInteger(v) && v >= 0 && v < samples && (!i || v >= reveal[i - 1])), 'surfaceReveal');
  }
  if (scene.contour) {
    const {points: loops, times: t} = scene.contour;
    require(Array.isArray(loops) && loops.length && loops.every(v => points(v) && v.length >= 3) && times(t, loops.length), 'contour');
  }
  if (scene.inset) {
    const {label, frames, times: t, bounds, windMax} = scene.inset;
    require(text(label) && Array.isArray(frames) && frames.length, 'inset label / frames');
    require(t === undefined || times(t, frames.length), 'inset times');
    require(bounds === undefined || (numeric(bounds, 2) && bounds[0] < bounds[1]), 'inset bounds');
    require(windMax === undefined || (Number.isFinite(windMax) && windMax > 0), 'inset windMax');
    require(frames.every((f, i) => [f.tick, f.x, f.velocity, f.wind, f.score].every(Number.isFinite) &&
      (!i || t || f.tick > frames[i - 1].tick) && Array.isArray(f.rings) &&
      f.rings.every(r => numeric(r, 3) && r[2] > 0)), 'inset frames');
  }
  require(scene.captions === undefined || (Array.isArray(scene.captions) && scene.captions.every((c, i) =>
    text(c.text) && Number.isFinite(c.start) && Number.isFinite(c.end) && c.start >= 0 && c.start < c.end && c.end <= 1 &&
    (!i || c.start >= scene.captions[i - 1].end))), 'captions');
  return scene;
}

export function validateLandscapeScene(scene, key) {
  if (scene.meta?.sceneKey !== undefined && scene.meta.sceneKey !== key) {
    throw new Error('Scene key does not match the requested landscape view');
  }
  const prohibited = key === 'landscape-smoothed-metric' ? ['learner', 'replica'] :
    key.endsWith('-metric') ? ['replica'] : [];
  if (scene.tracks.some(track => prohibited.includes(track.role))) {
    throw new Error('Off-surface recorded policies belong in Projection');
  }
  return scene;
}

export function validateTerrainScene(scene, key) {
  if (scene.meta?.sceneKey !== key) throw new Error('Scene key does not match the requested terrain view');
  if (scene.meta.period !== undefined && scene.meta.period !== key.split('-')[1]) {
    throw new Error('Scene period does not match the requested terrain view');
  }
  const times = scene.clockTimes;
  if (times?.length !== terrainEnd(key) + 1 || times[0] !== 0 || times.at(-1) !== 1) {
    throw new Error(`Terrain clockTimes must map updates 0 through ${terrainEnd(key)}`);
  }
  if (!scene.descriptionSections?.length) throw new Error('Terrain requires descriptionSections');
  const roles = scene.tracks.map(track => track.role);
  if (key.endsWith('-metric') ? roles.length !== 1 || roles[0] !== 'trend' :
    roles.filter(role => role === 'learner').length !== 1 || roles.length > 2 ||
    roles.some(role => !['learner', 'replica'].includes(role))) {
    throw new Error('Terrain Projection shows recorded policies; Metric reconstruction shows only the fitted route');
  }
  return scene;
}
