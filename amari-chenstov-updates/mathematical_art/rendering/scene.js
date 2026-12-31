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
export const gainKey = 'directional-adaptation';
export const livingKey = 'living-terrain';
export const livingPeriods = ['acquisition', 'complete'];
export const livingMethods = ['projection', 'metric'];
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
  require(scene.kind === undefined || scene.kind === gainKey, 'unsupported kind');
  if (scene.kind === gainKey || scene.meta?.sceneKey === gainKey) {
    const clock = scene.clockTimes, gain = scene.gainResponse;
    require(scene.kind === gainKey && scene.meta?.sceneKey === gainKey, 'gain exhibit identity');
    require(clock?.length >= 2 && clock[0] === 0 && clock.at(-1) === 1, 'gain exhibit clock');
    require(scene.descriptionSections?.length, 'gain exhibit description');
    require(scene.tracks.length === 3 && scene.tracks.every((track, i) =>
      track.role === ['teacher', 'scalar', 'matrix'][i] && track.times.length === clock.length &&
      track.times.every((t, j) => t === clock[j])), 'gain exhibit paired paths');
    require(Number.isFinite(gain?.radius) && gain.radius > 0, 'gain exhibit scale');
    const basis = v => Array.isArray(v) && v.length === 2 && v.every(vector);
    for (const [role, track] of [['scalar', scene.tracks[1]], ['matrix', scene.tracks[2]]]) {
      require(Array.isArray(gain[role]) && gain[role].length === clock.length - 1 &&
        gain[role].every((frame, i) => frame && vector(frame.center) &&
          frame.center.every((v, j) => v === track.points[i][j]) &&
          basis(frame.reference) && basis(frame.response) && numeric(frame.semiaxes, 2) &&
          frame.semiaxes[0] >= frame.semiaxes[1] && frame.semiaxes[1] >= 0), `gain exhibit ${role} responses`);
    }
  }
  return scene;
}

const livingAssert = (condition, name) => {
  if (!condition) throw new Error(`Invalid Living Terrain: ${name}`);
};
const count = value => Number.isSafeInteger(value) && value >= 0;
const coverage = value => value && count(value.valid) && count(value.eligible) && value.valid <= value.eligible;
const vector3 = value => Array.isArray(value) && value.length === 3 && value.every(Number.isFinite);
export function validateLivingSeries(series) {
  const entries = new Map();
  for (const period of livingPeriods) {
    const data = series?.periods?.[period];
    livingAssert(Array.isArray(data?.stops) && data.stops.length >= 1 && data.stops.length <= 100, `${period} stops`);
    const all = [...data.stops, data.affine];
    all.forEach((stop, i) => {
      livingAssert(stop?.id === (i === data.stops.length ? 'affine' : String(i).padStart(2, '0')) &&
        typeof stop.label === 'string' && stop.label.trim(), `${period} stop ${i}`);
      for (const method of livingMethods) {
        const id = stop[method];
        if (method === 'metric' && id === null) continue;
        livingAssert(id === `${period}-${stop.id}-${method}`, `${period} stop ${stop.id} ${method}`);
        entries.set(id, {id, period, method, detail: stop.id, index: i, label: stop.label});
      }
    });
  }
  livingAssert(entries.get(series.default)?.period === 'acquisition' &&
    entries.get(series.default)?.method === 'projection' && entries.get(series.default)?.detail !== 'affine', 'default');
  return {series, entries};
}

export function validateLivingScene(scene, entry) {
  validateScene(scene);
  const {meta, clockTimes: times, tracks, fidelity} = scene;
  livingAssert(meta?.sceneKey === livingKey && meta.period === entry.period && meta.detail === entry.detail &&
    meta.rendering === entry.method, 'packet identity');
  livingAssert(times?.length === (entry.period === 'acquisition' ? 201 : 1001) &&
    times[0] === 0 && times.at(-1) === 1, 'accepted-update clock');
  livingAssert(scene.descriptionSections?.length, 'description');
  livingAssert(coverage(fidelity) && [fidelity.reconstruction, fidelity.median, fidelity.p95]
    .every(value => value === null || Number.isFinite(value)) &&
    (fidelity.median === null || fidelity.median >= 0) && (fidelity.p95 === null || fidelity.p95 >= 0) &&
    (fidelity.median === null || fidelity.p95 === null || fidelity.median <= fidelity.p95) &&
    (fidelity.valid || (fidelity.median === null && fidelity.p95 === null)), 'fidelity');
  const roles = tracks.map(track => track.role);
  livingAssert(roles[0] === 'learner' && new Set(roles).size === roles.length &&
    roles.every(role => ['learner', 'fluid', 'replica'].includes(role)), 'independent trajectory roles');
  livingAssert(tracks.every(track =>
    (track.coverage === undefined || coverage(track.coverage)) &&
    (track.extrapolated === undefined || (Array.isArray(track.extrapolated) &&
      track.extrapolated.length === track.points.length && track.extrapolated.every(x => typeof x === 'boolean'))) &&
    (track.hideAfterEnd === undefined || typeof track.hideAfterEnd === 'boolean')), 'trajectory coverage / end');
  if (scene.surfaceTracks !== undefined) {
    validateScene({...scene, tracks: scene.surfaceTracks});
    const fittedRoles = scene.surfaceTracks.map(track => track.role);
    livingAssert(fittedRoles[0] === 'learner' && new Set(fittedRoles).size === fittedRoles.length &&
      scene.surfaceTracks.every(track => roles.includes(track.role) && coverage(track.coverage) &&
        track.hideInGaps === true && track.hideAfterEnd === true &&
        track.extrapolated?.length === track.points.length && track.extrapolated.every(x => typeof x === 'boolean')),
    'on-surface trajectories');
  }
  const bounds = meta.viewBounds;
  livingAssert(bounds === undefined || (Array.isArray(bounds) && bounds.length === 2 &&
    bounds.every(vector3) && bounds[0].every((value, i) => value <= bounds[1][i]) &&
    bounds[0].some((value, i) => value < bounds[1][i])), 'common display bounds');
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
