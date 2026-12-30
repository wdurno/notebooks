export const clamp = (v, low = 0, high = 1) => Math.max(low, Math.min(high, v));
export const lerp = (a, b, t) => a + (b - a) * t;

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
