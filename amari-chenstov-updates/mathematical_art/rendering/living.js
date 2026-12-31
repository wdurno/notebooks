import {livingKey, validateLivingScene, validateLivingSeries} from './scene.js';

const $ = id => document.getElementById(id);
const cacheLimit = 5;
const percent = value => value === null ? 'Unavailable' : new Intl.NumberFormat('en', {
  style: 'percent', maximumFractionDigits: 1,
}).format(value);

async function readJSON(url, signal) {
  const response = await fetch(url, {signal});
  if (!response.ok) throw new Error(`Cannot load ${url} (${response.status})`);
  return response.json();
}

export async function loadLiving(requested) {
  const {series, entries} = validateLivingSeries(await readJSON('./series.json'));
  const cache = new Map(), inflight = new Map();
  const touch = (id, packet) => {
    cache.delete(id);
    cache.set(id, packet);
    if (cache.size > cacheLimit) cache.delete(cache.keys().next().value);
    return packet;
  };
  function load(id) {
    if (!entries.has(id)) throw new Error('Unknown measured stop');
    if (cache.has(id)) return Promise.resolve(touch(id, cache.get(id)));
    if (inflight.has(id)) return inflight.get(id).promise;
    const controller = new AbortController();
    const promise = readJSON(`./scenes/${id}.json`, controller.signal)
      .then(packet => validateLivingScene(packet, entries.get(id)))
      .then(packet => {
        if (controller.signal.aborted) throw new DOMException('Aborted', 'AbortError');
        return touch(id, packet);
      })
      .finally(() => { if (inflight.get(id)?.controller === controller) inflight.delete(id); });
    inflight.set(id, {controller, promise});
    return promise;
  }
  function abortExcept(ids) {
    for (const [id, request] of inflight) {
      if (ids.includes(id)) continue;
      inflight.delete(id);
      request.controller.abort();
    }
  }
  const active = entries.has(requested) ? requested : series.default;
  return {series, entries, active, packet: await load(active), load, abortExcept,
    stats: () => ({cached: cache.size, pending: inflight.size, limit: cacheLimit})};
}

export function showFidelity(packet) {
  const {reconstruction, median, p95, valid, eligible} = packet.fidelity;
  $('fidelity-reconstruction').textContent = percent(reconstruction);
  $('fidelity-median').textContent = percent(median);
  $('fidelity-p95').textContent = percent(p95);
  $('fidelity-coverage').textContent = `${valid} / ${eligible}`;
  $('living-coverage').textContent = packet.tracks.filter(track => track.coverage).map(track =>
    `${track.label}: ${track.coverage.valid} / ${track.coverage.eligible} updates`).join(' · ');
  $('living-coverage').hidden = !$('living-coverage').textContent;
}

export function bindLiving(living, switchPacket, report) {
  const {series, entries, load, abortExcept} = living;
  const slider = $('living-detail');
  const buttons = document.querySelectorAll('#variants [data-period], #variants [data-strategy], #living-affine');
  const inside = (entry, i) => series.periods[entry.period].stops[i];
  let current = entries.get(living.active), intended = current, generation = 0, timer;
  let preferredIndex = current.detail === 'affine' ? 0 : current.index;

  function sync(pending = false) {
    const {period, method, detail, index, label} = intended;
    slider.max = series.periods[period].stops.length - 1;
    slider.disabled = Number(slider.max) === 0;
    slider.value = detail === 'affine' ? Math.min(preferredIndex, Number(slider.max)) : index;
    slider.setAttribute('aria-valuetext', detail === 'affine' ? 'Affine selected' : label);
    $('living-stop').textContent = pending ? `${current.label} · Loading ${label}…` : current.label;
    for (const button of buttons) {
      button.setAttribute('aria-pressed', String(button.dataset.period === period ||
        button.dataset.strategy === method || (button.id === 'living-affine' && detail === 'affine')));
      if (button.dataset.strategy) {
        const stop = detail === 'affine' ? series.periods[period].affine : inside(intended, index);
        button.toggleAttribute('data-unavailable', !stop[button.dataset.strategy]);
      }
    }
  }
  function neighbors(entry) {
    if (entry.detail === 'affine') return [];
    return [entry.index - 1, entry.index + 1]
      .map(i => inside(entry, i)?.[entry.method]).filter(Boolean);
  }
  function warm() {
    const adjacent = neighbors(current);
    abortExcept(adjacent);
    adjacent.forEach(id => load(id).catch(() => {}));
  }
  function select(id, debounce = false) {
    clearTimeout(timer);
    const serial = ++generation;
    if (!id) {
      intended = current;
      sync();
      warm();
      report('Metric reconstruction is unavailable at that measured stop. The displayed surface is unchanged.');
      return;
    }
    intended = entries.get(id);
    if (id === current.id) {
      sync();
      warm();
      report('');
      return;
    }
    abortExcept([id, ...neighbors(intended)]);
    sync(true);
    report('');
    const update = async () => {
      try {
        const packet = await load(id);
        if (serial !== generation) return;
        switchPacket(packet, intended);
        current = intended;
        if (current.detail !== 'affine') preferredIndex = current.index;
        const url = new URL(location.href);
        if (id === series.default) url.searchParams.delete('scene');
        else url.searchParams.set('scene', id);
        history.replaceState(null, '', url);
        sync();
        warm();
      } catch (error) {
        if (serial !== generation) return;
        intended = current;
        sync();
        report(`Surface unavailable: ${error.message}. The displayed surface is unchanged.`);
      }
    };
    if (debounce) timer = setTimeout(update, 55);
    else void update();
  }
  for (const button of buttons) button.addEventListener('click', () => {
    const period = button.dataset.period ?? intended.period;
    const method = button.dataset.strategy ?? intended.method;
    const {stops, affine} = series.periods[period];
    const index = Math.min(intended.detail === 'affine' ? preferredIndex : intended.index, stops.length - 1);
    const useAffine = button.id === 'living-affine' ? intended.detail !== 'affine' : intended.detail === 'affine';
    const stop = useAffine ? affine : stops[index];
    // Retain the requested window if its metric companion was not qualified.
    if (button.dataset.period && !stop[method]) {
      select(stop.projection);
      report('Metric reconstruction is unavailable at that measured stop. Showing Projection in the requested window.');
    } else select(stop[method]);
  });
  const scrubDetail = event => select(inside(intended, Number(event.target.value))[intended.method], true);
  slider.addEventListener('input', scrubDetail);
  // At the same index a pointer tap may not generate an input event.
  slider.addEventListener('change', event => {
    if (intended.detail === 'affine') scrubDetail(event);
  });
  sync();
  warm();
}

export const livingRoute = path => path.replace(/(?:\/index\.html|\/)$/, '').split('/').at(-1) === livingKey;
