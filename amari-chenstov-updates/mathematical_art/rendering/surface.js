import * as THREE from 'three';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';
import {LineSegments2} from 'three/addons/lines/LineSegments2.js';
import {LineSegmentsGeometry} from 'three/addons/lines/LineSegmentsGeometry.js';
import {LineMaterial} from 'three/addons/lines/LineMaterial.js';
import {clamp, primaryTrack, sampleIndex, sceneSampleTimes} from './scene.js';

export const roleColor = {learner: '#ffcb78', teacher: '#fff4d7', replica: '#61c6c1', population: '#c8b2f4',
  trend: '#d6e3db'};
const vec = p => new THREE.Vector3(...p);

function makeSheet(input, toLocal, mask, view) {
  const terrain = view?.startsWith('terrain-');
  const [rows, cols] = input.shape;
  const coordinates = input.vertices.map((p, i) => mask && !mask[i] ? new THREE.Vector3() : toLocal(p));
  const indices = [], uv = [], rim = [];
  const faceEnds = [], rimEnds = [], boundary = Array.from({length: rows}, () => []);
  const cellMask = input.surfaceCellMask;
  const edges = (mask || cellMask) && new Map();
  function edge(a, b) {
    const key = a < b ? `${a}:${b}` : `${b}:${a}`;
    // An edge appearing twice is interior, including the diagonals.
    if (edges.has(key)) edges.delete(key);
    else edges.set(key, [a, b]);
  }
  function triangle(a, b, c) {
    if (mask && !(mask[a] && mask[b] && mask[c])) return;
    indices.push(a, b, c);
    if (edges) { edge(a, b); edge(b, c); edge(c, a); }
  }
  for (let i = 0; i < rows; i++) {
    for (let j = 0; j < cols; j++) {
      const a = i * cols + j;
      uv.push(j / (cols - 1), i / (rows - 1));
      if (j < cols - 1 && i > 0 && (!cellMask || cellMask[i - 1][j])) {
        if (view) {
          triangle(a - cols, a + 1 - cols, a + 1);
          triangle(a - cols, a + 1, a);
        } else {
          triangle(a - cols, a + 1 - cols, a);
          triangle(a + 1 - cols, a + 1, a);
        }
      }
      if (!edges) {
        if (j < cols - 1 && (i === 0 || i === rows - 1)) boundary[i].push([a, a + 1]);
        if (i > 0 && (j === 0 || j === cols - 1)) boundary[i].push([a - cols, a]);
      }
    }
    faceEnds.push(indices.length);
  }
  if (edges) for (const [a, b] of edges.values()) boundary[Math.floor(Math.max(a, b) / cols)].push([a, b]);
  for (const row of boundary) {
    for (const [a, b] of row) rim.push(...coordinates[a], ...coordinates[b]);
    rimEnds.push(rim.length / 3);
  }
  let geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(coordinates.flatMap(p => p.toArray()), 3));
  geo.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2));
  if (terrain) geo.setAttribute('support', new THREE.Float32BufferAttribute(
    input.surfaceSupport?.flat().map(Number) ?? coordinates.map(() => 1), 1));
  geo.setIndex(indices);
  geo.computeVertexNormals();
  const curvature = input.surfaceCurvature?.flat();
  let firstColored = Infinity, range = input.meta?.surfaceCurvatureRange;
  if (curvature && indices.length) {
    let max = 0;
    const reliable = new Uint8Array(indices.length / 3);
    for (let i = 0; i < indices.length; i += 3) {
      const a = curvature[indices[i]], b = curvature[indices[i + 1]], c = curvature[indices[i + 2]];
      if (a === null || b === null || c === null) continue;
      max = Math.max(max, Math.abs(a), Math.abs(b), Math.abs(c));
      reliable[i / 3] = 1;
      firstColored = Math.min(firstColored, i);
    }
    if (firstColored < Infinity) {
      range ??= max || 1;
      // Keep any triangle touching an unqualified vertex wholly neutral.
      geo = geo.toNonIndexed();
      const values = new Float32Array(indices.length * 2);
      indices.forEach((vertex, i) => {
        if (!reliable[Math.floor(i / 3)]) return;
        values[2 * i] = clamp(curvature[vertex] / range, -1, 1);
        values[2 * i + 1] = 1;
      });
      geo.setAttribute('curvature', new THREE.BufferAttribute(values, 2));
    }
  }
  if (firstColored === Infinity) {
    geo.setAttribute('curvature', new THREE.BufferAttribute(new Float32Array(2 * coordinates.length), 2));
  }
  const mat = new THREE.ShaderMaterial({
    side: THREE.DoubleSide, transparent: true, forceSinglePass: true,
    polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1,
    vertexShader: `attribute vec2 curvature;
      ${terrain ? 'attribute float support; varying float supported;' : ''}
      varying vec3 n; varying vec3 p; varying vec2 v; varying vec2 k;
      void main() { n = normalize(normalMatrix * normal); p = (modelViewMatrix * vec4(position, 1.)).xyz;
      ${terrain ? 'supported = support;' : ''}
      v = uv; k = curvature; gl_Position = projectionMatrix * vec4(p, 1.); }`,
    fragmentShader: `varying vec3 n; varying vec3 p; varying vec2 v; varying vec2 k;
      ${terrain ? 'varying float supported;' : ''}
      float rule(float spacing) {
        vec2 u = v * spacing;
        vec2 d = abs(u - floor(u + .5)) / max(fwidth(u), vec2(.00001));
        return 1. - smoothstep(.06, .95, min(d.x, d.y));
      }
      void main() {
        vec3 nn = normalize(n);
        float light = .38 + .62 * abs(dot(nn, normalize(vec3(-.55,.55,.64))));
        float edge = pow(1. - abs(nn.z), 1.9);
        float near = smoothstep(-13.0, -9.0, p.z);
        vec3 fill = mix(vec3(.042,.146,.163), vec3(.09,.33,.355), light * near);
        float fine = ${terrain ? '0.' : 'rule(36.)'}; float major = rule(9.);
        vec3 ink = fill + vec3(.09,.26,.24) * (fine * .34 + major * .52) * (.48 + near * .52);
        vec3 tint = k.x < 0. ? vec3(.25,.44,.63) : vec3(.69,.385,.31);
        ink = mix(ink, tint * (.65 + .35 * light), abs(k.x) * k.y * .60);
        float opacity = .69 + .1 * edge;
        ${terrain ? 'opacity *= mix(.26, 1., supported);' : ''}
        gl_FragColor = vec4(ink + vec3(.019,.10,.099) * edge, opacity);
      }`,
  });
  const mesh = new THREE.Mesh(geo, mat);
  mesh.renderOrder = 0;
  const outline = new THREE.LineSegments(new THREE.BufferGeometry().setAttribute('position',
    new THREE.Float32BufferAttribute(rim, 3)),
  new THREE.LineBasicMaterial({color: '#82cbb5', transparent: true, opacity: terrain ? .17 : .49, depthWrite: false}));
  outline.renderOrder = 1;
  const group = new THREE.Group();
  group.add(mesh, outline);
  return {
    group, curvatureRange: firstColored < Infinity ? range : null,
    get curvatureVisible() { return group.visible && geo.drawRange.count > firstColored; },
    update(rowCount, visible) {
      group.visible = visible;
      geo.setDrawRange(0, faceEnds[rowCount - 1] ?? 0);
      outline.geometry.setDrawRange(0, rimEnds[rowCount - 1] ?? 0);
      return visible ? (faceEnds[rowCount - 1] ?? 0) / 3 : 0;
    },
  };
}

function makeTrack(track, toLocal, clock, metric) {
  const positions = [], counts = [0], breaks = new Set(track.breaks ?? []);
  const accepted = track.sampleTimes ?? track.times;
  const points = track.points.map(toLocal);
  for (let i = 1; i < points.length; i++) {
    if (metric && clock && track.interpolate !== true) {
      const next = sampleIndex(clock, track.times[i - 1] + 1e-12) + 1;
      if (clock[next] < track.times[i] - 1e-12) breaks.add(i);
    }
    if (!breaks.has(i) && !points[i].equals(points[i - 1])) positions.push(...points[i - 1], ...points[i]);
    counts.push(positions.length / 6);
  }
  const color = track.color ?? roleColor[track.role] ?? '#a6bbd5';
  const primary = track.role === 'learner', replica = track.role === 'replica';
  const opacity = track.opacity ?? (replica ? 0.32 : 0.95);
  const width = track.width ?? (primary ? 2.45 : replica ? 0.95 : 1.6);
  const group = new THREE.Group();
  const body = new LineSegmentsGeometry();
  body.setPositions(positions.length ? positions : [0, 0, 0, 0, 0, 0]);
  const tipLine = new LineSegmentsGeometry();
  tipLine.setPositions([0, 0, 0, 1, 0, 0]);
  const layers = [
    {width, opacity: opacity * .22, depthFunc: THREE.GreaterDepth, order: 2},
    ...(replica ? [] : [{width: width + 4, opacity: opacity * .14, depthFunc: THREE.LessEqualDepth, order: 3}]),
    {width, opacity, depthFunc: THREE.LessEqualDepth, order: primary ? 5 : 4},
  ];
  for (const layer of layers) {
    const material = new LineMaterial({color, linewidth: layer.width, opacity: layer.opacity,
      depthFunc: layer.depthFunc, depthWrite: false, transparent: true});
    for (const geometry of [body, tipLine]) {
      const stroke = new LineSegments2(geometry, material);
      stroke.frustumCulled = false;
      stroke.renderOrder = layer.order;
      group.add(stroke);
    }
  }
  const head = new THREE.Mesh(new THREE.SphereGeometry(primary ? .029 : replica ? .012 : .021, 12, 8),
    new THREE.MeshBasicMaterial({color, transparent: true, opacity, depthWrite: false}));
  head.renderOrder = 6;
  group.add(head);
  function update(progress, stepped, updateTime) {
    if (stepped) progress = accepted[sampleIndex(accepted, progress + 1e-12)] ?? -1;
    const i = sampleIndex(track.times, progress + 1e-12);
    body.instanceCount = i < 0 ? 0 : counts[i];
    tipLine.instanceCount = 0;
    head.visible = i >= 0 && !(metric && clock && track.interpolate !== true && track.times[i] < updateTime - 1e-12);
    if (i < 0) return i;
    head.position.copy(points[i]);
    if (!stepped && track.interpolate === true && i + 1 < points.length && !breaks.has(i + 1) && progress > track.times[i] && !points[i].equals(points[i + 1])) {
      head.position.lerp(points[i + 1], clamp((progress - track.times[i]) / (track.times[i + 1] - track.times[i])));
      const values = tipLine.getAttribute('instanceStart').data;
      points[i].toArray(values.array, 0); head.position.toArray(values.array, 3);
      values.needsUpdate = true;
      tipLine.instanceCount = 1;
    }
    return i;
  }
  return {group, update, head, count: () => body.instanceCount};
}

function makeContour(contour, toLocal) {
  const buffer = new THREE.BufferAttribute(new Float32Array(3 * (1 + Math.max(...contour.points.map(x => x.length)))), 3);
  buffer.setUsage(THREE.DynamicDrawUsage);
  const geometry = new THREE.BufferGeometry().setAttribute('position', buffer);
  const line = new THREE.Line(geometry, new THREE.LineBasicMaterial({color: '#f1bc7c', opacity: .64, transparent: true, depthWrite: false}));
  line.frustumCulled = false;
  line.renderOrder = 6;
  let previous = -2;
  function update(progress) {
    const index = sampleIndex(contour.times, progress);
    if (index === previous) return;
    previous = index;
    if (index < 0) { geometry.setDrawRange(0, 0); return; }
    const loop = contour.points[index];
    for (let i = 0; i <= loop.length; i++) toLocal(loop[i % loop.length]).toArray(buffer.array, 3 * i);
    buffer.needsUpdate = true;
    geometry.setDrawRange(0, loop.length + 1);
  }
  return {line, update};
}

function makeContent(input, view) {
  const group = new THREE.Group();
  const mask = input.surfaceMask?.flat();
  const bounds = new THREE.Box3();
  input.vertices.forEach((p, i) => { if (!mask || mask[i]) bounds.expandByPoint(vec(p)); });
  for (const track of input.tracks) for (const p of track.points) bounds.expandByPoint(vec(p));
  for (const loop of input.contour?.points ?? []) for (const p of loop) bounds.expandByPoint(vec(p));
  const {center, radius} = bounds.getBoundingSphere(new THREE.Sphere());
  const toLocal = p => vec(p).sub(center).multiplyScalar(1 / (radius || 1));
  const sheet = makeSheet(input, toLocal, mask, view);
  const tracks = input.tracks.map(track => makeTrack(track, toLocal, input.clockTimes, view?.endsWith('-metric')));
  const contour = input.contour && makeContour(input.contour, toLocal);
  group.add(sheet.group, ...tracks.map(t => t.group));
  if (contour) group.add(contour.line);
  return {group, sheet, tracks, contour, opening: toLocal(primaryTrack(input).points[0]), times: sceneSampleTimes(input)};
}

function disposeContent(group) {
  const resources = new Set();
  group.traverse(node => {
    if (node.geometry) resources.add(node.geometry);
    if (node.material) resources.add(node.material);
  });
  resources.forEach(resource => resource.dispose());
}

export function createSurface(host, redraw, {exportMode = false} = {}) {
  const renderer = new THREE.WebGLRenderer({antialias: true, alpha: false, preserveDrawingBuffer: true, powerPreference: 'high-performance'});
  renderer.setPixelRatio(Math.min(3, window.devicePixelRatio || 1));
  renderer.setClearColor('#0b171d');
  host.append(renderer.domElement);
  const scene = new THREE.Scene();
  const camera = new THREE.OrthographicCamera(-1, 1, 1, -1, .01, 40);
  let controls;
  function resetControls() {
    controls?.dispose();
    controls = new OrbitControls(camera, renderer.domElement);
    controls.touches.ONE = THREE.TOUCH.ROTATE;
    controls.touches.TWO = THREE.TOUCH.DOLLY_PAN;
    controls.minZoom = .4;
    controls.maxZoom = 6;
    controls.rotateSpeed = .68;
    controls.addEventListener('change', redraw);
  }
  let input, content, landscape, terrain, right, across, surfaceTriangles;
  let mode = 'cinematic', progress = 0, w = 0, h = 0;
  function authored() {
    const t = mode === 'cinematic' ? progress * progress * (3 - 2 * progress) : .44;
    const azimuth = terrain ? -1.07 + .25 * t : -.69 + .47 * t;
    const elevation = (terrain ? .64 : .47) + .12 * t;
    camera.position.copy(right).multiplyScalar(Math.cos(azimuth) * Math.cos(elevation) * 11);
    camera.position.addScaledVector(across, Math.sin(azimuth) * Math.cos(elevation) * 11);
    camera.position.addScaledVector(camera.up, Math.sin(elevation) * 11);
    controls.target.set(0, 0, 0);
    if (landscape && mode === 'cinematic') controls.target.copy(content.opening).multiplyScalar(.45 * (1 - t));
    camera.position.add(controls.target);
    camera.zoom = landscape && mode === 'cinematic' ? 1 + .28 * (1 - t) : 1;
    camera.updateProjectionMatrix();
    camera.lookAt(controls.target);
  }
  function resize() {
    if (host.clientWidth === w && host.clientHeight === h) return;
    w = host.clientWidth; h = host.clientHeight;
    if (!w || !h) return;
    renderer.setSize(w, h, false);
    const halfWidth = terrain ? 1.09 * Math.max(1, w / h) : 1.065;
    const halfHeight = halfWidth * h / w, shift = terrain ? 0 : -halfHeight * .135;
    camera.left = -halfWidth; camera.right = halfWidth;
    camera.top = halfHeight + shift; camera.bottom = -halfHeight + shift;
    camera.updateProjectionMatrix();
  }
  function draw(t, layers) {
    resize();
    progress = t;
    if (mode !== 'free') authored();
    controls.enabled = mode === 'free' && !exportMode;
    renderer.domElement.style.touchAction = controls.enabled ? 'none' : 'pan-y';
    const {sheet, tracks, contour, times} = content;
    const update = sampleIndex(times, progress + 1e-12);
    const rows = !terrain && input.surfaceReveal && !layers.fullSurface ?
      sampleIndex(input.surfaceReveal, update) + 1 : input.shape[0];
    surfaceTriangles = sheet.update(rows, terrain || layers.sheet);
    tracks.forEach((track, i) => {
      const replica = input.tracks[i].role === 'replica';
      track.group.visible = terrain ? layers.trail && (!replica || layers.cyan) : layers.replicas || !replica;
      track.update(progress, layers.samples, times[update]);
    });
    if (contour) {
      contour.line.visible = layers.contour;
      contour.update(layers.samples ? (times[update] ?? -1) : progress);
    }
    renderer.render(scene, camera);
  }
  if (!exportMode) new ResizeObserver(redraw).observe(host);
  const gl = renderer.getContext();
  const debug = gl.getExtension('WEBGL_debug_renderer_info');
  const gpu = debug && gl.getParameter(debug.UNMASKED_RENDERER_WEBGL);
  return {
    draw, gpu,
    get mode() { return mode; },
    get curvatureRange() { return content.sheet.curvatureRange; },
    get curvatureVisible() { return content.sheet.curvatureVisible; },
    get surfaceTriangles() { return surfaceTriangles; },
    cameraPosition: () => camera.position.toArray(),
    cameraZoom: () => camera.zoom,
    heads: () => content.tracks.map(t => t.head.visible && (!terrain || t.group.visible) ? t.head.position.toArray() : null),
    segments: () => content.tracks.map(t => terrain && !t.group.visible ? 0 : t.count()),
    setScene(value, t, view) {
      const replacement = makeContent(value, view);
      if (content) { scene.remove(content.group); disposeContent(content.group); }
      content = replacement;
      input = value;
      terrain = view?.startsWith('terrain-');
      landscape = !terrain && Boolean(view);
      progress = t;
      scene.add(content.group);
      camera.up.copy(vec(input.up ?? [0, 0, 1]).normalize());
      right = (Math.abs(camera.up.x) > .8 ? vec([0, 1, 0]) : vec([1, 0, 0])).projectOnPlane(camera.up).normalize();
      across = new THREE.Vector3().crossVectors(camera.up, right);
      // OrbitControls captures the scene's up axis when constructed.
      resetControls();
      authored();
      controls.update();
    },
    setMode(value) { if (['free', 'fixed', 'cinematic'].includes(value)) mode = value; },
    reset() { authored(); controls.update(); },
  };
}
