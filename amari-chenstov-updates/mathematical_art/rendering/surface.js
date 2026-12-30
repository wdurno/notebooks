import * as THREE from 'three';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';
import {LineSegments2} from 'three/addons/lines/LineSegments2.js';
import {LineSegmentsGeometry} from 'three/addons/lines/LineSegmentsGeometry.js';
import {LineMaterial} from 'three/addons/lines/LineMaterial.js';
import {clamp, sampleIndex} from './scene.js';

export const roleColor = {learner: '#ffcb78', teacher: '#fff4d7', replica: '#61c6c1', population: '#c8b2f4'};
const vec = p => new THREE.Vector3(...p);

function makeSheet(input, toLocal) {
  const [rows, cols] = input.shape;
  const coordinates = input.vertices.map(p => toLocal(p));
  const indices = [], uv = [], rim = [];
  for (let i = 0; i < rows; i++) {
    for (let j = 0; j < cols; j++) {
      const a = i * cols + j;
      uv.push(j / (cols - 1), i / (rows - 1));
      if (j < cols - 1 && i < rows - 1) indices.push(a, a + 1, a + cols, a + 1, a + cols + 1, a + cols);
      if (j < cols - 1 && (i === 0 || i === rows - 1)) rim.push(...coordinates[a], ...coordinates[a + 1]);
      if (i < rows - 1 && (j === 0 || j === cols - 1)) rim.push(...coordinates[a], ...coordinates[a + cols]);
    }
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(coordinates.flatMap(p => p.toArray()), 3));
  geo.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2));
  geo.setIndex(indices);
  geo.computeVertexNormals();
  const mat = new THREE.ShaderMaterial({
    side: THREE.DoubleSide, transparent: true, forceSinglePass: true,
    polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1,
    vertexShader: `varying vec3 n; varying vec3 p; varying vec2 v;
      void main() { n = normalize(normalMatrix * normal); p = (modelViewMatrix * vec4(position, 1.)).xyz;
      v = uv; gl_Position = projectionMatrix * vec4(p, 1.); }`,
    fragmentShader: `varying vec3 n; varying vec3 p; varying vec2 v;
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
        float fine = rule(36.); float major = rule(9.);
        vec3 ink = fill + vec3(.09,.26,.24) * (fine * .34 + major * .52) * (.48 + near * .52);
        gl_FragColor = vec4(ink + vec3(.019,.10,.099) * edge, .69 + .1 * edge);
      }`,
  });
  const mesh = new THREE.Mesh(geo, mat);
  mesh.renderOrder = 0;
  const outline = new THREE.LineSegments(new THREE.BufferGeometry().setAttribute('position',
    new THREE.Float32BufferAttribute(rim, 3)),
  new THREE.LineBasicMaterial({color: '#82cbb5', transparent: true, opacity: 0.49, depthWrite: false}));
  outline.renderOrder = 1;
  const group = new THREE.Group();
  group.add(mesh, outline);
  return group;
}

function makeTrack(track, toLocal) {
  const positions = [], counts = [0], breaks = new Set(track.breaks ?? []);
  const accepted = track.sampleTimes ?? track.times;
  const points = track.points.map(toLocal);
  for (let i = 1; i < points.length; i++) {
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
  function update(progress, stepped) {
    if (stepped) progress = accepted[sampleIndex(accepted, progress + 1e-12)] ?? -1;
    const i = sampleIndex(track.times, progress + 1e-12);
    body.instanceCount = i < 0 ? 0 : counts[i];
    tipLine.instanceCount = 0;
    head.visible = i >= 0;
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

export function createSurface(host, input, redraw, {exportMode = false} = {}) {
  const renderer = new THREE.WebGLRenderer({antialias: true, alpha: false, preserveDrawingBuffer: true, powerPreference: 'high-performance'});
  renderer.setPixelRatio(Math.min(3, window.devicePixelRatio || 1));
  renderer.setClearColor('#0b171d');
  host.append(renderer.domElement);
  const scene = new THREE.Scene();
  const bounds = new THREE.Box3();
  for (const p of input.vertices) bounds.expandByPoint(vec(p));
  for (const track of input.tracks) for (const p of track.points) bounds.expandByPoint(vec(p));
  for (const loop of input.contour?.points ?? []) for (const p of loop) bounds.expandByPoint(vec(p));
  const {center, radius} = bounds.getBoundingSphere(new THREE.Sphere());
  const toLocal = p => vec(p).sub(center).multiplyScalar(1 / (radius || 1));
  const sheet = makeSheet(input, toLocal);
  scene.add(sheet);
  const tracks = input.tracks.map(track => makeTrack(track, toLocal));
  scene.add(...tracks.map(t => t.group));
  const contour = input.contour && makeContour(input.contour, toLocal);
  if (contour) scene.add(contour.line);

  const camera = new THREE.OrthographicCamera(-1, 1, 1, -1, .01, 40);
  camera.up.copy(vec(input.up ?? [0, 0, 1]).normalize());
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = false;
  controls.touches.ONE = THREE.TOUCH.ROTATE;
  controls.touches.TWO = THREE.TOUCH.DOLLY_PAN;
  controls.minZoom = .4;
  controls.maxZoom = 6;
  controls.rotateSpeed = .68;
  const right = (Math.abs(camera.up.x) > .8 ? vec([0, 1, 0]) : vec([1, 0, 0])).projectOnPlane(camera.up).normalize();
  const across = new THREE.Vector3().crossVectors(camera.up, right);
  let mode = 'cinematic', progress = 0, w = 0, h = 0;
  function authored() {
    const t = mode === 'cinematic' ? progress * progress * (3 - 2 * progress) : .44;
    const azimuth = -.69 + .47 * t, elevation = .47 + .12 * t;
    camera.position.copy(right).multiplyScalar(Math.cos(azimuth) * Math.cos(elevation) * 11);
    camera.position.addScaledVector(across, Math.sin(azimuth) * Math.cos(elevation) * 11);
    camera.position.addScaledVector(camera.up, Math.sin(elevation) * 11);
    controls.target.set(0, 0, 0);
    camera.zoom = 1;
    camera.updateProjectionMatrix();
    camera.lookAt(controls.target);
  }
  function resize() {
    if (host.clientWidth === w && host.clientHeight === h) return;
    w = host.clientWidth; h = host.clientHeight;
    if (!w || !h) return;
    renderer.setSize(w, h, false);
    const halfWidth = 1.065, halfHeight = halfWidth * h / w, shift = -halfHeight * .135;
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
    sheet.visible = layers.sheet;
    tracks.forEach((track, i) => {
      track.group.visible = layers.replicas || input.tracks[i].role !== 'replica';
      track.update(progress, layers.samples);
    });
    if (contour) {
      const primary = input.tracks.find(t => t.role === 'learner') ?? input.tracks[0];
      const times = primary.sampleTimes ?? primary.times;
      contour.line.visible = layers.contour;
      contour.update(layers.samples ? (times[sampleIndex(times, progress + 1e-12)] ?? -1) : progress);
    }
    renderer.render(scene, camera);
  }
  controls.addEventListener('change', redraw);
  if (!exportMode) new ResizeObserver(redraw).observe(host);
  const gl = renderer.getContext();
  const debug = gl.getExtension('WEBGL_debug_renderer_info');
  const gpu = debug && gl.getParameter(debug.UNMASKED_RENDERER_WEBGL);
  return {
    draw, gpu,
    get mode() { return mode; },
    cameraPosition: () => camera.position.toArray(),
    heads: () => tracks.map(t => t.head.visible ? t.head.position.toArray() : null),
    segments: () => tracks.map(t => t.count()),
    setMode(value) { if (['free', 'fixed', 'cinematic'].includes(value)) mode = value; },
    reset() { authored(); controls.update(); },
  };
}
