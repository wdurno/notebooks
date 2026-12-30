import {clamp, lerp, sampleIndex} from './scene.js';

export function createFlight(canvas, score, inset) {
  const ctx = canvas.getContext('2d');
  const {frames} = inset;
  const first = frames[0].tick, last = frames.at(-1).tick;
  const times = inset.times ?? frames.map(f => (f.tick - first) / Math.max(1, last - first));
  const [low, high] = inset.bounds ?? [-1, 1];
  const windMax = inset.windMax ?? (Math.max(...frames.map(f => Math.abs(f.wind))) || 1);
  const horizon = inset.ringHorizon ?? 48;
  function draw(progress, stepped) {
    const dpr = Math.min(3, window.devicePixelRatio || 1);
    const w = canvas.clientWidth, h = canvas.clientHeight;
    if (!w || !h) return;
    const width = Math.round(w * dpr), height = Math.round(h * dpr);
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width;
      canvas.height = height;
    }
    const i = Math.max(0, sampleIndex(times, progress));
    const frame = frames[i], next = frames[i + 1];
    const blend = next && next.tick === frame.tick + 1 && !stepped ? clamp((progress - times[i]) / (times[i + 1] - times[i])) : 0;
    const lateral = x => 9 + clamp((x - low) / (high - low)) * (w - 18);
    const y = h * 0.73;
    const gliderX = lateral(next ? lerp(frame.x, next.x, blend) : frame.x);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    ctx.lineWidth = 1;
    ctx.strokeStyle = '#294c49';
    ctx.setLineDash([1, 5]);
    ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(w, y); ctx.stroke();
    ctx.setLineDash([]);
    for (const [center, ticks, half] of frame.rings) {
      const eta = ticks - blend;
      if (eta < 0 || eta > horizon) continue;
      const ry = y - (y - 8) * eta / horizon;
      const left = lateral(center - half), right = lateral(center + half);
      ctx.globalAlpha = lerp(0.28, 0.94, 1 - eta / horizon);
      ctx.strokeStyle = '#8ccab6';
      ctx.lineWidth = 1.35;
      ctx.beginPath(); ctx.ellipse((left + right) / 2, ry, Math.max(1, (right - left) / 2), 3.8, 0, 0, Math.PI * 2); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(5, ry); ctx.lineTo(Math.max(5, left - 3), ry);
      ctx.moveTo(Math.min(w - 5, right + 3), ry); ctx.lineTo(w - 5, ry); ctx.stroke();
      ctx.globalAlpha = 1;
    }
    const wind = clamp(frame.wind / windMax, -1, 1);
    const strength = Math.min(1, Math.abs(wind));
    const direction = Math.sign(wind);
    const dx = direction * (4 + 12 * strength);
    ctx.strokeStyle = '#68918c';
    ctx.globalAlpha = 0.34 + 0.55 * strength;
    for (let j = 0; j < 5; j++) {
      const px = (j + .5) * w / 5;
      const py = h * (0.2 + 0.11 * (j % 2));
      ctx.beginPath(); ctx.moveTo(px - dx, py); ctx.lineTo(px, py);
      if (direction) { ctx.lineTo(px - direction * 4, py - 2.5); ctx.moveTo(px, py); ctx.lineTo(px - direction * 4, py + 2.5); }
      ctx.stroke();
    }
    ctx.globalAlpha = 1;
    const delta = lateral(frame.x + (frame.velocity || 0) * 3) - lateral(frame.x);
    ctx.strokeStyle = '#d89f5488';
    ctx.lineWidth = 1.6;
    ctx.beginPath(); ctx.moveTo(gliderX - 0.35 * delta, h);
    ctx.quadraticCurveTo(gliderX - 0.2 * delta, y + 6, gliderX, y); ctx.stroke();
    ctx.save(); ctx.translate(gliderX, y); ctx.rotate(clamp(delta / 16, -0.55, 0.55));
    ctx.fillStyle = '#f5cb83'; ctx.shadowColor = '#e7a952'; ctx.shadowBlur = 6;
    ctx.beginPath(); ctx.moveTo(0, -9); ctx.lineTo(10, 5); ctx.lineTo(0, 2); ctx.lineTo(-10, 5); ctx.closePath(); ctx.fill();
    ctx.restore();
    const crossed = frames.slice(Math.max(0, i - 4), i + 1).findLast((f, j, tail) => j && f.score !== tail[j - 1].score);
    if (crossed) {
      const index = frames.indexOf(crossed);
      const deltaScore = crossed.score - frames[index - 1].score;
      ctx.fillStyle = deltaScore > 0 ? '#f5cb83' : '#f4a694';
      ctx.font = 'bold 10px monospace';
      ctx.fillText(deltaScore > 0 ? '+1' : '-1', Math.min(w - 16, gliderX + 11), y - 8);
    }
    score.textContent = `Score ${frame.score > 0 ? '+' : ''}${frame.score}`;
    return frame.tick;
  }
  return draw;
}
