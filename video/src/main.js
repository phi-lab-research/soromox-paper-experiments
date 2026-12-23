import { dividers } from './animate_section_titles.js';
import { drawing, paper, sat } from './drawing.js';
import { framework } from './animate_models_and_benchmarks.js';
import { applications } from './animate_application_cases.js';
import { endCard } from './animate_software_access.js';
const { scenes, duration } = SEQUENCE;
const ctx = document.querySelector('#board').getContext('2d');
const g = drawing(ctx);
const paint = { ...dividers(g), ...framework(g), ...applications(g), resources: endCard(g) };
const playhead = { time: 0 };
function draw() {
  const { time } = playhead;
  const scene = scenes.findLast((s) => time >= s.start);
  const t = time - scene.start;
  ctx.save();
  g.rect(0, 0, 1920, 1080, paper);
  for (const clip of scene.clips) {
    const u = t - clip.start;
    if (u < 0 || u >= clip.duration) continue;
    const { x, y, w, h } = clip;
    ctx.clearRect(x, y, w, h);
    if (
      clip.id === 'parallel_ppo_flythrough_trained' ||
      clip.id === 'parallel_ppo_flythrough_intermediate'
    ) {
      const size = w < 1000 ? 28 : 40;
      const cx = x + w - 1.62 * size;
      const cy = y + 1.18 * size;
      g.rect(cx - size, cy - 0.72 * size, 2 * size, 1.44 * size, '#152637cf', 6);
      g.text('5×', cx, cy, size, paper, '600');
    }
    let opacity = sat(Math.min(u, clip.duration - u) / 0.23);
    // Fade at common simulation restarts without interpolating the robot states.
    const restarts = {
      pid_gain_iterations: [2.5, 5, 7.5, 10],
      tendon_arm_identification: [9, 19],
      soromox_sorosim_backbones: [3, 6, 9],
      cpu_gpu_policy_comparison: [4, 8, 12, 16],
    };
    for (const cut of restarts[clip.id] || [])
      opacity = Math.min(opacity, sat(Math.abs(u - cut) / 0.16));
    g.layer(1 - opacity, 0, 0, () => g.rect(x, y, w, h, paper));
  }
  paint[scene.name](t);
  const fade = sat(Math.min(t, scene.duration - t) / 0.28);
  g.layer(1 - fade, 0, 0, () => g.rect(0, 0, 1920, 1080, paper));
  ctx.restore();
}
const tl = gsap.timeline({ paused: true });
tl.to(playhead, { time: duration, duration, ease: 'none' }, 0).eventCallback('onUpdate', draw);
window.__timelines = { soromoxFilm: tl };
draw();
Promise.all([
  ...Array.from(document.fonts, (f) => f.load()),
  ...Array.from(document.images, (f) => f.decode()),
]).then(draw);
