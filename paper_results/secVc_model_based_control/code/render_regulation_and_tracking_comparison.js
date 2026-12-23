import { trialTime, cut } from './regulation_tracking_timing.js';
import { sample, red, green } from '../../rendering/video/studio.js';
export function setup(S, d) {
  // The full motion spans x = [-13.2, 115] mm and projects vertically
  // to [-72, 67] mm. Use a shared fixed view for all arms, in both phases.
  const h = 0.154,
    w = h * (1824 / 380);
  S.cam.projectionMatrix.makeOrthographic(-w / 2, w / 2, h / 2, -h / 2, 0.01, 5);
  S.look([0.051, -0.8, 0.1175], [0.051, 0, -0.0025]);
  return (t) => {
    const time = trialTime(t);
    const k = (time / d.duration) * (d.body.length - 1);
    // Preserve setpoint jumps. Interpolate only the continuous trajectory.
    const ref = t < cut ? d.reference[Math.floor(k + 1e-6)] : sample(d.reference, k);
    let q = sample(d.body, k);
    for (let j = 0; j < 3; j++) {
      const shift = ([x, y, z]) => [x + ((j - 1) * w) / 3, y, z];
      let p = q[[1, 2, 4][j]].map(shift),
        target = ref.map(shift);
      S.base(p[0], 0.02, [1, 0, 0]);
      // Seat the first tube ring inside the clamp. The measured backbone
      // starts at the clamp face and can have a tilted cross section.
      const [x, y, z] = p[0];
      S.rod([[x - 0.006, y, z], ...p], 0.02, red);
      S.rod(target, 0.002, green, 0.65);
      S.mark(target.at(-1), 0.006);
      S.mark(p.at(-1), 0.003, 0xffffff);
    }
  };
}
