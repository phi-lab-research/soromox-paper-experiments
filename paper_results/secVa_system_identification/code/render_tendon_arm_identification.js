import { iteration } from './identification_iteration_timing.js';
import { gold, blue, red, sample } from '../../rendering/video/studio.js';
export function setup(S, d) {
  S.look([0.07, -0.76, -0.08], [0.07, 0, -0.141]);
  return (t) => {
    const k = t < 9 ? 0 : t < 19 ? 1 : 2;
    // Physical parameter iterates, followed by the running best force estimates.
    const f = k === 0 ? iteration(0, t) : d.loss.length + iteration(1, t - 9);
    const r =
      k === 2 ? d.rows[k] : { body: sample(d.fit.body, f), markers: sample(d.fit.markers, f) };
    S.base([0, 0, 0], 0.038, [0, 0, -1]);
    S.rod(r.body, 0.028, red, 0.68, 0.008);
    d.measured.forEach((p, i) => {
      const y = r.markers[i];
      S.rod([p, y], 0.0016, 0x344054);
      S.ball(p, 0.008, gold);
      S.mark(y, 0.005, [blue, red, 0x8f2d56][k]);
    });
  };
}
