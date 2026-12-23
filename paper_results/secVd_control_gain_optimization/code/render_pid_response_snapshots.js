import { sample, red } from '../../rendering/video/studio.js';
import { responseFrame, responseX } from './pid_response_timing.js';

export function setup(S, d) {
  const step = d.steps.indexOf(1);
  if (step < 0) throw Error('Missing first gain update');
  // Look slightly upwards so the end cap, tip and reference are all visible.
  const aim = [0, 0, -0.044];
  const height = S.cam.top - S.cam.bottom;
  S.look([2, 0, -0.544], aim);
  return (t) => {
    responseX.forEach((x, i) => {
      const offset = ((x - 960) * height) / 232;
      const place = ([a, b, c]) => [a, offset - b, -c];
      const points = sample(d.body[step], responseFrame(t, i)).map(place);
      S.base(points[0], 0.02, [0, 0, -1]);
      S.rod(points, 0.02, red);
      S.mark(place(d.target), 0.0053);
      S.mark(points.at(-1), 0.0032, 0xffffff);
    });
  };
}
