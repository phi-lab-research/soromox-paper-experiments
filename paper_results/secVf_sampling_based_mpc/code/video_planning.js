import { sample, clamp, red, blue, gold, green } from '../../rendering/video/studio.js';
export function setup(S, d, id) {
  const planning = id === 'receding',
    obj = planning ? 'box' : id,
    states = d[obj],
    goals = d[obj + 'Goal'],
    poses = d[obj + 'Pose'];
  S.look([0.485, -0.834, 0.704], [0.1, -0.05, 0.195]);
  function prop(p) {
    let mesh =
      obj === 'box'
        ? S.add(new S.T.BoxGeometry(0.05, 0.05, 0.05), gold, p.slice(0, 3))
        : S.disk(p.slice(0, 3), 0.025, 0.05, gold);
    if (obj === 'box') mesh.quaternion.fromArray(p, 3);
    else mesh.quaternion.premultiply(new S.T.Quaternion().fromArray(p, 3));
  }
  return (t) => {
    // Show a complete plan first, then shorten each successive planning cycle.
    let k = 0,
      u = 0,
      f;
    if (planning) {
      let left = t;
      while (k < states.length - 2 && left > cycle(k)) {
        left -= cycle(k);
        k++;
      }
      u = clamp(left / cycle(k));
      f = k + clamp((u - 0.72) / 0.28);
    } else f = clamp(t / 14.85) * (states.length - 1);
    const arm = sample(states, f),
      g = goals[Math.min(Math.floor(f), goals.length - 1)];
    S.floor();
    const corners = [
      [0.05, 0, 0.001],
      [0.05, -0.1, 0.001],
      [0.15, -0.1, 0.001],
      [0.15, 0, 0.001],
    ];
    corners.forEach((p, i) => S.rod([p, corners[(i + 1) % 4]], 0.0016, green));
    S.disk([...g, 0.0015], 0.022, 0.002, green);
    prop(sample(poses, f));
    if (planning) {
      let forecast = d.forecasts[k],
        h = clamp(u / 0.55) * 10,
        fade = 1 - clamp((u - 0.72) / 0.25);
      for (let i = forecast.length - 1; i >= 0; i--) {
        let points = sample(forecast[i], h);
        S.rod(points, 0.013, i ? blue : 0xf1552e, fade * (i ? 0.135 : 0.75), 0.004);
        const path = forecast[i].slice(0, Math.floor(h) + 1).map((x) => x.at(-1));
        if (path.length > 1)
          S.rod(path, i ? 0.0009 : 0.002, i ? blue : 0xff5722, fade * (i ? 0.34 : 0.95));
      }
    }
    S.rod(arm, 0.015, red, 1, 0.0048);
    S.base(arm[0], 0.022, [0, 0, -1]);
  };
}
import { cycle } from './video_cycle.js';
