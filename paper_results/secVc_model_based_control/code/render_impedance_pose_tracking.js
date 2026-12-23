import { sample, V, red, green } from '../../rendering/video/studio.js';
// Same camera direction and target frame as export_control_tuning_scene.py.
export function setup(S, d) {
  S.look([0.043, -0.287, 0.48], [0, 0, 0.115]);
  function trace(p, r) {
    const curve = new S.T.CatmullRomCurve3(p.map((v) => V(...v)));
    const tube = S.add(new S.T.TubeGeometry(curve, p.length, r, 10, false), green);
    tube.material.dispose();
    tube.castShadow = false;
    tube.material = new S.T.MeshBasicMaterial({ color: green, depthTest: false });
    tube.renderOrder = 8;
  }
  return (t) => {
    const i = t * 25;
    const arm = sample(d.body, i);
    S.floor(-0.014);
    S.base(arm[0], 0.02);
    S.rod(arm, 0.02, red);
    for (let j = 0; j < d.reference.length - 3; j += 8) trace(d.reference.slice(j, j + 5), 0.001);
    const p = V(...sample(d.center, i));
    const [n, u, v] = sample(d.axes, i).map((a) => V(...a).normalize());
    const ring = Array.from({ length: 65 }, (_, j) => {
      const a = (2 * Math.PI * j) / 64;
      return p
        .clone()
        .addScaledVector(u, 0.022 * Math.cos(a))
        .addScaledVector(v, 0.022 * Math.sin(a))
        .toArray();
    });
    trace(ring, 0.00086);
    for (const [axis, length] of [
      [n, 0.02],
      [u, 0.022],
    ])
      trace([p.toArray(), p.clone().addScaledVector(axis, length).toArray()], 0.00086);
  };
}
