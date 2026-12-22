import { sample, red, green, black, V } from '../../rendering/video/studio.js';
// Reuse recorded poses for the distant rows, as in Fig. 14A.
export function setup(S, d, id) {
  const { T, scene } = S;
  Object.assign(S.light.shadow.camera, { left: -3, right: 3, top: 3, bottom: -3, far: 12 });
  S.light.shadow.radius = 9;
  scene.fog = new T.FogExp2(0xd1d4d7, 0.17);
  const strip = id === 'intermediate';
  const count = d.body[0].length;
  S.cam.fov = strip ? 20 : 38;
  S.cam.updateProjectionMatrix();
  const startLight = S.light.position.clone();
  scene.add(S.light.target);
  const grid = [];
  for (let r = 0; r < 53; r++)
    for (let j = -34; j < 34; j++) {
      const x = (j + 0.5) * 0.28,
        y = r * 0.28;
      if (Math.abs(x) < 0.81 * (y + 1.8) + 0.38)
        grid.push({ x, y, i: (r * 13 + j * 7 + 256) % count });
    }
  const mesh = (geometry, color, count) => {
    const m = new T.InstancedMesh(
      geometry,
      new T.MeshStandardMaterial({ color, roughness: 0.75 }),
      count,
    );
    m.frustumCulled = false;
    m.castShadow = true;
    scene.add(m);
    return m;
  };
  const sides = 24;
  const arms = d.body[0].map((_, i) => {
    const offsets = grid.filter((p) => p.i === i);
    const arm = mesh(new T.BufferGeometry(), red, offsets.length);
    offsets.forEach(({ x, y }, j) => arm.setMatrixAt(j, new T.Matrix4().makeTranslation(x, y, 0)));
    return arm;
  });
  const targets = mesh(new T.SphereGeometry(0.013, 16, 10), green, grid.length);
  const caps = mesh(new T.CircleGeometry(0.025, sides), red, grid.length);
  const mounts = mesh(
    new T.CylinderGeometry(0.033, 0.041, 0.017, 32).rotateX(Math.PI / 2),
    black,
    grid.length,
  );
  const feet = mesh(
    new T.CylinderGeometry(0.044, 0.044, 0.005, 32).rotateX(Math.PI / 2),
    0x272a2e,
    grid.length,
  );
  const temp = new T.Object3D();
  grid.forEach(({ x, y }, k) => {
    mounts.setMatrixAt(k, new T.Matrix4().makeTranslation(x, y, -0.0085));
    feet.setMatrixAt(k, new T.Matrix4().makeTranslation(x, y, -0.0195));
  });
  return (t) => {
    S.floor(-0.022);
    // Move along an aisle, descending to just above the 0.25 m tip
    // envelope. Rise before the cut to the paired policy replays at 8 s.
    const smooth = (x) => x * x * (3 - 2 * x);
    const descend = smooth(Math.min(t / 3.25, 1));
    const rise = smooth(Math.max(0, (t - 4.8) / 5.2));
    const eyeX = strip ? -0.42 + 0.12 * t : 0.068 * Math.sin(t * 0.8);
    const eyeY = strip ? -0.96 + 0.19 * t : -1.13 + 0.47 * t - 0.0009 * t * t * t;
    const eyeZ = strip ? 0.52 - 0.09 * descend : 0.609 - 0.303 * descend + 1.18 * rise;
    const pitch = strip ? 0.34 - 0.08 * descend : 0.286 - 0.087 * descend + 0.33 * rise;
    S.look(
      [eyeX, eyeY, eyeZ],
      [eyeX + 0.046 * Math.cos(t * 0.8), eyeY + 1, eyeZ - Math.tan(pitch)],
    );
    S.light.target.position.y = eyeY + 1.55;
    S.light.position.copy(startLight).add(S.light.target.position);
    // Only the simulation clock runs at 5×. The camera uses film seconds above.
    const simulationTime = 5 * t;
    const bodies = sample(d.body, simulationTime * 15),
      balls = sample(d.ball, simulationTime * 15);
    // Build a single continuous surface per recorded robot, then instance it
    // at fixed offsets. The near rows retain their circular cross sections.
    const directions = bodies.map((points, i) => {
      const curve = new T.CatmullRomCurve3(points.map((v) => V(...v)));
      arms[i].geometry.dispose();
      arms[i].geometry = new T.TubeGeometry(curve, 10, 0.025, sides, false);
      return curve.getTangent(1);
    });
    grid.forEach(({ x, y, i }, k) => {
      const off = V(x, y, 0);
      temp.position.set(...bodies[i].at(-1)).add(off);
      temp.quaternion.setFromUnitVectors(V(0, 0, 1), directions[i]);
      temp.updateMatrix();
      caps.setMatrixAt(k, temp.matrix);
      targets.setMatrixAt(k, new T.Matrix4().makeTranslation(V(...balls[i]).add(off)));
    });
    caps.instanceMatrix.needsUpdate = true;
    targets.instanceMatrix.needsUpdate = true;
  };
}
