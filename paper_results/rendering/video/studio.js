// Z-up SI coordinates. A frame is a pure function of its simulation time.
import * as T from 'three';
export const V = (...x) => new T.Vector3(...x),
  red = 0xf1552e,
  blue = 0x006ba6,
  green = 0x0ead69,
  black = 0x33363b,
  gold = 0xe7ac42,
  orchid = 0x7b2cbf;
export const clamp = (v, max = 1) => Math.min(max, Math.max(0, v));
export function mix(a, b, t) {
  return Array.isArray(a) ? a.map((v, i) => mix(v, b[i], t)) : a + (b - a) * t;
}
export function sample(rows, f) {
  const i = clamp(f, rows.length - 1),
    j = Math.floor(i);
  return j === i ? rows[j] : mix(rows[j], rows[j + 1], i - j);
}
export function studio(width, height, { stencil = false, orthoHeight = 0 } = {}) {
  const renderer = new T.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true, stencil });
  renderer.setSize(width, height);
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = T.VSMShadowMap;
  document.body.append(renderer.domElement);
  const scene = new T.Scene(),
    halfY = orthoHeight / 2,
    halfX = (halfY * width) / height,
    cam = orthoHeight
      ? new T.OrthographicCamera(-halfX, halfX, halfY, -halfY, 0.003, 40)
      : new T.PerspectiveCamera(32, width / height, 0.003, 40);
  cam.up.set(0, 0, 1);
  const look = (eye, aim) => {
    cam.position.set(...eye);
    cam.lookAt(...aim);
  };
  // Match the continuous grey cyclorama and diffuse key, fill and rim of
  // paper_rtx_studio.py. Three.js light intensities are in different units.
  const bg = document.createElement('canvas');
  bg.width = 1;
  bg.height = 512;
  const ctx = bg.getContext('2d');
  const sweep = ctx.createLinearGradient(0, 0, 0, 512);
  for (const [z, color] of [
    [0, '#c1c6cb'],
    [0.46, '#d9dcde'],
    [0.75, '#c9cdd2'],
    [1, '#d3d6da'],
  ])
    sweep.addColorStop(z, color);
  ctx.fillStyle = sweep;
  ctx.fillRect(0, 0, 1, 512);
  scene.background = new T.CanvasTexture(bg);
  scene.background.colorSpace = T.SRGBColorSpace;
  const light = new T.DirectionalLight(0xffffff, 1.86);
  light.position.set(1.05, -2.45, 3.5);
  light.castShadow = true;
  Object.assign(light.shadow.camera, {
    left: -1.6,
    right: 1.6,
    top: 1.6,
    bottom: -1.6,
    near: 0.1,
    far: 7,
  });
  light.shadow.mapSize.set(1024, 1024);
  light.shadow.radius = 10;
  light.shadow.blurSamples = 24;
  light.shadow.bias = -0.00035;
  light.shadow.normalBias = 0.00045;
  const rim = new T.DirectionalLight(0xffffff, 1.05);
  rim.position.set(1, 2, 0.55);
  const fill = new T.DirectionalLight(0xffffff, 0.56);
  fill.position.set(-2, 1, 1);
  scene.add(new T.HemisphereLight(0xffffff, 0xe0e2e5, 1.36), light, fill, rim);
  const mat = (color, opacity) =>
    new T.MeshStandardMaterial({
      color,
      roughness: 0.72,
      transparent: opacity < 1,
      opacity,
      depthWrite: opacity === 1,
    });
  const active = new T.Group();
  scene.add(active);
  function add(geometry, color, position = [0, 0, 0], alpha = 1) {
    const m = new T.Mesh(geometry, mat(color, alpha));
    m.position.set(...position);
    m.castShadow = alpha === 1;
    active.add(m);
    return m;
  }
  const ball = (p, r, c = green, a = 1) => add(new T.SphereGeometry(r, 24, 16), c, p, a);
  function disk(p, r, h, color = black, axis = [0, 0, 1], r2 = r) {
    let m = add(new T.CylinderGeometry(r, r2, h, 48), color, p);
    m.quaternion.setFromUnitVectors(V(0, 1, 0), V(...axis).normalize());
    return m;
  }
  function base(p, r, axis = [0, 0, 1]) {
    disk(
      V(...p)
        .addScaledVector(V(...axis), -0.22 * r)
        .toArray(),
      r * 1.24,
      r * 0.46,
      black,
      axis,
      r * 1.55,
    );
    disk(
      V(...p)
        .addScaledVector(V(...axis), -0.55 * r)
        .toArray(),
      r * 1.63,
      r * 0.22,
      0x272a2e,
      axis,
    );
  }
  function rod(points, r, color = red, a = 1, end = r) {
    const path = new T.CatmullRomCurve3(points.map((v) => V(...v)));
    const g = new T.TubeGeometry(path, Math.max(points.length, 20), r, 32, false);
    if (end !== r) {
      const pos = g.getAttribute('position'),
        normal = g.getAttribute('normal');
      for (let k = 0; k < pos.count; k++) {
        const d = ((end - r) * Math.floor(k / 33)) / g.parameters.tubularSegments;
        pos.setXYZ(
          k,
          pos.getX(k) + normal.getX(k) * d,
          pos.getY(k) + normal.getY(k) * d,
          pos.getZ(k) + normal.getZ(k) * d,
        );
      }
    }
    const body = add(g, color, [0, 0, 0], a);
    if (a === 1) {
      const dir = path.getTangent(1);
      disk(points.at(-1), end, r * 0.015, color, dir.toArray());
    }
    return body;
  }
  function mark(p, r, c = green) {
    const m = add(new T.TorusGeometry(r, r * 0.14, 12, 48), c, p);
    m.quaternion.copy(cam.quaternion);
    m.material = new T.MeshBasicMaterial({ color: c, depthTest: false });
    m.renderOrder = 11;
  }
  // A broad pool of light fades to the grey backdrop beyond the work area.
  const pool = document.createElement('canvas');
  pool.width = pool.height = 1024;
  const p = pool.getContext('2d');
  const glow = p.createRadialGradient(512, 512, 0, 512, 512, 74);
  glow.addColorStop(0, '#dadcde');
  glow.addColorStop(0.42, '#cdd0d2');
  glow.addColorStop(1, '#b1b6ba');
  p.fillStyle = glow;
  p.fillRect(0, 0, 1024, 1024);
  const matte = new T.CanvasTexture(pool);
  matte.colorSpace = T.SRGBColorSpace;
  function floor(z = 0) {
    let m = add(new T.PlaneGeometry(28, 28), 0xc9cdd2, [0, 0, z]);
    m.material.map = matte;
    m.material.color.set(0xffffff);
    m.material.roughness = 1;
    m.receiveShadow = true;
    m.castShadow = false;
  }
  function draw() {
    renderer.render(scene, cam);
    for (const obj of active.children) {
      obj.geometry.dispose();
      obj.material.dispose();
    }
    active.clear();
  }
  return { T, cam, renderer, scene, light, add, ball, base, disk, rod, mark, floor, look, draw };
}
