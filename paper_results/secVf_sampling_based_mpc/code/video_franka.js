// Keep the arm in the scene across frames. Only the executed state drives its joints.
export function franka({ T, scene }, { meshes, ...poses }, trial) {
  const links = Array.from({ length: 8 }, () => new T.Group());
  scene.add(...links);
  const decode = (s) => Uint8Array.from(atob(s), (c) => c.charCodeAt(0)).buffer;
  for (const { link, vertices, normals, faces, color } of meshes) {
    const geometry = new T.BufferGeometry();
    geometry.setAttribute('position', new T.BufferAttribute(new Float32Array(decode(vertices)), 3));
    geometry.setAttribute('normal', new T.BufferAttribute(new Float32Array(decode(normals)), 3));
    geometry.setIndex(new T.BufferAttribute(new Uint32Array(decode(faces)), 1));
    const paint = new T.Color().setRGB(
      ...color.map((v) => Math.max(46, Math.min(226, v)) / 255),
      T.SRGBColorSpace,
    );
    const mesh = new T.Mesh(
      geometry,
      new T.MeshStandardMaterial({ color: paint, roughness: 0.52 }),
    );
    mesh.castShadow = true;
    links[link].add(mesh);
  }
  const trajectory = poses[trial],
    p = new T.Vector3(),
    q = new T.Quaternion();
  return (f) => {
    const k = Math.floor(f),
      a = trajectory[k],
      b = trajectory[Math.ceil(f)];
    links.forEach((link, i) => {
      link.position.fromArray(a[i]).lerp(p.fromArray(b[i]), f - k);
      link.quaternion.fromArray(a[i], 3).slerp(q.fromArray(b[i], 3), f - k);
    });
  };
}
