"""Export three matched-time CPU benchmark scenes per case for the paper studio."""

import argparse
import json
import sys
from pathlib import Path
import numpy as np
import trimesh
from cpu_agreement_data import CASE, PAPER, CASES, BACKENDS, load_comparison, sha256

sys.path.insert(0, str(PAPER))
from paper_render_style import PAPER_STUDIO


def tube(points, radius=0.03, sides=48):
    tangent = np.gradient(points, axis=0)
    tangent /= np.linalg.norm(tangent, axis=1)[:, None]
    ref = np.array([0.0, 1.0, 0.0])
    normal = np.cross(tangent, ref)
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    binormal = np.cross(tangent, normal)
    theta = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    rings = points[:, None] + radius * (
        np.cos(theta)[None, :, None] * normal[:, None]
        + np.sin(theta)[None, :, None] * binormal[:, None]
    )
    vertices = np.vstack((rings.reshape(-1, 3), points[0], points[-1]))
    faces = []
    for i in range(len(points) - 1):
        for j in range(sides):
            a = i * sides + j
            b = i * sides + (j + 1) % sides
            faces.extend(((a, b, b + sides), (a, b + sides, a + sides)))
    for j in range(sides):
        faces.append((len(vertices) - 2, (j + 1) % sides, j))
        a = (len(points) - 1) * sides
        faces.append((len(vertices) - 1, a + j, a + (j + 1) % sides))
    return trimesh.Trimesh(vertices, faces, process=False)


def fit_camera(bounds, direction, aspect):
    target = (bounds.min(0) + bounds.max(0)) / 2
    direction = np.asarray(direction, float)
    direction /= np.linalg.norm(direction)
    forward = -direction
    right = np.cross(forward, [0, 0, 1])
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    lo, hi = 0.1, 5.0
    for _ in range(50):
        distance = (lo + hi) / 2
        eye = target + distance * direction
        v = (bounds - eye) @ np.stack((right, up, forward), axis=1)
        half = v[:, 2] * np.tan(np.pi / 8)
        if (
            v[:, 2].min() > 0
            and max(np.max(abs(v[:, 0]) / half / aspect), np.max(abs(v[:, 1]) / half))
            < 0.91
        ):
            hi = distance
        else:
            lo = distance
    return (target + hi * direction).tolist(), target.tolist()


def export(data_dir, output, force=False):
    output.mkdir(parents=True, exist_ok=True)
    if list(output.glob("*_geometry.npz")) and not force:
        raise FileExistsError("Geometry exists; pass --force")
    for case in CASES:
        c = load_comparison(data_dir, case)
        # Keep the dark clamp short. A neutral studio riser provides clearance
        # for the deepest saved bend without extending the clamp itself.
        floor_z = -0.05
        mount_height = 0.035
        shift = np.array([0.0, 0.0, 0.05])
        support_top = shift[2] - mount_height
        support_height = support_top - floor_z
        meshes = []
        bounds = []
        for i in c["snapshot_indices"]:
            robot = tube(c["points"]["soromox"][i] + shift)
            mount = trimesh.creation.cylinder(
                radius=0.047, height=mount_height, sections=64
            )
            mount.apply_translation(shift + [0, 0, -mount_height / 2])
            support = trimesh.creation.box(extents=[0.14, 0.14, support_height])
            support.apply_translation([0, 0, (floor_z + support_top) / 2])
            # Preserve flat faces instead of smoothing normals across box edges.
            support.unmerge_vertices()
            meshes.append((robot, mount, support))
            bounds.extend((robot.vertices, mount.vertices, support.vertices))
            for b in BACKENDS:
                bounds.append(c["points"][b][i] + shift)
        direction = (
            (0, -1, 0.22)
            if case == "planar_pcs"
            else ((1, -1, 0.28) if case != "tendon_driven_gvs" else (-1, -1, 0.28))
        )
        eye, target = fit_camera(np.vstack(bounds), direction, 1.0)
        for k, (i, (robot, mount, support)) in enumerate(
            zip(c["snapshot_indices"], meshes, strict=True)
        ):
            meta = dict(
                case=case,
                snapshot=k,
                time_s=float(c["t"][i]),
                width=500,
                height=500,
                camera_eye=eye,
                camera_target=target,
                vertical_fov_degrees=45.0,
                display_translation=shift.tolist(),
                mesh_names=["robot", "mount", "support"],
                floor_height_m=floor_z,
                mount_height_m=mount_height,
                support_height_m=support_height,
                mesh_colors={
                    "robot": PAPER_STUDIO.robot,
                    "mount": PAPER_STUDIO.mount,
                    "support": PAPER_STUDIO.backdrop,
                },
                mesh_opacity={"robot": 0.35},
                source_sha256=c["source_sha256"],
                exporter_sha256=sha256(__file__),
                surface="constant-radius tube around recorded backbone",
            )
            arrays = {"metadata": json.dumps(meta)}
            for name, mesh in (
                ("robot", robot),
                ("mount", mount),
                ("support", support),
            ):
                arrays.update(
                    {
                        name + "_points": np.asarray(mesh.vertices),
                        name + "_indices": np.asarray(mesh.faces),
                        name + "_normals": np.asarray(mesh.vertex_normals),
                    }
                )
            for b in BACKENDS:
                arrays[b + "_backbone"] = c["points"][b][i] + shift
            np.savez_compressed(output / f"{case}_{k}_geometry.npz", **arrays)
    print(output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=CASE / "data/rollouts")
    p.add_argument("--output-dir", type=Path, default=CASE / "outputs/paper_snapshots")
    p.add_argument("--force", action="store_true")
    a = p.parse_args()
    export(a.data_dir, a.output_dir, a.force)
