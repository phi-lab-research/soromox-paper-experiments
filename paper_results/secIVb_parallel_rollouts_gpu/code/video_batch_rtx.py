"""Render a growing lattice from a simulated three-module helicoidal robot."""

import argparse
from pathlib import Path
import sys

import newton
import numpy as np
import warp as wp

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from paper_render_style import PAPER_STUDIO, rgb
from paper_rtx_studio import PaperViewerRTX, look_at, STUDIO_FLOOR_HEIGHT


class BatchViewer(PaperViewerRTX):
    def _write_runtime_attribute(self, paths, name, values, **kwargs):
        # All four mesh groups stay visible throughout. Avoid writing redundant
        # visibility tokens (Newton 1.8 and OVStage differ in token conversion).
        if name == "visibility" and values == ["inherited"]:
            return
        super()._write_runtime_attribute(paths, name, values, **kwargs)


def surface(viewer, name, points, color):
    # Stack independent tubular meshes, with the final vertex joined to the first.
    n, h, w, _ = points.shape
    idx = np.arange(n * h * w, dtype=np.int32).reshape(n, h, w)[:, :-1]
    other = np.roll(idx, -1, axis=2)
    faces = np.stack((idx, other, idx + w, other, other + w, idx + w), axis=-1)
    normal = np.cross(
        np.roll(points, -1, axis=2) - np.roll(points, 1, axis=2),
        np.gradient(points, axis=1),
    )
    normal /= np.maximum(1e-12, np.linalg.norm(normal, axis=-1, keepdims=True))
    viewer.log_mesh(
        name,
        wp.array(points.reshape(-1, 3), dtype=wp.vec3),
        wp.array(faces.ravel(), dtype=wp.int32),
        normals=wp.array(normal.reshape(-1, 3), dtype=wp.vec3),
        color=rgb(color, linear=True),
        roughness=PAPER_STUDIO.robot_roughness,
        metallic=0.0,
        dynamic=True,
    )


def radial(frame, sides, phase=0):
    a = phase + np.arange(sides) * (2 * np.pi / sides)
    return (
        frame[..., None, :, 1] * np.cos(a)[..., None]
        + frame[..., None, :, 2] * np.sin(a)[..., None]
    )


def scene(viewer, poses, frame):
    m = np.clip((frame / 24 - 1.6) / 1.05, 0, 10)
    side = 2 ** (m / 2)
    n = round(2**m)
    # Fill each new row and column without rearranging any previous robot.
    i = np.arange(n)
    row = np.floor(np.sqrt(i))
    k = i - row**2
    offset = np.column_stack(
        (
            np.minimum(k, row),
            np.maximum(row, k) - np.where(k < row, 0, row),
            np.zeros(n),
        )
    )
    offset[:, :2] = (offset[:, :2] - (side - 1) / 2) * 0.36
    # Real configurations from different phases of a single continuous rollout.
    pose = poses[60 + frame + (i * 37) % 106].copy()
    pose[..., 3] += offset[:, None, :]
    distance = (0.98 + 0.46 * (side - 1)) / (
        2 * np.tan(np.deg2rad(viewer.camera.fov / 2))
    )
    angle = np.deg2rad(13 + 3.3 * m)
    target = np.array([0, 0, 0.315])
    look_at(
        viewer,
        target
        + distance
        * np.array([0.32 * np.cos(angle), -0.9474 * np.cos(angle), np.sin(angle)]),
        target,
    )

    sides = 32 if n < 32 else 16 if n < 180 else 10
    stride = 1 if n < 32 else 2 if n < 180 else 5
    body = pose[:, ::stride]
    surface(
        viewer,
        "body",
        body[:, :, :, 3][:, :, None, :] + 0.023 * radial(body, sides),
        PAPER_STUDIO.robot,
    )
    # Windings follow each material frame. At long range they merge into the sleeve.
    strand = pose[:, ::stride]
    winding = np.arange(0, 121, stride)[None, None, :, None] * (18 * np.pi / 120)
    phase = (
        winding * np.array([1, -1, 1, -1, 1, -1])[None, :, None, None]
        + np.repeat(np.arange(3), 2)[None, :, None, None] * 2 * np.pi / 3
    )
    direction = radial(strand[:, None], 1, phase)
    centers = strand[:, None, :, :, 3] + 0.023 * direction[:, :, :, 0]
    tangent = np.gradient(centers, axis=2)
    binormal = np.cross(tangent, direction[:, :, :, 0])
    binormal /= np.linalg.norm(binormal, axis=-1, keepdims=True)
    a = np.arange(6) * np.pi / 3
    ribs = centers[:, :, :, None, :] + 0.0022 * (
        direction * np.cos(a)[:, None] + binormal[:, :, :, None, :] * np.sin(a)[:, None]
    )
    surface(viewer, "ribs", ribs.reshape(-1, len(body[0]), 6, 3), PAPER_STUDIO.robot)

    def lathe(name, part, r, z):
        p = (
            part[:, :, None, None, :, 3]
            + np.array(z)[:, None, None] * part[:, :, None, None, :, 0]
            + np.array(r)[:, None, None] * radial(part[:, :, None], sides)
        )
        surface(viewer, name, p.reshape(-1, len(z), sides, 3), PAPER_STUDIO.mount)

    lathe(
        "mount",
        pose[:, [0]],
        [0.07, 0.07, 0.065, 0.062, 0.046, 0.044, 0.0001],
        [STUDIO_FLOOR_HEIGHT, -0.036, -0.034, -0.033, 0.002, 0.005, 0.005],
    )
    lathe(
        "collar",
        pose[:, [0, 40, 81, 120]],
        [0.0001, 0.03, 0.032, 0.032, 0.03, 0.0001],
        [-0.009, -0.009, -0.007, 0.007, 0.009, 0.009],
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--frames", type=int, nargs="+", default=range(336))
    parser.add_argument("--samples", type=int, default=16)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    poses = np.load(args.data)["poses"]
    viewer = BatchViewer(
        width=960,
        height=760,
        headless=True,
        fps=24,
        samples_per_pixel=args.samples,
        backdrop_start=9.0,
    )
    model = newton.ModelBuilder().finalize(device="cuda")
    viewer.set_model(model)
    state = model.state()
    try:
        for frame in args.frames:
            scene(viewer, poses, frame)
            viewer.begin_frame(frame / 24)
            viewer.log_state(state)
            viewer.end_frame()
            viewer.save_screenshot(str(args.output / f"{frame:04d}.png"))
            print("Frame", frame, flush=True)
    finally:
        viewer.close()


if __name__ == "__main__":
    main()
