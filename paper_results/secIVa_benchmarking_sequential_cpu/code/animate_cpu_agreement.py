"""Export, RTX-render, and encode the CPU figure's full 0–3 s shape histories.

Run the export and compose stages on a CPU machine. Render requires the same
Newton/ovrtx installation as render_cpu_agreement_scene.py. Intermediate frames
live in .cache; only the final MP4 files and provenance JSON belong in the repo.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

from cpu_agreement_data import (
    CASE,
    PAPER,
    CASES,
    BACKENDS,
    LABELS,
    COLORS,
    STYLES,
    TITLES,
    load_comparison,
    sha256,
)
from export_cpu_agreement_scene import tube, fit_camera
from plot_cpu_agreement import project

CACHE = PAPER.parent / ".cache/cpu_agreement_videos"
OUTPUT = CASE / "outputs/videos"


def animation_times(start, end, fps, speed):
    if fps <= 0 or speed <= 0 or end <= start:
        raise ValueError("Require positive fps, playback speed, and duration")
    return np.linspace(start, end, round((end - start) * fps / speed) + 1)


def sample_positions(t, points, times):
    if times[0] < t[0] or times[-1] > t[-1]:
        raise ValueError("Animation cannot extrapolate the recorded rollout")
    flat = points.reshape(len(t), -1)
    return np.stack([np.interp(times, t, x) for x in flat.T], axis=1).reshape(
        len(times), -1, 3
    )


def export(args):
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    for case in args.cases:
        path = args.cache_dir / f"{case}_sequence.npz"
        if path.exists() and not args.force:
            raise FileExistsError(f"{path} exists; pass --force")
        c = load_comparison(args.data_dir, case)
        with np.load(args.snapshot_dir / f"{case}_0_geometry.npz") as g:
            arrays = {
                k: g[k].copy()
                for k in g.files
                if k != "metadata" and not k.endswith("_backbone")
            }
            meta = json.loads(str(g["metadata"]))
        if meta["source_sha256"] != c["source_sha256"]:
            raise ValueError("Export current snapshot geometry before the animation")
        times = animation_times(c["t"][0], c["t"][-1], args.fps, args.speed)
        points = {b: sample_positions(c["t"], c["points"][b], times) for b in BACKENDS}
        shift = np.array(meta["display_translation"])
        rods = [tube(p + shift) for p in points["soromox"]]
        # The full motion may dip below the three selected snapshots. Raise the
        # complete display scene, extending only its neutral gray support.
        lowest = min(mesh.vertices[:, 2].min() for mesh in rods)
        lift = max(0.0, meta["floor_height_m"] + 0.012 - lowest)
        if lift:
            shift[2] += lift
            for mesh in rods:
                mesh.apply_translation([0, 0, lift])
            arrays["mount_points"][:, 2] += lift
            top = arrays["support_points"][:, 2] > meta["floor_height_m"] + 1e-8
            arrays["support_points"][top, 2] += lift
            meta["support_height_m"] += lift
        arrays["robot_points_ts"] = np.stack([r.vertices for r in rods]).astype(
            np.float32
        )
        arrays["robot_normals_ts"] = np.stack([r.vertex_normals for r in rods]).astype(
            np.float32
        )
        arrays["robot_indices"] = rods[0].faces.astype(np.int32)
        bounds = [
            arrays["robot_points_ts"].reshape(-1, 3),
            arrays["mount_points"],
            arrays["support_points"],
        ]
        for b in BACKENDS:
            arrays[b + "_backbones"] = points[b] + shift
            bounds.append(arrays[b + "_backbones"].reshape(-1, 3))
        direction = np.array(meta["camera_eye"]) - meta["camera_target"]
        eye, target = fit_camera(np.concatenate(bounds), direction, 1.0)
        meta.update(
            camera_eye=eye,
            camera_target=target,
            width=args.size,
            height=args.size,
            display_translation=shift.tolist(),
            times_s=times.tolist(),
            fps=args.fps,
            playback_speed=args.speed,
            animation_exporter_sha256=sha256(__file__),
            interpolation="Linear interpolation at equal physical times for video display only",
            camera_scope="Fixed camera fitted to the entire 0–3 s motion",
        )
        meta.pop("time_s", None)
        meta.pop("snapshot", None)
        arrays["metadata"] = json.dumps(meta)
        np.savez_compressed(path, **arrays)
        print(path, flush=True)


def render(args):
    # Keep graphics dependencies optional for export, composition, and tests.
    import newton
    import warp as wp

    sys.path.insert(0, str(PAPER))
    from paper_render_style import PAPER_STUDIO, rgb
    from paper_rtx_studio import PaperViewerRTX, look_at

    for case in args.cases:
        path = args.cache_dir / f"{case}_sequence.npz"
        frames = args.cache_dir / f"{case}_frames"
        if frames.exists() and not args.force:
            raise FileExistsError(f"{frames} exists; pass --force")
        frames.mkdir(parents=True, exist_ok=True)
        with np.load(path) as data:
            meta = json.loads(str(data["metadata"]))
            viewer = PaperViewerRTX(
                width=meta["width"],
                height=meta["height"],
                headless=True,
                fps=meta["fps"],
                samples_per_pixel=args.samples,
            )
            model = newton.ModelBuilder().finalize(device="cuda")
            viewer.set_model(model)
            look_at(viewer, meta["camera_eye"], meta["camera_target"])
            viewer.shadow_excluded_mesh_names = ("robot",)
            try:
                for frame, time in enumerate(meta["times_s"]):
                    viewer.begin_frame(time)
                    for name in meta["mesh_names"]:
                        if frame and name != "robot":
                            continue
                        points = (
                            data["robot_points_ts"][frame]
                            if name == "robot"
                            else data[name + "_points"]
                        )
                        normals = (
                            data["robot_normals_ts"][frame]
                            if name == "robot"
                            else data[name + "_normals"]
                        )
                        viewer.log_mesh(
                            name,
                            wp.array(points, dtype=wp.vec3),
                            wp.array(data[name + "_indices"].flatten(), dtype=wp.int32),
                            normals=wp.array(normals, dtype=wp.vec3),
                            color=rgb(meta["mesh_colors"][name], linear=True),
                            roughness=PAPER_STUDIO.robot_roughness,
                            metallic=0.0,
                            opacity=meta["mesh_opacity"].get(name, 1.0),
                        )
                    # All meshes remain visible throughout this sequence. Newer
                    # ovstage token handles are incompatible with Newton's
                    # redundant per-frame visibility write, so leave that static
                    # attribute untouched while updating points and normals.
                    if frame and hasattr(viewer, "_pending_mesh_visibility"):
                        viewer._pending_mesh_visibility.clear()
                    viewer.log_state(model.state())
                    viewer.end_frame()
                    viewer.save_screenshot(str(frames / f"{frame:05d}.png"))
                    # The pixels are now on disk. Release GPU render products
                    # before the next path-traced frame allocates its buffers.
                    viewer._render_products = {}
                    if frame % 30 == 0:
                        print(
                            f"{case}: frame {frame + 1}/{len(meta['times_s'])}",
                            flush=True,
                        )
            finally:
                viewer.close()
        (frames / "render.json").write_text(
            json.dumps(
                dict(
                    geometry_sha256=sha256(path),
                    frames=len(meta["times_s"]),
                    samples_per_pixel=args.samples,
                    renderer_sha256=sha256(__file__),
                    studio=PAPER_STUDIO.manifest(),
                    studio_renderer_sha256=sha256(PAPER / "paper_rtx_studio.py"),
                ),
                indent=2,
            )
            + "\n"
        )


def compose(args):
    import matplotlib.pyplot as plt
    from matplotlib.animation import FFMpegWriter
    from matplotlib.lines import Line2D

    sys.path.insert(0, str(PAPER))
    from paper_style import PAPER_STYLE_PATH

    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg is required to encode MP4 videos")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plt.style.use(PAPER_STYLE_PATH)
    plt.rcParams.update({"text.usetex": False, "font.size": 10, "savefig.bbox": None})
    records = []
    for case in args.cases:
        output = args.output_dir / f"{case}.mp4"
        if output.exists() and not args.force:
            raise FileExistsError(f"{output} exists; pass --force")
        path = args.cache_dir / f"{case}_sequence.npz"
        frames = args.cache_dir / f"{case}_frames"
        render_meta = json.loads((frames / "render.json").read_text())
        if render_meta["geometry_sha256"] != sha256(path):
            raise ValueError("Render geometry is stale")
        c = load_comparison(args.data_dir, case)
        with np.load(path) as data:
            meta = json.loads(str(data["metadata"]))
            if meta["source_sha256"] != c["source_sha256"]:
                raise ValueError("Video source data are stale")
            if render_meta["frames"] != len(meta["times_s"]):
                raise ValueError("Incomplete rendered history")
            size = meta["width"]
            fig = plt.figure(figsize=(size / 100, (size + 80) / 100), dpi=100)
            ax = fig.add_axes([0, 0, 1, size / (size + 80)])
            img = ax.imshow(plt.imread(frames / "00000.png"))
            ax.set(xlim=(0, size), ylim=(size, 0))
            ax.set_axis_off()
            fig.text(0.03, 0.97, TITLES[CASES.index(case)], va="top", fontsize=13)
            stamp = fig.text(0.97, 0.97, "", va="top", ha="right", fontsize=12)
            fig.legend(
                [
                    Line2D([], [], color=color, ls=style, lw=1.8)
                    for color, style in zip(COLORS, STYLES)
                ],
                LABELS,
                loc="upper center",
                bbox_to_anchor=(0.5, 0.935),
                ncol=3,
                frameon=False,
            )
            lines = {}
            for b, color, style in reversed(list(zip(BACKENDS, COLORS, STYLES))):
                (lines[b],) = ax.plot([], [], color=color, ls=style, lw=1.8)
            writer = FFMpegWriter(
                fps=meta["fps"],
                codec="libx264",
                extra_args=[
                    "-crf",
                    "18",
                    "-pix_fmt",
                    "yuv420p",
                    "-movflags",
                    "+faststart",
                ],
            )
            try:
                with writer.saving(fig, str(output), dpi=100):
                    for i, time in enumerate(meta["times_s"]):
                        img.set_data(plt.imread(frames / f"{i:05d}.png"))
                        stamp.set_text(f"t = {time:.2f} s")
                        for b in BACKENDS:
                            xy = project(data[b + "_backbones"][i], meta)
                            lines[b].set_data(xy[:, 0], xy[:, 1])
                        writer.grab_frame()
            finally:
                plt.close(fig)
        records.append(
            dict(
                file=output.name,
                sha256=sha256(output),
                geometry_sha256=sha256(path),
                metadata=meta,
                rendering=render_meta,
            )
        )
        print(output, flush=True)
    if tuple(args.cases) == CASES:
        output = args.output_dir / "cpu_simulator_agreement.mp4"
        if output.exists() and not args.force:
            raise FileExistsError(f"{output} exists; pass --force")
        command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y"]
        for case in CASES:
            command += ["-i", str(args.output_dir / f"{case}.mp4")]
        command += [
            "-filter_complex",
            "[0:v][1:v][2:v][3:v]xstack=inputs=4:layout=0_0|w0_0|0_h0|w0_h0[v]",
            "-map",
            "[v]",
            "-c:v",
            "libx264",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(output),
        ]
        subprocess.run(command, check=True)
        records.append(dict(file=output.name, sha256=sha256(output)))
    (args.output_dir / "videos.json").write_text(
        json.dumps(
            dict(
                composer_sha256=sha256(__file__),
                videos=records,
                method_order=list(LABELS),
            ),
            indent=2,
        )
        + "\n"
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("export", "render", "compose"))
    p.add_argument("--data-dir", type=Path, default=CASE / "data/rollouts")
    p.add_argument(
        "--snapshot-dir", type=Path, default=CASE / "outputs/paper_snapshots"
    )
    p.add_argument("--cache-dir", type=Path, default=CACHE)
    p.add_argument("--output-dir", type=Path, default=OUTPUT)
    p.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    p.add_argument("--fps", type=int, default=30)
    p.add_argument(
        "--speed", type=float, default=0.5, help="simulation seconds per video second"
    )
    p.add_argument("--size", type=int, default=512)
    p.add_argument("--samples", type=int, default=64)
    p.add_argument("--force", action="store_true")
    args = p.parse_args()
    if args.size < 128 or args.size % 2:
        p.error("size must be even and at least 128")
    {"export": export, "render": render, "compose": compose}[args.stage](args)


if __name__ == "__main__":
    main()
