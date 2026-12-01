"""Export and encode the CPU figure's full 0–3 s shape histories.

Run the export and compose stages on a CPU machine. Render requires the same
Newton/ovrtx installation as render_cpu_agreement_scene.py and runs through render_cpu_agreement_video.py. Intermediate frames
live in .cache; only the final MP4 files and provenance JSON belong in the repo.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter
from matplotlib.lines import Line2D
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

sys.path.insert(0, str(PAPER))
from paper_style import PAPER_STYLE_PATH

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


def compose_case(args, case):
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
            with writer.saving(fig, str(output.with_suffix(".partial.mp4")), dpi=100):
                for i, time in enumerate(meta["times_s"]):
                    img.set_data(plt.imread(frames / f"{i:05d}.png"))
                    stamp.set_text(f"t = {time:.2f} s")
                    for b in BACKENDS:
                        xy = project(data[b + "_backbones"][i], meta)
                        lines[b].set_data(xy[:, 0], xy[:, 1])
                    writer.grab_frame()
        finally:
            plt.close(fig)
    output.with_suffix(".partial.mp4").replace(output)
    return dict(
        file=output.name,
        sha256=sha256(output),
        geometry_sha256=sha256(path),
        metadata=meta,
        rendering=render_meta,
        composer_sha256=sha256(__file__),
    )


def compose_overview(output_dir, records):
    output = output_dir / "cpu_simulator_agreement.mp4"
    command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y"]
    for case in CASES:
        command += ["-i", str(output_dir / f"{case}.mp4")]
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
        str(output.with_suffix(".partial.mp4")),
    ]
    subprocess.run(command, check=True)
    output.with_suffix(".partial.mp4").replace(output)
    return dict(
        file=output.name,
        sha256=sha256(output),
        composer_sha256=sha256(__file__),
        components={r["file"]: r["sha256"] for r in records},
    )


def compose(args):
    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg is required to encode MP4 videos")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plt.style.use(PAPER_STYLE_PATH)
    plt.rcParams.update({"text.usetex": False, "font.size": 10, "savefig.bbox": None})
    manifest_path = args.output_dir / "videos.json"
    previous = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    records = {r["file"]: dict(r) for r in previous.get("videos", [])}
    selected = {f"{case}.mp4" for case in args.cases}
    overview_name = "cpu_simulator_agreement.mp4"
    for name, record in records.items():
        if name not in selected and name != overview_name:
            path = args.output_dir / name
            if not path.is_file() or sha256(path) != record["sha256"]:
                raise ValueError(f"Untouched video differs from its provenance: {name}")
        # Retain the composer revision of clips generated by the original script.
        record.setdefault("composer_sha256", previous.get("composer_sha256"))
    for name in selected:
        if (args.output_dir / name).exists() and not args.force:
            raise FileExistsError(f"{name} exists; pass --force")

    def save_manifest():
        path = manifest_path.with_suffix(".tmp")
        path.write_text(
            json.dumps(
                dict(
                    composer_sha256=sha256(__file__),
                    videos=list(records.values()),
                    method_order=list(LABELS),
                ),
                indent=2,
            )
            + "\n"
        )
        path.replace(manifest_path)

    # Invalidate before changing a component so a failed encoding cannot leave a
    # stale overview advertised alongside the updated case videos.
    records.pop(overview_name, None)
    (args.output_dir / overview_name).unlink(missing_ok=True)
    save_manifest()
    for case in args.cases:
        record = compose_case(args, case)
        records[record["file"]] = record
        save_manifest()
        print(args.output_dir / record["file"], flush=True)
    components = [records.get(f"{case}.mp4") for case in CASES]
    if all(components):
        keys = ("fps", "times_s", "width", "height")
        reference = components[0]["metadata"]
        if all(
            all(r["metadata"][key] == reference[key] for key in keys)
            for r in components
        ):
            record = compose_overview(args.output_dir, components)
            records[record["file"]] = record
            save_manifest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("export", "compose"))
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
    p.add_argument("--force", action="store_true")
    args = p.parse_args()
    if args.size < 128 or args.size % 2:
        p.error("size must be even and at least 128")
    {"export": export, "compose": compose}[args.stage](args)


if __name__ == "__main__":
    main()
