"""Render CPU agreement animation frames in the Newton RTX environment."""

import argparse
import json
from pathlib import Path
import sys

import newton
import numpy as np
import warp as wp

from cpu_agreement_data import PAPER, CASES, sha256

sys.path.insert(0, str(PAPER))
from paper_render_style import PAPER_STUDIO, rgb
from paper_rtx_studio import PaperViewerRTX, look_at


def render(args):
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cache-dir", type=Path, default=PAPER.parent / ".cache/cpu_agreement_videos"
    )
    parser.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    parser.add_argument("--samples", type=int, default=64)
    parser.add_argument("--force", action="store_true")
    render(parser.parse_args())


if __name__ == "__main__":
    main()
