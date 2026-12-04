"""Four-case CPU backbone agreement figure with shared studio snapshots."""

import argparse
import json
from pathlib import Path
import sys
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from cpu_agreement_data import (
    CASE,
    PAPER,
    CASES,
    BACKENDS,
    REFERENCE,
    LABELS,
    TITLES,
    COLORS,
    STYLES,
    load_comparison,
    metrics,
    sha256,
)

sys.path.insert(0, str(PAPER))
from paper_render_style import PAPER_STUDIO
from paper_style import PAPER_STYLE_PATH

NAME = "cpu_simulator_agreement"


def project(points, meta):
    eye = np.array(meta["camera_eye"], dtype=float)
    forward = np.array(meta["camera_target"], dtype=float) - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    v = (points - eye) @ np.stack((right, up, forward), axis=1)
    scale = meta["height"] / (
        2 * v[:, 2] * np.tan(np.deg2rad(meta["vertical_fov_degrees"]) / 2)
    )
    return np.column_stack(
        (meta["width"] / 2 + scale * v[:, 0], meta["height"] / 2 - scale * v[:, 1])
    )


def compose(data_dir, snapshots, output, force=False):
    targets = [output / f"{NAME}.{ext}" for ext in ("pdf", "png", "svg", "json")]
    if not force and any(p.exists() for p in targets):
        raise FileExistsError("Figure exists; pass --force")
    comparisons = [load_comparison(data_dir, c) for c in CASES]
    plt.style.use(PAPER_STYLE_PATH)
    plt.rcParams.update(
        {
            "text.usetex": False,
            "font.size": 8,
            "axes.labelsize": 8,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "legend.fontsize": 8,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "svg.hashsalt": "cpu-simulator-agreement",
            "savefig.bbox": None,
        }
    )
    width, height = 180.0, 148.0
    fig = plt.figure(figsize=(width / 25.4, height / 25.4))

    def axes(x, y, w, h):
        return fig.add_axes([x / width, y / height, w / width, h / height])

    fig.legend(
        [Line2D([], [], color=c, ls=s, lw=1.5) for c, s in zip(COLORS, STYLES)],
        LABELS,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.998),
        ncol=3,
        frameon=False,
        handlelength=2.7,
    )
    maximum = max(e.max() for c in comparisons for e in c["errors"].values())
    ymax = 5 * np.ceil(maximum / 5)
    manifests = []
    for index, c in enumerate(comparisons):
        col = index % 2
        row = index // 2
        x0 = 3 + col * 90
        y0 = 9 + (1 - row) * 69
        fig.text(
            x0 / width,
            (y0 + 62) / height,
            f"{'ABCD'[index]}  {TITLES[index]}",
            va="top",
            fontsize=9.5,
        )
        scene_records = []
        for k, tindex in enumerate(c["snapshot_indices"]):
            name = f"{c['case']}_{k}"
            path = snapshots / (name + ".png")
            meta = json.loads(path.with_suffix(".json").read_text())
            geom = snapshots / (name + "_geometry.npz")
            if meta["source_sha256"] != c["source_sha256"]:
                raise ValueError("Snapshot data are stale")
            if meta["studio"] != json.loads(json.dumps(PAPER_STUDIO.manifest())):
                raise ValueError("Snapshot studio differs")
            if meta["geometry_sha256"] != sha256(geom):
                raise ValueError("Snapshot geometry differs")
            np.testing.assert_allclose(meta["time_s"], c["t"][tindex], atol=1e-9)
            ax = axes(x0 + k * 29, y0 + 28, 28, 28)
            ax.imshow(plt.imread(path))
            ax.set_axis_off()
            ax.set_aspect("equal")
            # Backbones are projected into the exact renderer camera as vector overlays.
            # Legend order is independent of draw order: keep baseline strokes
            # above the solid reference when the simulated backbones coincide.
            for b, color, style in reversed(list(zip(BACKENDS, COLORS, STYLES))):
                points = c["points"][b][tindex] + np.array(meta["display_translation"])
                xy = project(points, meta)
                ax.plot(
                    xy[:, 0],
                    xy[:, 1],
                    color=color,
                    ls=style,
                    lw=1.3,
                    solid_capstyle="round",
                )
            ax.set_xlim(0, meta["width"])
            ax.set_ylim(meta["height"], 0)
            ax.text(
                0.06,
                0.06,
                f"{c['t'][tindex]:.2f} s",
                transform=ax.transAxes,
                va="bottom",
                ha="left",
                fontsize=7.5,
            )
            scene_records.append(
                dict(file=path.name, image_sha256=sha256(path), metadata=meta)
            )
        ax = axes(x0 + 12, y0 + 1, 73, 23)
        for b, color, style in zip(BACKENDS, COLORS, STYLES):
            if b == REFERENCE:
                continue
            ax.plot(c["t"], c["errors"][b], color=color, ls=style, lw=1.4, zorder=3)
        ax.axvline(2, color=".5", ls=":", lw=0.8)
        ax.set_xlim(0, 3)
        # Separate near-zero GVS errors from the black bottom spine.
        # Keep the same linear scale and nonnegative tick labels in all panels.
        ax.set_ylim(-0.05 * ymax, ymax)
        ax.set_yticks(np.arange(0, ymax + 1, 10))
        ax.set_xticks([0, 1, 2, 3])
        ax.set_xlabel("Time [s]", labelpad=1.5)
        ax.set_ylabel("Backbone position\nRMSE [mm]", labelpad=2)
        ax.grid(color=".90", linewidth=0.5)
        ax.spines[["top", "right"]].set_visible(False)
        manifests.append(
            dict(
                case=c["case"],
                source_sha256=c["source_sha256"],
                snapshot_times_s=c["t"][c["snapshot_indices"]].tolist(),
                sample_count=len(c["t"]),
                sample_interval_s=float(np.median(np.diff(c["t"]))),
                metrics=metrics(c),
                snapshots=scene_records,
            )
        )
    output.mkdir(parents=True, exist_ok=True)
    for p in targets[:3]:
        fig.savefig(p, dpi=300)
        if p.suffix == ".svg":
            p.write_text(
                "\n".join(line.rstrip() for line in p.read_text().splitlines()) + "\n"
            )
    plt.close(fig)
    targets[3].write_text(
        json.dumps(
            dict(
                dimensions_mm=[width, height],
                method_styles=[
                    dict(backend=b, label=label, color=color, linestyle=style)
                    for b, label, color, style in zip(BACKENDS, LABELS, COLORS, STYLES)
                ],
                cases=manifests,
                metric="Root-mean-square Euclidean position error across 21 equal reference-arc-length points, relative to SoRoMoX",
                normalized_metric="Arithmetic mean of temporal Euclidean point RMSE divided by positive reference arc length s, times 100. The fixed base at s=0 is excluded.",
                comparison_times="Intersection of recorded timestamps rounded to microseconds. No phase alignment.",
                selection="Half the first prominent SoRoMoX tip-deflection peak time, that peak, and 2.8 s; snapped to common saved times.",
                calibration_boundary_s=2,
                calibrated_cases=list(CASES),
                composer_sha256=sha256(__file__),
                data_code_sha256=sha256(
                    Path(__file__).with_name("cpu_agreement_data.py")
                ),
                pdf_sha256=sha256(targets[0]),
            ),
            indent=2,
        )
        + "\n"
    )
    print(targets[0])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=CASE / "data/rollouts")
    p.add_argument(
        "--snapshot-dir", type=Path, default=CASE / "outputs/paper_snapshots"
    )
    p.add_argument("--output-dir", type=Path, default=PAPER / "final_outputs")
    p.add_argument("--force", action="store_true")
    a = p.parse_args()
    compose(a.data_dir, a.snapshot_dir, a.output_dir, a.force)
