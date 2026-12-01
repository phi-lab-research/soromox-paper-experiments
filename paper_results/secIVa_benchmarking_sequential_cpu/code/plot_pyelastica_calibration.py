"""Show the calibrated PyElastica agreement with both reference backends."""

import argparse
import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from paper_style import PAPER_STYLE_PATH, PAPER_COLORS


def main():
    section = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--report", type=Path, default=section / "data/pyelastica_calibration.json"
    )
    parser.add_argument("--output-dir", type=Path, default=section / "outputs")
    args = parser.parse_args()
    report = json.loads(args.report.read_text())
    cases = [
        ("planar_pcs", "Planar PCS"),
        ("spatial_pcs", "Spatial PCS"),
        ("complex_gvs", "Complex GVS"),
        ("tendon_driven_gvs", "Tendon-driven GVS"),
    ]
    with plt.style.context(PAPER_STYLE_PATH), plt.rc_context({"font.size": 8}):
        fig, ax = plt.subplots(figsize=(180 / 25.4, 65 / 25.4))
        fig.subplots_adjust(left=0.10, right=0.99, top=0.83, bottom=0.16)
        for offset, metric, label, color in [
            (-0.25, "train_rmse_m", "0 to 2 s", PAPER_COLORS["pre_opt_1"]),
            (0, "holdout_rmse_m", "2 to 3 s", PAPER_COLORS["post_opt_1"]),
            (0.25, "full_rmse_m", "0 to 3 s", PAPER_COLORS["x_t"]),
        ]:
            values = [
                1000 * report["cases"][case]["metrics"][metric] for case, _ in cases
            ]
            ax.bar(
                np.arange(len(cases)) + offset,
                values,
                width=0.23,
                label=label,
                color=color,
            )
        ax.set_xticks(np.arange(len(cases)), [title for _, title in cases])
        ax.set_ylim(bottom=0)
        ax.set_ylabel("Backbone position\nRMSE [mm]")
        ax.grid(False)
        ax.grid(axis="y", color=".90", linewidth=0.5)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        fig.legend(
            loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.00)
        )
        args.output_dir.mkdir(parents=True, exist_ok=True)
        for suffix in ("png", "pdf"):
            path = args.output_dir / f"pyelastica_calibration.{suffix}"
            fig.savefig(path, dpi=300)
            print(f"Saved {path}")
        plt.close(fig)


if __name__ == "__main__":
    main()
