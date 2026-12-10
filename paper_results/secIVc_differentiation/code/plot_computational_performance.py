"""Compose GPU throughput and CPU derivative speedup in the paper style."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np

PAPER = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PAPER))
sys.path.insert(0, str(PAPER / "secIVb_parallel_rollouts_gpu/code"))
from paper_style import PAPER_COLORS, PAPER_STYLE_PATH
from gpu_scaling_data import audit_measurements, sha256
from plot_gpu_scaling_compact import draw_scaling

QUERY_COLORS = dict(
    zip(
        ("state_jvp", "state_vjp", "state_jacfwd", "state_jacrev", "rollout_gradient"),
        (
            PAPER_COLORS[k]
            for k in ("pre_opt_1", "x_t", "ground_truth", "post_opt_3", "post_opt_1")
        ),
        strict=True,
    )
)
QUERY_LABELS = {
    "state_jvp": "State JVP",
    "state_vjp": "State VJP",
    "state_jacfwd": "Jacobian (forward)",
    "state_jacrev": "Jacobian (reverse)",
    "rollout_gradient": "Rollout gradient",
}
SYSTEM_LABELS = {
    "pcs": "PCS",
    "gvs": "GVS",
    "planar_pcs": "Planar PCS",
    "pendulum": "Pendulum",
    "articulated_soft_robot": "Articulated",
}
# Stable even when only one system is plotted. Markers also distinguish systems
# in grayscale and at the isolated measured points of a sparse sweep.
SYSTEM_STYLES = {
    "pcs": ("-", "o"),
    "gvs": ("--", "s"),
    "planar_pcs": (":", "^"),
    "pendulum": ("-.", "D"),
    "articulated_soft_robot": ((0, (5, 2)), "p"),
}
PROTOCOL_KEYS = (
    "gauss_points",
    "rollout_steps",
    "rollout_dt",
    "state_noise",
    "seed",
    "warmups",
    "repeats",
    "calls_per_sample",
    "rtol",
    "atol",
)
ENVIRONMENT_KEYS = (
    "cpu_model",
    "cpu_affinity",
    "jax_version",
    "jaxlib_version",
    "python_version",
    "x64_enabled",
    "generator_sha256",
    "factory_sha256",
)


def load_measurements(paths, systems, queries, allow_failed_cases=False):
    """Reject incomplete, duplicate, invalid, or incompatible comparisons."""
    result, seen, settings_ref, environment_ref = [], set(), None, None
    audits, failed_cases = [], []
    affinity_by_system = {}
    for path in paths:
        document = json.loads(path.read_text())
        if (
            document.get("schema_version") != 1
            or document.get("protocol") != "cpu-identity-full-strain-v1"
        ):
            raise ValueError(f"Unsupported derivative data format: {path}")
        if document["failures"] and not allow_failed_cases:
            raise ValueError(f"Benchmark contains failed cases: {path}")
        settings = {k: document["settings"][k] for k in PROTOCOL_KEYS}
        if settings_ref is not None and settings != settings_ref:
            raise ValueError("Mixed benchmark settings")
        settings_ref = settings
        wanted = {
            (s, n, q)
            for s in document["settings"]["systems"]
            if s in systems
            for n in document["settings"]["segment_counts"]
            for q in queries
        }
        failed = set()
        for failure in document["failures"]:
            if not all(k in failure for k in ("system", "segments", "query", "error")):
                raise ValueError("Incomplete failure record")
            if failure["system"] not in systems or failure["query"] not in queries:
                continue
            key = (failure["system"], failure["segments"], failure["query"])
            if key in seen or key not in wanted:
                raise ValueError(f"Duplicate or unexpected failed case: {key}")
            seen.add(key)
            failed.add(key)
            failed_cases.append(
                {k: failure[k] for k in ("system", "segments", "query")}
            )
        found = set()
        for row in document["results"]:
            if row["system"] not in systems or row["query"] not in queries:
                continue
            key = (row["system"], row["segments"], row["query"])
            if key in seen:
                raise ValueError(f"Duplicate measurement: {key}")
            seen.add(key)
            found.add(key)
            if not row["agreement_passed"] or not row["identity_actuation"]:
                raise ValueError(f"Invalid comparison: {key}")
            factor = {"pcs": 6, "planar_pcs": 3, "gvs": 6}.get(row["system"])
            if factor and row["num_velocities"] != factor * row["segments"]:
                raise ValueError(f"Not all strains are active: {key}")
            environment = {k: row["environment"][k] for k in ENVIRONMENT_KEYS}
            if not environment["x64_enabled"] or not row["environment"][
                "device_id"
            ].startswith("cpu:"):
                raise ValueError("Expected CPU FP64 measurements")
            # Each curve compares AD/custom on one pinned core. Different
            # systems may use separate cores on the same CPU; retain that
            # provenance and reject core changes within a system's sweep.
            affinity = environment.pop("cpu_affinity")
            if (
                row["system"] in affinity_by_system
                and affinity_by_system[row["system"]] != affinity
            ):
                raise ValueError("Mixed CPU affinity within a system")
            affinity_by_system[row["system"]] = affinity
            if environment_ref is not None and environment != environment_ref:
                raise ValueError("Mixed hardware or software settings")
            environment_ref = environment
            for mode in ("ad", "custom"):
                samples = np.asarray(row[mode]["samples_s"])
                if (
                    samples.shape != (settings["repeats"],)
                    or not np.isfinite(samples).all()
                    or np.any(samples <= 0)
                ):
                    raise ValueError(f"Invalid timing samples: {key}")
                if not np.isclose(
                    row[mode]["median_s"], np.median(samples), rtol=1e-12, atol=0
                ):
                    raise ValueError(f"Inconsistent timing median: {key}")
            speedup = row["ad"]["median_s"] / row["custom"]["median_s"]
            if not np.isclose(speedup, row["speedup"], rtol=1e-12, atol=0):
                raise ValueError(f"Inconsistent speedup: {key}")
            result.append(row)
        if found | failed != wanted:
            raise ValueError(f"Incomplete or unexpected measurement grid: {path}")
        audits.append(
            {"file": path.name, "sha256": sha256(path), "run_id": document["run_id"]}
        )
    if set(r["system"] for r in result) != set(systems):
        raise ValueError("Missing requested system")
    grids = [
        {r["segments"] for r in result + failed_cases if r["system"] == s}
        for s in systems
    ]
    if any(grid != grids[0] for grid in grids):
        raise ValueError("Systems must use the same segment-count sweep")
    return result, {
        "inputs": audits,
        "settings": settings_ref,
        "environment": environment_ref,
        "cpu_affinity_by_system": affinity_by_system,
        "failed_cases": failed_cases,
        "soromox_revisions": sorted(
            {
                r["environment"].get("soromox_source_revision")
                or r["environment"].get("soromox_git_revision")
                or "unknown"
                for r in result
            }
        ),
    }


def compose(
    paths, gpu_csv, output, systems, queries, force=False, allow_failed_cases=False
):
    name = "computational_performance"
    if not force and any(
        (output / f"{name}.{ext}").exists() for ext in ("pdf", "svg", "png", "json")
    ):
        raise FileExistsError("Figure exists; pass --force")
    rows, audit = load_measurements(paths, systems, queries, allow_failed_cases)
    gpu_data, gpu_audit = audit_measurements(gpu_csv)
    plt.style.use(PAPER_STYLE_PATH)
    plt.rcParams.update(
        {
            "text.usetex": False,
            "font.size": 8,
            "axes.labelsize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 7.3,
            "axes.linewidth": 0.7,
            "grid.alpha": 0.22,
            "grid.linewidth": 0.4,
            "savefig.bbox": None,
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(180 / 25.4, 56 / 25.4))
    # Reserve footer space only when an omission notice is actually present.
    bottom = 0.24 if audit["failed_cases"] else 0.15
    fig.subplots_adjust(left=0.075, right=0.985, bottom=bottom, top=0.925, wspace=0.18)
    draw_scaling(axes[0], gpu_data)
    ax = axes[1]
    for system in systems:
        style, marker = SYSTEM_STYLES[system]
        for query in queries:
            group = {
                r["segments"]: r["speedup"]
                for r in rows
                if r["system"] == system and r["query"] == query
            }
            failed_sizes = {
                r["segments"]
                for r in audit["failed_cases"]
                if r["system"] == system and r["query"] == query
            }
            sizes = sorted(set(group) | failed_sizes)
            ax.plot(
                sizes,
                [group.get(n, np.nan) for n in sizes],
                color=QUERY_COLORS[query],
                ls=style,
                marker=marker,
                ms=3,
                mfc="white",
                mew=0.7,
                lw=1.0,
            )
    query_legend = ax.legend(
        handles=[
            Line2D([], [], color=QUERY_COLORS[q], lw=1.3, label=QUERY_LABELS[q])
            for q in queries
        ],
        title=SYSTEM_LABELS[systems[0]] if len(systems) == 1 else None,
        title_fontsize=7.3,
        loc="upper left",
        frameon=False,
        handlelength=1.8,
        handletextpad=0.55,
        borderaxespad=0.45,
        labelspacing=0.1,
    )
    if len(systems) > 1:
        ax.add_artist(query_legend)
        ax.legend(
            handles=[
                Line2D(
                    [],
                    [],
                    color="#333333",
                    ls=SYSTEM_STYLES[s][0],
                    marker=SYSTEM_STYLES[s][1],
                    ms=3,
                    mfc="white",
                    mew=0.7,
                    lw=1,
                    label=SYSTEM_LABELS[s],
                )
                for s in systems
            ],
            loc="upper right",
            frameon=False,
            handlelength=2.1,
            handletextpad=0.55,
            borderaxespad=0.45,
            labelspacing=0.3,
        )
    ax.axhline(1, color="#777777", ls=(0, (1, 2)), lw=0.7, zorder=0)
    sizes = sorted({r["segments"] for r in rows + audit["failed_cases"]})
    ax.set_xscale("linear")
    ax.set_yscale("log", base=2)
    # Equal distances represent equal increases in system complexity. Keep
    # ticks sparse while retaining markers at every measured segment count.
    major_ticks = sorted(
        {min(sizes), max(sizes)}
        | {
            int(n)
            for n in MaxNLocator(nbins=4, integer=True).tick_values(
                min(sizes), max(sizes)
            )
            if min(sizes) <= n <= max(sizes)
        }
    )
    ax.set_xticks(major_ticks, [str(n) for n in major_ticks])
    margin = max(0.5, 0.03 * (max(sizes) - min(sizes)))
    ax.set_xlim(min(sizes) - margin, max(sizes) + margin)
    speedups = [r["speedup"] for r in rows] + [1.0]
    # Reserve space for the query legend above early Jacobian speedups.
    low, high = min(speedups) / 1.2, max(speedups) * (8 if len(systems) > 1 else 2.2)
    ax.set_ylim(low, high)
    ticks = [
        2.0**i
        for i in range(int(np.floor(np.log2(low))), int(np.ceil(np.log2(high))) + 1)
        if low <= 2.0**i <= high
    ]
    ax.set_yticks(ticks, [f"{t:g}" for t in ticks])
    ax.set_xlabel(r"Segments $N$")
    ax.set_ylabel("CPU derivative speedup")
    if audit["failed_cases"]:
        fig.text(
            0.73,
            0.015,
            f"{len(audit['failed_cases'])} failed comparisons omitted; see figure metadata.",
            ha="center",
            fontsize=6,
        )
    for letter, ax in zip("AB", axes, strict=True):
        ax.text(
            -0.13, 1.025, letter, transform=ax.transAxes, fontweight="bold", fontsize=10
        )
        ax.tick_params(length=2.5, pad=2)
        ax.tick_params(which="minor", length=1.3)
    output.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "svg", "png"):
        path = output / f"{name}.{ext}"
        fig.savefig(path, dpi=450)
        if ext == "svg":
            path.write_text(
                "\n".join(line.rstrip() for line in path.read_text().splitlines())
                + "\n"
            )
    plt.close(fig)
    audit.update(
        gpu=gpu_audit,
        gpu_drawer_sha256=sha256(
            PAPER / "secIVb_parallel_rollouts_gpu/code/plot_gpu_scaling_compact.py"
        ),
        gpu_envelope_opacity=0.035,
        gpu_envelope_meaning="Minimum and maximum throughput across tested sizes; not uncertainty",
        dimensions_mm=[180, 56],
        derivative_xscale="linear",
        systems=systems,
        queries=queries,
        query_colors=QUERY_COLORS,
        system_styles=SYSTEM_STYLES,
        metric="median AD runtime / median custom-rule runtime",
        custom_mode="Analytical rules where supported, with AD fallback; not a claim of analytical support for every system",
        composer_sha256=sha256(Path(__file__)),
        pdf_sha256=sha256(output / f"{name}.pdf"),
    )
    (output / f"{name}.json").write_text(json.dumps(audit, indent=2) + "\n")
    return output / f"{name}.pdf"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--derivatives", type=Path, nargs="+", required=True)
    p.add_argument(
        "--gpu-csv",
        type=Path,
        default=PAPER
        / "secIVb_parallel_rollouts_gpu/data/parallel_rollout_benchmark.csv",
    )
    p.add_argument("--systems", nargs="+", choices=list(SYSTEM_STYLES), default=["pcs"])
    p.add_argument(
        "--queries", nargs="+", choices=list(QUERY_COLORS), default=list(QUERY_COLORS)
    )
    p.add_argument("--output-dir", type=Path, default=PAPER / "final_outputs")
    p.add_argument("--force", action="store_true")
    p.add_argument(
        "--allow-failed-cases",
        action="store_true",
        help="Plot validated cases with gaps for explicitly recorded failures and a notice.",
    )
    args = p.parse_args()
    print(
        compose(
            args.derivatives,
            args.gpu_csv,
            args.output_dir,
            args.systems,
            args.queries,
            args.force,
            args.allow_failed_cases,
        )
    )


if __name__ == "__main__":
    main()
