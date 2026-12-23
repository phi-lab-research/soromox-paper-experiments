"""Run from the repository root. Build the animation inputs from the paper data."""

import subprocess
import sys

import numpy as np

from paper_results.rendering.video_data import BUILD, ROOT, pcs, save


def main():
    # Run each experiment with its own local imports, as in a standalone invocation.
    for script in (
        "secIVa_benchmarking_sequential_cpu/code/export_cpu_backbone_comparison.py",
        "secVa_system_identification/code/export_marker_predictions_and_errors.py",
        "secVc_model_based_control/code/export_regulation_and_tracking_trajectories.py",
        "secVe_safety_constrained_control/code/export_contact_forces_and_trajectories.py",
        "secVg_parallel_rl/code/export_ppo_rollouts_and_returns.py",
    ):
        subprocess.run([sys.executable, ROOT / "paper_results" / script], check=True)

    with np.load(BUILD / "gains.npz") as a:
        save(
            "gain",
            dict(
                body=pcs(a["q"][:, ::2], 0.1),
                steps=a["steps"],
                target=a["target"],
                loss=a["loss"],
            ),
        )
    with np.load(BUILD / "horizon.npz") as a:
        save("horizon", dict(a))


if __name__ == "__main__":
    main()
