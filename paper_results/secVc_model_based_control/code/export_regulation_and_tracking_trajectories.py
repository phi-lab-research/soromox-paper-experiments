"""Export configuration-space comparisons and operational-space pose tracking."""

from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from paper_results.rendering.video_data import at, pcs, save


def export():
    root = Path(__file__).resolve().parents[1]
    path = (
        root
        / "operational_space_impedance_control/data/control_pcs_with_impedance_trajectory.npz"
    )
    with np.load(path) as a:
        body = pcs(a["q_traj"], 0.2)
        np.testing.assert_allclose(body[:, -1], a["x_traj_full"][:, 3:], atol=1e-8)
        goal = a["x_des_traj_full"]
        # The same full reference period and moving pose frame as the paper panel.
        period = (a["t_traj"] >= 4) & (a["t_traj"] <= 8)
        save(
            "tracking",
            dict(
                body=body[::4],
                reference=goal[period, 3:],
                center=goal[::4, 3:],
                axes=Rotation.from_rotvec(goal[::4, :3]).as_matrix().transpose(0, 2, 1),
            ),
        )
    path = (
        Path(__file__).resolve().parents[1]
        / "configuration_space_comparison/data/regulation_tracking_comparison.npz"
    )
    with np.load(path) as a:
        q = np.stack([a[f"s0_c{i}_q"] for i in range(5)], axis=1)
        ref = a["s0_c0_metrics_q_des"]
        for i in range(5):
            np.testing.assert_allclose(a[f"s0_c{i}_metrics_q_des"], ref)
        save(
            "control",
            dict(
                body=pcs(at(q, 601), 0.1, True),
                reference=pcs(at(ref, 601), 0.1, True),
                ky=at(np.column_stack([ref[:, 1], q[:, :, 1]]), 901),
                duration=float(a["s0_c0_t"][-1]),
            ),
        )


if __name__ == "__main__":
    export()
