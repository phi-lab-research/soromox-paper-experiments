"""Export GVS predictions, selected candidates and executed poses from Section Vf."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from four_tendon_soft_arm import FourTendonSoftArm

DATA = Path(__file__).resolve().parents[1] / "data"
jax.config.update("jax_enable_x64", True)


def export():
    robot = FourTendonSoftArm().model
    s = jnp.linspace(0.0, robot.length, 24)
    fk = jax.jit(
        jax.vmap(lambda q: robot.forward_kinematics_abscissa_batched(q, s)[:, :3, 3])
    )

    def points(x):
        q = np.concatenate((x[..., 39:46], x[..., :17]), axis=-1)
        p = q.reshape(-1, 24)
        out = np.concatenate(
            [np.array(fk(jnp.asarray(p[i : i + 128]))) for i in range(0, len(p), 128)]
        )
        return out.reshape(*q.shape[:-1], 24, 3)

    result = {}
    for key, name in [("box", "seed0"), ("cylinder", "cylinder")]:
        # The released seed0 diagnostic arrays have ragged populations.
        with np.load(DATA / f"square_icem_{name}.npz", allow_pickle=True) as a:
            result[key] = points(a["X_final"])
            result[key + "Pose"] = a["object_pose"]
            result[key + "Goal"] = a["goal_xy"]
            # Both archives store the selected iCEM rollout first. Check the
            # full state before and after its first action at every replan.
            executed = a["X_final"]
            # The display arm assumes a fixed, downward-facing flange.
            np.testing.assert_allclose(
                executed[:, 39:43],
                np.broadcast_to([0, np.sqrt(0.5), 0, np.sqrt(0.5)], (len(executed), 4)),
                atol=1e-7,
            )
            selected = a["rollout_X_samples"][:, 0]
            np.testing.assert_allclose(
                selected[:, 0], executed[:-1], rtol=0, atol=1e-10
            )
            np.testing.assert_allclose(selected[:, 1], executed[1:], rtol=0, atol=1e-10)
            result[key + "Plan"] = points(selected)
            result[key + "PlanPose"] = selected[..., [34, 36, 38]]
            np.testing.assert_allclose(
                result[key + "Plan"][..., 0, :], selected[..., 43:46], atol=1e-6
            )
            np.testing.assert_allclose(
                result[key + "PlanPose"][:, 0, :2],
                result[key + "Pose"][:-1, :2],
                atol=1e-6,
            )
            if key == "box":
                xs = a["diagnostics_iter_X_samples"]
                costs = a["diagnostics_iter_cost"]
                actions = a["diagnostics_iter_U_samples"]
                preds = []
                for k, u in enumerate(a["U_best"]):
                    ranking = np.argsort(costs[k, -1])
                    best = ranking[0]
                    np.testing.assert_allclose(actions[k, -1][best, 0], u, atol=1e-8)
                    # Sample evenly across cost ranks. First entry is the selected plan.
                    preds.append(
                        xs[k, -1][
                            ranking[np.linspace(0, len(ranking) - 1, 16, dtype=int)]
                        ]
                    )
                plans = np.stack(preds)
                # The box also has all final-iteration candidates and costs.
                np.testing.assert_array_equal(selected, plans[:, 0])
                result["forecasts"] = points(plans)
                # The prediction model carries planar object position and yaw.
                # Its base orientation is fixed, and the first backbone point
                # gives its translation in the world frame.
                result["cubeForecasts"] = plans[..., [34, 36, 38]]
                np.testing.assert_allclose(
                    result["forecasts"][..., 0, :], plans[..., 43:46], atol=1e-6
                )
                np.testing.assert_allclose(
                    plans[:, :, 0],
                    np.broadcast_to(a["X_final"][:-1, None], plans[:, :, 0].shape),
                    atol=1e-6,
                )
                np.testing.assert_allclose(
                    result["cubeForecasts"][:, 0, 0, :2],
                    result["boxPose"][:-1, :2],
                    atol=1e-6,
                )
                np.testing.assert_allclose(
                    result["forecasts"][:, 0, 0], result["box"][:-1], atol=1e-5
                )
    return result


if __name__ == "__main__":
    np.savez_compressed("video/build/horizon.npz", **export())
