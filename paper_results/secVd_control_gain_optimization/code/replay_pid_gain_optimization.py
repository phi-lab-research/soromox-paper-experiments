"""Recompute closed-loop motion at saved gains from a single optimizer run."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from secvd_case import build_evaluator


def export():
    archive = (
        Path(__file__).resolve().parents[1]
        / "data/synergistic/optimization_results.npz"
    )
    with np.load(archive) as a:
        problem = build_evaluator("synergistic", solver_dt=float(a["solver_dt"]))
        b = int(a["best_batch"])
        checkpoints = [0, 1, 4, 15, int(a["best_iteration"][b])]

        @jax.jit
        def run(gains):
            (loss, aux), _ = problem.gradient_fn({"opt_ctr_params": gains})
            return loss, aux["q_ts"]

        rows = []
        for step in checkpoints:
            loss, q = run(
                {k: jnp.asarray(a["history_" + k][step, b]) for k in ["Kp", "Ki", "Kd"]}
            )
            expected = a["history_loss"][step, b]
            print(step, float(loss), expected, flush=True)
            np.testing.assert_allclose(loss, expected, rtol=0.002)
            rows.append(np.asarray(q)[::10])
        np.testing.assert_allclose(rows[-1], a["q_ts_best"][b, ::10], atol=1.0e-4)
        return dict(
            q=np.array(rows),
            target=a["x_des_ts"][0, 3:],
            steps=checkpoints,
            loss=a["history_loss"][:, b],
        )


if __name__ == "__main__":
    np.savez_compressed("video/build/gains.npz", **export())
