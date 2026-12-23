"""Solve the three-module helicoidal example from a SoRoMoX v0.8.0 checkout."""

import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from diffrax import Tsit5
from soromox.systems import SystemState


def export(checkout):
    sys.path.insert(0, str(Path(checkout) / "examples/simulation/gvs"))
    from simulate_helicoidal import build_robot

    jax.config.update("jax_enable_x64", True)
    robot = build_robot()
    n = robot.num_coordinates

    # Alternate distal tendons, carrying both configuration and velocity
    # between intervals. The simulation contains several complete cycles.
    @jax.jit
    def advance(y, u):
        return robot.rollout_to(
            SystemState(t=jnp.array(0.0), y=y, u=u),
            t1=0.4,
            solver_dt=0.00025,
            save_ts=jnp.linspace(0.0, 0.4, 25),
            solver=Tsit5(),
            max_steps=2000,
        ).y

    y = jnp.zeros(2 * n)
    segments = []
    for i in range(21):
        tension = jnp.zeros(robot.num_actuators).at[6 + i % 3].set(0.52)
        states = advance(y, tension)
        segments.append(np.asarray(states[:-1, :n]))
        y = states[-1]
    ts = np.concatenate(segments)
    if not np.isfinite(ts).all():
        raise ValueError("Unstable displacement")
    s = jnp.linspace(0.0, robot.segment_length.sum(), 121)
    fk = jax.jit(jax.vmap(lambda q: robot.forward_kinematics_abscissa_batched(q, s)))
    poses = np.asarray(fk(ts))
    print(poses[::24, -1, :3, 3])
    np.savez_compressed(
        "video/build/helix.npz", poses=poses[:, :, :3, :], lengths=robot.segment_length
    )


if __name__ == "__main__":
    export(sys.argv[1])
