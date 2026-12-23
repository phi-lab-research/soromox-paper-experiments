"""Recover the intermediate equilibria shown in the identification sequence."""

import identification_data as data
import identify_soft_tentacle_parameters as fit
import identify_soft_tentacle_residual as residual
import jax
import jax.numpy as jnp
import numpy as np
import optax


def optimize(fn, params, n, *, clip=False):
    optimizer = optax.adam(1.0e-2)
    if clip:
        optimizer = optax.chain(optax.clip_by_global_norm(1.0), optimizer)
    state = optimizer.init(params)
    step = jax.jit(jax.value_and_grad(fn))
    losses = []
    history = []
    for _ in range(n):
        cost, grad = step(params)
        losses.append(float(cost))
        history.append(params)
        delta, state = optimizer.update(grad, state, params)
        params = optax.apply_updates(params, delta)
    return np.array(losses), jnp.stack(history)


def export():
    jax.config.update("jax_enable_x64", True)
    # The published parameter-fitting functions reference these module constants.
    fit.E0, fit.nu0, fit.rho0 = 505000.0, 0.45, 1500.0
    fit.robot = data.build_robot(fit.E0, fit.nu0, fit.rho0)
    u = jnp.asarray(data.LOAD_PAIRS) / 0.0325
    q0 = jnp.zeros(9)
    case = 17
    measured = jnp.asarray(data.measured_from_csv(data.DATA)).reshape(-1, 12)

    def solve(z, ui):
        p = jnp.array([fit.E0, fit.nu0, fit.rho0]) + jnp.array(
            [495000.0, 0.05, 500.0]
        ) * jnp.tanh(z)
        return fit.solve_equilibrium_Enurho(fit.robot, ui, q0, *p).value

    def cost(z):
        def error(ui, markers):
            return fit.markers_from_q(fit.robot, solve(z, ui)) - markers

        return 0.5 * jnp.sum(jax.vmap(error)(u[:8], measured[:8]) ** 2) / 8

    losses, z = optimize(cost, jnp.zeros(3), 100, clip=True)
    np.testing.assert_allclose(
        losses, np.load(data.DATA / "loss_history.npy"), rtol=0.001
    )
    q = jax.jit(jax.vmap(lambda x: solve(x, u[case])))(z)
    robot = data.build_robot()
    loss_fn = residual.make_tau_loss_for_sample(
        robot, u[case], measured[case], q0, 1.0e-8
    )
    force_losses, tau = optimize(loss_fn, q0, 300)
    best = np.minimum.accumulate(force_losses)
    keep = np.flatnonzero(np.r_[True, np.diff(best) < 0])
    idx = keep[np.searchsorted(keep, np.arange(300), side="right") - 1]
    print(
        "Loss",
        losses[[0, -1]],
        "residual",
        force_losses[[0, -1]],
        "best",
        keep[-1],
        flush=True,
    )
    q_tau = jax.jit(
        jax.vmap(
            lambda x: residual.solve_equilibrium_with_tau(robot, u[case], x, q0).value
        )
    )(tau[idx])
    s = jnp.linspace(0, 0.36, 41)
    qs = jnp.concatenate([q, q_tau])
    poses = jax.jit(
        jax.vmap(lambda x: robot.forward_kinematics_abscissa_batched(x, s))
    )(qs)
    markers = jax.jit(
        jax.vmap(lambda x: residual.markers_from_q(robot, x).reshape(4, 3))
    )(qs)
    with np.load(
        data.CASE / "outputs/identification/identification_evaluation.npz"
    ) as a:
        for i, name in [
            (0, "initial"),
            (int(np.argmin(losses)), "exact_identified"),
            (100, "identified"),
            (-1, "fitted_residual"),
        ]:
            # The independent residual refit follows the same local minimum
            # to within 1 mm. All reported RMSEs use the archived evaluation.
            tol = 0.001 if name == "fitted_residual" else 1.0e-6
            np.testing.assert_allclose(markers[i], a[name + "_markers"][case], atol=tol)
    np.savez_compressed(
        "video/build/fit.npz", body=poses[:, :, :3, 3], markers=markers, steps=idx
    )


if __name__ == "__main__":
    export()
