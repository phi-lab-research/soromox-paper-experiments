import sys
import json
from pathlib import Path
import soromox

sys.path.insert(0, str(Path(soromox.__file__).resolve().parents[2]))
import jax
import jax.numpy as jnp
import numpy as np
from tests.systems.test_gvs_recursive import varied_model, state
from tests.systems.test_gvs_derivatives import _model, _inputs
from soromox.systems.gvs import _dynamics as spatial
from soromox import custom_jvp_mode

jax.config.update("jax_enable_x64", True)
for floating, full in [(False, False), (False, True), (True, False), (True, True)]:
    model = varied_model(floating=floating, full=full)
    q, v = state(model)
    a = jnp.sin(jnp.arange(model.num_velocities) * 0.3)

    def check(q, v, a):
        nodes, initial, _ = spatial._prepare(model, q, v)
        mass, c, g = spatial._assemble_prepared(model, nodes, initial)
        return (
            spatial.prepare_articulated_solver(model, nodes, initial)(mass @ a),
            spatial.inertial_bias(model, nodes, initial),
            c + g,
        )

    recovered, bias, expected = jax.jit(check)(q, v, a)
    np.testing.assert_allclose(recovered, a, rtol=1e-7, atol=1e-7)
    np.testing.assert_allclose(bias, expected, rtol=1e-10, atol=1e-10)
    print(
        json.dumps(
            {
                "floating": floating,
                "full_inertia": full,
                "velocities": model.num_velocities,
                "max_solve_error": float(jnp.max(jnp.abs(recovered - a))),
            }
        ),
        flush=True,
    )
    jax.clear_caches()
model = _model()
q, v, *_ = _inputs(model)
y = model.pack_state(q, v)
u = jnp.zeros(model.num_actuators)
rho = model.params.link.density
results = []
for enabled in [False, True]:
    with custom_jvp_mode(enabled):

        def f(scale):
            return model.update_link_params(density=rho * scale).forward_dynamics(
                0.0, y, (u,)
            )

        value, tangent = jax.jit(
            lambda scale: jax.jvp(f, (scale,), (jnp.ones_like(scale),))
        )(jnp.array(1.0))
        results.append((np.asarray(value), np.asarray(tangent)))
for i in [0, 1]:
    np.testing.assert_allclose(results[0][i], results[1][i], rtol=2e-7, atol=2e-9)
print(
    json.dumps(
        {
            "parameter_jvp_passed": True,
            "max_primal_difference": float(
                np.max(np.abs(results[0][0] - results[1][0]))
            ),
            "max_derivative_difference": float(
                np.max(np.abs(results[0][1] - results[1][1]))
            ),
        }
    ),
    flush=True,
)
