"""Capture PCS or GVS Jacobians and inputs for the independent precision reference.

Run with PYTHONPATH selecting the SoRoMoX revision under investigation. The
reference accepts only the fixed-base, zero-order, fully active benchmark model.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import jax
import jax.numpy as jnp
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
sys.path.insert(0, str(HERE.parents[1] / "code"))
from benchmark_common import build_system_with_gauss_points, get_system_registry
from generate_derivative_benchmark import source_metadata
from soromox import custom_jvp_mode
from soromox.systems.gvs import _dynamics as spatial


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--system", choices=("pcs", "gvs"), default="gvs")
    parser.add_argument("--segments", type=int, default=32)
    parser.add_argument("--output-prefix", type=Path, required=True)
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    if jax.default_backend() != "cpu":
        raise ValueError("Run this CPU check with JAX_PLATFORMS=cpu")
    model = build_system_with_gauss_points(
        get_system_registry()[args.system], args.segments, 5, backend="jax"
    )
    keys = jax.random.split(jax.random.PRNGKey(0), 4)
    q = 1e-3 * jax.random.normal(keys[0], (model.num_coordinates,))
    v = 1e-3 * jax.random.normal(keys[1], (model.num_velocities,))
    state = model.pack_state(q, v)
    u = jnp.zeros(model.num_actuators)
    arrays = {"state": state}
    for enabled in (False, True):
        with custom_jvp_mode(enabled):

            def dynamics(value):
                return model.forward_dynamics(0.0, value, (u,))

            prefix = "custom" if enabled else "ad"
            for name, fn in (
                ("value", dynamics),
                ("jacfwd", jax.jacfwd(dynamics)),
                ("jacrev", jax.jacrev(dynamics)),
            ):
                print(prefix, name, flush=True)
                arrays[f"{prefix}_{name}"] = np.asarray(jax.jit(fn)(state))
    # Only structural node layout and physical constants come from SoRoMoX.
    # The reference evaluates the spatial dynamics independently in NumPy.
    assert not model.floating_base
    if args.system == "gvs":
        ji, ci, ck, order, indices, inertias = spatial._node_layout(model, q.dtype)
        assert len(ji) == 0
        b1, b2 = model.B_Z1[ci, ck], model.B_Z2[ci, ck]
        np.testing.assert_array_equal(b1, b2)
        widths = (
            model.segment_lengths[ci]
            * (model.integration_points[ci, ck + 1] - model.integration_points[ci, ck])
        )[order]
        reference = model.xi_ref_Z1[ci, ck][order]
        basis = b1[order]
        base_gravity = spatial._prepare(model, q, v)[1][3]
    else:
        from soromox.systems.pcs import _spatial

        omega, basis, indices, inertias = model._inertial_motion_nodes(q)
        # PCS nodes already absorb interval length into their integrated twist.
        widths = np.ones(len(indices))
        reference = omega - jnp.einsum("nij,nj->ni", basis, q[indices])
        base_gravity = _spatial.prepare(model, q, v)[1][3]

    def force(z):
        return model._applied_force(z[: q.size], z[q.size :], u, jnp.zeros_like(v))

    with custom_jvp_mode(False):
        f = jax.jit(force)(state)
        fj = jax.jit(jax.jacfwd(force))(state)
        # The benchmark's constitutive force is linear. Verify its affine form.
        offset = 0.01 * jnp.cos(jnp.arange(state.size))
        np.testing.assert_allclose(
            force(state + offset), f + fj @ offset, rtol=1e-12, atol=1e-12
        )
    prefix = args.output_prefix
    prefix.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(str(prefix) + ".npz", **arrays)
    np.savez_compressed(
        str(prefix) + "_reference_inputs.npz",
        state=state,
        indices=indices,
        widths=widths,
        reference=reference,
        basis=basis,
        inertias=inertias,
        base_gravity=base_gravity,
        force=f,
        force_jac=fj,
    )
    metadata = {
        "system": args.system,
        "segments": args.segments,
        "seed": 0,
        "state_noise": 1e-3,
        "source": source_metadata(),
        "jax": jax.__version__,
        "reference_force": "Affine force coefficients exported from model",
    }
    Path(str(prefix) + ".json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
