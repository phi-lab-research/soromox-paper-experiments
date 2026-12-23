"""GVS model queries from the Python interface scene."""

import jax
import jax.numpy as jnp
from soromox.systems import (
    GVS,
    FixedBasisStrainParameterization,
    GVSSegment,
    JointSpec,
    LinkSpec,
)

jax.config.update("jax_enable_x64", True)

# A single continuum segment with linearly varying bending strain.
link = LinkSpec.circular(
    length=0.3,
    radius=0.01,
    density=1000.0,
    young_modulus=1e6,
    poisson_ratio=0.4,
    material_damping_coefficient=362.0,
    reference_strain=[0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
)
basis = FixedBasisStrainParameterization(
    family="legendre", strain_components=("kappa_y", "kappa_z"), order=1
)
segments = [
    GVSSegment(
        link=link,
        joint=JointSpec.fixed(),
        strain_parameterization=basis,
        num_gauss_points=8,
    )
]

robot = GVS.from_segments(segments)
q = jnp.zeros(robot.num_coordinates)
v = jnp.zeros(robot.num_velocities)
J = robot.jacobian(q, robot.length)
M, Cv, G = robot.dynamics_terms(q, v)
A = robot.actuation_matrix(q)
