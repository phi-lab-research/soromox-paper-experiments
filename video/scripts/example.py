import jax
import jax.numpy as jnp
from soromox.systems import PCS, LinkSpec

jax.config.update("jax_enable_x64", True)

# Two-segment spatial PCS rod with shared link specs.
num_segments = 2
ref_strain = jnp.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0])
links = [
    LinkSpec.circular(
        length=0.15,
        radius=0.01,
        density=1000.0,
        young_modulus=1e6,
        shear_modulus=1e5,
        material_damping_coefficient=362.0,  # Pa s
        reference_strain=ref_strain,
    )
    for _ in range(num_segments)
]

# Defaults: upright +z mounting and world -z gravity.
robot = PCS.from_links(links)
q = jnp.zeros(robot.num_coordinates)
s_tip = robot.segment_length.sum()
M = robot.inertia_matrix(q)
J = robot.jacobian(q, s_tip)
A = robot.actuation_matrix(q)
