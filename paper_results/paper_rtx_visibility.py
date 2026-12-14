"""Compute visibility weights for overlapping translucent meshes in the paper RTX studio."""

import numpy as np
import warp as wp


@wp.kernel
def _visible_layers(
    mesh: wp.uint64,
    eye: wp.vec3,
    points: wp.array(dtype=wp.vec3),
    weights: wp.array(dtype=wp.vec2),
):
    """Attenuate each vertex according to the number of intervening surfaces.

    Args:
        mesh: Triangle mesh containing all surfaces that attenuate each other.
        eye: Camera position in world coordinates.
        points: Vertices of the combined mesh in world coordinates.
        weights: Output UVs with the visibility factor in the first component.
    """
    i = wp.tid()
    ray = points[i] - eye
    direction = wp.normalize(ray)
    # Stop one micrometre short of the vertex to avoid counting the vertex itself.
    end = wp.length(ray) - 1.0e-6
    start = float(0.0)
    count = int(0)
    # Deeper layers contribute less than 0.05% of an exposed surface.
    while start < end and count < 120:
        hit = wp.mesh_query_ray(mesh, eye + direction * start, direction, end - start)
        if not hit.result:
            break
        count += 1
        start += hit.t + 0.000001
    weights[i] = wp.vec2(1.0 / wp.pow(1.0 + 0.55 * float(count), 1.85), 0.0)


def visibility_uvs(
    points: np.ndarray, indices: np.ndarray, eye: tuple, device: str
) -> np.ndarray:
    """Encode per-vertex visibility in the first texture coordinate.

    Combine all translucent surfaces in one mesh and recompute the weights
    whenever the camera position or geometry changes.

    Args:
        points: World positions of the mesh vertices in metres, shape (N, 3).
        indices: Flat triangle indices into the combined mesh.
        eye: Camera position in world coordinates.
        device: Warp device used for ray queries.

    Returns:
        Texture coordinates of shape (N, 2). The first component attenuates
        opacity behind nearer surfaces. The second is zero.
    """
    vertices = wp.array(points, dtype=wp.vec3, device=device)
    mesh = wp.Mesh(
        points=vertices, indices=wp.array(indices, dtype=wp.int32, device=device)
    )
    weights = wp.empty(len(points), dtype=wp.vec2, device=device)
    wp.launch(
        _visible_layers,
        dim=len(points),
        inputs=[mesh.id, wp.vec3(*eye), vertices],
        outputs=[weights],
        device=device,
    )
    return weights.numpy()
