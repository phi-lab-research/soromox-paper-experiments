"""Check the shared RTX visibility calculation independently of any scene."""

import numpy as np
import pytest

wp = pytest.importorskip("warp")
from paper_results.paper_rtx_visibility import visibility_uvs


@pytest.mark.parametrize(
    "device", ["cpu", "cuda"] if wp.is_cuda_available() else ["cpu"]
)
def test_visibility_follows_camera_depth(device):
    """Only surfaces between the eye and the vertex attenuate its weight."""

    # From either side the nearest triangle covers the other two.
    triangle = np.array([[-1, -1, 0], [1, -1, 0], [0, 1, 0]], dtype=np.float32)
    points = np.concatenate([triangle + [0, 0, z] for z in (1, 2, 3)]).astype(
        np.float32
    )
    indices = np.arange(len(points), dtype=np.int32)
    front = visibility_uvs(points, indices, (0, 0, 0), device)
    back = visibility_uvs(points, indices, (0, 0, 4), device)
    np.testing.assert_array_equal(front[:, 1], 0)
    weights = front[:, 0].reshape(3, 3)
    np.testing.assert_array_equal(weights[0], 1)
    assert np.all(np.diff(weights, axis=0) < 0)
    assert np.all(weights[-1] > 0)
    np.testing.assert_allclose(back[:, 0].reshape(3, 3), weights[::-1])
