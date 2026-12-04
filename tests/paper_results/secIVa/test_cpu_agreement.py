"""Check the scientific comparison and its projection into the rendered scenes."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

CODE = (
    Path(__file__).resolve().parents[3]
    / "paper_results/secIVa_benchmarking_sequential_cpu/code"
)
sys.path.insert(0, str(CODE))
from cpu_agreement_data import (
    BACKENDS,
    CASE,
    CASES,
    backbone_rms,
    normalized_backbone_rmse,
    common_times,
    load_comparison,
    positions_at,
)
from plot_cpu_agreement import project


def test_rms_is_euclidean_and_uses_whole_backbone():
    displacement = np.array([[[3.0, 4.0, 0.0], [0.0, 0.0, 0.0]]])
    np.testing.assert_allclose(backbone_rms(displacement), [5 / np.sqrt(2)])


def test_time_intersection_does_not_phase_align():
    runs = {
        "a": {"t_ts": np.array([0.0, 0.1, 0.2, 0.3])},
        "b": {"t_ts": np.array([0.0, 0.2, 0.4])},
    }
    np.testing.assert_allclose(common_times(runs), [0.0, 0.2])
    runs["b"]["t_ts"] += 0.01
    with pytest.raises(ValueError, match="common"):
        common_times(runs)


def test_time_sampling_rejects_extrapolation():
    run = {
        "t_ts": np.array([0.0, 1.0]),
        "p_ts": np.array([[[0.0, 0.0, 0.0]], [[2.0, 4.0, 6.0]]]),
    }
    np.testing.assert_allclose(positions_at(run, [0.5]), [[[1.0, 2.0, 3.0]]])
    with pytest.raises(ValueError, match="extrapolate"):
        positions_at(run, [1.1])


@pytest.mark.parametrize("case", CASES)
def test_saved_snapshots_match_data_and_share_camera(case):
    c = load_comparison(CASE / "data/rollouts", case)
    assert c["t"][0] == 0 and c["t"][-1] == 3
    assert len(c["s"]) == 21
    assert len(set(c["snapshot_indices"])) == 3
    cameras = []
    for k, i in enumerate(c["snapshot_indices"]):
        with np.load(CASE / f"outputs/paper_snapshots/{case}_{k}_geometry.npz") as g:
            meta = json.loads(str(g["metadata"]))
            cameras.append(meta["camera_eye"] + meta["camera_target"])
            assert meta["time_s"] == c["t"][i]
            for b in BACKENDS:
                expected = c["points"][b][i] + meta["display_translation"]
                np.testing.assert_array_equal(g[b + "_backbone"], expected)
                pixels = project(expected, meta)
                assert np.all(pixels >= 0)
                assert np.all(pixels < [meta["width"], meta["height"]])
    np.testing.assert_allclose(cameras, [cameras[0]] * 3)


def test_projection_targets_image_center():
    meta = dict(
        camera_eye=[0, -2, 0],
        camera_target=[0, 0, 0],
        width=500,
        height=720,
        vertical_fov_degrees=45,
    )
    np.testing.assert_allclose(
        project(np.array([[0.0, 0.0, 0.0]]), meta), [[250.0, 360.0]]
    )


def test_normalized_rmse_averages_temporal_point_errors_and_excludes_base():
    s = np.array([0.0, 0.1, 0.2])
    delta = np.zeros((2, 3, 3))
    delta[:, 0, 0] = 99.0  # Zero-length base must not enter the normalized mean.
    delta[:, 1, :2] = [[0.003, 0.0], [0.0, 0.004]]
    delta[1, 2, 2] = 0.020
    expected = (
        100
        * (np.sqrt((0.003**2 + 0.004**2) / 2) / 0.1 + np.sqrt(0.020**2 / 2) / 0.2)
        / 2
    )
    assert normalized_backbone_rmse(delta, s) == pytest.approx(expected)
    # Scaling positions and reference lengths together preserves percentages.
    assert normalized_backbone_rmse(1000 * delta, 1000 * s) == pytest.approx(expected)


def test_normalized_rmse_requires_a_positive_reference_length():
    with pytest.raises(ValueError, match="positive reference arc length"):
        normalized_backbone_rmse(np.zeros((2, 1, 3)), np.array([0.0]))
