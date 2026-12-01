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
