"""Verify full-history video sampling and shared scene coordinates without a GPU."""

from pathlib import Path
from types import SimpleNamespace
import json
import sys

import numpy as np
import pytest

CODE = (
    Path(__file__).resolve().parents[3]
    / "paper_results/secIVa_benchmarking_sequential_cpu/code"
)
sys.path.insert(0, str(CODE))
from animate_cpu_agreement import animation_times, sample_positions, export
from cpu_agreement_data import CASE, BACKENDS, load_comparison
from plot_cpu_agreement import project


def test_video_sampling_includes_both_endpoints_and_playback_speed():
    times = animation_times(0.0, 3.0, 30, 0.5)
    assert len(times) == 181
    assert times[0] == 0.0 and times[-1] == 3.0
    np.testing.assert_allclose(np.diff(times), 1 / 60)
    with pytest.raises(ValueError):
        animation_times(0.0, 3.0, 0, 0.5)


def test_interpolation_preserves_positions_and_refuses_extrapolation():
    p = np.array([[[0.0, 1.0, 2.0]], [[2.0, 3.0, 4.0]]])
    np.testing.assert_allclose(
        sample_positions(np.array([0.0, 1.0]), p, np.array([0.5])), [[[1.0, 2.0, 3.0]]]
    )
    with pytest.raises(ValueError):
        sample_positions(np.array([0.0, 1.0]), p, np.array([0.0, 1.1]))


def test_export_keeps_every_simulator_in_one_fixed_camera(tmp_path):
    export(
        SimpleNamespace(
            cache_dir=tmp_path,
            cases=["planar_pcs"],
            force=False,
            data_dir=CASE / "data/rollouts",
            snapshot_dir=CASE / "outputs/paper_snapshots",
            fps=2,
            speed=1.0,
            size=128,
        )
    )
    c = load_comparison(CASE / "data/rollouts", "planar_pcs")
    with np.load(tmp_path / "planar_pcs_sequence.npz") as g:
        meta = json.loads(str(g["metadata"]))
        assert len(meta["times_s"]) == 7
        for b in BACKENDS:
            expected = (
                sample_positions(c["t"], c["points"][b], np.array(meta["times_s"]))
                + meta["display_translation"]
            )
            np.testing.assert_allclose(g[b + "_backbones"], expected)
            pixels = project(expected.reshape(-1, 3), meta)
            assert np.all(pixels >= 0) and np.all(pixels <= 128)
        assert g["robot_points_ts"][:, :, 2].min() > meta["floor_height_m"]
        np.testing.assert_allclose(np.ptp(g["mount_points"][:, 2]), 0.035)
