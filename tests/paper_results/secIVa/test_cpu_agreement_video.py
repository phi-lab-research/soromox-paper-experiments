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
import animate_cpu_agreement as animation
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


@pytest.fixture
def compose_setup(tmp_path, monkeypatch):
    """Use fake encoders to exercise manifest and overview lifecycle directly."""
    metadata = dict(fps=30, times_s=[0.0, 3.0], width=128, height=128)
    records = []
    for case in animation.CASES:
        path = tmp_path / f"{case}.mp4"
        path.write_bytes(case.encode())
        records.append(
            dict(
                file=path.name,
                sha256=animation.sha256(path),
                metadata=dict(metadata),
                composer_sha256="old",
            )
        )
    overview = tmp_path / "cpu_simulator_agreement.mp4"
    overview.write_bytes(b"old overview")
    records.append(dict(file=overview.name, sha256=animation.sha256(overview)))
    manifest = tmp_path / "videos.json"
    manifest.write_text(json.dumps(dict(videos=records, composer_sha256="old")))
    args = SimpleNamespace(output_dir=tmp_path, cases=["planar_pcs"], force=True)
    calls = []

    def encode_case(args, case):
        path = args.output_dir / f"{case}.mp4"
        path.write_bytes(b"new case")
        return dict(
            file=path.name,
            sha256=animation.sha256(path),
            metadata=dict(metadata),
            composer_sha256="new",
        )

    def encode_overview(output_dir, components):
        calls.append(components)
        overview.write_bytes(b"new overview")
        return dict(
            file=overview.name,
            sha256=animation.sha256(overview),
            components={r["file"]: r["sha256"] for r in components},
        )

    monkeypatch.setattr(animation.shutil, "which", lambda _: "/usr/bin/ffmpeg")
    monkeypatch.setattr(animation, "compose_case", encode_case)
    monkeypatch.setattr(animation, "compose_overview", encode_overview)
    return animation, args, records, manifest, overview, calls, metadata


def test_scoped_compose_preserves_other_records_and_rebuilds_overview(compose_setup):
    animation, args, old, manifest, overview, calls, _ = compose_setup
    animation.compose(args)
    records = {r["file"]: r for r in json.loads(manifest.read_text())["videos"]}
    assert len(records) == 5
    for record in old[1:4]:
        assert records[record["file"]] == record
    assert records["planar_pcs.mp4"]["sha256"] != old[0]["sha256"]
    assert overview.read_bytes() == b"new overview"
    assert len(calls) == 1
    assert (
        records[overview.name]["components"]["planar_pcs.mp4"]
        == records["planar_pcs.mp4"]["sha256"]
    )


@pytest.mark.parametrize(
    "key,value", [("fps", 15), ("times_s", [0.0, 2.0]), ("width", 256), ("height", 256)]
)
def test_scoped_compose_invalidates_incompatible_overview(compose_setup, key, value):
    animation, args, _, manifest, overview, calls, metadata = compose_setup
    metadata[key] = value
    animation.compose(args)
    assert not overview.exists()
    assert not calls
    assert len(json.loads(manifest.read_text())["videos"]) == 4


def test_scoped_compose_failure_keeps_case_records_but_invalidates_overview(
    compose_setup, monkeypatch
):
    animation, args, old, manifest, overview, _, _ = compose_setup

    def fail(*_):
        raise RuntimeError("encoding failed")

    monkeypatch.setattr(animation, "compose_case", fail)
    with pytest.raises(RuntimeError, match="encoding failed"):
        animation.compose(args)
    assert not overview.exists()
    assert json.loads(manifest.read_text())["videos"] == old[:4]


def test_scoped_compose_refuses_untracked_changes_before_mutation(compose_setup):
    animation, args, _, manifest, overview, calls, _ = compose_setup
    original = manifest.read_bytes()
    (args.output_dir / "spatial_pcs.mp4").write_bytes(b"changed externally")
    with pytest.raises(ValueError, match="Untouched video differs"):
        animation.compose(args)
    assert manifest.read_bytes() == original
    assert overview.read_bytes() == b"old overview"
    assert not calls


def test_scoped_compose_without_force_preserves_existing_outputs(compose_setup):
    animation, args, _, manifest, overview, calls, _ = compose_setup
    original = manifest.read_bytes()
    args.force = False
    with pytest.raises(FileExistsError):
        animation.compose(args)
    assert manifest.read_bytes() == original
    assert overview.read_bytes() == b"old overview"
    assert not calls


def test_first_scoped_compose_creates_only_available_case_record(compose_setup):
    animation, args, _, manifest, overview, calls, _ = compose_setup
    manifest.unlink()
    animation.compose(args)
    assert [r["file"] for r in json.loads(manifest.read_text())["videos"]] == [
        "planar_pcs.mp4"
    ]
    assert not overview.exists()
    assert not calls
