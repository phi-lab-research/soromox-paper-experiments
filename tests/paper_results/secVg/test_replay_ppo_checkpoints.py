"""Test the clock alignment separately from PPO and rendering dependencies."""

import importlib.util
from pathlib import Path

import numpy as np

CASE = Path(__file__).resolve().parents[3] / "paper_results/secVg_parallel_rl"
spec = importlib.util.spec_from_file_location(
    "replay_ppo_checkpoints", CASE / "code/replay_ppo_checkpoints.py"
)
video = importlib.util.module_from_spec(spec)
spec.loader.exec_module(video)


def test_paper_clock_and_matched_replays():
    expected = [[0, 0], [0, 4], [0, 8], [1, 12], [2, 27]]
    np.testing.assert_array_equal(video.budgets(), expected)
    with np.load(CASE / "data/traj/video_policy_replays.npz") as archive:
        np.testing.assert_array_equal(archive["updates"], expected)
        np.testing.assert_array_equal(archive["minutes"], video.MINUTES)
        np.testing.assert_array_equal(archive["devices"], video.DEVICES)
        q = archive["q"]
        assert q.shape == (5, 2, 106, 6)
        assert np.isfinite(q).all()
        np.testing.assert_allclose(q[0, 0], q[2, 0])
        assert not np.allclose(q[0, 1], q[-1, 1])
        ball = archive["ball"]
        np.testing.assert_allclose(ball, np.broadcast_to(ball[0, 0], ball.shape))


def test_pre_update_callback_and_final_checkpoint(tmp_path):
    initial, stats = video.checkpoint(tmp_path, "cpu", 0)
    assert initial.name == "ppo_model_step_12800.zip"
    assert stats is None
    weights, stats = video.checkpoint(tmp_path, "gpu", 4)
    assert weights.name == "ppo_model_step_64000.zip"
    assert stats.name == "env_vecnormalize_step_51200.pkl"
    final, stats = video.checkpoint(tmp_path, "cpu", 2)
    assert final.name == "ppo_model.zip"
    assert stats.name == "env_vecnormalize.pkl"
