"""Regression checks for the studio pass of the growing GPU population."""

import numpy as np

from paper_results.secIVb_parallel_rollouts_gpu.code.composite_helicoidal_grid_shadows import (
    compose,
    layout,
    studio,
)


def test_distant_backdrop_is_stationary_during_the_whole_dolly():
    # Use the render aspect ratio at quarter resolution.
    # The farthest row of bases enters the lower part of the background.
    # Check the wall above those bases, plus the full floor against a
    # synthetic shadow that changes location and brightness each frame.
    clear = np.full((190, 240, 3), 210, dtype=np.uint8)
    reference = compose(clear, 0)
    previous, _, _ = layout(0)
    for frame in range(1, 336):
        mounts, _, _ = layout(frame)
        np.testing.assert_array_equal(mounts[: len(previous)], previous)
        previous = mounts
        shadow = clear.copy()
        x = frame % 180
        shadow[:, x : x + 60] = 144 + frame % 24
        image = compose(shadow, frame)
        np.testing.assert_array_equal(image, compose(clear, frame))
        np.testing.assert_array_equal(image[:45], reference[:45])
    assert len(previous) == 1024


def test_background_changes_do_not_leak_through_or_blur_the_robot():
    arm = np.full((190, 240, 3), 205, dtype=np.uint8)
    arm[30:156, 116:124] = [46, 85, 241]
    arm[150:164, 108:132] = [59, 54, 51]
    shadow = arm.copy()
    shadow[32:60, 12:88] = 153
    for frame in (0, 173, 187, 335):
        image = compose(arm, frame)
        np.testing.assert_array_equal(image, compose(shadow, frame))
        np.testing.assert_array_equal(image[30:164, 116:124], arm[30:164, 116:124])


def test_new_mount_shadows_appear_gradually():
    # Frame 54 introduces the second arm while the camera is stationary.
    floor = np.stack([studio(frame, 190, 240) for frame in range(52, 63)])
    assert np.max(floor[0] - floor[-1]) > 40
    assert np.max(np.abs(np.diff(floor, axis=0))) < 12
