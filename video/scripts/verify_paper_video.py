"""Inspect the rendered film with OpenCV, including QR decoding and playback."""

import json
import subprocess
from pathlib import Path

import cv2
import numpy as np

root = Path(__file__).resolve().parents[1]
timeline = json.loads(
    subprocess.check_output(
        [
            "node",
            "--input-type=module",
            "-e",
            "import {sequence,urls} from './src/timeline.js'; console.log(JSON.stringify({...sequence(),urls}))",
        ],
        cwd=root,
    )
)
video = cv2.VideoCapture(str(root / "SoRoMoX.mp4"))
assert video.isOpened()
assert int(video.get(cv2.CAP_PROP_FPS)) == 30
assert int(video.get(cv2.CAP_PROP_FRAME_COUNT)) == timeline["duration"] * 30


def frame(t):
    video.set(cv2.CAP_PROP_POS_FRAMES, round(t * 30))
    ok, image = video.read()
    assert ok and image.shape == (1080, 1920, 3)
    return image


scenes = {s["name"]: s for s in timeline["scenes"]}
np.testing.assert_array_equal(frame(4), frame(scenes["credits"]["start"] + 4))
# Check the filmed comparison, including the force band above the limit.
comparison = frame(scenes["contact"]["start"] + 12).astype(float)
blue, _, red = cv2.split(comparison)
for x1, x2, contrast in [(64, 584, blue - red), (584, 1104, red - blue)]:
    assert np.count_nonzero(contrast[264:898, x1:x2] > 65) > 8000
# At this point both curves end before x=1500. Sample the empty grid.
assert np.median((red - blue)[275:422, 1500:1770]) > 15
assert abs(np.median((red - blue)[434:449, 1500:1770])) < 5
card = frame(scenes["resources"]["start"] + 4)
for w in [1920, 1280]:
    im = cv2.resize(card, (w, round(w * 9 / 16)))
    for x, url in zip([402, 960, 1518], timeline["urls"], strict=True):
        y1, y2, x1, x2 = [round(n * w / 1920) for n in (455, 907, x - 236, x + 236)]
        found = cv2.QRCodeDetector().detectAndDecode(im[y1:y2, x1:x2])[0]
        assert found == url, (w, url, found)
for scene in scenes.values():
    for clip in scene["clips"]:
        x, y, w, h = [clip[k] for k in ("x", "y", "w", "h")]
        crops = []
        start = 0.4
        if clip["id"] == "pid_response_snapshots":
            # The first arm appears at 0.6 s. Check the staged reveal of
            # all four views before sampling the visible strip for motion.
            for i in range(4):
                image = frame(scene["start"] + i + 1)
                for j, center in enumerate([260, 727, 1194, 1661]):
                    view = image[y : y + h, center - 115 : center + 115]
                    assert (view.std() > 6) == (j <= i), (i, j)
            start = 1.0
        for offset in np.arange(start, clip["duration"] - 0.2, 0.73):
            crop = frame(scene["start"] + clip["start"] + offset)[y : y + h, x : x + w]
            assert crop.std() > 6, (clip["id"], offset)
            crops.append(cv2.resize(crop, (200, 120)))
        assert max(np.abs(c.astype(float) - crops[0]).mean() for c in crops) > 0.2, (
            clip["id"]
        )
print(
    "Verified film duration, title reprise, clip playback and all QR destinations at two resolutions."
)
