"""Composite the RTX helices over a stable studio floor for the GPU sequence."""

import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from paper_render_style import PAPER_STUDIO, rgb

FPS = 24
FOV = 45.0
FLOOR = -0.05
PITCH = 0.36
RADIUS = 0.07


def layout(frame):
    """Return the same growing lattice and camera for both rendering passes."""
    m = np.clip((frame / FPS - 1.6) / 1.05, 0, 10)
    x, y = np.meshgrid(np.arange(-16, 16), np.arange(-2, 30))
    order = np.argsort((x**2 + y**2 + 20 * (y < 0)).ravel(), kind="stable")[
        : round(2**m)
    ]
    offset = (
        np.column_stack((x.ravel()[order], y.ravel()[order], np.zeros(len(order))))
        * PITCH
    )
    u = np.clip((frame / FPS - 2.6) / 10.6, 0, 1)
    ease = u * u * (3 - 2 * u)
    distance = (0.98 + 1.55 * ease) / (2 * np.tan(np.deg2rad(FOV / 2)))
    angle = np.deg2rad(12 + 1.8 * ease)
    target = np.array([0, 0.22 * ease, 0.315 + 0.13 * ease])
    eye = target + distance * np.array(
        [0.18 * np.cos(angle), -0.98367 * np.cos(angle), np.sin(angle)]
    )
    return offset, eye, target


def studio(frame, h, w):
    """Trace camera rays to the floor and shade only the mount footprints."""
    mounts, eye, target = layout(frame)
    forward = target - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0, 0, 1])
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    f = h / (2 * np.tan(np.deg2rad(FOV / 2)))
    v = ((h - 1) / 2 - np.arange(h, dtype=np.float32)[:, None]) / np.float32(f)
    u = (np.arange(w, dtype=np.float32)[None, :] - (w - 1) / 2) / np.float32(f)
    # A seamless sweep, with no distant horizon or distant cast shadows.
    wall = np.array(rgb(PAPER_STUDIO.backdrop)[::-1], np.float32) * 255
    ground = np.array(rgb(PAPER_STUDIO.surface)[::-1], np.float32) * 255
    mix = np.clip(0.5 - 2.6 * v, 0, 1)
    mix = mix * mix * (3 - 2 * mix)
    background = wall + mix[..., None] * (ground - wall)

    # Work in metres so the penumbra follows the camera throughout the dolly.
    forward, right, up, eye = (a.astype(np.float32) for a in (forward, right, up, eye))
    z = forward[2] + v * up[2]
    depth = (FLOOR - eye[2]) / np.minimum(z, -0.01)
    x, y = [eye[j] + depth * (forward[j] + u * right[j] + v * up[j]) for j in (0, 1)]
    ix, iy = np.rint(x / PITCH), np.rint(y / PITCH)
    # Fade in the contact patch once, when a new mount first enters the grid.
    # The population doubles every 1.05 s and rounds to the nearest integer.
    first = (1.6 + 1.05 * np.log2(np.arange(len(mounts)) + 0.5)) * FPS
    first[0] = -FPS
    fade = np.clip((frame - first + 1) / 7, 0, 1)
    occupied = np.zeros((32, 32), dtype=np.float32)
    mx, my = np.rint(mounts[:, :2] / PITCH).astype(int).T
    occupied[my + 2, mx + 16] = fade * fade * (3 - 2 * fade)
    active = occupied[
        (iy + 2).astype(int).clip(0, 31), (ix + 16).astype(int).clip(0, 31)
    ]
    active *= (ix >= -16) & (ix < 16) & (iy >= -2) & (iy < 30) & (z < 0)
    r = np.hypot(x - ix * PITCH, y - iy * PITCH)
    d = np.maximum(r - RADIUS, 0)
    shade = 36 * np.exp(-((d / 0.016) ** 2)) + 16 * np.exp(-((d / 0.055) ** 2))
    shade *= np.clip((PITCH / 2 - r) / 0.03, 0, 1) * active
    return background - shade[..., None]


def compose(image, frame):
    """Keep opaque RTX pixels, and transfer mixed edge pixels to the new floor."""
    import cv2

    h, w = image.shape[:2]
    # The sleeve is coral and the mounts are charcoal. Both have a low blue
    # channel, well separated from the neutral RTX cyclorama even in shadow.
    b = image[:, :, 0]
    kernel = np.ones((5, 5), np.uint8)
    high = cv2.dilate(b, kernel).astype(np.float32)
    low = cv2.erode(b, kernel).astype(np.float32)
    bg = studio(frame, h, w)
    result = bg.copy()
    solid = b < 92
    result[solid] = image[solid]
    # Use only a narrow contour for alpha estimation. No robot pose or color
    # is blended with another frame.
    edge = (low < 92) & ~solid & (high - b > 6)
    alpha = ((high[edge] - b[edge]) / (high[edge] - low[edge]))[:, None]
    old = high[edge, None] - np.array([0, 3, 5], np.float32)
    result[edge] = image[edge] + (1 - alpha) * (bg[edge] - old)
    return np.rint(result).clip(0, 255).astype(np.uint8)


def main():
    import cv2

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--frames", type=int, nargs="+", default=range(336))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for frame in args.frames:
        name = f"{frame:04d}.png"
        image = cv2.imread(str(args.source / name))
        if image is None:
            raise FileNotFoundError(args.source / name)
        if not cv2.imwrite(str(args.output / name), compose(image, frame)):
            raise OSError(args.output / name)


if __name__ == "__main__":
    main()
