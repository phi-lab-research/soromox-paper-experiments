"""Geometry and curve serialization shared by the silent video attachment."""

import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "video/build"


def save(name, data):
    BUILD.mkdir(exist_ok=True)

    def encode(x):
        return np.asarray(x).round(7).tolist()

    (BUILD / (name + ".json")).write_text(
        json.dumps(data, default=encode, allow_nan=False, separators=(",", ":"))
    )


def pcs(q, length, horizontal=False, n=16):
    """Integrate constant material strain over each section. q contains strain offsets."""
    shape = q.shape[:-1]
    q = q.reshape(-1, q.shape[-1] // 6, 6)
    base = Rotation.from_quat([0.5, -0.5, 0.5, 0.5]).as_matrix()
    R = np.broadcast_to(np.eye(3) if horizontal else base, (len(q), 3, 3))
    x = np.zeros((len(q), 3))
    h = length / (q.shape[1] * n)
    rows = [x]
    for part in q.transpose(1, 0, 2):
        w = part[:, :3] * h
        v = (part[:, 3:] + [1.0, 0.0, 0.0]) * h
        a = np.linalg.norm(w, axis=1)[:, None]
        # Left Jacobian of SO(3), with a series expansion at zero.
        s = np.maximum(a, 1.0e-5)
        b = 0.5 * np.sinc(a / (2 * np.pi)) ** 2
        c = np.where(a < 1.0e-4, 1 / 6 - a**2 / 120, (s - np.sin(s)) / s**3)
        cross = np.cross(w, v)
        dx = v + b * cross + c * np.cross(w, cross)
        rot = Rotation.from_rotvec(w).as_matrix()
        for _ in range(n):
            x = x + (R @ dx[..., None])[..., 0]
            rows.append(x)
            R = R @ rot
    return np.stack(rows, axis=1).reshape(*shape, len(rows), 3)


def at(a, size):
    return a[np.linspace(0, len(a) - 1, size).round().astype(int)]
