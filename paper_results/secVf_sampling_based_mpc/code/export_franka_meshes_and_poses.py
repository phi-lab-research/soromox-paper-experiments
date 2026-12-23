"""Prepare the paper's display-only FR3 for the push sequences and planning explanation."""

import argparse
import base64
import json
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import trimesh
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

BUILD = Path("video/build")


def transform(xyz, rotation):
    frame = np.eye(4)
    frame[:3, 3] = xyz
    frame[:3, :3] = rotation.as_matrix()
    return frame


def poses(robot, targets, plans):
    """Solve for fr3_link8 using the mounting convention in rendering.FrankaDisplay."""
    joints = [robot.find(f"joint[@name='fr3_joint{i}']") for i in range(1, 9)]
    origins = []
    for joint in joints:
        origin = joint.find("origin")
        xyz, rpy = [np.fromstring(origin.get(k), sep=" ") for k in ("xyz", "rpy")]
        origins.append(transform(xyz, Rotation.from_euler("xyz", rpy)))
    # All seven revolute joints in the FR3 URDF rotate about their local z.
    axes = np.array(
        [np.fromstring(j.find("axis").get("xyz"), sep=" ") for j in joints[:-1]]
    )
    bounds = [
        [float(j.find("limit").get(k)) for j in joints[:-1]] for k in ("lower", "upper")
    ]
    base = transform([0.45, 0.45, 0], Rotation.from_euler("z", -3 * np.pi / 4))
    q = np.array([0.0, -0.4, 0.0, -2.0, 0.0, 2.4, np.pi / 4])
    # The tentacle is mounted with a -pi/2 rotation about the flange y axis.
    orientation = Rotation.from_euler("y", np.pi).as_matrix()

    def frames(angles):
        links = [base]
        rotations = Rotation.from_rotvec(axes * angles[:, None]).as_matrix()
        for origin, rotation in zip(origins[:-1], rotations, strict=True):
            link = links[-1] @ origin
            link[:3, :3] = link[:3, :3] @ rotation
            links.append(link)
        return np.stack(links), links[-1] @ origins[-1]

    def solve(target, seed):
        def residual(angles):
            _, flange = frames(angles)
            error = Rotation.from_matrix(orientation.T @ flange[:3, :3]).as_rotvec()
            # Resolve redundancy by staying close to the preceding solution.
            return np.r_[flange[:3, 3] - target, 0.1 * error, 1e-4 * (angles - seed)]

        q = least_squares(residual, seed, bounds=bounds, gtol=1e-11).x
        links, flange = frames(q)
        np.testing.assert_allclose(
            flange, transform(target, Rotation.from_matrix(orientation)), atol=2e-5
        )
        return q, np.c_[
            links[:, :3, 3], Rotation.from_matrix(links[:, :3, :3]).as_quat()
        ]

    # Branch each forecast from its own executed configuration. A predicted
    # joint solution never seeds the next executed state.
    executed, predicted = [], []
    assert len(targets) == len(plans) + 1
    for k, target in enumerate(targets):
        q, links = solve(target, q)
        executed.append(links)
        if k < len(plans):
            # The planning explanation animates the full selected horizon.
            seed = q
            future = []
            for mount in plans[k, 1:]:
                seed, links = solve(mount, seed)
                future.append(links)
            predicted.append(future)
    return {
        "executed": np.array(executed).round(8).tolist(),
        "predicted": np.array(predicted).round(8).tolist(),
    }


def visuals(asset, robot):
    """Pack indexed triangles once per link for the local browser renderer."""

    def encode(values, dtype):
        return base64.b64encode(np.asarray(values, dtype=dtype).tobytes()).decode(
            "ascii"
        )

    for i in range(8):
        visual = robot.find(f"link[@name='fr3_link{i}']/visual/geometry/mesh")
        path = visual.get("filename").removeprefix("package://franka_emika_panda/")
        for mesh in trimesh.load_scene(asset / path, process=False).dump():
            yield dict(
                link=i,
                color=mesh.visual.material.main_color[:3].tolist(),
                vertices=encode(mesh.vertices, "<f4"),
                normals=encode(mesh.vertex_normals, "<f4"),
                faces=encode(mesh.faces, "<u4"),
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "asset", type=Path, help="Newton franka_emika_panda asset directory"
    )
    asset = parser.parse_args().asset
    robot = ElementTree.parse(asset / "urdf/fr3.urdf")
    with np.load(BUILD / "horizon.npz") as data:
        output = {
            name: poses(robot, data[name][:, 0], data[name + "Plan"][:, :, 0])
            for name in ("box", "cylinder")
        }
    output["meshes"] = list(visuals(asset, robot))
    (BUILD / "franka.json").write_text(json.dumps(output))
