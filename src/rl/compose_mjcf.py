"""Compose single- and multi-robot MuJoCo MJCF scenes from mujoco/gyroroll_r1b.xml.

Generates:
  - mujoco/swarms/single.xml     (1 robot)
  - mujoco/swarms/side_1x2.xml   (2 robots side-by-side rigid weld, 320 mm wheel track)
  - mujoco/swarms/snake_2x1.xml  (2 robots front-rear articulated via rear +-30 deg yaw hinge)
  - mujoco/swarms/snake_3x1.xml  (3 robots front-rear articulated via 2x rear +-30 deg yaw hinges)
Plus lightweight collision-only variants (*_fast.xml) for high-throughput headless RL training.
"""

from __future__ import annotations

import copy
import math
from pathlib import Path
import struct
import xml.etree.ElementTree as ET
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BASE_XML = ROOT / "mujoco" / "gyroroll_r1b.xml"
MESH_DIR = ROOT / "mujoco" / "meshes"
OUT_DIR = ROOT / "mujoco" / "swarms"


def ensure_tire_collision_stl(r_major=0.0625, r_crown=0.025, n_theta=96, n_phi=20) -> Path:
    out_path = MESH_DIR / "wheel_tire_collision.stl"
    if out_path.is_file():
        return out_path
    MESH_DIR.mkdir(parents=True, exist_ok=True)
    thetas = np.linspace(0.0, 2.0 * math.pi, n_theta, endpoint=False)
    us = np.linspace(-0.5 * math.pi, 0.5 * math.pi, n_phi + 1)
    rings = [
        np.stack([(r_major + r_crown * math.cos(u)) * np.cos(thetas),
                  np.full_like(thetas, r_crown * math.sin(u)),
                  (r_major + r_crown * math.cos(u)) * np.sin(thetas)], axis=1)
        for u in us
    ]
    tris = []
    for j in range(n_phi):
        r0, r1 = rings[j], rings[j + 1]
        for i in range(n_theta):
            inext = (i + 1) % n_theta
            p00, p01, p10, p11 = r0[i], r0[inext], r1[i], r1[inext]
            c_mid = 0.25 * (p00 + p01 + p10 + p11)
            if np.dot(np.cross(p01 - p00, p10 - p00), c_mid) >= 0:
                tris.extend([(p00, p01, p11), (p00, p11, p10)])
            else:
                tris.extend([(p00, p11, p01), (p00, p10, p11)])
    for sgn, ring in ((-1.0, rings[0]), (1.0, rings[-1])):
        c = np.array([0.0, sgn * r_crown, 0.0])
        for i in range(n_theta):
            v1, v2 = ring[i], ring[(i + 1) % n_theta]
            if np.cross(v1 - c, v2 - c)[1] * sgn > 0:
                tris.append((c, v1, v2))
            else:
                tris.append((c, v2, v1))
    with out_path.open("wb") as f:
        f.write(b"GyroRoll R1B toroidal tire collision mesh".ljust(80, b" "))
        f.write(struct.pack("<I", len(tris)))
        for v0, v1, v2 in tris:
            n = np.cross(v1 - v0, v2 - v0)
            nl = np.linalg.norm(n)
            n = n / nl if nl > 1e-12 else np.array([0.0, 0.0, 1.0])
            f.write(struct.pack("<12fH", *n, *v0, *v1, *v2, 0))
    return out_path

# Exact R1B coupled pitch U = 0.320 m
U = 0.320

TOPOLOGIES = {
    "single": {
        "positions": [(0.0, 0.0, 0.0)],
        "welds": [],
    },
    "side_1x2": {
        # Robot 0 at y = -0.16 (right), Robot 1 at y = +0.16 (left)
        # Note in gyroroll_r1b.xml: dock_left is at y = -0.16, dock_right is at y = +0.16!
        # So r0 at y = -0.16 has r0_dock_right at y = 0.0; r1 at y = +0.16 has r1_dock_left at y = 0.0!
        "positions": [(0.0, -U / 2, 0.0), (0.0, U / 2, 0.0)],
        "welds": [("r0_dock_right", "r1_dock_left")],
    },
    "side_1x3": {
        # 3 robots side-by-side (640 mm outer wheel track) -> proves 1x2 -> 1xn scalability
        "positions": [(0.0, -U, 0.0), (0.0, 0.0, 0.0), (0.0, U, 0.0)],
        "welds": [
            ("r0_dock_right", "r1_dock_left"),
            ("r1_dock_right", "r2_dock_left"),
        ],
    },
    "snake_2x1": {
        # Robot 0 (front) at x = +0.16, Robot 1 (rear) at x = -0.16
        # r0_dock_rear (on r0_rear_head) at x = 0.0 meets r1_dock_front at x = 0.0!
        "positions": [(U / 2, 0.0, 0.0), (-U / 2, 0.0, 0.0)],
        "welds": [("r0_dock_rear", "r1_dock_front")],
    },
    "snake_3x1": {
        "positions": [(U, 0.0, 0.0), (0.0, 0.0, 0.0), (-U, 0.0, 0.0)],
        "welds": [
            ("r0_dock_rear", "r1_dock_front"),
            ("r1_dock_rear", "r2_dock_front"),
        ],
    },
    "snake_4x1": {
        # 4 robots front-rear articulated via 3x passive +-30 deg yaw hinges -> proves 3x1 -> nx1 scalability
        "positions": [(1.5 * U, 0.0, 0.0), (0.5 * U, 0.0, 0.0), (-0.5 * U, 0.0, 0.0), (-1.5 * U, 0.0, 0.0)],
        "welds": [
            ("r0_dock_rear", "r1_dock_front"),
            ("r1_dock_rear", "r2_dock_front"),
            ("r2_dock_rear", "r3_dock_front"),
        ],
    },
    "t_shape_3p1": {
        # Front 3-wide crossbar: r0 (y=-0.32), r1 (y=0.0), r2 (y=+0.32) rigidly welded left-right
        # Rear +1 tail: r3 (x=-0.32, y=0.0) attached to r1's passive +-30 deg rear yaw hinge
        "positions": [(0.0, -U, 0.0), (0.0, 0.0, 0.0), (0.0, U, 0.0), (-U, 0.0, 0.0)],
        "welds": [
            ("r0_dock_right", "r1_dock_left"),
            ("r1_dock_right", "r2_dock_left"),
            ("r1_dock_rear", "r3_dock_front"),
        ],
    },
    "grid_2x2": {
        # 2x2 minimal cycle: front pair r0 (right), r1 (left); rear pair r2 (right), r3 (left).
        # mag_weld_3 (r2_dock_right <-> r3_dock_left) can be toggled via data.eq_active for
        # Closed-Loop vs. Break-1-Keep-1 pure-rolling turns and passive straight-line relatching!
        "positions": [
            (U / 2, -U / 2, 0.0),
            (U / 2, U / 2, 0.0),
            (-U / 2, -U / 2, 0.0),
            (-U / 2, U / 2, 0.0),
        ],
        "welds": [
            ("r0_dock_right", "r1_dock_left"),
            ("r0_dock_rear", "r2_dock_front"),
            ("r1_dock_rear", "r3_dock_front"),
            ("r2_dock_right", "r3_dock_left"),
        ],
    },
}


def _prefix_attrs(elem: ET.Element, prefix: str, ref_attrs: tuple[str, ...]) -> None:
    if "name" in elem.attrib:
        elem.attrib["name"] = prefix + elem.attrib["name"]
    for attr in ref_attrs:
        if attr in elem.attrib:
            elem.attrib[attr] = prefix + elem.attrib[attr]
    for child in elem:
        _prefix_attrs(child, prefix, ref_attrs)


def build_topology_xml(name: str, fast_headless: bool = False) -> Path:
    ensure_tire_collision_stl()
    spec = TOPOLOGIES[name]
    base_tree = ET.parse(BASE_XML)
    base_root = base_tree.getroot()

    mj = ET.Element("mujoco", {"model": f"gyroroll_r1b_{name}" + ("_fast" if fast_headless else "")})
    ET.SubElement(mj, "compiler", {"angle": "radian", "meshdir": "../meshes", "autolimits": "true"})

    # Copy option & default
    opt = copy.deepcopy(base_root.find("option"))
    if fast_headless:
        # Slightly larger solver tolerance / iterations cap for fast stable RL stepping
        opt.attrib["iterations"] = "40"
    mj.append(opt)
    mj.append(copy.deepcopy(base_root.find("default")))

    # Visual settings
    vis = ET.SubElement(mj, "visual")
    ET.SubElement(vis, "headlight", {"diffuse": "0.65 0.65 0.65", "ambient": "0.32 0.32 0.32", "specular": "0.15 0.15 0.15"})
    ET.SubElement(vis, "global", {"azimuth": "135", "elevation": "-20", "offwidth": "1280", "offheight": "720"})

    # Assets (shared across all robot clones; strip visual meshes in fast_headless mode!)
    asset = ET.SubElement(mj, "asset")
    ET.SubElement(asset, "texture", {"type": "2d", "name": "groundplane", "builtin": "checker", "mark": "edge",
                                     "rgb1": "0.90 0.93 0.96", "rgb2": "0.82 0.86 0.90", "markrgb": "0.70 0.74 0.80",
                                     "width": "300", "height": "300"})
    ET.SubElement(asset, "material", {"name": "groundplane", "texture": "groundplane", "texuniform": "true",
                                      "texrepeat": "5 5", "reflectance": "0.10"})
    base_asset = base_root.find("asset")
    for item in base_asset:
        if fast_headless and item.tag == "mesh" and item.attrib.get("name") != "m_wheel_tire_collision":
            continue
        asset.append(copy.deepcopy(item))

    worldbody = ET.SubElement(mj, "worldbody")
    ET.SubElement(worldbody, "light", {"pos": "1.2 -1.2 2.8", "dir": "-0.3 0.3 -1", "directional": "true", "castshadow": "false"})
    ET.SubElement(worldbody, "geom", {
        "name": "floor", "size": "0 0 0.05", "type": "plane", "material": "groundplane",
        "contype": "1", "conaffinity": "7", "condim": "4", "friction": "1.0 0.005 0.0005",
    })

    equality = ET.SubElement(mj, "equality")
    actuator = ET.SubElement(mj, "actuator")
    sensor = ET.SubElement(mj, "sensor")

    base_chassis = base_root.find("worldbody/body")
    base_eq = base_root.find("equality")
    base_act = base_root.find("actuator")
    base_sen = base_root.find("sensor")

    for i, (px, py, pz) in enumerate(spec["positions"]):
        pfx = f"r{i}_"
        body = copy.deepcopy(base_chassis)
        body.attrib["pos"] = f"{px:.6f} {py:.6f} {pz:.6f}"
        if fast_headless:
            # Remove visual-only mesh geoms (contype=0) for 5x faster MuJoCo stepping
            for parent in body.iter():
                for ch in list(parent):
                    if ch.tag == "geom" and ch.attrib.get("class") == "visual":
                        parent.remove(ch)
        _prefix_attrs(body, pfx, ())
        worldbody.append(body)

        for eq_item in base_eq:
            ec = copy.deepcopy(eq_item)
            _prefix_attrs(ec, pfx, ("joint1", "joint2"))
            equality.append(ec)

        for act_item in base_act:
            ac = copy.deepcopy(act_item)
            _prefix_attrs(ac, pfx, ("joint",))
            actuator.append(ac)

        for sen_item in base_sen:
            sc = copy.deepcopy(sen_item)
            _prefix_attrs(sc, pfx, ("site", "objname", "joint"))
            sensor.append(sc)

    # Add inter-robot magnetic weld constraints (site-based -> exact 0 initial error!)
    for idx, (s1, s2) in enumerate(spec["welds"]):
        ET.SubElement(equality, "weld", {
            "name": f"mag_weld_{idx}",
            "site1": s1,
            "site2": s2,
            "solref": "0.004 1.0",
            "solimp": "0.95 0.99 0.001",
        })

    # Ensure rear_head_joint has rigid +-30 deg stop compliance matching weld/wheel solref
    for jnt in mj.iter("joint"):
        if jnt.attrib.get("name", "").endswith("rear_head_joint"):
            jnt.attrib["solreflimit"] = "0.004 1.0"
            jnt.attrib["solimplimit"] = "0.95 0.99 0.001"

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    suffix = "_fast.xml" if fast_headless else ".xml"
    out_path = OUT_DIR / f"{name}{suffix}"
    ET.indent(mj, space="  ")
    ET.ElementTree(mj).write(out_path, encoding="utf-8", xml_declaration=False)
    return out_path


def build_all() -> dict[str, tuple[Path, Path]]:
    res = {}
    for name in TOPOLOGIES:
        full_p = build_topology_xml(name, fast_headless=False)
        fast_p = build_topology_xml(name, fast_headless=True)
        res[name] = (full_p, fast_p)
    return res


if __name__ == "__main__":
    import mujoco
    paths = build_all()
    for name, (full_p, fast_p) in paths.items():
        m = mujoco.MjModel.from_xml_path(str(fast_p))
        d = mujoco.MjData(m)
        for _ in range(50):
            mujoco.mj_step(m, d)
        print(f"[OK] {name:10s} -> nq={m.nq:2d} nv={m.nv:2d} nu={m.nu:2d} neq={m.neq:2d} mass={m.body_mass.sum():.2f} kg  ({fast_p.name})")
