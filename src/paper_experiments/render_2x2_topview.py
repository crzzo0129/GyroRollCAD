"""Render three Full-CAD MuJoCo simulation snapshots of 2x2 topology switching for Fig. 4(c),
with visible MuJoCo checkerboard simulation floor, soft shadows, and 0.0-pixel exact mono projection:
  1. Locked     (t = 1.6 s): straight rightward cruise (+X), all 4 links latched
  2. Outer off  (t = 4.2 s): mid-90-deg upward left turn, inner hinge = 14 deg, outer gap = 77 mm
  3. Re-latched (t = 7.2 s): straight upward exit (+Y) after passive hinge decay & re-latch
"""

from __future__ import annotations

import json
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.control.gyroroll_controllers import Grid2x2Controller, quat_to_rpy  # noqa: E402

SWARM_DIR = ROOT / "mujoco" / "swarms"
OUT = ROOT / "runs" / "paper_sims"
OUT.mkdir(parents=True, exist_ok=True)

STUDIO_MATS_BASE = {
    "mat_roof":        ([0.66, 0.73, 0.79, 1.0], 0.30, 0.14),
    "mat_frame":       ([0.54, 0.61, 0.68, 1.0], 0.28, 0.12),
    "mat_dock":        ([0.46, 0.53, 0.61, 1.0], 0.28, 0.12),
    "mat_magnet":      ([0.79, 0.82, 0.85, 1.0], 0.45, 0.22),
    "mat_electronics": ([0.39, 0.44, 0.51, 1.0], 0.24, 0.10),
    "mat_tire":        ([0.19, 0.21, 0.24, 1.0], 0.14, 0.08),
    "mat_metal":       ([0.80, 0.82, 0.85, 1.0], 0.45, 0.22),
    "mat_flywheel":    ([0.67, 0.70, 0.74, 1.0], 0.26, 0.10),  # flywheels off in 2x2
}


def load_sim_studio_model(offw: int = 1400, offh: int = 1400) -> mujoco.MjModel:
    """Load grid_2x2.xml with crisp MuJoCo checker floor (zero headlight glare) and studio materials."""
    src_xml = SWARM_DIR / "grid_2x2.xml"
    tree = ET.parse(src_xml)
    root = tree.getroot()

    comp = root.find("compiler")
    comp.attrib["meshdir"] = str((ROOT / "mujoco" / "meshes").resolve())

    vis = root.find("visual")
    if vis is None:
        vis = ET.SubElement(root, "visual")
    glob = vis.find("global")
    if glob is None:
        glob = ET.SubElement(vis, "global")
    glob.attrib["offwidth"] = str(offw)
    glob.attrib["offheight"] = str(offh)
    glob.attrib["fovy"] = "30"

    qual = vis.find("quality")
    if qual is None:
        qual = ET.SubElement(vis, "quality")
    qual.attrib["shadowsize"] = "4096"
    qual.attrib["offsamples"] = "4"

    hl = vis.find("headlight")
    if hl is None:
        hl = ET.SubElement(vis, "headlight")
    # At -90 deg top-down, headlight hits horizontal floor & decks at cos(0)=1.0; keep total irradiance ~0.95 (<1.0, zero clipping!)
    hl.attrib["diffuse"] = "0.16 0.16 0.17"
    hl.attrib["ambient"] = "0.26 0.27 0.28"
    hl.attrib["specular"] = "0.06 0.06 0.07"

    asset = root.find("asset")
    for tex in asset.findall("texture"):
        if tex.attrib.get("name") == "groundplane":
            tex.attrib["rgb1"] = "0.94 0.96 0.99"
            tex.attrib["rgb2"] = "0.81 0.86 0.92"
            tex.attrib["markrgb"] = "0.70 0.76 0.84"

    worldbody = root.find("worldbody")
    lights = worldbody.findall("light")
    if lights:
        lights[0].attrib.update({
            "pos": "0 0 4.0",
            "dir": "-0.32 0.28 -1.0",
            "directional": "true",
            "castshadow": "true",
            "diffuse": "0.42 0.42 0.41",
            "specular": "0.10 0.10 0.10",
        })
    ET.SubElement(worldbody, "light", {
        "pos": "0 0 3.0",
        "dir": "0.35 -0.30 -1.0",
        "directional": "true",
        "castshadow": "false",
        "diffuse": "0.15 0.16 0.17",
        "specular": "0.02 0.02 0.02",
    })

    tmp_xml = SWARM_DIR / "_tmp_fig4_grid_2x2.xml"
    tree.write(tmp_xml, encoding="utf-8")
    try:
        model = mujoco.MjModel.from_xml_path(str(tmp_xml))
    finally:
        tmp_xml.unlink(missing_ok=True)

    for m_id in range(model.nmat):
        mname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MATERIAL, m_id) or ""
        if mname == "groundplane":
            # CRITICAL: zero specular/shininess on floor so overhead headlight never bleaches the checker tiles!
            model.mat_reflectance[m_id] = 0.0
            model.mat_specular[m_id] = 0.0
            model.mat_shininess[m_id] = 0.0
            model.mat_texrepeat[m_id] = [6.25, 6.25]
        elif mname in STUDIO_MATS_BASE:
            col, shin, spec = STUDIO_MATS_BASE[mname]
            model.mat_rgba[m_id] = col
            model.mat_shininess[m_id] = shin
            model.mat_specular[m_id] = spec
    return model


def body_point_world(d: mujoco.MjData, bid: int, local_xyz: list[float]) -> np.ndarray:
    R = d.xmat[bid].reshape(3, 3)
    return d.xpos[bid] + R @ np.array(local_xyz, dtype=float)


def render_snapshot(m: mujoco.MjModel, d: mujoco.MjData, size: int = 640) -> tuple[np.ndarray, dict]:
    bids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"r{i}_chassis") for i in range(4)]
    b0_rhead = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "r0_rear_head")
    com_xy = np.mean([d.xpos[b][:2] for b in bids], axis=0)
    _, _, yaw0 = quat_to_rpy(d.xquat[bids[0]])

    # Track shadow-map frustum center with the moving 2x2 formation so all 3 frames have identical crisp shadows!
    m.stat.center[:] = [com_xy[0], com_xy[1], 0.20]
    m.stat.extent = 1.2

    j1_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "r1_rear_head_joint")
    h1_adr = m.jnt_qposadr[j1_id]
    h1_deg = abs(math.degrees(float(d.qpos[h1_adr])))

    s0r = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "r0_dock_rear")
    s2f = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "r2_dock_front")
    gap_mm = float(np.linalg.norm(d.site_xpos[s0r] - d.site_xpos[s2f])) * 1000.0

    # Exact 3D visual landmarks at the docking mid-plane (z_world = 0.2925 m; note r0_rear_head & r1_rear_head
    # body origins are ALREADY at z = 0.2925 m in their parent chassis frames!):
    b1_rhead = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "r1_rear_head")
    # 1. Exact 2D silhouette center of r1's passive rear yaw hinge pin:
    p_hinge = body_point_world(d, bids[1], [-0.130, 0.0, 0.306])
    # 2. Exact visual center of mated coupler housing assembly (r2 front frustum + r0 rear head):
    p_coupler = body_point_world(d, bids[2], [0.154, 0.0, 0.286])
    # 3. Exact outer lip center & face tangent of r2's female frustum mouth (z = 0.282 centers 3D top+side silhouette):
    p_r2_mouth = body_point_world(d, bids[2], [0.175, 0.0, 0.282])
    p_r2_mouth_y = body_point_world(d, bids[2], [0.175, 0.025, 0.282])
    # 4. Exact mating face center & tangent of r0's male frustum (in r0_rear_head local frame: z_rel = -0.010 -> z_world = 0.2825):
    p_r0_tip = body_point_world(d, b0_rhead, [-0.032, 0.0, -0.010])
    p_r0_tip_y = body_point_world(d, b0_rhead, [-0.032, 0.025, -0.010])

    S2 = size * 2
    renderer = mujoco.Renderer(m, height=S2, width=S2)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = [com_xy[0], com_xy[1], 0.25]
    cam.distance = 1.82
    cam.elevation = -89.8
    cam.azimuth = 90.0  # Fixed world frame: +X = right, +Y = up!

    opt = mujoco.MjvOption()
    opt.sitegroup[:] = 0
    renderer.update_scene(d, camera=cam, scene_option=opt)
    rgb2 = renderer.render().copy()

    # CRITICAL FIX: scene.camera[0] and scene.camera[1] are left/right stereo eyes (+/- ipd/2)!
    # Mono offscreen rendering uses the exact midpoint (cyclopean eye) of camera[0] and camera[1]!
    c0, c1 = renderer.scene.camera[0], renderer.scene.camera[1]
    pos = 0.5 * (np.array(c0.pos, dtype=float) + np.array(c1.pos, dtype=float))
    fwd = 0.5 * (np.array(c0.forward, dtype=float) + np.array(c1.forward, dtype=float))
    fwd /= np.linalg.norm(fwd)
    up = 0.5 * (np.array(c0.up, dtype=float) + np.array(c1.up, dtype=float))
    right = np.cross(fwd, up)
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    fy = (size / 2.0) * float(c0.frustum_near / c0.frustum_top)
    fx = fy
    renderer.close()

    img = Image.fromarray(rgb2).resize((size, size), Image.Resampling.LANCZOS)
    arr = np.array(img, dtype=np.uint8)

    def project(pt3: np.ndarray) -> list[float]:
        rel = pt3 - pos
        zc = float(np.dot(rel, fwd))
        xc = float(np.dot(rel, right))
        yc = float(np.dot(rel, up))
        u = size / 2.0 + fx * (xc / zc)
        v = size / 2.0 - fy * (yc / zc)
        return [u, v]

    t_r2 = np.array(project(p_r2_mouth_y)) - np.array(project(p_r2_mouth))
    t_r2 = (t_r2 / (np.linalg.norm(t_r2) + 1e-9)).tolist()
    t_r0 = np.array(project(p_r0_tip_y)) - np.array(project(p_r0_tip))
    t_r0 = (t_r0 / (np.linalg.norm(t_r0) + 1e-9)).tolist()

    meta = {
        "hinge_pin": project(p_hinge),
        "coupler_center": project(p_coupler),
        "r2_mouth": project(p_r2_mouth),
        "r2_tan": t_r2,
        "r0_tip": project(p_r0_tip),
        "r0_tan": t_r0,
        "gap_mm": gap_mm,
        "hinge_deg": h1_deg,
        "yaw_deg": math.degrees(yaw0),
    }
    return arr, meta


def main() -> None:
    m = load_sim_studio_model(offw=1400, offh=1400)
    d = mujoco.MjData(m)
    mujoco.mj_resetData(m, d)
    ctrl = Grid2x2Controller(allow_break_outer=True, allow_split_1x2=False)
    ctrl.reset()

    t_turn_end = 2.0 + (math.pi / 2.0) / 0.4
    targets = {
        160: "locked",    # t = 1.60 s (straight rightward +X, all 4 links locked)
        420: "midturn",   # t = 4.20 s (mid-90-deg upward left turn, outer link released)
        720: "relatch",   # t = 7.20 s (straight upward +Y, passively re-latched)
    }
    all_meta = {}
    for s in range(max(targets) + 1):
        t = s * 0.01
        vx_c, wz_c = (0.6, 0.4) if (2.0 <= t <= t_turn_end) else (0.6, 0.0)
        d.ctrl[:] = ctrl.step(m, d, t, vx_c, wz_c)
        for _ in range(10):
            mujoco.mj_step(m, d)
        if s in targets:
            tag = targets[s]
            arr, meta = render_snapshot(m, d, size=640)
            png_path = OUT / f"grid_2x2_seq_{tag}.png"
            Image.fromarray(arr).save(png_path)
            all_meta[tag] = meta
            print(f"Saved {png_path.name}: yaw={meta['yaw_deg']:.1f} deg, gap={meta['gap_mm']:.1f} mm, hinge={meta['hinge_deg']:.1f} deg")

    (OUT / "grid_2x2_seq_meta.json").write_text(json.dumps(all_meta, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
