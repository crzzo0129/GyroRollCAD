"""Simulate and render Fig. 5 (Direct Payload Transport and Pushing in Full-CAD MuJoCo).

Runs six genuinely simulated Full-CAD MuJoCo transport experiments (5.0 s, 1 kHz physics,
100 Hz control) with unmodified topology-aware controllers (`SingleController`,
`SideNx1Controller`, `TShape3p1Controller`, `Grid2x2Controller`) and freejoint objects
coupled solely through unilateral contact and Coulomb friction:
  (a) Solo: in-cabin   - 0.8 kg parcel inside open-hatch bay (2/2 motors, flywheels on)
  (b) Solo: top deck   - 0.8 kg parcel resting on 400 mm flat deck (2/2 motors, flywheels on)
  (c) 3+1 T: shared deck - 10 kg wide crate on 1x3 front deck through a 0.40 rad/s turn
                           (2/8 motors, flywheels off, passive tail hinge free)
  (d) 2x2: floor pushing - 10 kg crate (mu=0.25) pushed upright along floor (4/8 motors)
Plus `side_1x2_deck` (2.5 kg) and `side_1x2_push` (2.0 kg) logged to JSON for text comparison.

Outputs:
  runs/paper_sims/transport_demo.json
  runs/paper_sims/fig5_transport.png
  paper/swarmcycles/figures/fig5_transport.pdf
"""

from __future__ import annotations

import json
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, Polygon, Wedge
import matplotlib.patheffects as pe
import mujoco
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.control.gyroroll_controllers import (  # noqa: E402
    Grid2x2Controller,
    SideNx1Controller,
    SingleController,
    TShape3p1Controller,
    quat_to_rpy,
)

SWARM_DIR = ROOT / "mujoco" / "swarms"
MESH_DIR = ROOT / "mujoco" / "meshes"
CABIN_OPEN_STL = ROOT / "mujoco" / "studio_renders" / "meshes_fig2" / "cabin_roof.stl"
OUT_SIM = ROOT / "runs" / "paper_sims"
OUT_FIG = ROOT / "paper" / "swarmcycles" / "figures"

PT = 8.0
PT_TITLE = 9.0

plt.rcParams.update({
    "font.family": "Arial",
    "mathtext.fontset": "custom",
    "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold",
    "mathtext.sf": "Arial",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.size": PT,
    "axes.titlesize": PT_TITLE,
})

STUDIO_MATS_BASE = {
    "mat_roof":        ([0.68, 0.74, 0.80, 1.0], 0.30, 0.16),
    "mat_frame":       ([0.56, 0.63, 0.70, 1.0], 0.28, 0.14),
    "mat_dock":        ([0.49, 0.56, 0.64, 1.0], 0.28, 0.14),
    "mat_magnet":      ([0.79, 0.82, 0.85, 1.0], 0.45, 0.25),
    "mat_electronics": ([0.39, 0.44, 0.51, 1.0], 0.24, 0.12),
    "mat_tire":        ([0.19, 0.21, 0.24, 1.0], 0.14, 0.10),
    "mat_metal":       ([0.80, 0.82, 0.85, 1.0], 0.45, 0.25),
}
FLYWHEEL_ON = ([0.81, 0.70, 0.43, 1.0], 0.48, 0.28)
FLYWHEEL_OFF = ([0.67, 0.70, 0.74, 1.0], 0.26, 0.10)

C_CU_W = 12.8
C_CU_F = 22.0


def add_cargo_visuals(
    cargo_body: ET.Element,
    hx: float,
    hy: float,
    hz: float,
    strap_y_offsets: tuple[float, ...],
    bright_cargo: bool = False,
) -> None:
    """Attach visual cardboard box + crisp packing straps (mass=0, non-colliding, group=2)."""
    mat_box = "mat_cargo_bright" if bright_cargo else "mat_cargo"
    ET.SubElement(cargo_body, "geom", {
        "name": "cargo_vis_box",
        "type": "box",
        "size": f"{hx:.4f} {hy:.4f} {hz:.4f}",
        "material": mat_box,
        "mass": "0",
        "contype": "0",
        "conaffinity": "0",
        "group": "2",
    })
    eps_tape = 0.0006
    eps_strap = 0.0014
    strap_w = min(0.011, 0.14 * hy)
    for k, sy in enumerate(strap_y_offsets):
        ET.SubElement(cargo_body, "geom", {
            "name": f"cargo_strap_{k}",
            "type": "box",
            "pos": f"0 {sy:.4f} 0",
            "size": f"{hx + eps_strap:.4f} {strap_w:.4f} {hz + eps_strap:.4f}",
            "material": "mat_strap",
            "mass": "0",
            "contype": "0",
            "conaffinity": "0",
            "group": "2",
        })
    # Subtle top packing tape seam along Y (sits cleanly beneath outer straps -> zero Z-fighting!)
    tape_x = min(0.013, 0.16 * hx)
    ET.SubElement(cargo_body, "geom", {
        "name": "cargo_tape_top",
        "type": "box",
        "pos": f"0 0 {0.5 * hz:.4f}",
        "size": f"{tape_x:.4f} {hy + eps_tape:.4f} {0.5 * hz + eps_tape:.4f}",
        "material": "mat_tape",
        "mass": "0",
        "contype": "0",
        "conaffinity": "0",
        "group": "2",
    })


def build_transport_model(
    xml_name: str,
    flywheels_on: bool,
    mode: str,
    cargo_mass: float,
    cargo_pos: tuple[float, float, float],
    cargo_half: tuple[float, float, float],
    mu_cargo: float,
    offw: int = 1280,
    offh: int = 1040,
    open_hatch: bool = False,
    cargo_priority: int = 0,
    front_fill_light: bool = False,
) -> mujoco.MjModel:
    """Build Full-CAD studio MJCF with unattached freejoint cargo body placed strictly AFTER robots."""
    src_xml = SWARM_DIR / xml_name
    tree = ET.parse(src_xml)
    root = tree.getroot()

    root.find("compiler").attrib["meshdir"] = str(MESH_DIR.resolve())

    # Configure high-resolution studio offscreen rendering & non-bleaching floor
    vis = root.find("visual")
    if vis is None:
        vis = ET.SubElement(root, "visual")
    glob = vis.find("global")
    if glob is None:
        glob = ET.SubElement(vis, "global")
    glob.attrib.update({"offwidth": str(offw), "offheight": str(offh), "fovy": "30"})
    qual = vis.find("quality")
    if qual is None:
        qual = ET.SubElement(vis, "quality")
    qual.attrib.update({"shadowsize": "4096", "offsamples": "4"})
    hl = vis.find("headlight")
    if hl is None:
        hl = ET.SubElement(vis, "headlight")
    hl.attrib.update({"diffuse": "0.26 0.26 0.27", "ambient": "0.28 0.29 0.30", "specular": "0.08 0.08 0.09"})

    asset = root.find("asset")
    for tex in asset.findall("texture"):
        if tex.attrib.get("name") == "groundplane":
            tex.attrib["rgb1"] = "0.89 0.92 0.96"
            tex.attrib["rgb2"] = "0.79 0.84 0.90"
            tex.attrib["markrgb"] = "0.67 0.73 0.81"
    if open_hatch:
        for mesh in asset.findall("mesh"):
            if mesh.attrib.get("name") == "m_chassis_roof":
                mesh.attrib["file"] = str(CABIN_OPEN_STL.resolve())

    ET.SubElement(asset, "material", {"name": "mat_cargo", "rgba": "0.80 0.65 0.47 1", "shininess": "0.18", "specular": "0.07"})
    ET.SubElement(asset, "material", {"name": "mat_cargo_bright", "rgba": "0.88 0.72 0.45 1", "shininess": "0.22", "specular": "0.10"})
    ET.SubElement(asset, "material", {"name": "mat_strap", "rgba": "0.31 0.37 0.44 1", "shininess": "0.24", "specular": "0.10"})
    ET.SubElement(asset, "material", {"name": "mat_tape", "rgba": "0.69 0.54 0.38 1", "shininess": "0.15", "specular": "0.05"})

    # Upgrade deck friction on r{i}_col_upper_cabin so unattached boxes ride without artificial welds
    for g in root.iter("geom"):
        if "col_upper_cabin" in g.attrib.get("name", ""):
            g.attrib["condim"] = "4"
            g.attrib["friction"] = "0.75 0.005 0.0001"

    worldbody = root.find("worldbody")
    lights = worldbody.findall("light")
    if lights:
        lights[0].attrib.update({
            "pos": "1.2 -1.2 2.8",
            "dir": "-0.38 0.35 -1.0",
            "directional": "true",
            "castshadow": "true",
            "diffuse": "0.50 0.50 0.49",
            "specular": "0.15 0.15 0.15",
        })
    ET.SubElement(worldbody, "light", {
        "pos": "-1.2 1.1 2.0",
        "dir": "0.45 -0.40 -0.80",
        "directional": "true",
        "castshadow": "false",
        "diffuse": "0.21 0.22 0.24",
        "specular": "0.03 0.03 0.03",
    })
    if front_fill_light:
        # Soft horizontal front-right fill light into the open cabin bay
        ET.SubElement(worldbody, "light", {
            "pos": "1.6 -0.8 0.55",
            "dir": "-0.88 0.42 -0.22",
            "directional": "true",
            "castshadow": "false",
            "diffuse": "0.34 0.34 0.33",
            "specular": "0.04 0.04 0.04",
        })

    # If open_hatch (solo in-cabin transport), replace solid upper cabin collider with hollow bay + floor + open front
    if open_hatch:
        r0 = next(b for b in worldbody.findall("body") if b.attrib.get("name") == "r0_chassis")
        for g in list(r0.findall("geom")):
            if g.attrib.get("name") == "r0_col_upper_cabin":
                r0.remove(g)
        hollow_walls = [
            ("r0_col_cabin_floor", "0 0 0.3085", "0.088 0.075 0.0035"),
            ("r0_col_cabin_roof",  "0 0 0.3950", "0.088 0.075 0.0025"),
            ("r0_col_cabin_back",  "-0.086 0 0.352", "0.004 0.075 0.042"),
            ("r0_col_cabin_left",  "0 -0.073 0.352", "0.086 0.004 0.042"),
            ("r0_col_cabin_right", "0 0.073 0.352", "0.086 0.004 0.042"),
            ("r0_col_cabin_sill",  "0.086 0 0.3155", "0.004 0.064 0.004"),
        ]
        for nm, pos_s, sz_s in hollow_walls:
            ET.SubElement(r0, "geom", {
                "name": nm,
                "class": "collision_chassis",
                "type": "box",
                "pos": pos_s,
                "size": sz_s,
                "condim": "4",
                "friction": "0.75 0.005 0.0001",
            })

    # CRITICAL: append freejoint cargo body at the VERY END of <worldbody> so robot qpos/qvel indices remain untouched
    hx, hy, hz = cargo_half
    cbody = ET.SubElement(worldbody, "body", {
        "name": "cargo",
        "pos": f"{cargo_pos[0]:.4f} {cargo_pos[1]:.4f} {cargo_pos[2]:.4f}",
    })
    ET.SubElement(cbody, "freejoint", {"name": "cargo_free"})
    col_attr = {
        "name": "cargo_col",
        "type": "box",
        "size": f"{hx:.4f} {hy:.4f} {hz:.4f}",
        "mass": f"{cargo_mass:.4f}",
        "contype": "1",
        "conaffinity": "3",
        "condim": "4",
        "friction": f"{mu_cargo:.3f} 0.005 0.0001",
        "group": "3",
    }
    if cargo_priority > 0:
        col_attr["priority"] = str(cargo_priority)
    ET.SubElement(cbody, "geom", col_attr)

    strap_y = (-0.52 * hy, 0.52 * hy) if hy >= 0.16 else ()
    add_cargo_visuals(cbody, hx, hy, hz, strap_y, bright_cargo=(mode == "solo_cabin"))

    tmp_xml = SWARM_DIR / f"_tmp_fig5_{mode}.xml"
    tree.write(tmp_xml, encoding="utf-8")
    try:
        model = mujoco.MjModel.from_xml_path(str(tmp_xml))
    finally:
        tmp_xml.unlink(missing_ok=True)

    for m_id in range(model.nmat):
        mname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MATERIAL, m_id) or ""
        if mname == "groundplane":
            model.mat_reflectance[m_id] = 0.0
            model.mat_specular[m_id] = 0.0
            model.mat_shininess[m_id] = 0.0
            model.mat_texrepeat[m_id] = [4.0, 4.0]
        elif mname in STUDIO_MATS_BASE:
            col, shin, spec = STUDIO_MATS_BASE[mname]
            model.mat_rgba[m_id] = col
            model.mat_shininess[m_id] = shin
            model.mat_specular[m_id] = spec
        elif mname == "mat_flywheel":
            col, shin, spec = FLYWHEEL_ON if flywheels_on else FLYWHEEL_OFF
            model.mat_rgba[m_id] = col
            model.mat_shininess[m_id] = shin
            model.mat_specular[m_id] = spec
    return model


def snapshot_studio(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    n_robots: int,
    ref_body_idx: int,
    distance: float,
    azimuth_rel: float,
    elevation: float,
    z_look: float,
    focus_points: list[np.ndarray],
    arrow_world_pts: tuple[np.ndarray, ...] | None = None,
    extra_world_pts: dict[str, np.ndarray] | None = None,
    raw_w: int = 1240,
    raw_h: int = 960,
    crop_w: int = 860,
    crop_h: int = 530,
    cy_shift: int = -10,
) -> tuple[np.ndarray, dict]:
    """Render Full-CAD scene with silhouette auto-centering + exact cyclopean mono 2D projection."""
    mujoco.mj_forward(model, data)

    ref_b = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"r{ref_body_idx}_chassis")
    bc = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "cargo")
    _, _, yaw = quat_to_rpy(data.xquat[ref_b])

    pts_xy = np.array([p[:2] for p in focus_points], dtype=float)
    mid_xy = 0.5 * (pts_xy.min(axis=0) + pts_xy.max(axis=0))

    # Keep shadow frustum & key light centered on the moving robot+cargo cluster with sufficient extent
    # so the z=0 floor never hits the shadow-map zfar clipping plane (eliminates floor shadow acne!)
    model.stat.center[:] = [float(mid_xy[0]), float(mid_xy[1]), 0.20]
    model.stat.extent = 4.8
    orig_lpos = model.light_pos[0].copy()
    model.light_pos[0] = [float(mid_xy[0]) + 1.20, float(mid_xy[1]) - 1.20, 3.00]
    mujoco.mj_forward(model, data)

    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = [float(mid_xy[0]), float(mid_xy[1]), z_look]
    cam.distance = distance
    cam.azimuth = azimuth_rel + math.degrees(yaw)
    cam.elevation = elevation

    renderer = mujoco.Renderer(model, height=raw_h, width=raw_w)

    opt_mask = mujoco.MjvOption()
    opt_mask.geomgroup[:] = 0
    opt_mask.geomgroup[2] = 1
    opt_mask.sitegroup[:] = 0
    renderer.update_scene(data, camera=cam, scene_option=opt_mask)
    mask_rgb = renderer.render().copy()
    fg = np.any(mask_rgb > 5, axis=2)
    ys_fg, xs_fg = np.where(fg)
    u0, u1 = int(xs_fg.min()), int(xs_fg.max())
    v0, v1 = int(ys_fg.min()), int(ys_fg.max())

    opt_full = mujoco.MjvOption()
    opt_full.geomgroup[:] = 0
    opt_full.geomgroup[0] = 1
    opt_full.geomgroup[2] = 1
    opt_full.sitegroup[:] = 0
    renderer.update_scene(data, camera=cam, scene_option=opt_full)
    full_rgb = renderer.render().copy()

    # Exact cyclopean midpoint between stereo eyes for 0.0-px offscreen projection
    c0, c1 = renderer.scene.camera[0], renderer.scene.camera[1]
    cpos = 0.5 * (np.array(c0.pos, dtype=float) + np.array(c1.pos, dtype=float))
    cfwd = 0.5 * (np.array(c0.forward, dtype=float) + np.array(c1.forward, dtype=float))
    cfwd /= np.linalg.norm(cfwd)
    cup = 0.5 * (np.array(c0.up, dtype=float) + np.array(c1.up, dtype=float))
    cright = np.cross(cfwd, cup)
    cright /= np.linalg.norm(cright)
    cup = np.cross(cright, cfwd)
    fy = (raw_h / 2.0) * float(c0.frustum_near / c0.frustum_top)
    fx = fy
    renderer.close()
    model.light_pos[0] = orig_lpos
    mujoco.mj_forward(model, data)

    cx = int(round(0.5 * (u0 + u1)))
    cy = int(round(0.5 * (v0 + v1))) + cy_shift
    x_start = int(np.clip(cx - crop_w // 2, 0, raw_w - crop_w))
    y_start = int(np.clip(cy - crop_h // 2, 0, raw_h - crop_h))
    cropped = full_rgb[y_start:y_start + crop_h, x_start:x_start + crop_w].copy()

    def project_crop(pt3: np.ndarray) -> list[float]:
        rel = pt3 - cpos
        zc = float(np.dot(rel, cfwd))
        xc = float(np.dot(rel, cright))
        yc = float(np.dot(rel, cup))
        u = raw_w / 2.0 + fx * (xc / zc) - x_start
        v = raw_h / 2.0 - fy * (yc / zc) - y_start
        return [u, v]

    arr_2d = [project_crop(p) for p in arrow_world_pts] if arrow_world_pts else []
    extra_2d = {k: project_crop(p) for k, p in extra_world_pts.items()} if extra_world_pts else {}
    meta = {
        "crop_w": crop_w,
        "crop_h": crop_h,
        "w_fill": (u1 - u0) / crop_w,
        "h_fill": (v1 - v0) / crop_h,
        "l_margin": (u0 - x_start) / crop_w,
        "r_margin": (x_start + crop_w - u1) / crop_w,
        "t_margin": (v0 - y_start) / crop_h,
        "b_margin": (y_start + crop_h - v1) / crop_h,
        "cargo_xy_m": [float(data.xpos[bc][0]), float(data.xpos[bc][1])],
        "arrow_2d": arr_2d,
        "extra_2d": extra_2d,
    }
    return cropped, meta


def run_scenario(spec: dict) -> tuple[dict, np.ndarray | None, dict | None]:
    """Run one 5.0 s Full-CAD MuJoCo transport simulation and capture optional snapshot."""
    model = build_transport_model(
        xml_name=spec["xml"],
        flywheels_on=spec["fly_on"],
        mode=spec["key"],
        cargo_mass=spec["mass"],
        cargo_pos=spec["cargo_pos"],
        cargo_half=spec["cargo_half"],
        mu_cargo=spec["mu_cargo"],
        open_hatch=spec.get("open_hatch", False),
        cargo_priority=spec.get("priority", 0),
        front_fill_light=spec.get("front_fill", False),
    )
    data = mujoco.MjData(model)
    mujoco.mj_resetData(model, data)
    mujoco.mj_forward(model, data)

    ctrl = spec["ctrl_fn"]()
    ctrl.reset()

    n_rob = spec["n_robots"]
    ref_idx = spec["ref_idx"]
    bids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"r{i}_chassis") for i in range(n_rob)]
    b_ref = bids[ref_idx]
    b_cargo = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "cargo")
    h1_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "r1_rear_head_joint")
    h1_adr = model.jnt_qposadr[h1_id] if h1_id >= 0 else -1

    cargo_x0 = float(data.xpos[b_cargo][0])
    rel0 = None
    max_slip_mm = 0.0
    max_roll_deg = 0.0
    max_pitch_deg = 0.0
    steady_pitch_deg = 0.0
    max_tau = 0.0
    max_hinge_deg = 0.0
    pcu_samples = []
    survived = True

    snap_img = None
    snap_meta = None
    snap_step = spec.get("snap_step", -1)

    for s in range(501):
        t = s * 0.01
        vx_c, wz_c = spec["cmd_fn"](t)
        u = ctrl.step(model, data, t, vx_c, wz_c)
        data.ctrl[:] = u
        for _ in range(10):
            mujoco.mj_step(model, data)

        rolls = [quat_to_rpy(data.xquat[b])[0] for b in bids]
        pitches = [quat_to_rpy(data.xquat[b])[1] for b in bids]
        max_roll_deg = max(max_roll_deg, max(abs(math.degrees(r)) for r in rolls))
        max_pitch_deg = max(max_pitch_deg, max(abs(math.degrees(p)) for p in pitches))
        if s == 400:
            steady_pitch_deg = float(np.mean([math.degrees(p) for p in pitches]))
        if max(abs(r) for r in rolls) > 0.55 or max(abs(p) for p in pitches) > 0.55:
            survived = False
            break

        tw = np.array([u[2 * i] for i in range(n_rob)])
        tf = np.array([u[2 * i + 1] for i in range(n_rob)])
        max_tau = max(max_tau, float(np.max(np.abs(tw))))
        if t >= 1.5:
            pcu_samples.append(float(np.sum(C_CU_W * tw ** 2) + np.sum(C_CU_F * tf ** 2)))

        if h1_adr >= 0:
            max_hinge_deg = max(max_hinge_deg, abs(math.degrees(float(data.qpos[h1_adr]))))

        # Relative slip on deck / inside bay
        R_ref = data.xmat[b_ref].reshape(3, 3)
        rel = R_ref.T @ (data.xpos[b_cargo] - data.xpos[b_ref])
        if s == 20:
            rel0 = rel.copy()
        elif rel0 is not None and spec["kind"] == "carry":
            max_slip_mm = max(max_slip_mm, float(np.linalg.norm((rel - rel0)[:2])) * 1000.0)

        if s == snap_step:
            focus = [data.xpos[b] for b in bids]
            if spec["key"] == "grid_2x2_push":
                focus.append(data.xpos[b_cargo])
            _, _, yaw = quat_to_rpy(data.xquat[b_ref])
            R_w = np.array([[math.cos(yaw), -math.sin(yaw), 0.0],
                            [math.sin(yaw),  math.cos(yaw), 0.0],
                            [0.0, 0.0, 1.0]])
            p_rob = np.array(data.xpos[b_ref], dtype=float)
            arrow_pts = tuple(
                np.array([p_rob[0], p_rob[1], 0.008]) + R_w @ np.array(lp, dtype=float)
                for lp in spec["arrow_local"]
            )
            extra_pts: dict[str, np.ndarray] = {}
            if spec["key"] == "t_shape_deck":
                R_c = data.xmat[b_cargo].reshape(3, 3)
                p_c = np.array(data.xpos[b_cargo], dtype=float)
                extra_pts["cargo_com"] = p_c
                extra_pts["cargo_top"] = p_c + R_c @ np.array([0.0, 0.0, spec["cargo_half"][2]])
                extra_pts["hinge"] = np.array(data.xanchor[h1_id], dtype=float)
                # Rigid 1x3 front-axle wheel ground contacts (r0, r1, r2) and unloaded rear (r3)
                for idx in range(4):
                    pb = np.array(data.xpos[bids[idx]], dtype=float)
                    extra_pts[f"wheel_gnd_{idx}"] = np.array([pb[0], pb[1], 0.006])
                # Rigid 1x3 front-deck support zone corners at deck height z = 0.398 m in r1 frame
                R_1 = data.xmat[bids[1]].reshape(3, 3)
                p_1 = np.array(data.xpos[bids[1]], dtype=float)
                for tag, lx, ly in (
                    ("deck_rl", -0.095, -0.405),
                    ("deck_rr", -0.095,  0.405),
                    ("deck_fr",  0.095,  0.405),
                    ("deck_fl",  0.095, -0.405),
                ):
                    extra_pts[tag] = p_1 + R_1 @ np.array([lx, ly, 0.398])
            snap_img, snap_meta = snapshot_studio(
                model=model,
                data=data,
                n_robots=n_rob,
                ref_body_idx=ref_idx,
                distance=spec["dist"],
                azimuth_rel=spec["az"],
                elevation=spec["el"],
                z_look=spec["z"],
                focus_points=focus,
                arrow_world_pts=arrow_pts,
                extra_world_pts=extra_pts if extra_pts else None,
                crop_w=spec.get("crop_w", 860),
                crop_h=spec.get("crop_h", 530),
                cy_shift=spec.get("cy_shift", -10),
            )
            if h1_adr >= 0:
                snap_meta["snap_hinge_deg"] = abs(math.degrees(float(data.qpos[h1_adr])))

    cargo_dx = float(data.xpos[b_cargo][0] - cargo_x0)
    cargo_disp = float(np.linalg.norm(data.xpos[b_cargo][:2] - np.array([cargo_x0, 0.0])))
    crate_yaw = math.degrees(quat_to_rpy(data.xquat[b_cargo])[2])

    res = {
        "key": spec["key"],
        "kind": spec["kind"],
        "payload_kg": spec["mass"],
        "total_mass_kg": float(model.body_mass.sum()),
        "survived": survived,
        "dx_cargo_m": round(cargo_dx, 3),
        "disp_cargo_m": round(cargo_disp, 3),
        "end_cargo_z_m": round(float(data.xpos[b_cargo][2]), 4),
        "crate_end_yaw_deg": round(crate_yaw, 2),
        "max_slip_mm": round(max_slip_mm, 2),
        "max_roll_deg": round(max_roll_deg, 2),
        "max_pitch_deg": round(max_pitch_deg, 2),
        "steady_pitch_deg": round(steady_pitch_deg, 2),
        "max_hinge_deg": round(max_hinge_deg, 2),
        "max_wheel_torque_Nm": round(max_tau, 3),
        "mean_pcu_W": round(float(np.mean(pcu_samples)) if pcu_samples else 0.0, 3),
    }
    if snap_meta is not None:
        res["snap_meta"] = snap_meta
    return res, snap_img, snap_meta


def make_figure(snaps: dict[str, tuple[np.ndarray, dict]], metrics: dict[str, dict]) -> None:
    FIG_W, FIG_H = 3.50, 2.38
    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=350)
    fig.patch.set_facecolor("white")

    panels = [
        ("solo_cabin",    "(a) Solo: in-cabin",          "0.8 kg \u00b7 bay",      "bl"),
        ("solo_top",      "(b) Solo: top deck",          "0.8 kg \u00b7 deck",     "bl"),
        ("t_shape_deck",  "(c) T (3+1): shared deck",    "10 kg \u00b7 2/8 motors", "tl"),
        ("grid_2x2_push", "(d) Grid (2\u00d72): pushing",     "10 kg \u00b7 push",      "tr"),
    ]

    # Exact symmetric 2x2 grid fitting 1:1 inside 3.50 in column
    x_l = 0.025 * FIG_W
    x_r = 0.975 * FIG_W
    gap_x = 0.11
    pw = (x_r - x_l - gap_x) / 2.0  # ~1.608 in
    ph = pw * (530.0 / 860.0)       # ~0.991 in -> exact 1:1 aspect ratio, zero crop distortion!

    y_bot = 0.02
    y_top = 1.20

    coords = [
        (x_l, y_top),
        (x_l + pw + gap_x, y_top),
        (x_l, y_bot),
        (x_l + pw + gap_x, y_bot),
    ]

    for (key, title, badge, corner), (xi, yi) in zip(panels, coords):
        rgb, meta = snaps[key]
        cw, ch = meta["crop_w"], meta["crop_h"]
        ax = fig.add_axes([xi / FIG_W, yi / FIG_H, pw / FIG_W, ph / FIG_H])
        ax.imshow(rgb, interpolation="bilinear", extent=(0, cw, ch, 0))
        ax.set_xlim(0, cw)
        ax.set_ylim(ch, 0)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#64748b")
            sp.set_linewidth(0.75)

        ax.set_title(title, loc="center", pad=4.2, fontsize=PT_TITLE, fontweight="normal", color="#0f172a")

        # Corner metric pill (8 pt Arial) placed strictly in clear background corner
        if corner == "tr":
            pill_x, pill_y, pill_ha, pill_va = 0.962, 0.942, "right", "top"
        elif corner == "bl":
            pill_x, pill_y, pill_ha, pill_va = 0.038, 0.058, "left", "bottom"
        else:
            pill_x, pill_y, pill_ha, pill_va = 0.026, 0.958, "left", "top"
        ax.text(
            pill_x, pill_y, badge,
            transform=ax.transAxes, ha=pill_ha, va=pill_va,
            fontsize=PT, color="#1e293b", fontweight="normal",
            bbox=dict(boxstyle="round,pad=0.18", facecolor=(1.0, 1.0, 1.0, 0.90), edgecolor="#cbd5e1", linewidth=0.55),
            zorder=8,
        )

        # Clean floor-plane travel direction arrow projected with exact cyclopean camera
        pts = meta.get("arrow_2d", [])
        if len(pts) >= 2:
            p0, p1 = pts[0], pts[1]
            rad = -0.25 if key == "t_shape_deck" else 0.0
            arr_halo = FancyArrowPatch(
                p0, p1,
                connectionstyle=f"arc3,rad={rad}",
                arrowstyle="-|>,head_length=5.0,head_width=3.2",
                color="white", linewidth=2.6, zorder=6,
            )
            arr_fg = FancyArrowPatch(
                p0, p1,
                connectionstyle=f"arc3,rad={rad}",
                arrowstyle="-|>,head_length=5.0,head_width=3.2",
                color="#2563eb", linewidth=1.45, zorder=7,
            )
            ax.add_patch(arr_halo)
            ax.add_patch(arr_fg)

        # Panel (c): mark 1x3 front-axle support zone, payload CoM, and unloaded free rear hinge
        if key == "t_shape_deck" and meta.get("extra_2d"):
            ex = meta["extra_2d"]
            halo = [pe.withStroke(linewidth=2.3, foreground="white")]

            # 1) Rigid 1x3 front-axle support span (dashed teal line along front-deck underside)
            if all(k in ex for k in ("deck_rl", "deck_rr")):
                p_rl = np.array(ex["deck_rl"], dtype=float)  # right end in image (x~662, y~152)
                p_rr = np.array(ex["deck_rr"], dtype=float)  # left end in image  (x~266, y~298)
                ax.plot(
                    [p_rr[0], p_rl[0]], [p_rr[1], p_rl[1]],
                    color="white", lw=3.0, solid_capstyle="round", zorder=7.4,
                )
                ax.plot(
                    [p_rr[0], p_rl[0]], [p_rr[1], p_rl[1]],
                    color="#0f766e", lw=1.55, ls="--", dash_capstyle="round", zorder=7.8,
                )
                for pt in (p_rr, p_rl):
                    ax.plot(pt[0], pt[1], "o", ms=2.6, mfc="#0f766e", mec="white", mew=0.6, zorder=8.2)
                # Two-line label cleanly inside clear left margin (u < 177 px), short leader to left end
                lbl_sup = (14.0, 362.0)
                ax.plot([142.0, p_rr[0] - 8.0], [344.0, p_rr[1] + 4.0],
                        color="white", lw=2.1, zorder=7.5)
                ax.plot([142.0, p_rr[0] - 8.0], [344.0, p_rr[1] + 4.0],
                        color="#0f766e", lw=0.85, zorder=8.0)
                ax.text(
                    lbl_sup[0], lbl_sup[1], "1\u00d73\nsupport",
                    ha="left", va="center", fontsize=6.5, linespacing=1.05, color="#0f766e",
                    fontweight="bold", path_effects=halo, zorder=9.0,
                )

            # 2) Payload CoM (quartered black/white CoM marker at exact projected 3D CoM)
            if "cargo_com" in ex:
                cx_m, cy_m = ex["cargo_com"]
                r_com = 15.0
                ax.add_patch(Circle((cx_m, cy_m), r_com + 3.0, facecolor="white", edgecolor="none", zorder=8.3))
                ax.add_patch(Circle((cx_m, cy_m), r_com, facecolor="white", edgecolor="#0f172a", lw=0.75, zorder=8.4))
                ax.add_patch(Wedge((cx_m, cy_m), r_com, 0, 90, facecolor="#0f172a", edgecolor="none", zorder=8.5))
                ax.add_patch(Wedge((cx_m, cy_m), r_com, 180, 270, facecolor="#0f172a", edgecolor="none", zorder=8.5))
                # Two-line label in clear upper-right margin (u > 685 px)
                lbl_com = (844.0, 66.0)
                ax.plot([cx_m + 14.0, 738.0], [cy_m - 10.0, 66.0],
                        color="white", lw=2.1, zorder=8.1)
                ax.plot([cx_m + 14.0, 738.0], [cy_m - 10.0, 66.0],
                        color="#0f172a", lw=0.80, zorder=8.2)
                ax.text(
                    lbl_com[0], lbl_com[1], "Load\nCoM",
                    ha="right", va="center", fontsize=6.5, linespacing=1.05, color="#0f172a",
                    fontweight="bold", path_effects=halo, zorder=9.0,
                )

            # 3) Free unloaded rear hinge (exact projected 3D r1_rear_head_joint)
            if "hinge" in ex:
                hx_m, hy_m = ex["hinge"]
                ax.plot(hx_m, hy_m, "o", ms=4.8, mfc="#ea580c", mec="white", mew=0.95, zorder=8.6)
                # Two-line label in clear mid-right floor margin (u > 685 px), above blue turn arrow
                lbl_h = (844.0, 244.0)
                ax.plot([hx_m + 10.0, 724.0], [hy_m - 2.0, 244.0],
                        color="white", lw=2.1, zorder=8.1)
                ax.plot([hx_m + 10.0, 724.0], [hy_m - 2.0, 244.0],
                        color="#c2410c", lw=0.85, zorder=8.2)
                ax.text(
                    lbl_h[0], lbl_h[1], "Free\nhinge",
                    ha="right", va="center", fontsize=6.5, linespacing=1.05, color="#c2410c",
                    fontweight="bold", path_effects=halo, zorder=9.0,
                )

    OUT_FIG.mkdir(parents=True, exist_ok=True)
    OUT_SIM.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG / "fig5_transport.pdf", facecolor="white")
    fig.savefig(OUT_SIM / "fig5_transport.png", dpi=350, facecolor="white")
    plt.close(fig)


def main() -> None:
    specs = [
        # (a) Solo in-cabin (open hatch front bay, 0.8 kg parcel)
        {
            "key": "solo_cabin",
            "kind": "carry",
            "xml": "single.xml",
            "n_robots": 1,
            "ref_idx": 0,
            "fly_on": True,
            "open_hatch": True,
            "front_fill": True,
            "mass": 0.8,
            "cargo_pos": (0.018, 0.0, 0.337),
            "cargo_half": (0.052, 0.046, 0.025),
            "mu_cargo": 0.75,
            "ctrl_fn": SingleController,
            "cmd_fn": lambda t: (min(0.45, max(0.0, (t - 0.5) * 0.25)), 0.0),
            "snap_step": 340,
            "dist": 1.54,
            "az": 146.0,
            "el": -15.5,
            "z": 0.245,
            "cy_shift": -6,
            "arrow_local": ([-0.12, 0.22, 0.0], [0.10, 0.22, 0.0]),
        },
        # (b) Solo top deck (0.8 kg parcel sitting on 400 mm flat roof via friction)
        {
            "key": "solo_top",
            "kind": "carry",
            "xml": "single.xml",
            "n_robots": 1,
            "ref_idx": 0,
            "fly_on": True,
            "open_hatch": False,
            "front_fill": False,
            "mass": 0.8,
            "cargo_pos": (0.0, 0.0, 0.4325),
            "cargo_half": (0.068, 0.058, 0.034),
            "mu_cargo": 0.75,
            "ctrl_fn": SingleController,
            "cmd_fn": lambda t: (min(0.45, max(0.0, (t - 0.5) * 0.25)), 0.0),
            "snap_step": 340,
            "dist": 1.74,
            "az": 135.0,
            "el": -24.0,
            "z": 0.250,
            "cy_shift": -6,
            "arrow_local": ([-0.10, 0.22, 0.0], [0.12, 0.22, 0.0]),
        },
        # Supporting verification: 1x2 pair deck carry (2.5 kg) during turn
        {
            "key": "side_1x2_deck",
            "kind": "carry",
            "xml": "side_1x2.xml",
            "n_robots": 2,
            "ref_idx": 0,
            "fly_on": False,
            "mass": 2.5,
            "cargo_pos": (0.0, 0.0, 0.4485),
            "cargo_half": (0.095, 0.215, 0.050),
            "mu_cargo": 0.75,
            "ctrl_fn": lambda: SideNx1Controller([-0.160, 0.160]),
            "cmd_fn": lambda t: (min(0.45, max(0.0, (t - 0.5) * 0.25)), 0.35 if t >= 2.2 else 0.0),
        },
        # Supporting verification: 1x2 pair floor pushing (2.0 kg, single axle leans forward ~5.7 deg)
        {
            "key": "side_1x2_push",
            "kind": "push",
            "xml": "side_1x2.xml",
            "n_robots": 2,
            "ref_idx": 0,
            "fly_on": False,
            "mass": 2.0,
            "cargo_pos": (0.315, 0.0, 0.150),
            "cargo_half": (0.130, 0.220, 0.150),
            "mu_cargo": 0.22,
            "priority": 1,
            "ctrl_fn": lambda: SideNx1Controller([-0.160, 0.160]),
            "cmd_fn": lambda t: (min(0.40, max(0.0, (t - 0.5) * 0.25)), 0.0),
        },
        # (c) 3+1 T shared front-deck carry (10 kg wide crate during 0.40 rad/s turn, 2/8 motors)
        {
            "key": "t_shape_deck",
            "kind": "carry",
            "xml": "t_shape_3p1.xml",
            "n_robots": 4,
            "ref_idx": 1,
            "fly_on": False,
            "mass": 10.0,
            "cargo_pos": (0.0, 0.0, 0.4685),
            "cargo_half": (0.130, 0.410, 0.070),
            "mu_cargo": 0.75,
            "ctrl_fn": TShape3p1Controller,
            "cmd_fn": lambda t: (min(0.50, max(0.0, (t - 0.4) * 0.30)), 0.40 if t >= 2.2 else 0.0),
            "snap_step": 400,
            "dist": 2.98,
            "az": -38.0,
            "el": -30.0,
            "z": 0.240,
            "cy_shift": -6,
            "arrow_local": ([-0.50, -0.44, 0.0], [-0.22, -0.50, 0.0]),
        },
        # (d) 2x2 upright floor pushing (10 kg crate, 0.0 deg pitch, 4/8 motors)
        {
            "key": "grid_2x2_push",
            "kind": "push",
            "xml": "grid_2x2.xml",
            "n_robots": 4,
            "ref_idx": 0,
            "fly_on": False,
            "mass": 10.0,
            "cargo_pos": (0.475, 0.0, 0.170),
            "cargo_half": (0.140, 0.240, 0.170),
            "mu_cargo": 0.25,
            "priority": 1,
            "ctrl_fn": lambda: Grid2x2Controller(allow_break_outer=True, allow_split_1x2=False),
            "cmd_fn": lambda t: (min(0.40, max(0.0, (t - 0.5) * 0.25)), 0.0),
            "snap_step": 360,
            "dist": 3.02,
            "az": 134.0,
            "el": -26.0,
            "z": 0.210,
            "cy_shift": -6,
            "arrow_local": ([-0.14, -0.38, 0.0], [0.14, -0.38, 0.0]),
        },
    ]

    OUT_SIM.mkdir(parents=True, exist_ok=True)
    if "--plot-only" in sys.argv:
        all_metrics = json.loads((OUT_SIM / "transport_demo.json").read_text(encoding="utf-8"))
        snaps = {}
        for k in ("solo_cabin", "solo_top", "t_shape_deck", "grid_2x2_push"):
            rgb = np.array(Image.open(OUT_SIM / f"fig5_{k}.png"))
            snaps[k] = (rgb, all_metrics[k]["snap_meta"])
        make_figure(snaps, all_metrics)
        print("Re-plotted", OUT_FIG / "fig5_transport.pdf", "and", OUT_SIM / "fig5_transport.png")
        return

    all_metrics = {}
    snaps = {}

    for sp in specs:
        res, img, meta = run_scenario(sp)
        all_metrics[sp["key"]] = res
        if not res["survived"]:
            raise RuntimeError(f"Transport scenario {sp['key']} failed stability!")
        if img is not None and meta is not None:
            snaps[sp["key"]] = (img, meta)
            Image.fromarray(img).save(OUT_SIM / f"fig5_{sp['key']}.png")
        print(
            f"[{sp['key']:14s}] surv={res['survived']} dx={res['dx_cargo_m']:.2f}m "
            f"disp={res['disp_cargo_m']:.2f}m z={res['end_cargo_z_m']:.3f}m "
            f"slip={res['max_slip_mm']:.2f}mm pitch={res['steady_pitch_deg']:.2f}deg "
            f"tau={res['max_wheel_torque_Nm']:.2f}Nm Pcu={res['mean_pcu_W']:.2f}W",
            flush=True,
        )

    (OUT_SIM / "transport_demo.json").write_text(json.dumps(all_metrics, indent=2), encoding="utf-8")
    make_figure(snaps, all_metrics)
    print("Saved", OUT_FIG / "fig5_transport.pdf", "and", OUT_SIM / "fig5_transport.png")


if __name__ == "__main__":
    main()
