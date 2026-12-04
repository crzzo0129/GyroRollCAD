"""Generate publication-ready Fig. 1 (SwarmCycle Morphology Family) for RSS 2027.

Scheme A + B kinematic clarity upgrade:
  - Physical width = 7.16 in (IEEEtran two-column \textwidth, 1:1 scale).
  - Scheme A (3D MuJoCo): Every formation is simulated in its signature motion mode
    (Solo camber-lean carving, 3x1 front-pulled articulated curve, 1x2 differential
    in-place spin, 2x2 outer-magnet-released scrub-free turn, 3+1 T outer-wheel
    differential turn with passive swinging tail), with exact cyclopean-projected 3D
    floor motion ribbons/arrows naturally occluded by the robot silhouette.
  - Scheme B (2D kinematic schematics): Articulated module icons with horizontal roll
    flywheels drawn on all modules (brass=on, grey=off), differential/pull wheel arrows,
    pivoted passive hinges, and opened outer link in 2x2.
"""

from __future__ import annotations

import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
from matplotlib.transforms import Affine2D
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.control.gyroroll_controllers import (  # noqa: E402
    Grid2x2Controller,
    SideNx1Controller,
    SingleController,
    SnakeNx1Controller,
    TShape3p1Controller,
    quat_to_rpy,
)

SWARM_DIR = ROOT / "mujoco" / "swarms"
OUT_SIM = ROOT / "runs" / "paper_sims"
OUT_FIG = ROOT / "paper" / "swarmcycles" / "figures"

PT = 8.2
PT_BAR = 9.0
PT_HDR = 9.0
PT_TITLE = 9.0
PT_AXIS = 9.0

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


def load_studio_model(xml_name: str, flywheels_on: bool, offw: int = 1360, offh: int = 1260) -> mujoco.MjModel:
    """Load full-CAD swarm XML with crisp MuJoCo checker floor and telephoto fovy=30 studio lighting."""
    src_xml = SWARM_DIR / xml_name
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
    hl.attrib["diffuse"] = "0.27 0.27 0.28"
    hl.attrib["ambient"] = "0.28 0.29 0.30"
    hl.attrib["specular"] = "0.09 0.09 0.10"

    asset = root.find("asset")
    for tex in asset.findall("texture"):
        if tex.attrib.get("name") == "groundplane":
            tex.attrib["rgb1"] = "0.88 0.91 0.95"
            tex.attrib["rgb2"] = "0.78 0.83 0.89"
            tex.attrib["markrgb"] = "0.66 0.72 0.79"

    worldbody = root.find("worldbody")
    lights = worldbody.findall("light")
    if lights:
        lights[0].attrib.update({
            "pos": "1.2 -1.2 2.8",
            "dir": "-0.38 0.35 -1.0",
            "directional": "true",
            "castshadow": "true",
            "diffuse": "0.50 0.50 0.49",
            "specular": "0.16 0.16 0.16",
        })
    ET.SubElement(worldbody, "light", {
        "pos": "-1.2 1.1 2.0",
        "dir": "0.45 -0.40 -0.80",
        "directional": "true",
        "castshadow": "false",
        "diffuse": "0.22 0.23 0.25",
        "specular": "0.04 0.04 0.04",
    })

    tmp_xml = SWARM_DIR / f"_tmp_fig1_{src_xml.stem}.xml"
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
            model.mat_texrepeat[m_id] = [3.6, 3.6]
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


def _step_controller(model: mujoco.MjModel, data: mujoco.MjData, ctrl, cmd_fn, duration_s: float) -> None:
    steps = int(round(duration_s / 0.01))
    ctrl.reset()
    for s in range(steps):
        vx_c, wz_c = cmd_fn(s * 0.01)
        data.ctrl[:] = ctrl.step(model, data, s * 0.01, vx_c, wz_c)
        for _ in range(10):
            mujoco.mj_step(model, data)


def _body_pt(data: mujoco.MjData, bid: int, local_xyz: list[float] | np.ndarray) -> np.ndarray:
    R = data.xmat[bid].reshape(3, 3)
    return data.xpos[bid] + R @ np.asarray(local_xyz, dtype=float)


def _arc_world(origin_xy: np.ndarray, yaw: float, radius: float, s0: float, s1: float, z: float = 0.004, n: int = 28) -> np.ndarray:
    """3D left-turning circular arc (radius > 0 curves +Y left) in heading frame (origin_xy, yaw)."""
    ss = np.linspace(s0, s1, n)
    c, s = math.cos(yaw), math.sin(yaw)
    pts = []
    for ds in ss:
        th = ds / radius
        lx = radius * math.sin(th)
        ly = radius * (1.0 - math.cos(th))
        wx = origin_xy[0] + c * lx - s * ly
        wy = origin_xy[1] + s * lx + c * ly
        pts.append([wx, wy, z])
    return np.array(pts, dtype=float)


def render_panel(
    xml_name: str,
    n_robots: int,
    flywheels_on: bool,
    pose_mode: str,
    distance: float,
    azimuth_rel: float,
    elevation: float,
    z_look: float,
    crop_w: int = 960,
    crop_h: int = 900,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Simulate signature turning/spinning state, render studio crop + foreground RGBA + 2D projected cues."""
    raw_w, raw_h = 1320, 1220
    model = load_studio_model(xml_name, flywheels_on=flywheels_on, offw=1360, offh=1260)
    data = mujoco.MjData(model)
    mujoco.mj_resetData(model, data)

    if pose_mode == "single":
        ctrl = SingleController()
        _step_controller(model, data, ctrl, lambda t: (0.90, 0.80 if t >= 0.55 else 0.0), 2.20)
    elif pose_mode == "snake_3x1":
        ctrl = SnakeNx1Controller(3, front_wheel_only=True)
        _step_controller(model, data, ctrl, lambda t: (0.88, 0.56 if t >= 0.5 else 0.0), 2.35)
    elif pose_mode == "side_1x2":
        ctrl = SideNx1Controller([-0.160, 0.160])
        _step_controller(model, data, ctrl, lambda t: (0.0, 0.90 if t >= 0.15 else 0.0), 0.75)
    elif pose_mode == "grid_2x2":
        ctrl = Grid2x2Controller(allow_break_outer=True, allow_split_1x2=False)
        _step_controller(model, data, ctrl, lambda t: (0.58, 0.45 if t >= 0.35 else 0.0), 2.35)
    elif pose_mode == "t_shape_3p1":
        ctrl = TShape3p1Controller()
        _step_controller(model, data, ctrl, lambda t: (0.55, 0.52 if t >= 0.20 else 0.0), 1.85)
    else:
        raise ValueError(f"Unknown pose_mode: {pose_mode}")

    mujoco.mj_forward(model, data)

    bids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"r{i}_chassis") for i in range(n_robots)]
    pts_xy = np.array([data.xpos[b][:2] for b in bids])
    mid_xy = 0.5 * (pts_xy.min(axis=0) + pts_xy.max(axis=0))
    ref_b = bids[1] if pose_mode in ("snake_3x1", "t_shape_3p1") else bids[0]
    _, _, yaw = quat_to_rpy(data.xquat[ref_b])

    # Track directional shadow map with moving formation so ground shadows never clip!
    model.stat.center[:] = [float(mid_xy[0]), float(mid_xy[1]), 0.18]
    model.stat.extent = 1.45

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
    fg_lum = mask_rgb.max(axis=2).astype(np.float32)
    fg = fg_lum > 6.0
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

    # Exact cyclopean mono camera projection (midpoint of stereo eyes 0 and 1)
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

    cx = int(round(0.5 * (u0 + u1)))
    cy = int(round(0.5 * (v0 + v1))) + 22
    x_start = int(np.clip(cx - crop_w // 2, 0, raw_w - crop_w))
    y_start = int(np.clip(cy - crop_h // 2, 0, raw_h - crop_h))
    cropped = full_rgb[y_start:y_start + crop_h, x_start:x_start + crop_w].copy()

    # Build foreground RGBA cutout so robot tires/chassis naturally occlude floor ribbons underneath!
    fg_alpha = np.clip((fg_lum[y_start:y_start + crop_h, x_start:x_start + crop_w] - 6.0) / 18.0, 0.0, 1.0)
    fg_rgba = np.zeros((crop_h, crop_w, 4), dtype=np.uint8)
    fg_rgba[:, :, :3] = cropped
    fg_rgba[:, :, 3] = (fg_alpha * 255.0).astype(np.uint8)

    def proj(pts3: np.ndarray) -> np.ndarray:
        pts3 = np.atleast_2d(np.asarray(pts3, dtype=float))
        rel = pts3 - cpos
        zc = rel @ cfwd
        xc = rel @ cright
        yc = rel @ cup
        u = raw_w / 2.0 + fx * (xc / zc) - x_start
        v = raw_h / 2.0 - fy * (yc / zc) - y_start
        return np.stack([u, v], axis=1)

    # Compute exact 2D projected motion cues for this formation
    cues: dict = {}
    if pose_mode == "single":
        _, _, y0 = quat_to_rpy(data.xquat[bids[0]])
        cues["floor_arcs"] = [
            ("main", proj(_arc_world(data.xpos[bids[0]][:2], y0, radius=0.88, s0=-0.14, s1=0.28, n=80)))
        ]
        # Anchor roof top center for a clear, high-curvature roll-lean arch into the turn
        cues["roof_top"] = proj(_body_pt(data, bids[0], [0.02, 0.0, 0.405]))[0]

    elif pose_mode == "snake_3x1":
        _, _, yf = quat_to_rpy(data.xquat[bids[0]])
        p2 = np.array([data.xpos[bids[2]][0], data.xpos[bids[2]][1], 0.004])
        p1 = np.array([data.xpos[bids[1]][0], data.xpos[bids[1]][1], 0.004])
        ahead = _arc_world(data.xpos[bids[0]][:2], yf, radius=1.00, s0=0.0, s1=0.31, n=60)
        spine_3d = np.vstack([p2, p1, ahead])
        cues["floor_arcs"] = [("main", proj(spine_3d))]

    elif pose_mode == "side_1x2":
        # Two smooth, generous CCW spin arcs on the floor (clear of borders and clearly visible on both sides!)
        _, _, yp = quat_to_rpy(data.xquat[bids[0]])
        c, s = math.cos(yp), math.sin(yp)
        R2 = np.array([[c, -s], [s, c]])
        ths1 = np.linspace(-1.72, 0.42, 140)
        spin_front = np.array([
            [*(mid_xy + R2 @ np.array([0.34 * math.cos(th), 0.34 * math.sin(th)])), 0.004]
            for th in ths1
        ])
        ths2 = np.linspace(1.72, 3.92, 140)
        spin_back = np.array([
            [*(mid_xy + R2 @ np.array([0.36 * math.cos(th), 0.36 * math.sin(th)])), 0.004]
            for th in ths2
        ])
        cues["floor_arcs"] = [
            ("main", proj(spin_front)),
            ("main", proj(spin_back)),
        ]

    elif pose_mode == "grid_2x2":
        # Front 1x2 tractor midpoint + curved trajectory arrow (clean CAD gap & hinge, no overlay rings/calipers)
        _, _, yf0 = quat_to_rpy(data.xquat[bids[0]])
        f_mid = 0.5 * (data.xpos[bids[0]][:2] + data.xpos[bids[1]][:2])
        cues["floor_arcs"] = [
            ("main", proj(_arc_world(f_mid, yf0, radius=1.08, s0=-0.04, s1=0.33, n=80)))
        ]

    elif pose_mode == "t_shape_3p1":
        # Outer front wheels r0 (long arc) and r2 (short arc) drive differentially; r1 & r3 unpowered!
        _, _, yc = quat_to_rpy(data.xquat[bids[1]])
        arc_r0 = _arc_world(data.xpos[bids[0]][:2], yc, radius=1.30, s0=-0.02, s1=0.34, n=80)
        arc_r2 = _arc_world(data.xpos[bids[2]][:2], yc, radius=0.66, s0=-0.02, s1=0.19, n=60)
        _, _, yt = quat_to_rpy(data.xquat[bids[3]])
        arc_r3 = _arc_world(data.xpos[bids[3]][:2], yt, radius=1.05, s0=-0.24, s1=0.02, n=60)
        cues["floor_arcs"] = [
            ("passive", proj(arc_r3)),
            ("main",    proj(arc_r0)),
            ("wheel",   proj(arc_r2)),
        ]

    stats = {
        "w_fill": (u1 - u0) / crop_w,
        "l_margin": (u0 - x_start) / crop_w,
        "r_margin": (x_start + crop_w - u1) / crop_w,
        "t_margin": (v0 - y_start) / crop_h,
        "b_margin": (y_start + crop_h - v1) / crop_h,
        "crop_w": crop_w,
        "crop_h": crop_h,
        "cues": cues,
    }
    return cropped, fg_rgba, stats


def _circular_arc_2d(p0: tuple[float, float] | np.ndarray, p1: tuple[float, float] | np.ndarray, bend: float, n: int = 120) -> np.ndarray:
    """True constant-curvature circular arc from p0 to p1; bend = sagitta / chord (bend > 0 curves left of p0->p1)."""
    p0 = np.asarray(p0, dtype=float)
    p1 = np.asarray(p1, dtype=float)
    chord = p1 - p0
    L = float(np.linalg.norm(chord))
    if L < 1e-9 or abs(bend) < 1e-4:
        ts = np.linspace(0.0, 1.0, n)[:, None]
        return p0[None, :] * (1.0 - ts) + p1[None, :] * ts
    u = chord / L
    nrm = np.array([-u[1], u[0]])
    h = bend * L
    R = (0.25 * L * L + h * h) / (2.0 * abs(h))
    center = 0.5 * (p0 + p1) + (h - math.copysign(R, h)) * nrm
    a0 = math.atan2(p0[1] - center[1], p0[0] - center[0])
    a1 = math.atan2(p1[1] - center[1], p1[0] - center[0])
    da = (a1 - a0 + math.pi) % (2.0 * math.pi) - math.pi
    ths = np.linspace(a0, a0 + da, n)
    return np.stack([center[0] + R * np.cos(ths), center[1] + R * np.sin(ths)], axis=1)


def _draw_polyline_arrow(
    ax,
    pts: np.ndarray,
    col: str,
    lw: float,
    head_len: float,
    head_half_w: float,
    z_base: float,
    halo_lw: float = 0.0,
) -> None:
    """Draw polyline + triangle head whose base midpoint coincides EXACTLY with the shaft end."""
    pts = np.asarray(pts, dtype=float)
    if len(pts) < 2:
        return
    p_tip = pts[-1]
    dists = np.linalg.norm(pts - p_tip[None, :], axis=1)
    # Walk backward from tip until Euclidean distance crosses head_len
    idx_b = 0
    p_base = pts[0]
    for k in range(len(pts) - 2, -1, -1):
        d1, d0 = dists[k + 1], dists[k]
        if d0 >= head_len >= d1:
            alpha = (head_len - d1) / max(1e-9, d0 - d1)
            p_base = pts[k + 1] + alpha * (pts[k] - pts[k + 1])
            idx_b = k
            break
    u_h = p_tip - p_base
    un = float(np.linalg.norm(u_h))
    if un < 1e-9:
        return
    u_h /= un
    n_h = np.array([-u_h[1], u_h[0]])

    # Shaft terminates strictly at p_base (plus tiny 15% overlap tucked inside center of triangle)
    shaft = np.vstack([pts[:idx_b + 1], p_base, p_base + 0.15 * head_len * u_h])
    tri_xy = np.array([
        p_tip,
        p_base + head_half_w * n_h,
        p_base - head_half_w * n_h,
    ])

    if halo_lw > 0.0:
        ax.plot(shaft[:, 0], shaft[:, 1], color="white", lw=lw + halo_lw, solid_capstyle="round", zorder=z_base)
        ax.add_patch(Polygon(
            tri_xy, closed=True, facecolor="white", edgecolor="white",
            linewidth=halo_lw, joinstyle="round", zorder=z_base + 0.05,
        ))

    ax.plot(shaft[:, 0], shaft[:, 1], color=col, lw=lw, solid_capstyle="butt", zorder=z_base + 0.10)
    ax.add_patch(Polygon(
        tri_xy, closed=True, facecolor=col, edgecolor=col,
        linewidth=max(0.35, 0.35 * lw), joinstyle="round", zorder=z_base + 0.15,
    ))


def draw_3d_motion_cues(ax, fg_rgba: np.ndarray, stats: dict, topo: str) -> None:
    """Composite floor-level vector trajectories UNDER robot foreground, and callouts ABOVE."""
    cw, ch = stats["crop_w"], stats["crop_h"]
    cues = stats["cues"]

    # Layer 2 (zorder=2): Floor vector arrows & ribbons (occluded naturally by robot fg_rgba at zorder=3!)
    for kind, pts in cues.get("floor_arcs", []):
        if len(pts) < 2:
            continue
        if kind == "passive":
            ax.plot(pts[:, 0], pts[:, 1], color="white", lw=2.5, solid_capstyle="round", zorder=2.0)
            ax.plot(pts[:, 0], pts[:, 1], color="#64748b", lw=1.15, ls="--", solid_capstyle="round", zorder=2.1)
        else:
            lw = 1.45 if kind == "wheel" else 1.70
            hl, hw = (46.0, 24.0) if kind == "wheel" else (54.0, 29.0)
            _draw_polyline_arrow(ax, pts, col="#2563eb", lw=lw, head_len=hl, head_half_w=hw, z_base=2.0, halo_lw=1.55)

    # Layer 3 (zorder=3): Robot foreground RGBA cutout (occludes floor lines passing under wheels/bodies!)
    ax.imshow(fg_rgba, interpolation="bilinear", extent=(0, cw, ch, 0), zorder=3.0)

    # Layer 4 (zorder=4): Clear high-curvature brass roll-lean arch floating cleanly above Solo roof deck
    if topo == "single" and "roof_top" in cues:
        rt = cues["roof_top"]
        p0 = (rt[0] - 50.0, rt[1] - 32.0)
        p1 = (rt[0] + 142.0, rt[1] - 16.0)
        larc = _circular_arc_2d(p0, p1, bend=-0.38, n=100)
        _draw_polyline_arrow(ax, larc, col="#c28e2e", lw=1.45, head_len=46.0, head_half_w=25.0, z_base=4.1, halo_lw=1.50)


def get_docking_icon_width_mm(topo: str) -> float:
    """Tight physical width (in mm) of each enlarged 2D kinematic docking icon."""
    return {
        "single":      6.2,
        "snake_3x1":   6.4,
        "side_1x2":   10.4,
        "grid_2x2":   11.0,
        "t_shape_3p1": 11.6,
    }[topo]


def draw_docking_graph_mm(ax, topo: str, w_mm: float, h_mm: float) -> None:
    """Draw 2D kinematic action schematic (Scheme B: articulated hinges, open outer link, wheel arrows).

    In top view (heading +X UP, lateral +-Y LEFT-RIGHT):
      - Drive wheel spins about Y -> vertical capsule in the center (rotated with module yaw).
      - Co-driven roll flywheels spin about X -> symmetric left/right HORIZONTAL capsules
        (drawn on EVERY module: brass when active, grey when switched off).
    """
    ax.set_xlim(-w_mm / 2.0, w_mm / 2.0)
    ax.set_ylim(-h_mm / 2.0, h_mm / 2.0)
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")

    c_node_fill = "#f8fafc"
    c_node_edge = "#334155"
    c_link = "#1e293b"
    c_switch = "#dc2626"
    c_wheel_on = "#2563eb"
    c_wheel_semi = "#60a5fa"
    c_off = "#aebac8"
    c_fly_on = "#c28e2e"

    def rot_pt(cx: float, cy: float, dx: float, dy: float, deg: float) -> tuple[float, float]:
        r = math.radians(deg)
        return cx + dx * math.cos(r) - dy * math.sin(r), cy + dx * math.sin(r) + dy * math.cos(r)

    def module_icon(
        cx: float,
        cy: float,
        mw: float,
        mh: float,
        wheel_state: str,
        fly_on: bool,
        angle_deg: float = 0.0,
    ) -> None:
        tr = Affine2D().rotate_deg_around(cx, cy, angle_deg) + ax.transData
        box = FancyBboxPatch(
            (cx - mw / 2.0, cy - mh / 2.0), mw, mh,
            boxstyle="round,pad=0.0,rounding_size=0.58",
            facecolor=c_node_fill, edgecolor=c_node_edge, linewidth=0.92,
            transform=tr, zorder=3,
        )
        ax.add_patch(box)

        # Central drive wheel (vertical capsule along module heading)
        wc = c_wheel_on if wheel_state == "on" else (c_wheel_semi if wheel_state == "semi" else c_off)
        ww = min(0.66, mw * 0.165)
        wh = mh * 0.65
        wheel_patch = FancyBboxPatch(
            (cx - ww / 2.0, cy - wh / 2.0), ww, wh,
            boxstyle=f"round,pad=0.0,rounding_size={ww * 0.48:.3f}",
            facecolor=wc, edgecolor="none", transform=tr, zorder=4,
        )
        ax.add_patch(wheel_patch)

        # Left & right roll flywheels (HORIZONTAL capsules perpendicular to module heading, on ALL modules)
        fc = c_fly_on if fly_on else c_off
        x_in = ww / 2.0 + max(0.18, mw * 0.048)
        x_out = mw * 0.44
        fw = x_out - x_in
        fh = min(0.50, mh * 0.22, fw * 0.48)
        for sgn in (-1.0, 1.0):
            x0 = (cx + x_in) if sgn > 0 else (cx - x_out)
            fly_patch = FancyBboxPatch(
                (x0, cy - fh / 2.0), fw, fh,
                boxstyle=f"round,pad=0.0,rounding_size={fh * 0.45:.3f}",
                facecolor=fc, edgecolor="none", transform=tr, zorder=4,
            )
            ax.add_patch(fly_patch)

    def hinge_pin(px: float, py: float, r_mm: float = 0.54, edge_col: str = c_link) -> None:
        ax.add_patch(Circle((px, py), radius=r_mm, facecolor="white", edgecolor=edge_col, linewidth=0.95, zorder=5))

    def mini_arrow(p0: tuple[float, float], p1: tuple[float, float], col: str = c_wheel_on, bend: float = 0.0, lw: float = 0.95) -> None:
        pts_mm = _circular_arc_2d(p0, p1, bend=bend, n=80)
        _draw_polyline_arrow(ax, pts_mm, col=col, lw=lw, head_len=1.02, head_half_w=0.56, z_base=6.0, halo_lw=0.0)

    if topo == "single":
        # Tilted slightly left (+7 deg) with graceful curved carve arrow + generous camber roll arch
        module_icon(0.25, -0.80, 4.6, 4.7, wheel_state="on", fly_on=True, angle_deg=7.0)
        mini_arrow((0.05, 1.80), (-1.75, 5.50), col=c_wheel_on, bend=-0.24, lw=1.00)
        mini_arrow((1.95, -3.85), (-1.75, -3.85), col=c_fly_on, bend=0.28, lw=0.95)

    elif topo == "snake_3x1":
        # Articulated 3-module left curve (+14 deg front, 0 deg mid, -12 deg tail) + clean front pull arrow!
        c0 = (-0.36, 2.85)
        c1 = (0.20, -0.75)
        c2 = (-0.24, -4.35)
        h01 = (-0.06, 1.05)
        h12 = (0.00, -2.55)
        ax.plot([c2[0], h12[0], c1[0], h01[0], c0[0]], [c2[1], h12[1], c1[1], h01[1], c0[1]], color=c_link, lw=1.55, zorder=2)
        module_icon(c0[0], c0[1], 4.35, 2.65, wheel_state="on",  fly_on=True, angle_deg=14.0)
        module_icon(c1[0], c1[1], 4.35, 2.65, wheel_state="off", fly_on=True, angle_deg=0.0)
        module_icon(c2[0], c2[1], 4.35, 2.65, wheel_state="off", fly_on=True, angle_deg=-12.0)
        hinge_pin(*h01, r_mm=0.46)
        hinge_pin(*h12, r_mm=0.46)
        mini_arrow((-0.65, 4.40), (-2.30, 6.25), col=c_wheel_on, bend=-0.22, lw=1.00)

    elif topo == "side_1x2":
        # Differential spin: right wheel up-arrow, left wheel down-arrow, and CCW spin curve rotated into open upper-left!
        xs = [-2.55, 2.55]
        cy_p = -0.45
        ax.plot(xs, [cy_p, cy_p], color=c_link, lw=1.85, zorder=2)
        for x in xs:
            module_icon(x, cy_p, 4.20, 4.40, wheel_state="on", fly_on=False, angle_deg=0.0)
        mini_arrow((xs[1], cy_p + 2.40), (xs[1], cy_p + 4.85), col=c_wheel_on, bend=0.0, lw=0.96)
        mini_arrow((xs[0], cy_p - 2.40), (xs[0], cy_p - 4.85), col=c_wheel_on, bend=0.0, lw=0.96)
        # Rotated ~45 deg CCW into wide-open upper-left quadrant (arches outward up-left, well clear of right arrow!)
        mini_arrow((0.10, 5.25), (-3.70, 2.80), col="#0284c7", bend=-0.32, lw=0.98)

    elif topo == "grid_2x2":
        # Proposition 2 in 2D: front 1x2 row at 0 deg; inner-left hinge pivots rear 1x2 row, outer-right opens!
        xl, xr = -2.55, 2.55
        yf = 2.25
        ax.plot([xl, xr], [yf, yf], color=c_link, lw=1.85, zorder=2)
        module_icon(xl, yf, 4.05, 3.25, wheel_state="on", fly_on=False, angle_deg=0.0)
        module_icon(xr, yf, 4.05, 3.25, wheel_state="on", fly_on=False, angle_deg=0.0)

        hp_l = (xl, -0.05)
        ang_r = -18.0
        rl_cx, rl_cy = rot_pt(hp_l[0], hp_l[1], 0.0, -2.25, ang_r)
        rr_cx, rr_cy = rot_pt(rl_cx, rl_cy, xr - xl, 0.0, ang_r)
        ax.plot([hp_l[0], xl], [hp_l[1], yf], color=c_link, lw=1.55, zorder=2)
        ax.plot([hp_l[0], rl_cx], [hp_l[1], rl_cy], color=c_link, lw=1.55, zorder=2)
        ax.plot([rl_cx, rr_cx], [rl_cy, rr_cy], color=c_link, lw=1.85, zorder=2)
        module_icon(rl_cx, rl_cy, 4.05, 3.25, wheel_state="semi", fly_on=False, angle_deg=ang_r)
        module_icon(rr_cx, rr_cy, 4.05, 3.25, wheel_state="semi", fly_on=False, angle_deg=ang_r)
        hinge_pin(*hp_l, r_mm=0.48, edge_col=c_link)

        hp_r = (xr, 0.18)
        ax.plot([xr, hp_r[0]], [yf, hp_r[1]], color=c_link, lw=1.45, zorder=2)
        hinge_pin(*hp_r, r_mm=0.44, edge_col=c_link)
        mini_arrow((1.65, 4.25), (-1.95, 5.55), col=c_wheel_on, bend=-0.24, lw=0.98)

    elif topo == "t_shape_3p1":
        # Rigid 1x3 front row (only outer 2 wheels active with short/long differential arrows) + swung tail!
        xs = [-3.88, 0.0, 3.88]
        y_top = 1.75
        ax.plot([xs[0], xs[2]], [y_top, y_top], color=c_link, lw=1.80, zorder=2)
        module_icon(xs[0], y_top, 3.38, 3.20, wheel_state="on",  fly_on=False, angle_deg=0.0)
        module_icon(xs[1], y_top, 3.38, 3.20, wheel_state="off", fly_on=False, angle_deg=0.0)
        module_icon(xs[2], y_top, 3.38, 3.20, wheel_state="on",  fly_on=False, angle_deg=0.0)

        hp_c = (0.0, -0.45)
        ang_t = -19.0
        tcx, tcy = rot_pt(hp_c[0], hp_c[1], 0.0, -2.40, ang_t)
        ax.plot([0.0, hp_c[0]], [y_top, hp_c[1]], color=c_link, lw=1.55, zorder=2)
        ax.plot([hp_c[0], tcx], [hp_c[1], tcy], color=c_link, lw=1.55, zorder=2)
        module_icon(tcx, tcy, 3.38, 3.20, wheel_state="off", fly_on=False, angle_deg=ang_t)
        hinge_pin(*hp_c, r_mm=0.48, edge_col=c_link)

        # Short inner-left arrow vs tall outer-right arrow + curved turn arrow above center
        mini_arrow((xs[0], y_top + 1.65), (xs[0], y_top + 3.25), col=c_wheel_on, bend=0.0, lw=0.95)
        mini_arrow((xs[2], y_top + 1.65), (xs[2], y_top + 4.55), col=c_wheel_on, bend=0.0, lw=0.98)
        mini_arrow((1.25, y_top + 2.45), (-1.35, y_top + 3.70), col=c_wheel_on, bend=-0.24, lw=0.95)


def draw_spectrum_bar(
    fig,
    x0: float,
    x1: float,
    y0: float,
    h: float,
    col_centers: list[float],
    primary_vals: list[str],
) -> None:
    """Draw rounded-capsule spectrum bar with column pointer ticks and left/right endpoint meanings."""
    capsule = FancyBboxPatch(
        (x0, y0), x1 - x0, h,
        boxstyle="round,pad=0.0,rounding_size=0.018",
        facecolor="none", edgecolor="#94a3b8", linewidth=0.90,
        transform=fig.transFigure, zorder=3.0,
    )

    ax = fig.add_axes([x0, y0, x1 - x0, h], zorder=2.0)
    stops = [
        (0.00, np.array([240, 206, 198], dtype=float) / 255.0),  # muted rose (2)
        (0.28, np.array([244, 226, 197], dtype=float) / 255.0),  # warm sand (4/3)
        (0.58, np.array([228, 236, 244], dtype=float) / 255.0),  # calm ice-slate (1)
        (1.00, np.array([192, 228, 214], dtype=float) / 255.0),  # soft sage (1/2)
    ]
    n_px = 600
    ts = np.linspace(0.0, 1.0, n_px)
    grad = np.zeros((4, n_px, 3), dtype=float)
    for k, t in enumerate(ts):
        for s_i in range(len(stops) - 1):
            t0, c0 = stops[s_i]
            t1, c1 = stops[s_i + 1]
            if t0 <= t <= t1:
                u = (t - t0) / (t1 - t0)
                grad[:, k, :] = (1.0 - u) * c0 + u * c1
                break

    im = ax.imshow(grad, aspect="auto", extent=(0.0, 1.0, 0.0, 1.0), interpolation="bilinear")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")
    im.set_clip_path(capsule)
    fig.add_artist(capsule)

    tri_w = 0.0052
    tri_h = 0.0102
    for cx, p_val in zip(col_centers, primary_vals):
        tri = Polygon(
            [(cx - tri_w, y0 + h), (cx + tri_w, y0 + h), (cx, y0 + h + tri_h)],
            closed=True, facecolor="#64748b", edgecolor="none",
            transform=fig.transFigure, zorder=3.5,
        )
        fig.add_artist(tri)
        rx = (cx - x0) / (x1 - x0)
        ax.text(
            rx, 0.48,
            rf"$\mathbf{{{p_val}}}$",
            ha="center", va="center", fontsize=PT_BAR, color="#0f172a", zorder=4.0,
        )

    y_axis_lbl = 0.033
    t_left = fig.text(
        x0 + 0.006, y_axis_lbl,
        "Active balance",
        ha="left", va="center", fontsize=PT_AXIS, fontweight="bold", color="#7a3e3a",
    )
    t_mid = fig.text(
        0.5 * (x0 + x1), y_axis_lbl,
        "Active motors per module",
        ha="center", va="center", fontsize=PT_AXIS, fontweight="bold", color="#0f172a",
    )
    t_right = fig.text(
        x1 - 0.006, y_axis_lbl,
        "Passive stability",
        ha="right", va="center", fontsize=PT_AXIS, fontweight="bold", color="#2b5b46",
    )

    fig.canvas.draw()
    renderer_mpl = fig.canvas.get_renderer()
    fw_px = fig.bbox.width
    bb_l = t_left.get_window_extent(renderer=renderer_mpl)
    bb_m = t_mid.get_window_extent(renderer=renderer_mpl)
    bb_r = t_right.get_window_extent(renderer=renderer_mpl)

    pad_arr = 0.012
    lx_end = bb_l.x1 / fw_px + pad_arr
    mx_left = bb_m.x0 / fw_px - pad_arr
    mx_right = bb_m.x1 / fw_px + pad_arr
    rx_start = bb_r.x0 / fw_px - pad_arr

    arr_l = FancyArrowPatch(
        (mx_left, y_axis_lbl), (lx_end, y_axis_lbl),
        arrowstyle="-|>,head_length=5.0,head_width=2.8",
        linewidth=1.15, color="#9a6b66",
        transform=fig.transFigure, zorder=3.5,
    )
    arr_r = FancyArrowPatch(
        (mx_right, y_axis_lbl), (rx_start, y_axis_lbl),
        arrowstyle="-|>,head_length=5.0,head_width=2.8",
        linewidth=1.15, color="#55826d",
        transform=fig.transFigure, zorder=3.5,
    )
    fig.add_artist(arr_l)
    fig.add_artist(arr_r)


def main() -> None:
    OUT_SIM.mkdir(parents=True, exist_ok=True)
    OUT_FIG.mkdir(parents=True, exist_ok=True)

    configs = [
        {
            "key": "single",
            "xml": "single.xml",
            "n": 1,
            "fly_on": True,
            "dist": 1.56,
            "az": 136.0,
            "el": -32.0,
            "z": 0.175,
            "pill": "Width 1U",
            "title": "(a) Solo",
            "lines": ["Lean to turn", "Flywheels on", r"$\mathbf{2/2}$ motors"],
            "p_val": "2",
        },
        {
            "key": "snake_3x1",
            "xml": "snake_3x1.xml",
            "n": 3,
            "fly_on": True,
            "dist": 2.68,
            "az": 132.0,
            "el": -33.0,
            "z": 0.175,
            "pill": "Width 1U",
            "title": "(b) Chain (3\u00d71)",
            "lines": ["Lean + front pull", "Flywheels on", r"$\mathbf{4/6}$ motors"],
            "p_val": "4/3",
        },
        {
            "key": "side_1x2",
            "xml": "side_1x2.xml",
            "n": 2,
            "fly_on": False,
            "dist": 2.02,
            "az": 135.0,
            "el": -33.0,
            "z": 0.180,
            "pill": "Width 2U",
            "title": "(c) Pair (1\u00d72)",
            "lines": ["Diff. spin / turn", "Flywheels off", r"$\mathbf{2/4}$ motors"],
            "p_val": "1",
        },
        {
            "key": "grid_2x2",
            "xml": "grid_2x2.xml",
            "n": 4,
            "fly_on": False,
            "dist": 2.58,
            "az": 135.0,
            "el": -35.0,
            "z": 0.175,
            "pill": "Width 2U",
            "title": "(d) Grid (2\u00d72)",
            "lines": ["Opens in turns", "No tire scrub", r"$\mathbf{4/8}$ motors"],
            "p_val": "1",
        },
        {
            "key": "t_shape_3p1",
            "xml": "t_shape_3p1.xml",
            "n": 4,
            "fly_on": False,
            "dist": 2.72,
            "az": 112.0,
            "el": -38.0,
            "z": 0.175,
            "pill": "Width 3U",
            "title": "(e) T (3+1)",
            "lines": ["Outer-wheel diff.", "Free tail hinge", r"$\mathbf{2/8}$ motors"],
            "p_val": "1/2",
        },
    ]

    print("Rendering 5 Full-CAD MuJoCo dynamic scenes (Scheme A + B)...")
    renders = {}
    fg_rgbas = {}
    stats_map = {}
    for c in configs:
        rgb, fg_rgba, st = render_panel(
            xml_name=c["xml"],
            n_robots=c["n"],
            flywheels_on=c["fly_on"],
            pose_mode=c["key"],
            distance=c["dist"],
            azimuth_rel=c["az"],
            elevation=c["el"],
            z_look=c["z"],
        )
        renders[c["key"]] = rgb
        fg_rgbas[c["key"]] = fg_rgba
        stats_map[c["key"]] = st
        print(
            f"  {c['key']:12s}: fill={st['w_fill']*100:4.1f}%, "
            f"L={st['l_margin']*100:4.1f}% R={st['r_margin']*100:4.1f}% "
            f"T={st['t_margin']*100:4.1f}% B={st['b_margin']*100:4.1f}%"
        )

    fig_w_in = 7.16
    fig_h_in = 2.92
    fig_w_mm = fig_w_in * 25.4
    fig_h_mm = fig_h_in * 25.4

    fig = plt.figure(figsize=(fig_w_in, fig_h_in), dpi=300)
    fig.patch.set_facecolor("white")

    x_left_outer = 0.005
    x_right_outer = 0.995
    pad_box_x = 0.007
    col_gap = 0.011
    box_sep = 0.014
    col_w = ((x_right_outer - x_left_outer) - 6 * pad_box_x - 2 * col_gap - 2 * box_sep) / 5.0

    group_specs = [
        {"cols": [0],    "label": r"$\mathbf{2}$ unstable modes", "tint": "#f7ecea", "edge": "#c2a8a5"},
        {"cols": [1, 2], "label": r"$\mathbf{1}$ unstable mode",  "tint": "#f6f1e5", "edge": "#c2b497"},
        {"cols": [3, 4], "label": r"$\mathbf{0}$ unstable modes", "tint": "#ebf4ef", "edge": "#9bb9a8"},
    ]

    col_x0s: list[float] = [0.0] * 5
    box_bounds: list[tuple[float, float]] = []
    cur_x = x_left_outer
    for g in group_specs:
        bx0 = cur_x
        inner_x = bx0 + pad_box_x
        for k, c_idx in enumerate(g["cols"]):
            col_x0s[c_idx] = inner_x
            inner_x += col_w + (col_gap if k < len(g["cols"]) - 1 else 0.0)
        bx1 = inner_x + pad_box_x
        box_bounds.append((bx0, bx1))
        cur_x = bx1 + box_sep

    group_bottom = 0.160
    group_top = 0.988
    header_y = 0.912
    img_bottom = 0.356
    img_height = 0.472
    strip_bottom = 0.168
    strip_height = 0.178
    icon_h_mm = strip_height * fig_h_mm  # ~13.20 mm uniform height across all 5 icons

    for (bx0, bx1), g in zip(box_bounds, group_specs):
        outer_box = FancyBboxPatch(
            (bx0, group_bottom), bx1 - bx0, group_top - group_bottom,
            boxstyle="round,pad=0.0,rounding_size=0.010",
            facecolor="#ffffff", edgecolor=g["edge"], linewidth=0.95,
            transform=fig.transFigure, zorder=0.5,
        )
        fig.add_artist(outer_box)
        header_rect = Rectangle(
            (bx0, header_y), bx1 - bx0, group_top - header_y,
            facecolor=g["tint"], edgecolor="none",
            transform=fig.transFigure, zorder=0.6,
        )
        header_rect.set_clip_path(outer_box)
        fig.add_artist(header_rect)
        fig.add_artist(plt.Line2D(
            [bx0, bx1], [header_y, header_y],
            color=g["edge"], lw=0.65, transform=fig.transFigure, zorder=0.8,
        ))
        fig.text(
            0.5 * (bx0 + bx1), 0.5 * (header_y + group_top),
            g["label"], ha="center", va="center",
            fontsize=PT_HDR, color="#0f172a", fontweight="normal", zorder=1.0,
        )
        if len(g["cols"]) == 2:
            c0_idx, c1_idx = g["cols"]
            x_div = 0.5 * ((col_x0s[c0_idx] + col_w) + col_x0s[c1_idx])
            fig.add_artist(plt.Line2D(
                [x_div, x_div], [group_bottom + 0.014, header_y - 0.012],
                color="#e28f00" if False else "#e2e8f0", lw=0.75, transform=fig.transFigure, zorder=0.8,
            ))

    tmp_texts = [
        [fig.text(0.0, 0.0, s, fontsize=PT) for s in c["lines"]]
        for c in configs
    ]
    fig.canvas.draw()
    renderer_mpl = fig.canvas.get_renderer()
    fig_w_px = fig.bbox.width
    text_widths_fig: list[float] = []
    for t_pair in tmp_texts:
        w_px = max(t.get_window_extent(renderer=renderer_mpl).width for t in t_pair)
        text_widths_fig.append(w_px / fig_w_px)
        for t in t_pair:
            t.remove()

    gap_icon_txt = 1.25 / fig_w_mm

    col_centers: list[float] = []
    for idx, c in enumerate(configs):
        key = c["key"]
        x_col = col_x0s[idx]
        col_centers.append(x_col + 0.5 * col_w)

        st = stats_map[key]
        cw, ch = st["crop_w"], st["crop_h"]
        ax = fig.add_axes([x_col, img_bottom, col_w, img_height], zorder=1.5)
        ax.imshow(renders[key], interpolation="bilinear", extent=(0, cw, ch, 0), zorder=1.0)
        draw_3d_motion_cues(ax, fg_rgbas[key], st, key)
        ax.set_xlim(0, cw)
        ax.set_ylim(ch, 0)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#cbd5e1")
            sp.set_linewidth(0.70)
        ax.set_title(c["title"], loc="center", pad=4.8, fontsize=PT_TITLE, fontweight="normal", color="#0f172a")
        ax.text(
            0.045, 0.945, c["pill"],
            transform=ax.transAxes, ha="left", va="top",
            fontsize=PT, color="#1e293b", fontweight="normal",
            bbox=dict(boxstyle="round,pad=0.18", facecolor=(1.0, 1.0, 1.0, 0.90), edgecolor="#cbd5e1", linewidth=0.55),
            zorder=6.0,
        )

        icon_w_mm = get_docking_icon_width_mm(key)
        sch_w = icon_w_mm / fig_w_mm
        txt_w = text_widths_fig[idx]
        unit_w = sch_w + gap_icon_txt + txt_w
        x_unit_start = x_col + 0.5 * (col_w - unit_w)

        ax_g = fig.add_axes([x_unit_start, strip_bottom, sch_w, strip_height], zorder=2.0)
        draw_docking_graph_mm(ax_g, key, w_mm=icon_w_mm, h_mm=icon_h_mm)

        txt_x = x_unit_start + sch_w + gap_icon_txt
        line_ys = [
            strip_bottom + strip_height * 0.78,
            strip_bottom + strip_height * 0.50,
            strip_bottom + strip_height * 0.22,
        ]
        line_colors = ["#1e293b", "#1e293b", "#334155"]
        for ly, line_str, lcol in zip(line_ys, c["lines"], line_colors):
            fig.text(
                txt_x, ly, line_str,
                ha="left", va="center", fontsize=PT, color=lcol, zorder=2.5,
            )

    draw_spectrum_bar(
        fig,
        x0=x_left_outer,
        x1=x_right_outer,
        y0=0.067,
        h=0.064,
        col_centers=col_centers,
        primary_vals=[c["p_val"] for c in configs],
    )

    pdf_path = OUT_FIG / "fig1_overview.pdf"
    png_path = OUT_SIM / "fig1_overview.png"
    fig.savefig(pdf_path, facecolor="white")
    fig.savefig(png_path, dpi=350, facecolor="white")
    plt.close(fig)
    print(f"Saved {pdf_path} and {png_path}")


if __name__ == "__main__":
    main()
