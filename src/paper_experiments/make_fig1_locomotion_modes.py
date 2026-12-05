"""Round-1 New Fig. 1 (Full-CAD MuJoCo Edition): Reconfigurable Locomotion Modes of SwarmCycle.

Combines photorealistic full-CAD MuJoCo renders on a crisp architectural checker floor with exact
cyclopean-projected 3D floor wheel tracks (naturally occluded beneath robot silhouettes) and
tailored vector arrowheads:
  - Top row (choice of connection for the SAME four modules A-D, identical camera distance & scale):
      (a) Articulated chain (N x 1, N=4): A-D linked end-to-end along an S-bend through two 3D
          staggered obstacles, with bold lead (A) and rear (D) tracks showing rear off-tracking.
      (b) Transverse row (1 x N, N=4): same A-D rigidly linked along a shared axle with equal
          forward tracks, plus a top-down MuJoCo inset showing differential steering (v_R != v_L).
  - Bottom row:
      (c) Solo (lean to turn): rear-oblique 3D MuJoCo view leaning by phi with vertical reference
          line, lean angle arc, and curved floor wheel track.
      (d) T-formation (3+1): 3D MuJoCo view in exact off-axle steady turn (La=128 mm, Lb=192 mm),
          showing shared front-axle load deck, free rear hinge, and trailing wheel track.
      (e) Switchable grid (2x2): two side-by-side 3D MuJoCo views connected by the ONLY switching
          arrow ("Release outer link") -- 1. Locked (straight) -> 2. Outer-released (turn).
"""

from __future__ import annotations

import copy
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.offsetbox import AnnotationBbox, DrawingArea, HPacker, TextArea
from matplotlib.patches import Circle, FancyBboxPatch, Polygon, Rectangle
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SWARM_DIR = ROOT / "mujoco" / "swarms"
OUT_DIR = ROOT / "runs" / "paper_sims" / "reconstruct_r1"
PAPER_FIG_DIR = ROOT / "paper" / "swarmcycles" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Exact SwarmCycle geometry (meters)
U = 0.320
L_A = 0.128   # front axle to passive rear hinge pivot
L_B = 0.192   # passive rear hinge pivot to trailing module axle
R_CROWN = 0.025

# Studio materials (matched to Fig. 1–5 house style with crisp contrast over checker floor)
STUDIO_MATS_BASE = {
    "mat_roof":        ([0.66, 0.72, 0.79, 1.0], 0.30, 0.16),
    "mat_frame":       ([0.53, 0.60, 0.68, 1.0], 0.28, 0.14),
    "mat_dock":        ([0.45, 0.52, 0.61, 1.0], 0.28, 0.14),
    "mat_magnet":      ([0.80, 0.83, 0.86, 1.0], 0.45, 0.25),
    "mat_electronics": ([0.36, 0.41, 0.48, 1.0], 0.24, 0.12),
    "mat_tire":        ([0.17, 0.19, 0.22, 1.0], 0.14, 0.10),
    "mat_metal":       ([0.80, 0.82, 0.85, 1.0], 0.45, 0.25),
}
FLYWHEEL_ON = ([0.95, 0.72, 0.18, 1.0], 0.42, 0.28)   # rich warm brass when active
FLYWHEEL_OFF = ([0.62, 0.66, 0.71, 1.0], 0.22, 0.08)  # muted cool steel when off

# Flywheel badge & legend swatch palette (1:1 matched)
C_FW_ON_FILL = "#e3a62e"
C_FW_ON_EDGE = "#854d0e"
C_FW_ON_TEXT = "#78350f"
C_FW_OFF_FILL = "#a8b3bf"
C_FW_OFF_EDGE = "#475569"
C_FW_OFF_TEXT = "#334155"

# Overlay palette
C_BORDER = "#475569"
C_SUB_BORDER = "#94a3b8"
C_PILL_BORDER = "#94a3b8"
C_TEXT = "#0f172a"
C_MUTED = "#334155"
C_TRACK_LEAD = "#2563eb"   # cobalt blue: lead / front / solo track
C_TRACK_TAIL = "#ea580c"   # vermilion-orange: rear / tail track
C_HINGE = "#0f766e"        # deep teal: passive rear hinge highlight
C_GAP = "#dc2626"          # crimson: opened outer port gap & release action
C_DECK = "#0369a1"         # deep sky-blue: shared front-axle load deck
C_LEAN = "#c2410c"         # warm amber-rust: lean angle phi

plt.rcParams.update({
    "font.family": "Arial",
    "mathtext.fontset": "custom",
    "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold",
    "mathtext.sf": "Arial",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


# ---------------------------------------------------------------------------
# Exact planar kinematics helpers
# ---------------------------------------------------------------------------
def rot2(theta: float) -> np.ndarray:
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, -s], [s, c]], dtype=float)


def yaw_quat(yaw: float) -> list[float]:
    return [math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw)]


def roll_yaw_quat(roll: float, yaw: float) -> list[float]:
    """Quaternion for Rz(yaw) * Rx(roll) in MuJoCo [w, x, y, z] convention."""
    cr, sr = math.cos(0.5 * roll), math.sin(0.5 * roll)
    cy, sy = math.cos(0.5 * yaw), math.sin(0.5 * yaw)
    return [cy * cr, cy * sr, sy * sr, sy * cr]


def exact_steady_turn_delta(R1: float, y_hitch: float = 0.0) -> tuple[float, float]:
    """Exact steady-turn (delta_rad, R2) for off-axle hitch (L_A, L_B)."""
    r1 = R1 - y_hitch
    r2 = math.sqrt(max(1e-6, r1 * r1 + L_A * L_A - L_B * L_B))
    delta = math.atan2(L_A, r1) + math.atan2(L_B, r2)
    return delta, r2 + y_hitch


def integrate_chain_s_bend(n_mod: int = 4):
    """Exact off-axle multi-trailer integration along an S-bend (max hinge ~23 deg)."""
    ds = 0.0025
    n_snap = 960
    n_total = 1150

    def kappa_fn(s: float) -> float:
        return (
            1.78 * math.exp(-((s - 1.15) / 0.28) ** 2)
            - 1.92 * math.exp(-((s - 2.02) / 0.28) ** 2)
        )

    xs = [-(i * U) for i in range(n_mod)]
    ys = [0.0 for _ in range(n_mod)]
    yaws = [0.0 for _ in range(n_mod)]
    hist_A, hist_D = [], []
    snap_pos, snap_yaws = None, None

    for step in range(n_total):
        s = step * ds
        yaw0 = yaws[0]
        xs[0] += ds * math.cos(yaw0)
        ys[0] += ds * math.sin(yaw0)
        yaws[0] = yaw0 + ds * kappa_fn(s)

        for i in range(1, n_mod):
            hx = xs[i - 1] - L_A * math.cos(yaws[i - 1])
            hy = ys[i - 1] - L_A * math.sin(yaws[i - 1])
            yaw_i = math.atan2(hy - ys[i], hx - xs[i])
            yaws[i] = yaw_i
            xs[i] = hx - L_B * math.cos(yaw_i)
            ys[i] = hy - L_B * math.sin(yaw_i)

        if step <= n_snap and step % 2 == 0:
            hist_D.append((xs[-1], ys[-1]))
        if step % 2 == 0:
            hist_A.append((xs[0], ys[0]))
        if step == n_snap:
            snap_pos = [np.array([xs[i], ys[i]]) for i in range(n_mod)]
            snap_yaws = list(yaws)

    chord = snap_pos[0] - snap_pos[-1]
    ang_align = -math.atan2(chord[1], chord[0]) + math.radians(3.0)
    R = rot2(ang_align)
    mid = 0.5 * (snap_pos[0] + snap_pos[-1])
    snap_pos = [R @ (p - mid) for p in snap_pos]
    snap_yaws = [y + ang_align for y in snap_yaws]
    hist_A = (R @ (np.array(hist_A) - mid).T).T
    hist_D = (R @ (np.array(hist_D) - mid).T).T
    return snap_pos, snap_yaws, hist_A, hist_D


# ---------------------------------------------------------------------------
# Full-CAD MuJoCo studio scene builder & renderer
# ---------------------------------------------------------------------------
def _rename_prefix(elem: ET.Element, idx: int) -> None:
    for attr in ("name", "joint", "body1", "body2", "site1", "site2", "site"):
        val = elem.attrib.get(attr)
        if val and val.startswith("r0_"):
            elem.attrib[attr] = f"r{idx}_" + val[3:]
    for child in elem:
        _rename_prefix(child, idx)


def build_studio_model(
    n_modules: int,
    flywheels_on: bool,
    obstacles: list[tuple[float, float, float, float, float]] | None = None,
    offw: int = 1600,
    offh: int = 1100,
    fovy: float = 26.0,
) -> mujoco.MjModel:
    """Build a kinematic studio MuJoCo model with calibrated non-clipping checker floor."""
    tree = ET.parse(SWARM_DIR / "single.xml")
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
    glob.attrib["fovy"] = f"{fovy:.1f}"

    qual = vis.find("quality")
    if qual is None:
        qual = ET.SubElement(vis, "quality")
    qual.attrib["shadowsize"] = "4096"
    qual.attrib["offsamples"] = "4"

    # Low camera headlight + calibrated directional lights so checker tiles NEVER clip to white
    hl = vis.find("headlight")
    if hl is None:
        hl = ET.SubElement(vis, "headlight")
    hl.attrib["diffuse"] = "0.09 0.09 0.10"
    hl.attrib["ambient"] = "0.29 0.30 0.31"
    hl.attrib["specular"] = "0.08 0.08 0.09"

    asset = root.find("asset")
    for tex in asset.findall("texture"):
        if tex.attrib.get("name") == "groundplane":
            tex.attrib["rgb1"] = "0.905 0.928 0.956"
            tex.attrib["rgb2"] = "0.812 0.852 0.902"
            tex.attrib["markrgb"] = "0.715 0.768 0.828"

    worldbody = root.find("worldbody")
    lights = worldbody.findall("light")
    if lights:
        lights[0].attrib.update({
            "pos": "1.6 -1.5 3.4",
            "dir": "-0.34 0.32 -1.0",
            "directional": "true",
            "castshadow": "true",
            "diffuse": "0.47 0.47 0.46",
            "specular": "0.15 0.15 0.15",
        })
    ET.SubElement(worldbody, "light", {
        "pos": "-1.5 1.4 2.4",
        "dir": "0.42 -0.38 -0.85",
        "directional": "true",
        "castshadow": "false",
        "diffuse": "0.20 0.21 0.23",
        "specular": "0.04 0.04 0.04",
    })
    # Upward-grazing under-cabin rim lights (dir.z > 0 => zero illumination added to horizontal floor or roofs!)
    # Directly illuminates the YZ-plane brass/steel flywheels in (a) and (c) out of cabin shadow.
    ET.SubElement(worldbody, "light", {
        "pos": "-1.4 -0.6 0.05",
        "dir": "0.93 0.16 0.32",
        "directional": "true",
        "castshadow": "false",
        "diffuse": "0.40 0.38 0.34",
        "specular": "0.14 0.12 0.08",
    })
    ET.SubElement(worldbody, "light", {
        "pos": "1.4 -0.6 0.05",
        "dir": "-0.93 0.16 0.32",
        "directional": "true",
        "castshadow": "false",
        "diffuse": "0.28 0.27 0.25",
        "specular": "0.08 0.07 0.05",
    })

    # Warm sandstone-slate architectural obstacle blocks (distinct from cool steel CAD & blue floor)
    if obstacles:
        for k, (cx, cy, hx, hy, hz) in enumerate(obstacles):
            ET.SubElement(worldbody, "geom", {
                "name": f"obs_{k}",
                "type": "box",
                "pos": f"{cx:.4f} {cy:.4f} {hz:.4f}",
                "size": f"{hx:.4f} {hy:.4f} {hz:.4f}",
                "rgba": "0.86 0.84 0.80 1.0",
                "group": "0",
                "contype": "0",
                "conaffinity": "0",
            })

    r0_body = worldbody.find("body[@name='r0_chassis']")
    for idx in range(1, n_modules):
        cloned = copy.deepcopy(r0_body)
        _rename_prefix(cloned, idx)
        worldbody.append(cloned)

    for tag in ("equality", "actuator", "sensor"):
        sec = root.find(tag)
        if sec is not None:
            root.remove(sec)

    tmp_xml = SWARM_DIR / f"_tmp_fig1_loco_{n_modules}.xml"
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


def render_studio_view(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    lookat: tuple[float, float, float],
    distance: float,
    azimuth: float,
    elevation: float,
    width: int,
    height: int,
    stat_extent: float = 5.0,
):
    """Render full scene RGB + robot-only foreground RGBA cutout + exact 3D->2D projector."""
    model.stat.center[:] = [lookat[0], lookat[1], 0.16]
    model.stat.extent = stat_extent

    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = list(lookat)
    cam.distance = distance
    cam.azimuth = azimuth
    cam.elevation = elevation

    renderer = mujoco.Renderer(model, height=height, width=width)

    opt_mask = mujoco.MjvOption()
    opt_mask.geomgroup[:] = 0
    opt_mask.geomgroup[2] = 1
    opt_mask.sitegroup[:] = 0
    renderer.update_scene(data, camera=cam, scene_option=opt_mask)
    mask_rgb = renderer.render().copy()
    fg_lum = mask_rgb.max(axis=2).astype(np.float32)

    opt_full = mujoco.MjvOption()
    opt_full.geomgroup[:] = 0
    opt_full.geomgroup[0] = 1
    opt_full.geomgroup[2] = 1
    opt_full.sitegroup[:] = 0
    renderer.update_scene(data, camera=cam, scene_option=opt_full)
    full_rgb = renderer.render().copy()

    c0, c1 = renderer.scene.camera[0], renderer.scene.camera[1]
    cpos = 0.5 * (np.array(c0.pos, dtype=float) + np.array(c1.pos, dtype=float))
    cfwd = 0.5 * (np.array(c0.forward, dtype=float) + np.array(c1.forward, dtype=float))
    cfwd /= np.linalg.norm(cfwd)
    cup = 0.5 * (np.array(c0.up, dtype=float) + np.array(c1.up, dtype=float))
    cright = np.cross(cfwd, cup)
    cright /= np.linalg.norm(cright)
    cup = np.cross(cright, cfwd)
    fy = (height / 2.0) * float(c0.frustum_near / c0.frustum_top)
    fx = fy
    renderer.close()

    fg_alpha = np.clip((fg_lum - 6.0) / 18.0, 0.0, 1.0)
    fg_rgba = np.zeros((height, width, 4), dtype=np.uint8)
    fg_rgba[:, :, :3] = full_rgb
    fg_rgba[:, :, 3] = (fg_alpha * 255.0).astype(np.uint8)

    def proj(pts3: np.ndarray) -> np.ndarray:
        pts3 = np.atleast_2d(np.asarray(pts3, dtype=float))
        rel = pts3 - cpos
        zc = rel @ cfwd
        u = width / 2.0 + fx * (rel @ cright) / zc
        v = height / 2.0 - fy * (rel @ cup) / zc
        return np.column_stack([u, v])

    return full_rgb, fg_rgba, proj


def set_module_pose(data: mujoco.MjData, idx: int, xy: np.ndarray, yaw: float, rear_hinge: float = 0.0, roll: float = 0.0) -> None:
    base = 13 * idx
    if abs(roll) < 1e-9:
        data.qpos[base : base + 3] = [float(xy[0]), float(xy[1]), 0.0]
        data.qpos[base + 3 : base + 7] = yaw_quat(yaw)
    else:
        ly = R_CROWN * math.sin(roll)
        lz = R_CROWN * (1.0 - math.cos(roll))
        dx = -math.sin(yaw) * ly
        dy = math.cos(yaw) * ly
        data.qpos[base : base + 3] = [float(xy[0] + dx), float(xy[1] + dy), float(lz)]
        data.qpos[base + 3 : base + 7] = roll_yaw_quat(roll, yaw)
    data.qpos[base + 12] = float(rear_hinge)


# ---------------------------------------------------------------------------
# Crisp vector track & sleek arrowhead primitives (all floor layers < z=3.0!)
# ---------------------------------------------------------------------------
def draw_track_curve(
    ax: plt.Axes,
    pts: np.ndarray,
    color: str,
    lw: float = 2.3,
    dashed: bool = False,
    arrow_at: float | None = 1.0,
    head_len: float = 34.0,
    head_half_w: float = 11.8,
    halo_lw: float = 1.8,
    shaft_z: float = 1.8,
    head_z: float = 2.35,
) -> None:
    """Draw a floor track polyline + sleek 1.45:1 triangle head strictly ON the floor (< z=3.0)."""
    pts = np.asarray(pts, dtype=float)
    if len(pts) < 2:
        return

    shaft_pts = pts
    p_tip = None
    p_base = None
    if arrow_at is not None and arrow_at >= 0.999:
        p_tip = pts[-1]
        dists = np.linalg.norm(pts - p_tip[None, :], axis=1)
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
        if un > 1e-6:
            u_h /= un
            shaft_pts = np.vstack([pts[: idx_b + 1], p_base, p_base + 0.16 * head_len * u_h])

    if halo_lw > 0:
        ax.plot(
            shaft_pts[:, 0], shaft_pts[:, 1],
            color="#ffffff", lw=lw + halo_lw, alpha=0.92,
            solid_capstyle="butt" if p_tip is not None else "round",
            zorder=shaft_z,
        )
    if dashed:
        ax.plot(
            shaft_pts[:, 0], shaft_pts[:, 1],
            color=color, lw=lw, dashes=(4.8, 2.6),
            zorder=shaft_z + 0.15,
        )
    else:
        ax.plot(
            shaft_pts[:, 0], shaft_pts[:, 1],
            color=color, lw=lw,
            solid_capstyle="butt" if p_tip is not None else "round",
            zorder=shaft_z + 0.15,
        )

    if arrow_at is not None:
        if p_tip is None:
            idx_t = max(2, min(len(pts) - 1, int(round(arrow_at * (len(pts) - 1)))))
            p_tip = pts[idx_t]
            dists = np.linalg.norm(pts[: idx_t + 1] - p_tip[None, :], axis=1)
            p_base = pts[0]
            for k in range(idx_t - 1, -1, -1):
                d1, d0 = dists[k + 1], dists[k]
                if d0 >= head_len >= d1:
                    alpha = (head_len - d1) / max(1e-9, d0 - d1)
                    p_base = pts[k + 1] + alpha * (pts[k] - pts[k + 1])
                    break
        u_h = p_tip - p_base
        un = float(np.linalg.norm(u_h))
        if un > 1e-6:
            u_h /= un
            n_h = np.array([-u_h[1], u_h[0]])
            tri = np.array([p_tip, p_base + head_half_w * n_h, p_base - head_half_w * n_h])
            if halo_lw > 0:
                ax.add_patch(Polygon(
                    tri, closed=True, facecolor="#ffffff", edgecolor="#ffffff",
                    lw=halo_lw * 0.85, joinstyle="round", zorder=head_z,
                ))
            ax.add_patch(Polygon(
                tri, closed=True, facecolor=color, edgecolor=color,
                lw=0.40, joinstyle="round", zorder=head_z + 0.1,
            ))


def draw_hinge_ring(ax: plt.Axes, xy: tuple[float, float], r_px: float = 11.0, zorder: float = 6.2) -> None:
    """Refined white-haloed teal ring highlighting a passive rear yaw hinge."""
    ax.add_patch(Circle(xy, radius=r_px, facecolor="none", edgecolor="#ffffff", lw=2.6, zorder=zorder))
    ax.add_patch(Circle(xy, radius=r_px, facecolor=(0.80, 0.98, 0.95, 0.30), edgecolor=C_HINGE, lw=1.40, zorder=zorder + 0.1))
    ax.add_patch(Circle(xy, radius=3.1, facecolor=C_HINGE, edgecolor="#ffffff", lw=0.50, zorder=zorder + 0.2))


def draw_callout(
    ax: plt.Axes,
    text: str,
    xy: tuple[float, float],
    xytext: tuple[float, float],
    color: str,
    ha: str = "left",
    va: str = "center",
    rad: float = 0.0,
    fontsize: float = 7.2,
    zorder: float = 8.5,
) -> None:
    """Clean callout pill with subtle white-haloed thin pointer arrow."""
    conn = f"arc3,rad={rad:.2f}" if abs(rad) > 1e-3 else "arc3,rad=0.0"
    ax.annotate(
        text, xy=xy, xytext=xytext,
        fontsize=fontsize, fontweight="normal", color=color, ha=ha, va=va, linespacing=1.12,
        bbox=dict(boxstyle="round,pad=0.18", facecolor=(1.0, 1.0, 1.0, 0.90), edgecolor="none"),
        arrowprops=dict(
            arrowstyle="-|>,head_length=0.34,head_width=0.17",
            color="#ffffff", lw=2.3, connectionstyle=conn, shrinkA=1, shrinkB=1,
        ),
        zorder=zorder - 0.1,
    )
    ax.annotate(
        text, xy=xy, xytext=xytext,
        fontsize=fontsize, fontweight="normal", color=color, ha=ha, va=va, linespacing=1.12,
        bbox=dict(boxstyle="round,pad=0.18", facecolor=(1.0, 1.0, 1.0, 0.94), edgecolor=C_PILL_BORDER, lw=0.65),
        arrowprops=dict(
            arrowstyle="-|>,head_length=0.34,head_width=0.17",
            color=color, lw=1.10, connectionstyle=conn, shrinkA=1, shrinkB=1,
        ),
        zorder=zorder,
    )


def setup_img_panel(ax: plt.Axes, bg: np.ndarray, fg: np.ndarray, title: str, subtitle: str = "") -> tuple[int, int]:
    h, w = bg.shape[:2]
    ax.imshow(bg, extent=(0, w, h, 0), interpolation="bilinear", zorder=0.5)
    ax.imshow(fg, extent=(0, w, h, 0), interpolation="bilinear", zorder=3.0)
    ax.set_xlim(0, w)
    ax.set_ylim(h, 0)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor(C_BORDER)
        sp.set_linewidth(1.45)
    hdr = f"{title}" + (f"  ·  {subtitle}" if subtitle else "")
    ax.text(
        0.014, 0.966, hdr, transform=ax.transAxes,
        fontsize=7.75, fontweight="bold", color=C_TEXT, ha="left", va="top", zorder=9.5,
        bbox=dict(boxstyle="round,pad=0.20", facecolor=(1.0, 1.0, 1.0, 0.95), edgecolor=C_PILL_BORDER, lw=0.85),
    )
    return w, h


def put_badge(ax: plt.Axes, xy: tuple[float, float], text: str, zorder: float = 7.8, fontsize: float = 7.4) -> None:
    ax.text(
        xy[0], xy[1], text,
        fontsize=fontsize, fontweight="bold", color=C_TEXT,
        ha="center", va="center", zorder=zorder,
        bbox=dict(boxstyle="circle,pad=0.17", facecolor="#ffffff", edgecolor="#334155", lw=1.00, alpha=0.96),
    )


def put_footer(ax: plt.Axes, text: str, x: float = 0.02, ha: str = "left") -> None:
    ax.text(
        x, 0.028, text, transform=ax.transAxes,
        fontsize=7.0, fontweight="normal", color=C_TEXT, ha=ha, va="bottom", zorder=9.0,
        bbox=dict(boxstyle="round,pad=0.20", facecolor=(1.0, 1.0, 1.0, 0.94), edgecolor=C_PILL_BORDER, lw=0.70),
    )


def put_flywheel_badge(
    ax: plt.Axes,
    on: bool,
    xy: tuple[float, float],
    align: tuple[float, float] = (1.0, 1.0),
) -> None:
    """Compact flywheel state badge matching the bottom legend's brass / grey swatch 1-to-1."""
    da = DrawingArea(9.2, 6.4, 0.0, 0.0)
    da.add_artist(FancyBboxPatch(
        (0.5, 0.6), 8.2, 5.2,
        boxstyle="round,pad=0.0,rounding_size=1.3",
        facecolor=C_FW_ON_FILL if on else C_FW_OFF_FILL,
        edgecolor=C_FW_ON_EDGE if on else C_FW_OFF_EDGE,
        lw=0.72,
    ))
    ta = TextArea(
        "Flywheels on" if on else "Flywheels off",
        textprops=dict(
            fontsize=6.65,
            fontweight="bold",
            color=C_FW_ON_TEXT if on else C_FW_OFF_TEXT,
        ),
    )
    packed = HPacker(children=[da, ta], align="center", pad=0.0, sep=2.8)
    ab = AnnotationBbox(
        packed,
        xy=xy,
        xycoords="axes fraction",
        box_alignment=align,
        pad=0.22,
        bboxprops=dict(
            boxstyle="round,pad=0.20",
            facecolor=(1.0, 0.988, 0.942, 0.95) if on else (0.968, 0.976, 0.986, 0.95),
            edgecolor="#b45309" if on else "#64748b",
            lw=0.80,
        ),
        zorder=12.5,
    )
    ax.add_artist(ab)


def add_dashed_inset_frame(parent_ax: plt.Axes, sub_ax: plt.Axes, bounds: tuple[float, float, float, float]) -> None:
    """Hide solid spines on sub_ax and draw a crisp dashed inset border inside parent_ax."""
    for sp in sub_ax.spines.values():
        sp.set_visible(False)
    x0, y0, wi, hi = bounds
    parent_ax.add_patch(Rectangle(
        (x0, y0), wi, hi,
        facecolor="none", edgecolor="#ffffff", lw=1.40,
        joinstyle="round", transform=parent_ax.transAxes, zorder=11.8,
    ))
    parent_ax.add_patch(Rectangle(
        (x0, y0), wi, hi,
        facecolor="none", edgecolor="#334155", lw=1.40,
        linestyle=(0, (4.5, 2.6)), joinstyle="round",
        transform=parent_ax.transAxes, zorder=12.0,
    ))


# ---------------------------------------------------------------------------
# Panel (a): Articulated chain (N x 1, N=4) — FULL-CAD MuJoCo + staggered chicane
# ---------------------------------------------------------------------------
def render_panel_chain(ax: plt.Axes) -> None:
    pos, yaws, hist_A, hist_D = integrate_chain_s_bend(4)
    pA, pB, pC, pD = pos

    # True staggered chicane: upper-left obstacle forces low entry at D, lower-right obstacle forces upward arch at C-B!
    # Leaves wide-open checker floor above all four roofs D, C, B, A!
    obstacles = [
        (-0.80, 0.25, 0.16, 0.10, 0.12),
        (float(pB[0] + 0.14), float(pB[1] - 0.38), 0.18, 0.11, 0.12),
    ]
    model = build_studio_model(4, flywheels_on=True, obstacles=obstacles, offw=1588, offh=800, fovy=26.0)
    data = mujoco.MjData(model)
    mujoco.mj_resetData(model, data)

    for i in range(4):
        hinge = 0.0 if i == 3 else float((yaws[i + 1] - yaws[i] + math.pi) % (2 * math.pi) - math.pi)
        set_module_pose(data, i, pos[i], yaws[i], rear_hinge=hinge)
    mujoco.mj_forward(model, data)

    bg, fg, proj = render_studio_view(
        model, data, lookat=(-0.02, 0.01, 0.16),
        distance=3.05, azimuth=90.0, elevation=-58.0,
        width=1588, height=800, stat_extent=5.0,
    )
    w, h = setup_img_panel(ax, bg, fg, r"(a) Articulated chain ($N$×1)", "End-to-end hinged")

    tr_A = hist_A[hist_A[:, 0] > -0.96]
    tr_D = hist_D[hist_D[:, 0] > -0.96]
    tr_A2 = proj(np.column_stack([tr_A, np.full(len(tr_A), 0.005)]))
    tr_D2 = proj(np.column_stack([tr_D, np.full(len(tr_D), 0.006)]))

    draw_track_curve(ax, tr_A2, C_TRACK_LEAD, lw=2.5, dashed=False, arrow_at=1.0, head_len=36.0, head_half_w=12.5)
    draw_track_curve(ax, tr_D2, C_TRACK_TAIL, lw=2.3, dashed=True, arrow_at=0.22, head_len=30.0, head_half_w=10.8)

    for i in range(3):
        piv3 = np.array([pos[i][0] - L_A * math.cos(yaws[i]), pos[i][1] - L_A * math.sin(yaws[i]), 0.305])
        pu = proj(piv3)[0]
        draw_hinge_ring(ax, (pu[0], pu[1]), r_px=11.0)

    # All 4 module badges A-D sit cleanly in open space above each module's roof!
    labels = ["A", "B", "C", "D"]
    offsets_3d = [(0.0, 0.21, 0.43), (0.0, 0.21, 0.43), (0.0, 0.21, 0.43), (0.07, 0.21, 0.43)]
    for i, (lab, off) in enumerate(zip(labels, offsets_3d)):
        nvec = rot2(yaws[i]) @ np.array([off[0], off[1]])
        p3 = np.array([pos[i][0] + nvec[0], pos[i][1] + nvec[1], off[2]])
        u, v = proj(p3)[0]
        put_badge(ax, (u, v), lab)

    for (cx, cy, _, _, hz) in obstacles:
        u, v = proj(np.array([cx, cy, 2.0 * hz]))[0]
        ax.text(u, v, "Obstacle", fontsize=7.0, fontweight="normal", color=C_MUTED, ha="center", va="center", zorder=6.0)

    idx_d = int(0.46 * len(tr_D2))
    draw_callout(
        ax, "Rear track (D)\ncuts inside",
        xy=(tr_D2[idx_d, 0] - 4, tr_D2[idx_d, 1] - 4),
        xytext=(w * 0.025, h * 0.46),
        color=C_TRACK_TAIL, ha="left", va="center", rad=-0.14,
    )
    idx_a = len(tr_A2) - 42
    draw_callout(
        ax, "Lead track (A)",
        xy=(tr_A2[idx_a, 0], tr_A2[idx_a, 1] - 4),
        xytext=(w * 0.81, h * 0.45),
        color=C_TRACK_LEAD, ha="center", va="center", rad=-0.14,
    )
    put_flywheel_badge(ax, on=True, xy=(0.986, 0.966), align=(1.0, 1.0))
    put_footer(ax, "Narrow 1U width · articulated S-bend")


# ---------------------------------------------------------------------------
# Panel (b): Transverse row (1 x N, N=4) + Top-Down MuJoCo Diff-steer inset
# ---------------------------------------------------------------------------
def render_panel_row(ax: plt.Axes) -> None:
    model = build_studio_model(4, flywheels_on=False, offw=1588, offh=800, fovy=26.0)
    data = mujoco.MjData(model)
    mujoco.mj_resetData(model, data)

    xs = [-0.90 + i * U for i in range(4)]
    y0 = -0.12
    yaw = math.pi / 2.0
    for i, xi in enumerate(xs):
        set_module_pose(data, i, np.array([xi, y0]), yaw, rear_hinge=0.0)
    mujoco.mj_forward(model, data)

    bg, fg, proj = render_studio_view(
        model, data, lookat=(-0.02, 0.00, 0.16),
        distance=3.05, azimuth=90.0, elevation=-58.0,
        width=1588, height=800, stat_extent=5.0,
    )
    w, h = setup_img_panel(ax, bg, fg, r"(b) Transverse row (1×$N$)", "Side-by-side rigid")

    # Subtle shared-axle reference across the 4 wheel contacts
    ax_pts = proj(np.array([[-1.13, y0, 0.005], [0.26, y0, 0.005]]))
    ax.plot(ax_pts[:, 0], ax_pts[:, 1], color=C_MUTED, lw=1.25, ls=(0, (3.2, 2.4)), alpha=0.85, zorder=1.7)
    u_sh, v_sh = proj(np.array([-1.14, y0, 0.005]))[0]
    ax.text(
        u_sh - 6, v_sh, "Shared\naxle", fontsize=6.9, color=C_MUTED, fontweight="normal",
        ha="right", va="center", linespacing=1.08, zorder=7.0,
        bbox=dict(boxstyle="round,pad=0.14", facecolor=(1.0, 1.0, 1.0, 0.90), edgecolor=C_SUB_BORDER, lw=0.45),
    )

    # Extend forward tracks well past the front roof overhang so full shaft + sleek head emerge cleanly!
    for xi in xs:
        ys_t = np.linspace(y0 - 0.10, y0 + 0.56, 50)
        seg = proj(np.column_stack([np.full(len(ys_t), xi), ys_t, np.full(len(ys_t), 0.005)]))
        draw_track_curve(ax, seg, C_TRACK_LEAD, lw=2.35, dashed=False, arrow_at=1.0, head_len=33.0, head_half_w=11.5)

    for xi, lab in zip(xs, ["A", "B", "C", "D"]):
        u, v = proj(np.array([xi, y0 - 0.28, 0.05]))[0]
        put_badge(ax, (u, v), lab)

    u_eq, v_eq = proj(np.array([-0.42, y0 + 0.69, 0.02]))[0]
    ax.text(
        u_eq, v_eq, "Equal wheel speeds (straight)", fontsize=7.2, color=C_TRACK_LEAD, fontweight="normal",
        ha="center", va="center", zorder=8.0,
        bbox=dict(boxstyle="round,pad=0.18", facecolor=(1.0, 1.0, 1.0, 0.92), edgecolor=C_SUB_BORDER, lw=0.45),
    )
    put_flywheel_badge(ax, on=False, xy=(0.986, 0.966), align=(1.0, 1.0))
    put_footer(ax, "Wide 4U axle · rigid lateral links")

    # --- Top-Down Full-CAD MuJoCo Dashed Turning Inset: Differential steering ---
    w_in, h_in = 512, 760
    model_in = build_studio_model(4, flywheels_on=False, offw=w_in, offh=h_in, fovy=26.0)
    data_in = mujoco.MjData(model_in)
    mujoco.mj_resetData(model_in, data_in)
    iyaw = math.pi / 2.0 + math.radians(14.0)
    u_ax = np.array([math.sin(iyaw), -math.cos(iyaw)])   # vehicle RIGHT
    u_fwd = np.array([math.cos(iyaw), math.sin(iyaw)])   # vehicle FORWARD
    offs = [-1.5, -0.5, 0.5, 1.5]
    for i, off in enumerate(offs):
        set_module_pose(data_in, i, off * U * u_ax, iyaw, rear_hinge=0.0)
    mujoco.mj_forward(model_in, data_in)

    bg_in, fg_in, proj_in = render_studio_view(
        model_in, data_in, lookat=(0.0, 0.08, 0.16),
        distance=5.62, azimuth=90.0, elevation=-86.0,
        width=w_in, height=h_in, stat_extent=5.0,
    )

    in_bounds = (0.704, 0.028, 0.282, 0.834)
    ax_in = ax.inset_axes(list(in_bounds))
    ax_in.imshow(bg_in, extent=(0, w_in, h_in, 0), interpolation="bilinear", zorder=0.5)
    ax_in.imshow(fg_in, extent=(0, w_in, h_in, 0), interpolation="bilinear", zorder=3.0)
    ax_in.set_xlim(0, w_in)
    ax_in.set_ylim(h_in, 0)
    ax_in.set_xticks([])
    ax_in.set_yticks([])
    add_dashed_inset_frame(ax, ax_in, in_bounds)

    # All 4 opposing differential wheel-velocity arrows extend cleanly past front/rear docks!
    speeds = [-0.52, -0.34, +0.34, +0.52]
    for off, spd in zip(offs, speeds):
        ci = off * U * u_ax
        ss = np.linspace(0.0, spd, 32)
        pts3 = np.column_stack([ci[0] + ss * u_fwd[0], ci[1] + ss * u_fwd[1], np.full(len(ss), 0.005)])
        seg = proj_in(pts3)
        col = C_TRACK_LEAD if spd > 0 else C_TRACK_TAIL
        draw_track_curve(ax_in, seg, col, lw=2.0, dashed=False, arrow_at=1.0, head_len=24.0, head_half_w=8.5, halo_lw=1.5)

    # Curved CCW yaw rotation arc cleanly separated between Differential steer header and 4 wheel arrows
    ang = np.linspace(math.radians(54), math.radians(140), 50)
    r_arc = 0.86
    arc3 = np.column_stack([r_arc * np.cos(ang), r_arc * np.sin(ang), np.full(len(ang), 0.006)])
    arc2 = proj_in(arc3)
    draw_track_curve(ax_in, arc2, C_TRACK_LEAD, lw=2.05, dashed=False, arrow_at=1.0, head_len=25.0, head_half_w=8.8, halo_lw=1.6, shaft_z=4.2, head_z=4.8)
    u_w, v_w = proj_in(np.array([-0.04, 0.92, 0.01]))[0]
    ax_in.text(
        u_w, v_w, r"$\omega_z$", fontsize=8.0, color=C_TRACK_LEAD, ha="center", va="bottom", zorder=7.0,
        bbox=dict(boxstyle="round,pad=0.06", facecolor=(1.0, 1.0, 1.0, 0.85), edgecolor="none"),
    )

    ax_in.text(
        0.50, 0.960, "Differential steer", transform=ax_in.transAxes, fontsize=7.2, fontweight="bold",
        color=C_TEXT, ha="center", va="top", zorder=8.0,
        bbox=dict(boxstyle="round,pad=0.17", facecolor=(1.0, 1.0, 1.0, 0.94), edgecolor=C_SUB_BORDER, lw=0.55),
    )
    ax_in.text(
        0.50, 0.165, r"$v_R \neq v_L \;\Rightarrow\; \omega_z$", transform=ax_in.transAxes,
        fontsize=7.2, color=C_TEXT, ha="center", va="center", zorder=8.0,
        bbox=dict(boxstyle="round,pad=0.15", facecolor=(1.0, 1.0, 1.0, 0.92), edgecolor=C_SUB_BORDER, lw=0.45),
    )
    ax_in.text(
        0.50, 0.032, "Upright · zero-speed", transform=ax_in.transAxes,
        fontsize=6.7, color=C_MUTED, ha="center", va="bottom", zorder=8.0,
        bbox=dict(boxstyle="round,pad=0.15", facecolor=(1.0, 1.0, 1.0, 0.90), edgecolor=C_SUB_BORDER, lw=0.45),
    )


# ---------------------------------------------------------------------------
# Panel (c): Solo (lean to turn) — rear-oblique 3D MuJoCo CAD view
# ---------------------------------------------------------------------------
def render_panel_solo(ax: plt.Axes) -> None:
    model = build_studio_model(1, flywheels_on=True, offw=718, offh=800, fovy=26.0)
    data = mujoco.MjData(model)
    mujoco.mj_resetData(model, data)

    phi_deg = 17.5
    phi = math.radians(-phi_deg)  # tilts +z toward +y (LEFT when looking along +x)
    set_module_pose(data, 0, np.array([0.0, 0.0]), yaw=0.0, rear_hinge=0.0, roll=phi)
    mujoco.mj_forward(model, data)

    bg, fg, proj = render_studio_view(
        model, data, lookat=(0.08, 0.06, 0.23),
        distance=1.86, azimuth=-14.0, elevation=-23.0,
        width=718, height=800, stat_extent=5.0,
    )
    w, h = setup_img_panel(ax, bg, fg, "(c) Solo (lean to turn)")

    # Smooth left-curving wheel track emerging cleanly past the left brass flywheel onto the floor
    R_turn = 0.68
    th = np.linspace(-0.26, 0.90, 90)
    tr3 = np.column_stack([R_turn * np.sin(th), R_turn * (1.0 - np.cos(th)), np.full(len(th), 0.005)])
    tr2 = proj(tr3)
    draw_track_curve(ax, tr2, C_TRACK_LEAD, lw=2.6, dashed=False, arrow_at=1.0, head_len=34.0, head_half_w=12.0)

    # Subtle lower stem + crisp upper extension above roof for vertical reference & tilted body axis
    vref = proj(np.array([[0.0, 0.0, R_CROWN], [0.0, 0.0, 0.51]]))
    ax.plot(vref[:, 0], vref[:, 1], color="#ffffff", lw=2.1, alpha=0.65, zorder=5.8)
    ax.plot(vref[:, 0], vref[:, 1], color=C_MUTED, lw=1.25, ls=(0, (3.6, 2.4)), zorder=6.0)
    ax.text(
        vref[1, 0] + 10, vref[1, 1] + 8, "Vertical", fontsize=7.0, fontweight="normal", color=C_MUTED,
        ha="left", va="center", zorder=7.5,
        bbox=dict(boxstyle="round,pad=0.14", facecolor=(1.0, 1.0, 1.0, 0.90), edgecolor=C_SUB_BORDER, lw=0.45),
    )

    L_ax = 0.51 - R_CROWN
    axis_top = np.array([0.0, -L_ax * math.sin(phi), R_CROWN + L_ax * math.cos(phi)])
    bref = proj(np.array([[0.0, 0.0, R_CROWN], axis_top]))
    ax.plot(bref[:, 0], bref[:, 1], color="#ffffff", lw=2.1, alpha=0.65, zorder=6.0)
    ax.plot(bref[:, 0], bref[:, 1], color=C_LEAN, lw=1.25, ls="-.", zorder=6.2)

    angs = np.linspace(0.0, abs(phi), 32)
    r_phi = 0.43
    arc3 = np.column_stack([np.zeros(len(angs)), r_phi * np.sin(angs), R_CROWN + r_phi * np.cos(angs)])
    arc2 = proj(arc3)
    ax.plot(arc2[:, 0], arc2[:, 1], color="#ffffff", lw=3.0, alpha=0.90, solid_capstyle="round", zorder=6.6)
    ax.plot(arc2[:, 0], arc2[:, 1], color=C_LEAN, lw=1.80, solid_capstyle="round", zorder=6.8)
    mid_p = arc2[len(arc2) // 2]
    ax.text(
        mid_p[0] - 8, mid_p[1] - 22, r"$\phi$", fontsize=8.8, color=C_LEAN,
        ha="center", va="center", zorder=8.0,
        bbox=dict(boxstyle="round,pad=0.08", facecolor=(1.0, 1.0, 1.0, 0.90), edgecolor="none"),
    )

    draw_callout(
        ax, "Curved\nwheel track",
        xy=(tr2[-16, 0] + 4, tr2[-16, 1] + 6),
        xytext=(w * 0.045, h * 0.77),
        color=C_TRACK_LEAD, ha="left", va="center", rad=-0.12,
    )
    put_flywheel_badge(ax, on=True, xy=(0.020, 0.858), align=(0.0, 1.0))
    put_footer(ax, "Active roll & pitch · leans to turn", x=0.50, ha="center")


# ---------------------------------------------------------------------------
# Panel (d): T-formation (3+1) — 3D MuJoCo exact off-axle steady left turn
# ---------------------------------------------------------------------------
def render_panel_t(ax: plt.Axes) -> None:
    model = build_studio_model(4, flywheels_on=False, offw=920, offh=800, fovy=26.0)
    data = mujoco.MjData(model)
    mujoco.mj_resetData(model, data)

    R1 = 0.88
    delta, _ = exact_steady_turn_delta(R1, y_hitch=0.0)
    yaw_f = math.radians(78.0)
    u_fwd = np.array([math.cos(yaw_f), math.sin(yaw_f)])
    u_left = np.array([-math.sin(yaw_f), math.cos(yaw_f)])

    p_f1 = np.array([0.04, 0.04])
    icr = p_f1 + R1 * u_left
    p_f_out = p_f1 - U * u_left
    p_f_in = p_f1 + U * u_left

    yaw_t = yaw_f - delta
    piv = p_f1 - L_A * u_fwd
    p_tail = piv - L_B * np.array([math.cos(yaw_t), math.sin(yaw_t)])

    set_module_pose(data, 0, p_f_out, yaw_f, rear_hinge=0.0)
    set_module_pose(data, 1, p_f1, yaw_f, rear_hinge=-delta)
    set_module_pose(data, 2, p_f_in, yaw_f, rear_hinge=0.0)
    set_module_pose(data, 3, p_tail, yaw_t, rear_hinge=0.0)
    mujoco.mj_forward(model, data)

    bg, fg, proj = render_studio_view(
        model, data, lookat=(0.04, 0.00, 0.16),
        distance=2.82, azimuth=90.0, elevation=-58.0,
        width=920, height=800, stat_extent=5.0,
    )
    w, h = setup_img_panel(ax, bg, fg, "(d) T-formation (3+1)")

    def make_arc2(p_xy: np.ndarray, span: tuple[float, float]) -> np.ndarray:
        r = float(np.linalg.norm(p_xy - icr))
        th0 = math.atan2(p_xy[1] - icr[1], p_xy[0] - icr[0])
        ths = np.linspace(th0 + span[0], th0 + span[1], 75)
        pts3 = np.column_stack([icr[0] + r * np.cos(ths), icr[1] + r * np.sin(ths), np.full(len(ths), 0.005)])
        return proj(pts3)

    # Both front tracks extend cleanly ahead of the 1x3 roofs & dashed deck frame!
    draw_track_curve(ax, make_arc2(p_f_out, (-0.26, 0.62)), C_TRACK_LEAD, lw=2.45, dashed=False, arrow_at=1.0, head_len=32.0, head_half_w=11.2)
    draw_track_curve(ax, make_arc2(p_f_in, (-0.28, 0.88)), C_TRACK_LEAD, lw=1.95, dashed=False, arrow_at=1.0, head_len=29.0, head_half_w=10.2)
    tr_tail2 = make_arc2(p_tail, (-0.42, 0.02))
    draw_track_curve(ax, tr_tail2, C_TRACK_TAIL, lw=2.35, dashed=True, arrow_at=0.58, head_len=30.0, head_half_w=10.8)

    dl, dw = 0.145, U + 0.145
    corners_local = np.array([[-dl, -dw], [dl, -dw], [dl, dw], [-dl, dw]])
    corners_xy = p_f1 + (rot2(yaw_f) @ corners_local.T).T
    deck2 = proj(np.column_stack([corners_xy, np.full(4, 0.405)]))
    ax.add_patch(Polygon(deck2, closed=True, facecolor=(0.88, 0.95, 1.0, 0.22), edgecolor="#ffffff", lw=2.8, zorder=5.1))
    ax.add_patch(Polygon(deck2, closed=True, facecolor="none", edgecolor=C_DECK, lw=1.70, ls=(0, (4.2, 2.4)), zorder=5.4))

    piv2 = proj(np.array([piv[0], piv[1], 0.305]))[0]
    draw_hinge_ring(ax, (piv2[0], piv2[1]), r_px=12.0)

    draw_callout(
        ax, "Shared\nload axle",
        xy=(deck2[2, 0] - 4, deck2[2, 1] + 2),
        xytext=(w * 0.030, h * 0.195),
        color=C_DECK, ha="left", va="center", rad=0.10,
    )
    draw_callout(
        ax, r"Free hinge ($\delta$)",
        xy=(piv2[0] - 13, piv2[1] + 2),
        xytext=(w * 0.030, h * 0.68),
        color=C_HINGE, ha="left", va="center", rad=-0.22,
    )
    draw_callout(
        ax, "Trailing\nwheel track",
        xy=(tr_tail2[22, 0] + 6, tr_tail2[22, 1] + 2),
        xytext=(w * 0.52, h * 0.77),
        color=C_TRACK_TAIL, ha="left", va="center", rad=0.08,
    )
    put_flywheel_badge(ax, on=False, xy=(0.984, 0.966), align=(1.0, 1.0))
    put_footer(ax, "Acyclic tree · rigid front load axle", x=0.50, ha="center")


# ---------------------------------------------------------------------------
# Panel (e): Switchable grid (2x2) — Two side-by-side 3D MuJoCo frames + switch arrow
# ---------------------------------------------------------------------------
def render_panel_grid(ax: plt.Axes) -> None:
    w_main, h_main = 1576, 800
    model = build_studio_model(4, flywheels_on=False, offw=w_main, offh=h_main, fovy=26.0)
    data = mujoco.MjData(model)

    # --- Main panel floor + Frame 1 (1. Locked straight) on unified checker canvas ---
    mujoco.mj_resetData(model, data)
    yaw_s = math.pi / 2.0
    dx_h, dy_h = 0.5 * U, 0.5 * U
    y_shift = -0.05
    fL = np.array([-dx_h, +dy_h + y_shift])
    fR = np.array([+dx_h, +dy_h + y_shift])
    rL = np.array([-dx_h, -dy_h + y_shift])
    rR = np.array([+dx_h, -dy_h + y_shift])
    for i, p in enumerate((fL, fR, rL, rR)):
        set_module_pose(data, i, p, yaw_s, rear_hinge=0.0)
    mujoco.mj_forward(model, data)

    bg1, fg1, proj1 = render_studio_view(
        model, data, lookat=(0.72, 0.10, 0.16),
        distance=2.92, azimuth=90.0, elevation=-64.0,
        width=w_main, height=h_main, stat_extent=5.0,
    )
    setup_img_panel(ax, bg1, fg1, "(e) Switchable grid (2×2)")

    for px in (-dx_h, +dx_h):
        ys_s = np.linspace(-dy_h + y_shift - 0.22, +dy_h + y_shift + 0.48, 50)
        seg = proj1(np.column_stack([np.full(len(ys_s), px), ys_s, np.full(len(ys_s), 0.005)]))
        draw_track_curve(ax, seg, C_TRACK_LEAD, lw=2.3, dashed=False, arrow_at=1.0, head_len=31.0, head_half_w=10.8)

    for px in (-dx_h, +dx_h):
        hp = proj1(np.array([px, dy_h + y_shift - L_A, 0.305]))[0]
        draw_hinge_ring(ax, (hp[0], hp[1]), r_px=9.2)

    ax.text(
        0.228, 0.862, "1. Locked (straight)", transform=ax.transAxes, fontsize=7.2, fontweight="bold",
        color=C_TEXT, ha="center", va="top", zorder=8.5,
        bbox=dict(boxstyle="round,pad=0.16", facecolor=(1.0, 1.0, 1.0, 0.92), edgecolor=C_SUB_BORDER, lw=0.50),
    )
    put_footer(ax, "Closed cycle · rigid", x=0.228, ha="center")
    put_flywheel_badge(ax, on=False, xy=(0.989, 0.966), align=(1.0, 1.0))

    # --- Dashed Turning Inset: 2. Outer-released (turn) ---
    w2, h2 = 896, 720
    model2 = build_studio_model(4, flywheels_on=False, offw=w2, offh=h2, fovy=26.0)
    data2 = mujoco.MjData(model2)
    mujoco.mj_resetData(model2, data2)
    R1_g = 0.88
    delta_g, _ = exact_steady_turn_delta(R1_g, y_hitch=0.5 * U)
    yaw_f = math.radians(82.0)
    u_fwd = np.array([math.cos(yaw_f), math.sin(yaw_f)])
    u_left = np.array([-math.sin(yaw_f), math.cos(yaw_f)])

    pf_mid = np.array([-0.03, 0.05])
    icr = pf_mid + R1_g * u_left
    fL2 = pf_mid + (0.5 * U) * u_left
    fR2 = pf_mid - (0.5 * U) * u_left

    piv_in = fL2 - L_A * u_fwd
    yaw_r = yaw_f - delta_g
    u_rfwd = np.array([math.cos(yaw_r), math.sin(yaw_r)])
    u_rleft = np.array([-math.sin(yaw_r), math.cos(yaw_r)])
    rL2 = piv_in - L_B * u_rfwd
    rR2 = rL2 - U * u_rleft

    set_module_pose(data2, 0, fL2, yaw_f, rear_hinge=-delta_g)
    set_module_pose(data2, 1, fR2, yaw_f, rear_hinge=0.0)
    set_module_pose(data2, 2, rL2, yaw_r, rear_hinge=0.0)
    set_module_pose(data2, 3, rR2, yaw_r, rear_hinge=0.0)
    mujoco.mj_forward(model2, data2)

    s_fR_rear = mujoco.mj_name2id(model2, mujoco.mjtObj.mjOBJ_SITE, "r1_dock_rear")
    s_rR_front = mujoco.mj_name2id(model2, mujoco.mjtObj.mjOBJ_SITE, "r3_dock_front")
    p_gap_f3 = data2.site_xpos[s_fR_rear].copy()
    p_gap_r3 = data2.site_xpos[s_rR_front].copy()

    bg2, fg2, proj2 = render_studio_view(
        model2, data2, lookat=(0.01, -0.105, 0.16),
        distance=3.08, azimuth=90.0, elevation=-64.0,
        width=w2, height=h2, stat_extent=5.0,
    )

    in2_bounds = (0.464, 0.028, 0.525, 0.834)
    ax2 = ax.inset_axes(list(in2_bounds))
    ax2.imshow(bg2, extent=(0, w2, h2, 0), interpolation="bilinear", zorder=0.5)
    ax2.imshow(fg2, extent=(0, w2, h2, 0), interpolation="bilinear", zorder=3.0)
    ax2.set_xlim(0, w2)
    ax2.set_ylim(h2, 0)
    ax2.set_xticks([])
    ax2.set_yticks([])
    add_dashed_inset_frame(ax, ax2, in2_bounds)

    def make_g_arc(p_xy: np.ndarray, span: tuple[float, float]) -> np.ndarray:
        r = float(np.linalg.norm(p_xy - icr))
        th0 = math.atan2(p_xy[1] - icr[1], p_xy[0] - icr[0])
        ths = np.linspace(th0 + span[0], th0 + span[1], 65)
        pts3 = np.column_stack([icr[0] + r * np.cos(ths), icr[1] + r * np.sin(ths), np.full(len(ths), 0.005)])
        return proj2(pts3)

    draw_track_curve(ax2, make_g_arc(fR2, (-0.12, 0.44)), C_TRACK_LEAD, lw=2.3, dashed=False, arrow_at=1.0, head_len=28.0, head_half_w=9.8)
    draw_track_curve(ax2, make_g_arc(fL2, (-0.14, 0.56)), C_TRACK_LEAD, lw=1.90, dashed=False, arrow_at=1.0, head_len=26.0, head_half_w=9.2)
    draw_track_curve(ax2, make_g_arc(rR2, (-0.30, 0.03)), C_TRACK_TAIL, lw=2.15, dashed=True, arrow_at=None)
    draw_track_curve(ax2, make_g_arc(rL2, (-0.34, 0.03)), C_TRACK_TAIL, lw=1.75, dashed=True, arrow_at=None)

    piv2 = proj2(np.array([piv_in[0], piv_in[1], 0.305]))[0]
    draw_hinge_ring(ax2, (piv2[0], piv2[1]), r_px=11.2)

    ext_f3 = np.array([piv_in[0] + 0.25 * u_left[0], piv_in[1] + 0.25 * u_left[1], 0.305])
    ext_r3 = np.array([piv_in[0] + 0.25 * u_rleft[0], piv_in[1] + 0.25 * u_rleft[1], 0.305])
    ef2 = proj2(np.array([[piv_in[0], piv_in[1], 0.305], ext_f3]))
    er2 = proj2(np.array([[piv_in[0], piv_in[1], 0.305], ext_r3]))
    for e_seg in (ef2, er2):
        ax2.plot(e_seg[:, 0], e_seg[:, 1], color="#ffffff", lw=2.2, alpha=0.80, zorder=5.6)
        ax2.plot(e_seg[:, 0], e_seg[:, 1], color=C_HINGE, lw=1.15, ls=(0, (3.2, 2.2)), zorder=5.8)

    angs_d = np.linspace(0.0, -delta_g, 24)
    d_arc3 = np.array([
        [piv_in[0] + 0.19 * (rot2(a) @ u_left)[0], piv_in[1] + 0.19 * (rot2(a) @ u_left)[1], 0.305]
        for a in angs_d
    ])
    d_arc2 = proj2(d_arc3)
    ax2.plot(d_arc2[:, 0], d_arc2[:, 1], color="#ffffff", lw=2.8, alpha=0.88, zorder=6.5)
    ax2.plot(d_arc2[:, 0], d_arc2[:, 1], color=C_HINGE, lw=1.6, zorder=6.6)
    mid_d = proj2(np.array([
        piv_in[0] + 0.29 * (rot2(-0.5 * delta_g) @ u_left)[0],
        piv_in[1] + 0.29 * (rot2(-0.5 * delta_g) @ u_left)[1],
        0.305,
    ]))[0]
    ax2.text(
        mid_d[0], mid_d[1], r"$\delta$", fontsize=8.0, color=C_HINGE,
        ha="center", va="center", zorder=8.0,
        bbox=dict(boxstyle="round,pad=0.08", facecolor=(1.0, 1.0, 1.0, 0.90), edgecolor="none"),
    )

    # Crisp crimson caliper across separated outer ports (separated Polygon arrowheads, zero overlap!)
    gf2, gr2 = proj2(np.array([p_gap_f3, p_gap_r3]))
    d_gap = gf2 - gr2
    L_gap = float(np.linalg.norm(d_gap))
    u_gap = d_gap / max(L_gap, 1e-6)
    u_perp = np.array([-u_gap[1], u_gap[0]])
    n_gap = u_perp * 12.2
    for ep in (gf2, gr2):
        ax2.plot([ep[0] - n_gap[0], ep[0] + n_gap[0]], [ep[1] - n_gap[1], ep[1] + n_gap[1]],
                 color="#ffffff", lw=2.3, solid_capstyle="round", zorder=8.0)
        ax2.plot([ep[0] - n_gap[0], ep[0] + n_gap[0]], [ep[1] - n_gap[1], ep[1] + n_gap[1]],
                 color=C_GAP, lw=1.30, solid_capstyle="round", zorder=8.2)
    hl_g = min(10.5, 0.22 * L_gap)
    hw_g = 0.62 * hl_g
    p_s0 = gr2 + (1.2 + 0.85 * hl_g) * u_gap
    p_s1 = gf2 - (1.2 + 0.85 * hl_g) * u_gap
    ax2.plot([p_s0[0], p_s1[0]], [p_s0[1], p_s1[1]], color=C_GAP, lw=1.20, solid_capstyle="butt", zorder=8.3)
    for tip_p, dir_v in ((gr2 + 1.0 * u_gap, -u_gap), (gf2 - 1.0 * u_gap, u_gap)):
        base_p = tip_p - hl_g * dir_v
        tri_g = np.array([tip_p, base_p + hw_g * u_perp, base_p - hw_g * u_perp])
        ax2.add_patch(Polygon(tri_g, closed=True, facecolor=C_GAP, edgecolor=C_GAP, lw=0.35, joinstyle="round", zorder=8.4))

    draw_callout(
        ax2, "Retained\ninner hinge",
        xy=(piv2[0] - 12, piv2[1] + 4),
        xytext=(20, 505),
        color=C_HINGE, ha="left", va="center", rad=-0.30, fontsize=6.8,
    )
    gmid = 0.5 * (gf2 + gr2)
    draw_callout(
        ax2, "Open\nouter gap",
        xy=(gmid[0] + 12, gmid[1]),
        xytext=(685, 318),
        color=C_GAP, ha="left", va="center", rad=0.0, fontsize=6.8,
    )

    ax2.text(
        0.50, 0.958, "2. Outer-released (turn)", transform=ax2.transAxes, fontsize=7.1, fontweight="bold",
        color=C_TEXT, ha="center", va="top", zorder=8.5,
        bbox=dict(boxstyle="round,pad=0.16", facecolor=(1.0, 1.0, 1.0, 0.94), edgecolor=C_PILL_BORDER, lw=0.65),
    )
    put_footer(ax2, "Articulated tree · pure rolling", x=0.50, ha="center")

    # Crisp vector transition arrow across Frame 1 -> Dashed Turning Inset (sleek custom Polygon head!)
    x_s0, x_s1, y_sw = 0.412, 0.508, 0.405
    hw_x, hh_y = 0.024, 0.026
    tri_sw = np.array([[x_s1, y_sw], [x_s1 - hw_x, y_sw + hh_y], [x_s1 - hw_x, y_sw - hh_y]])
    ax.plot([x_s0, x_s1 - hw_x * 0.82], [y_sw, y_sw], color="#ffffff", lw=4.8, solid_capstyle="round",
            transform=ax.transAxes, zorder=13.7)
    ax.add_patch(Polygon(tri_sw, closed=True, facecolor="#ffffff", edgecolor="#ffffff", lw=2.2,
                         joinstyle="round", transform=ax.transAxes, zorder=13.8))
    ax.plot([x_s0, x_s1 - hw_x * 0.82], [y_sw, y_sw], color=C_GAP, lw=2.5, solid_capstyle="round",
            transform=ax.transAxes, zorder=13.9)
    ax.add_patch(Polygon(tri_sw, closed=True, facecolor=C_GAP, edgecolor=C_GAP, lw=0.5,
                         joinstyle="round", transform=ax.transAxes, zorder=14.0))
    ax.text(
        0.459, 0.460, "Release\nouter link", transform=ax.transAxes,
        fontsize=6.8, fontweight="bold", color=C_GAP, ha="center", va="bottom", linespacing=1.08,
        zorder=14.0,
        bbox=dict(boxstyle="round,pad=0.16", facecolor="#ffffff", edgecolor="#f87171", lw=0.80, alpha=0.96),
    )


# ---------------------------------------------------------------------------
# Assemble compact double-column figure (7.16 in wide)
# ---------------------------------------------------------------------------
def build_figure() -> None:
    fig = plt.figure(figsize=(7.16, 3.85), dpi=300, facecolor="#ffffff")

    gs_top = fig.add_gridspec(1, 2, left=0.005, right=0.995, top=0.992, bottom=0.528, wspace=0.0)
    gs_bot = fig.add_gridspec(
        1, 3, left=0.005, right=0.995, top=0.528, bottom=0.070, wspace=0.0,
        width_ratios=[0.92, 1.18, 2.02],
    )

    ax_a = fig.add_subplot(gs_top[0, 0])
    ax_b = fig.add_subplot(gs_top[0, 1])
    ax_c = fig.add_subplot(gs_bot[0, 0])
    ax_d = fig.add_subplot(gs_bot[0, 1])
    ax_e = fig.add_subplot(gs_bot[0, 2])

    render_panel_chain(ax_a)
    render_panel_row(ax_b)
    render_panel_solo(ax_c)
    render_panel_t(ax_d)
    render_panel_grid(ax_e)

    # Crisp unclipped outer master frame & row divider in figure coordinates
    from matplotlib.patches import Rectangle
    fig.add_artist(Rectangle(
        (0.005, 0.070), 0.990, 0.922,
        facecolor="none", edgecolor=C_BORDER, linewidth=1.55,
        transform=fig.transFigure, zorder=20.0,
    ))
    fig.add_artist(plt.Line2D(
        [0.005, 0.995], [0.528, 0.528],
        color=C_BORDER, linewidth=1.45, transform=fig.transFigure, zorder=20.0,
    ))

    # Dynamically centered bottom legend strip with guaranteed positive inter-item spacing
    ax_leg = fig.add_axes([0.005, 0.004, 0.990, 0.058])
    ax_leg.axis("off")
    ax_leg.set_xlim(0, 1)
    ax_leg.set_ylim(0, 1)

    leg_specs = [
        ("track_lead", "Lead / front wheel track"),
        ("track_tail", "Trailing / rear wheel track"),
        ("hinge", "Passive rear hinge"),
        ("fly_on", "Flywheels on (brass)"),
        ("fly_off", "Flywheels off (grey)"),
        ("gap", "Open port gap"),
    ]
    pt_leg = 6.75
    tmp_t = [ax_leg.text(0, 0, lbl, fontsize=pt_leg) for _, lbl in leg_specs]
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    leg_ext = ax_leg.get_window_extent(renderer=renderer)
    leg_bbox_w = leg_ext.width
    leg_bbox_h = leg_ext.height
    dpi_scale = fig.dpi / 72.0

    glyph_w = 0.026
    glyph_pad = 0.0055
    item_ws = []
    for (kind_i, _), t_obj in zip(leg_specs, tmp_t):
        tw = t_obj.get_window_extent(renderer=renderer).width / leg_bbox_w
        gw_i = 0.030 if kind_i == "gap" else glyph_w
        item_ws.append(gw_i + glyph_pad + tw)
        t_obj.remove()

    gap_leg = (0.980 - sum(item_ws)) / (len(leg_specs) - 1)
    assert gap_leg > 0.012, f"Legend items too wide: gap_leg={gap_leg:.4f}"
    cur_x = 0.5 * (1.0 - (sum(item_ws) + gap_leg * (len(leg_specs) - 1)))
    y = 0.50

    for (kind, text), iw in zip(leg_specs, item_ws):
        gw_cur = 0.030 if kind == "gap" else glyph_w
        if kind == "track_lead":
            ax_leg.plot([cur_x, cur_x + gw_cur], [y, y], color=C_TRACK_LEAD, lw=2.4, solid_capstyle="round")
        elif kind == "track_tail":
            ax_leg.plot([cur_x, cur_x + gw_cur], [y, y], color=C_TRACK_TAIL, lw=2.2, dashes=(2.5, 1.6))
        elif kind == "hinge":
            cx_h = cur_x + 0.5 * gw_cur
            ax_leg.scatter([cx_h], [y], s=42, facecolor=(0.80, 0.98, 0.95, 0.6), edgecolor=C_HINGE, lw=1.40, zorder=5)
            ax_leg.scatter([cx_h], [y], s=6.5, facecolor=C_HINGE, edgecolor="none", zorder=6)
        elif kind == "fly_on":
            ax_leg.add_patch(FancyBboxPatch(
                (cur_x + 0.003, y - 0.16), gw_cur - 0.006, 0.32,
                boxstyle="round,pad=0.0,rounding_size=0.004",
                facecolor=C_FW_ON_FILL, edgecolor=C_FW_ON_EDGE, lw=0.72,
            ))
        elif kind == "fly_off":
            ax_leg.add_patch(FancyBboxPatch(
                (cur_x + 0.003, y - 0.16), gw_cur - 0.006, 0.32,
                boxstyle="round,pad=0.0,rounding_size=0.004",
                facecolor=C_FW_OFF_FILL, edgecolor=C_FW_OFF_EDGE, lw=0.72,
            ))
        elif kind == "gap":
            xL = cur_x + 0.0012
            xR = cur_x + gw_cur - 0.0012
            ax_leg.plot([xL, xL], [y - 0.18, y + 0.18], color=C_GAP, lw=1.25, solid_capstyle="round")
            ax_leg.plot([xR, xR], [y - 0.18, y + 0.18], color=C_GAP, lw=1.25, solid_capstyle="round")
            hl_x = (2.6 * dpi_scale) / leg_bbox_w
            hw_y = (1.65 * dpi_scale) / leg_bbox_h
            dx_pad = (0.4 * dpi_scale) / leg_bbox_w
            ax_leg.plot([xL + dx_pad + 0.8 * hl_x, xR - dx_pad - 0.8 * hl_x], [y, y],
                        color=C_GAP, lw=1.15, solid_capstyle="butt")
            ax_leg.add_patch(Polygon(
                [[xL + dx_pad, y], [xL + dx_pad + hl_x, y + hw_y], [xL + dx_pad + hl_x, y - hw_y]],
                closed=True, facecolor=C_GAP, edgecolor=C_GAP, lw=0.3, joinstyle="round",
            ))
            ax_leg.add_patch(Polygon(
                [[xR - dx_pad, y], [xR - dx_pad - hl_x, y + hw_y], [xR - dx_pad - hl_x, y - hw_y]],
                closed=True, facecolor=C_GAP, edgecolor=C_GAP, lw=0.3, joinstyle="round",
            ))
        ax_leg.text(cur_x + gw_cur + glyph_pad, y, text, fontsize=pt_leg, color=C_TEXT, ha="left", va="center")
        cur_x += iw + gap_leg

    pdf_path = OUT_DIR / "fig1_locomotion_modes.pdf"
    png_path = OUT_DIR / "fig1_locomotion_modes.png"
    paper_pdf_path = PAPER_FIG_DIR / "fig1_overview.pdf"
    fig.savefig(pdf_path)
    if PAPER_FIG_DIR.is_dir():
        fig.savefig(paper_pdf_path)
    fig.savefig(png_path, dpi=350)
    plt.close(fig)
    print(f"Saved full-CAD MuJoCo Fig. 1 -> {pdf_path}, {paper_pdf_path} & {png_path}")


if __name__ == "__main__":
    build_figure()
