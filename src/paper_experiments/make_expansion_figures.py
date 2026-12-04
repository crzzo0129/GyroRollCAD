"""Generate single-column 1xN and Nx1 expansion figures (2D topology & 3D MuJoCo views).

Produces two twin-styled 3.50-in (IEEEtran single-column, 1:1 scale) figures:
  1. runs/paper_sims/expansion/expansion_2d.{pdf,png}
     - (a) Lateral row (1xN): rigid side-by-side expansion, flywheels off, drive wheels on.
     - (b) Articulated chain (Nx1): longitudinal passive-hinge chain laid horizontally,
       flywheels on, leading wheel pulling.
  2. runs/paper_sims/expansion/expansion_mujoco.{pdf,png}
     - Matching Full-CAD MuJoCo studio views of (a) 1xN lateral row and (b) Nx1 articulated
       chain, showing modules 1, 2, 3 ... N-1, N with exact port-aligned 3D continuation cues.
"""

from __future__ import annotations

import copy
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch
from matplotlib.transforms import Affine2D
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.paper_experiments.make_fig1_overview import (  # noqa: E402
    FLYWHEEL_OFF,
    FLYWHEEL_ON,
    STUDIO_MATS_BASE,
)

SWARM_DIR = ROOT / "mujoco" / "swarms"
MESH_DIR = ROOT / "mujoco" / "meshes"
OUT_DIR = ROOT / "runs" / "paper_sims" / "expansion"

FIG_W_IN = 3.50  # Exact IEEEtran \columnwidth (252.0 pt)
PT_TITLE = 9.0
PT_LABEL = 8.0

# Exact Fig. 1 2D topology palette
NODE_FILL = "#f8fafc"
NODE_EDGE = "#334155"
LINK_COL = "#1e293b"
WHEEL_ON_COL = "#2563eb"
MOTOR_OFF_COL = "#aebac8"
FLYWHEEL_ON_COL = "#c28e2e"
BORDER_COL = "#cbd5e1"
TITLE_COL = "#0f172a"

plt.rcParams.update({
    "font.family": "Arial",
    "mathtext.fontset": "custom",
    "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold",
    "mathtext.sf": "Arial",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.size": PT_LABEL,
    "axes.titlesize": PT_TITLE,
})


def draw_module_icon_scaled(
    ax,
    cx: float,
    cy: float,
    mw: float,
    mh: float,
    wheel_state: str,
    fly_on: bool,
    angle_deg: float = 0.0,
) -> None:
    """Draw Fig. 1's exact 2D module unit with scale-invariant proportions at any size."""
    s = mw / 4.20  # Exact proportional scale relative to Fig. 1's 4.20 mm icon
    tr = Affine2D().rotate_deg_around(cx, cy, angle_deg) + ax.transData

    box = FancyBboxPatch(
        (cx - mw / 2.0, cy - mh / 2.0), mw, mh,
        boxstyle=f"round,pad=0.0,rounding_size={0.58 * s:.3f}",
        facecolor=NODE_FILL, edgecolor=NODE_EDGE, linewidth=1.02,
        transform=tr, zorder=3,
    )
    ax.add_patch(box)

    # Central drive wheel (capsule along module heading)
    wc = WHEEL_ON_COL if wheel_state == "on" else MOTOR_OFF_COL
    ww = min(0.66 * s, mw * 0.165)
    wh = mh * 0.65
    wheel_patch = FancyBboxPatch(
        (cx - ww / 2.0, cy - wh / 2.0), ww, wh,
        boxstyle=f"round,pad=0.0,rounding_size={ww * 0.48:.3f}",
        facecolor=wc, edgecolor="none", transform=tr, zorder=4,
    )
    ax.add_patch(wheel_patch)

    # Symmetric roll flywheels (capsules perpendicular to module heading)
    fc = FLYWHEEL_ON_COL if fly_on else MOTOR_OFF_COL
    x_in = ww / 2.0 + max(0.18 * s, mw * 0.048)
    x_out = mw * 0.44
    fw = x_out - x_in
    fh = min(0.50 * s, mh * 0.22, fw * 0.48)
    for sgn in (-1.0, 1.0):
        x0 = (cx + x_in) if sgn > 0 else (cx - x_out)
        fly_patch = FancyBboxPatch(
            (x0, cy - fh / 2.0), fw, fh,
            boxstyle=f"round,pad=0.0,rounding_size={fh * 0.45:.3f}",
            facecolor=fc, edgecolor="none", transform=tr, zorder=4,
        )
        ax.add_patch(fly_patch)


def draw_hinge_pin(ax, px: float, py: float, r_mm: float = 0.80, lw: float = 1.02) -> None:
    ax.add_patch(
        Circle((px, py), radius=r_mm, facecolor="white", edgecolor=LINK_COL, linewidth=lw, zorder=5)
    )


def make_topology_figure() -> None:
    """Render 2D topology view (expansion_2d.pdf / .png) reusing Fig. 1's module units."""
    w_mm = FIG_W_IN * 25.4  # 88.90 mm
    h_mm = 55.60
    fig_h_in = h_mm / 25.4

    fig = plt.figure(figsize=(FIG_W_IN, fig_h_in), dpi=300)
    fig.patch.set_facecolor("white")
    ax = fig.add_axes((0.0, 0.0, 1.0, 1.0))
    ax.set_xlim(0.0, w_mm)
    ax.set_ylim(0.0, h_mm)
    ax.set_aspect("equal")
    ax.axis("off")

    card_x0 = 0.75
    card_w = w_mm - 2.0 * card_x0  # 87.40 mm
    card_h = 18.50

    # Vertical positions (bottom-up in mm)
    legend_y = 2.55
    card_b_y0 = 6.20
    title_b_y = card_b_y0 + card_h + 2.30
    card_a_y0 = 31.35
    title_a_y = card_a_y0 + card_h + 2.30

    # 5 module horizontal centers: [1, 2, 3, ..., N-1, N]
    # Crisp link necks on both sides of every hinge pin + compact Fig. 1 lateral pitch
    mw, mh = 9.55, 10.00
    dx_adj = 13.10  # 3.10 mm longitudinal gap around r=0.78 mm hinge pin -> 0.77 mm link shoulder each side
    dx_gap = 23.20
    span = 3.0 * dx_adj + dx_gap  # 62.50 mm center-to-center (72.50 mm outer width inside 87.40 mm card)
    x1 = 0.5 * (w_mm - span)
    xs = [
        x1,
        x1 + dx_adj,
        x1 + 2.0 * dx_adj,
        x1 + 2.0 * dx_adj + dx_gap,
        x1 + 3.0 * dx_adj + dx_gap,
    ]
    labels = ["1", "2", "3", r"$N{-}1$", r"$N$"]
    x_mid = 0.5 * (xs[2] + xs[3])

    rows = [
        (r"(a) Lateral row (1×$N$)", card_a_y0, title_a_y, False),
        (r"(b) Articulated chain ($N$×1)", card_b_y0, title_b_y, True),
    ]

    for title, cy0, ty, is_chain in rows:
        ax.text(w_mm / 2.0, ty, title, ha="center", va="center", fontsize=PT_TITLE, color=TITLE_COL)
        card = FancyBboxPatch(
            (card_x0, cy0), card_w, card_h,
            boxstyle="round,pad=0.0,rounding_size=1.10",
            facecolor="#ffffff", edgecolor=BORDER_COL, linewidth=0.75, zorder=0.5,
        )
        ax.add_patch(card)

        ym = cy0 + 10.75  # Module center Y
        ylbl = cy0 + 2.55  # Index label Y

        if not is_chain:
            stub = 2.75
            ax.plot([xs[0], xs[2] + mw / 2.0 + stub], [ym, ym], color=LINK_COL, lw=2.15, zorder=2)
            ax.plot([xs[3] - mw / 2.0 - stub, xs[4]], [ym, ym], color=LINK_COL, lw=2.15, zorder=2)
            for dx_dot in (-1.65, 0.0, 1.65):
                ax.add_patch(Circle((x_mid + dx_dot, ym), radius=0.40, facecolor=LINK_COL, edgecolor="none", zorder=4))

            for x, lbl in zip(xs, labels):
                draw_module_icon_scaled(ax, x, ym, mw, mh, wheel_state="on", fly_on=False, angle_deg=0.0)
                ax.text(x, ylbl, lbl, ha="center", va="center", fontsize=PT_LABEL, color="#1e293b")
        else:
            # Rotated 90 deg: longitudinal axis lies horizontally, heading points left (module 1 pulls)
            half_len = mh / 2.0  # 5.00 mm along X
            pin_off = 0.5 * (dx_adj - mh)  # 1.55 mm outside module face (identical at every joint!)
            stub_after_pin = 1.45

            ax.plot([xs[0], xs[2] + half_len + pin_off + stub_after_pin], [ym, ym], color=LINK_COL, lw=1.75, zorder=2)
            ax.plot([xs[3] - half_len - pin_off - stub_after_pin, xs[4]], [ym, ym], color=LINK_COL, lw=1.75, zorder=2)

            hinge_xs = [
                0.5 * (xs[0] + xs[1]),
                0.5 * (xs[1] + xs[2]),
                xs[2] + half_len + pin_off,
                xs[3] - half_len - pin_off,
                0.5 * (xs[3] + xs[4]),
            ]
            for hx in hinge_xs:
                draw_hinge_pin(ax, hx, ym, r_mm=0.78, lw=1.02)

            for dx_dot in (-1.55, 0.0, 1.55):
                ax.add_patch(Circle((x_mid + dx_dot, ym), radius=0.40, facecolor=LINK_COL, edgecolor="none", zorder=4))

            for i, (x, lbl) in enumerate(zip(xs, labels)):
                w_state = "on" if i == 0 else "off"
                draw_module_icon_scaled(ax, x, ym, mw, mh, wheel_state=w_state, fly_on=True, angle_deg=90.0)
                ax.text(x, ylbl, lbl, ha="center", va="center", fontsize=PT_LABEL, color="#1e293b")

    # Dynamically measure and center the 4-item legend with guaranteed symmetric margins
    leg_specs = [
        ("pill", WHEEL_ON_COL, "Drive wheel on"),
        ("pill", FLYWHEEL_ON_COL, "Flywheels on"),
        ("pill", MOTOR_OFF_COL, "Motor off"),
        ("hinge", LINK_COL, "Hinge"),
    ]
    tmp_texts = [ax.text(0.0, 0.0, text, fontsize=PT_LABEL) for _, _, text in leg_specs]
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    px_to_mm = w_mm / fig.bbox.width

    icon_w_mm = 2.45
    icon_txt_gap = 0.85
    item_widths = []
    for t_obj in tmp_texts:
        tw_mm = t_obj.get_window_extent(renderer=renderer).width * px_to_mm
        item_widths.append(icon_w_mm + icon_txt_gap + tw_mm)
        t_obj.remove()

    inter_gap = 4.60
    total_leg_w = sum(item_widths) + inter_gap * (len(leg_specs) - 1)
    cur_lx = 0.5 * (w_mm - total_leg_w)

    for (kind, col, text), iw in zip(leg_specs, item_widths):
        if kind == "pill":
            pill = FancyBboxPatch(
                (cur_lx, legend_y - 0.50), icon_w_mm, 1.00,
                boxstyle="round,pad=0.0,rounding_size=0.48",
                facecolor=col, edgecolor="none", zorder=4,
            )
            ax.add_patch(pill)
        else:
            ax.plot([cur_lx, cur_lx + icon_w_mm], [legend_y, legend_y], color=LINK_COL, lw=1.55, zorder=3)
            draw_hinge_pin(ax, cur_lx + 0.5 * icon_w_mm, legend_y, r_mm=0.70, lw=0.98)
        ax.text(
            cur_lx + icon_w_mm + icon_txt_gap, legend_y, text,
            ha="left", va="center", fontsize=PT_LABEL, color="#1e293b",
        )
        cur_lx += iw + inter_gap

    for ext in ("pdf", "png"):
        fig.savefig(OUT_DIR / f"expansion_2d.{ext}", dpi=450, facecolor="white")
    plt.close(fig)


def _rename_prefix(elem: ET.Element, idx: int) -> None:
    """Recursively replace 'r0_' prefix with f'r{idx}_' in cloned XML subtree."""
    for node in elem.iter():
        for k, v in list(node.attrib.items()):
            if "r0_" in v:
                node.attrib[k] = v.replace("r0_", f"r{idx}_")


def build_five_module_studio_model(flywheels_on: bool, offw: int = 1800, offh: int = 840) -> mujoco.MjModel:
    """Build a 5-module Full-CAD studio MuJoCo model with Fig. 1 lighting and floor."""
    tree = ET.parse(SWARM_DIR / "single.xml")
    root = tree.getroot()

    comp = root.find("compiler")
    comp.attrib["meshdir"] = str(MESH_DIR.resolve())

    vis = root.find("visual")
    glob = vis.find("global")
    glob.attrib["offwidth"] = str(offw)
    glob.attrib["offheight"] = str(offh)
    glob.attrib["fovy"] = "24"

    qual = vis.find("quality")
    if qual is None:
        qual = ET.SubElement(vis, "quality")
    qual.attrib["shadowsize"] = "4096"
    qual.attrib["offsamples"] = "4"

    hl = vis.find("headlight")
    hl.attrib.update({
        "diffuse": "0.27 0.27 0.28",
        "ambient": "0.28 0.29 0.30",
        "specular": "0.09 0.09 0.10",
    })

    asset = root.find("asset")
    for tex in asset.findall("texture"):
        if tex.attrib.get("name") == "groundplane":
            tex.attrib.update({
                "rgb1": "0.88 0.91 0.95",
                "rgb2": "0.78 0.83 0.89",
                "markrgb": "0.66 0.72 0.79",
            })

    worldbody = root.find("worldbody")
    lights = worldbody.findall("light")
    if lights:
        lights[0].attrib.update({
            "pos": "1.5 -1.4 3.2",
            "dir": "-0.38 0.35 -1.0",
            "directional": "true",
            "castshadow": "true",
            "diffuse": "0.50 0.50 0.49",
            "specular": "0.16 0.16 0.16",
        })
    ET.SubElement(worldbody, "light", {
        "pos": "-1.4 1.3 2.3",
        "dir": "0.45 -0.40 -0.80",
        "directional": "true",
        "castshadow": "false",
        "diffuse": "0.23 0.24 0.26",
        "specular": "0.04 0.04 0.04",
    })

    r0_body = worldbody.find("body[@name='r0_chassis']")
    for idx in range(1, 5):
        cloned = copy.deepcopy(r0_body)
        _rename_prefix(cloned, idx)
        worldbody.append(cloned)

    for tag in ("equality", "actuator", "sensor"):
        sec = root.find(tag)
        if sec is not None:
            root.remove(sec)

    tmp_xml = SWARM_DIR / "_tmp_expansion_5mod.xml"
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


def _yaw_quat(yaw_rad: float) -> list[float]:
    return [math.cos(0.5 * yaw_rad), 0.0, 0.0, math.sin(0.5 * yaw_rad)]


def render_expansion_scene(mode: str) -> tuple[np.ndarray, np.ndarray, dict]:
    """Render wide panoramic studio view of 5-module 1xN lateral row or Nx1 articulated chain."""
    raw_w, raw_h = 1760, 860
    crop_w, crop_h = 1520, 625

    fly_on = (mode == "chain")
    model = build_five_module_studio_model(flywheels_on=fly_on, offw=1800, offh=880)
    data = mujoco.MjData(model)
    mujoco.mj_resetData(model, data)

    U = 0.320  # Exact module port-to-port pitch (m)

    if mode == "lateral":
        # Modules 0,1,2 rigidly docked side-by-side along +Y; 0.33 m break; modules 3,4 docked along +Y
        gap_edge = 0.330
        ys = [0.0, U, 2.0 * U, 2.0 * U + (U + gap_edge), 3.0 * U + (U + gap_edge)]
        for i, y_pos in enumerate(ys):
            base = 13 * i
            data.qpos[base : base + 3] = [0.0, y_pos, 0.0]
            data.qpos[base + 3 : base + 7] = _yaw_quat(0.0)
        az, el, dist, z_look = 154.0, -26.5, 2.78, 0.185
    else:
        # Modules 0,1,2 docked front-to-rear with clear passive yaw articulation (+13, +1, -11 deg);
        # clean 0.33 m longitudinal break; modules 3,4 docked (+9, -9 deg)
        yaws_deg = [13.0, 1.0, -11.0]
        yaws = [math.radians(d) for d in yaws_deg]
        xy = [(0.0, 0.0)]
        for i in range(2):
            x_i, y_i = xy[i]
            ci, si = math.cos(yaws[i]), math.sin(yaws[i])
            pin_x = x_i - 0.128 * ci
            pin_y = y_i - 0.128 * si
            cn, sn = math.cos(yaws[i + 1]), math.sin(yaws[i + 1])
            xy.append((pin_x - 0.192 * cn, pin_y - 0.192 * sn))

        x2, y2 = xy[2]
        c2, s2 = math.cos(yaws[2]), math.sin(yaws[2])
        rear_dock_2 = np.array([x2 - 0.160 * c2, y2 - 0.160 * s2])

        gap_edge = 0.330
        yaw3 = math.radians(9.5)
        yaw4 = math.radians(-9.5)
        front_dock_3 = np.array([rear_dock_2[0] - gap_edge, 0.015])
        c3, s3 = math.cos(yaw3), math.sin(yaw3)
        x3, y3 = float(front_dock_3[0] - 0.160 * c3), float(front_dock_3[1] - 0.160 * s3)
        pin3_x, pin3_y = x3 - 0.128 * c3, y3 - 0.128 * s3
        c4, s4 = math.cos(yaw4), math.sin(yaw4)
        x4, y4 = pin3_x - 0.192 * c4, pin3_y - 0.192 * s4

        all_xy = [*xy, (x3, y3), (x4, y4)]
        all_yaws = [*yaws, yaw3, yaw4]
        hinges = [
            all_yaws[1] - all_yaws[0],
            all_yaws[2] - all_yaws[1],
            0.0,
            all_yaws[4] - all_yaws[3],
            0.0,
        ]
        for i in range(5):
            base = 13 * i
            data.qpos[base : base + 3] = [all_xy[i][0], all_xy[i][1], 0.0]
            data.qpos[base + 3 : base + 7] = _yaw_quat(all_yaws[i])
            data.qpos[base + 12] = hinges[i]

        az, el, dist, z_look = -114.0, -28.0, 2.84, 0.185

    mujoco.mj_forward(model, data)

    bids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"r{i}_chassis") for i in range(5)]
    pts_xy = np.array([data.xpos[b][:2] for b in bids])
    mid_xy = 0.5 * (pts_xy.min(axis=0) + pts_xy.max(axis=0))

    # Wide shadow-map extent eliminates any shadow-frustum boundary stipple on floor corners
    model.stat.center[:] = [float(mid_xy[0]), float(mid_xy[1]), 0.18]
    model.stat.extent = 3.80

    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = [float(mid_xy[0]), float(mid_xy[1]), z_look]
    cam.distance = dist
    cam.azimuth = az
    cam.elevation = el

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
    # Balanced top margin above Module N roof and bottom margin below Module 1 badge
    cy = int(round(0.5 * (v0 + v1))) + 24
    x_start = int(np.clip(cx - crop_w // 2, 0, raw_w - crop_w))
    y_start = int(np.clip(cy - crop_h // 2, 0, raw_h - crop_h))
    cropped = full_rgb[y_start : y_start + crop_h, x_start : x_start + crop_w].copy()

    fg_crop = fg[y_start : y_start + crop_h, x_start : x_start + crop_w]
    fg_alpha = np.clip((fg_lum[y_start : y_start + crop_h, x_start : x_start + crop_w] - 6.0) / 18.0, 0.0, 1.0)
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

    if mode == "lateral":
        s_left = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "r2_dock_right")
        s_right = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "r3_dock_left")
    else:
        s_left = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "r2_dock_rear")
        s_right = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "r3_dock_front")

    p_port_l = proj(data.site_xpos[s_left])[0]
    p_port_r = proj(data.site_xpos[s_right])[0]

    # Exact tire-bottom pixel per module from foreground mask so badges never touch any tire!
    mod_badges = []
    for i in range(5):
        ux, vy_ground = proj([data.xpos[bids[i]][0], data.xpos[bids[i]][1], 0.0])[0]
        u_lo = max(0, int(round(ux)) - 42)
        u_hi = min(crop_w, int(round(ux)) + 43)
        sub_ys = np.where(fg_crop[:, u_lo:u_hi])[0]
        v_bot = float(sub_ys.max()) if len(sub_ys) else float(vy_ground)
        mod_badges.append((float(ux), min(crop_h - 34.0, v_bot + 34.0)))

    meta = {
        "crop_w": crop_w,
        "crop_h": crop_h,
        "port_l": p_port_l,
        "port_r": p_port_r,
        "mod_badges": mod_badges,
        "w_fill": (u1 - u0) / crop_w,
        "t_margin": (v0 - y_start) / crop_h,
        "b_margin": (y_start + crop_h - v1) / crop_h,
    }
    return cropped, fg_rgba, meta


def make_simulator_figure() -> None:
    """Render 3D MuJoCo simulator view (expansion_mujoco.pdf / .png) matching Fig. 1 & 2D layout."""
    w_mm = FIG_W_IN * 25.4  # 88.90 mm
    panel_x0 = 0.75
    panel_w = w_mm - 2.0 * panel_x0  # 87.40 mm
    panel_h = panel_w * (625.0 / 1520.0)  # ~35.94 mm exact 1:1 aspect ratio

    top_title_h = 5.15
    mid_gap_h = 5.65
    bot_pad = 0.85
    h_mm = bot_pad + panel_h + mid_gap_h + panel_h + top_title_h
    fig_h_in = h_mm / 25.4

    fig = plt.figure(figsize=(FIG_W_IN, fig_h_in), dpi=300)
    fig.patch.set_facecolor("white")

    specs = [
        ("lateral", r"(a) Lateral row (1×$N$)", bot_pad + panel_h + mid_gap_h),
        ("chain",   r"(b) Articulated chain ($N$×1)", bot_pad),
    ]
    labels = ["1", "2", "3", r"$N{-}1$", r"$N$"]

    for mode, title, y0_mm in specs:
        rgb, fg_rgba, meta = render_expansion_scene(mode)
        cw, ch = meta["crop_w"], meta["crop_h"]
        print(
            f"  MuJoCo {mode:7s}: fill={meta['w_fill']*100:4.1f}%, "
            f"T={meta['t_margin']*100:4.1f}%, B={meta['b_margin']*100:4.1f}%"
        )

        ax = fig.add_axes([panel_x0 / w_mm, y0_mm / h_mm, panel_w / w_mm, panel_h / h_mm])
        ax.imshow(rgb, interpolation="bilinear", extent=(0, cw, ch, 0), zorder=1.0)

        pl, pr = meta["port_l"], meta["port_r"]
        u_vec = pr - pl
        L = float(np.linalg.norm(u_vec))
        u_dir = u_vec / max(L, 1e-6)
        pm = 0.5 * (pl + pr)

        # Port-to-port continuation stubs + 3 centered dots
        s_end1 = pl + 0.25 * L * u_dir
        s_beg2 = pr - 0.25 * L * u_dir
        for seg_a, seg_b in ((pl, s_end1), (s_beg2, pr)):
            ax.plot([seg_a[0], seg_b[0]], [seg_a[1], seg_b[1]], color="white", lw=2.6, solid_capstyle="round", zorder=2.2)
            ax.plot([seg_a[0], seg_b[0]], [seg_a[1], seg_b[1]], color=LINK_COL, lw=1.30, solid_capstyle="round", zorder=2.3)

        ax.imshow(fg_rgba, interpolation="bilinear", extent=(0, cw, ch, 0), zorder=3.0)

        for frac in (-0.125, 0.0, 0.125):
            pt = pm + frac * L * u_dir
            ax.scatter([pt[0]], [pt[1]], s=18.0, color="white", linewidths=0, zorder=4.1)
            ax.scatter([pt[0]], [pt[1]], s=8.5, color=LINK_COL, linewidths=0, zorder=4.2)

        for (ux, vy_badge), lbl in zip(meta["mod_badges"], labels):
            ax.text(
                ux, vy_badge, lbl,
                ha="center", va="center", fontsize=PT_LABEL, color="#0f172a",
                bbox=dict(
                    boxstyle="round,pad=0.16,rounding_size=0.22",
                    facecolor=(1.0, 1.0, 1.0, 0.90),
                    edgecolor=BORDER_COL,
                    linewidth=0.50,
                ),
                zorder=5.0,
            )

        ax.set_xlim(0, cw)
        ax.set_ylim(ch, 0)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor(BORDER_COL)
            sp.set_linewidth(0.75)
        ax.set_title(title, loc="center", pad=4.2, fontsize=PT_TITLE, fontweight="normal", color=TITLE_COL)

    for ext in ("pdf", "png"):
        fig.savefig(OUT_DIR / f"expansion_mujoco.{ext}", dpi=450, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    make_topology_figure()
    make_simulator_figure()
    print(f"Saved expansion_2d and expansion_mujoco to {OUT_DIR}")
