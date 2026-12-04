"""Generate publication-quality Fig. 1 (Full-CAD 3D Teaser) and Fig. 2 (Hardware + Exploded View).

Outputs:
  - paper/swarmcycles/figures/fig1_overview.pdf
  - paper/swarmcycles/figures/fig2_hardware.pdf
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import mujoco
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
SWARM_DIR = ROOT / "mujoco" / "swarms"
STUDIO_DIR = ROOT / "mujoco" / "studio_renders"
FIG_DIR = ROOT / "paper" / "swarmcycles" / "figures"


def crop_whitespace(img: np.ndarray, pad: int = 18, bg_thresh: int = 248) -> np.ndarray:
    gray = img.mean(axis=2)
    mask = gray < bg_thresh
    if not mask.any():
        return img
    ys, xs = np.where(mask)
    y0 = max(0, int(ys.min()) - pad)
    y1 = min(img.shape[0], int(ys.max()) + pad)
    x0 = max(0, int(xs.min()) - pad)
    x1 = min(img.shape[1], int(xs.max()) + pad)
    return img[y0:y1, x0:x1]


def render_cad_pose(
    xml_name: str,
    distance: float,
    azimuth: float,
    elevation: float,
    lookat: tuple[float, float, float],
    setup_fn=None,
    width: int = 900,
    height: int = 680,
) -> np.ndarray:
    model = mujoco.MjModel.from_xml_path(str(SWARM_DIR / xml_name))
    # Bright clean studio floor & sky for paper figures
    for i in range(model.ngeom):
        if mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) == "floor":
            model.geom_rgba[i] = [0.96, 0.97, 0.98, 1.0]
            model.geom_matid[i] = -1
    model.vis.rgba.fog = [1.0, 1.0, 1.0, 1.0]
    model.vis.rgba.haze = [1.0, 1.0, 1.0, 1.0]
    data = mujoco.MjData(model)
    mujoco.mj_resetData(model, data)
    if setup_fn is not None:
        setup_fn(model, data)
    mujoco.mj_forward(model, data)

    renderer = mujoco.Renderer(model, height=height, width=width)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance = distance
    cam.azimuth = azimuth
    cam.elevation = elevation
    cam.lookat[:] = lookat

    opt = mujoco.MjvOption()
    renderer.update_scene(data, camera=cam, scene_option=opt)
    rgb = renderer.render()
    renderer.close()
    return rgb


def pose_snake_serpentine(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    # Step briefly with hinge angle bend so snake_3x1 shows a crisp curved posture
    # Or set gentle curved pose by letting rear joints deflect via turning
    dt = model.opt.timestep
    for _ in range(30):
        mujoco.mj_step(model, data)
    # Apply slight differential/hinge turn for visual clarity
    h0 = model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "r0_rear_head_joint")]
    h1 = model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "r1_rear_head_joint")]
    # Use small forward run with mild turn torque on front wheel to naturally curve the chain
    for step in range(250):
        data.ctrl[:] = [0.18, 0.0, 0.14, 0.0, 0.10, 0.0]
        if step < 120:
            data.xfrc_applied[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "r0_chassis"), 5] = 0.9
            data.xfrc_applied[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "r2_chassis"), 5] = -0.9
        else:
            data.xfrc_applied[:] = 0.0
        mujoco.mj_step(model, data)


def pose_t_shape_turn(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    # Drive a brief differential turn so rear passive tail visibly articulates
    for _ in range(420):
        data.ctrl[:] = [0.32, 0.0, 0.16, 0.0, 0.02, 0.0, 0.10, 0.0]
        mujoco.mj_step(model, data)


def pose_2x2_break1_turn(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    # Unlatch rear lateral magnet (mag_weld_3) and turn 30 deg so the open gap is clearly visible
    eq_rear = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, "mag_weld_3")
    data.eq_active[eq_rear] = 0
    for _ in range(650):
        data.ctrl[:] = [0.30, 0.0, 0.05, 0.0, 0.06, 0.0, 0.02, 0.0]
        mujoco.mj_step(model, data)


def build_fig1_overview() -> None:
    print("Rendering 5 Full-CAD MuJoCo configurations for Fig. 1...")
    img_single = render_cad_pose("single.xml", distance=0.88, azimuth=132, elevation=-22, lookat=(0.0, 0.0, 0.20))
    img_1x2 = render_cad_pose("side_1x2.xml", distance=1.08, azimuth=130, elevation=-25, lookat=(0.0, 0.0, 0.20))
    img_snake = render_cad_pose("snake_3x1.xml", distance=1.42, azimuth=125, elevation=-30, lookat=(0.12, 0.02, 0.18), setup_fn=pose_snake_serpentine)
    img_t = render_cad_pose("t_shape_3p1.xml", distance=1.55, azimuth=135, elevation=-30, lookat=(0.04, 0.08, 0.18), setup_fn=pose_t_shape_turn)
    img_2x2 = render_cad_pose("grid_2x2.xml", distance=1.48, azimuth=145, elevation=-32, lookat=(0.08, 0.14, 0.18), setup_fn=pose_2x2_break1_turn)

    panels = [
        (img_single, "(a) Solo (N=1)", "1U (320 mm) Narrow Gap\nActive RW · v_crit ≈ 0.92 m/s", "#1e40af"),
        (img_1x2, "(b) 1×2 Pair (N=2)", "0 W Flywheels · 25× Roll\nFull-Speed Diff. Steering", "#047857"),
        (img_snake, "(c) 3×1 Snake (N=3)", "1U Narrow Corridor\n0 W Flywheels · Serpentine", "#b45309"),
        (img_t, "(d) Symmetric-T (N=4)", "0 W · 0% Slip · No Switch\n2/8-Motor Dead-Tail Tow", "#6d28d9"),
        (img_2x2, "(e) 2×2 Cycle↔Tree (N=4)", "2U Compact · Break-1 Turn\n24× Less Torque · Relatch", "#be123c"),
    ]

    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 7.5,
    })
    fig, axes = plt.subplots(1, 5, figsize=(7.16, 2.02), dpi=300)
    fig.patch.set_facecolor("white")

    for ax, (img, title, subtitle, color) in zip(axes, panels):
        # Center crop slightly to focus on robots
        h, w = img.shape[:2]
        cropped = img[int(h * 0.08):int(h * 0.92), int(w * 0.06):int(w * 0.94)]
        ax.imshow(cropped)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_edgecolor("#d1d5db")
            spine.set_linewidth(0.9)
        ax.set_title(title, fontsize=7.0, fontweight="bold", color=color, pad=3.5)
        ax.set_xlabel(subtitle, fontsize=6.2, color="#1f2937", labelpad=3.0)

    plt.tight_layout(pad=0.35, w_pad=0.65)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = FIG_DIR / "fig1_overview.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"[FIG] Saved {out}")


def build_fig2_hardware() -> None:
    print("Composing Fig. 2 (Hardware Assembled + Exploded View)...")
    asm = np.array(Image.open(STUDIO_DIR / "studio_assembled_front.png").convert("RGB"))
    exp = np.array(Image.open(STUDIO_DIR / "studio_exploded_front.png").convert("RGB"))

    asm_c = crop_whitespace(asm, pad=28, bg_thresh=244)
    exp_c = crop_whitespace(exp, pad=28, bg_thresh=244)

    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 8.2,
    })
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 2.75), dpi=300, gridspec_kw={"width_ratios": [1.0, 1.32]})
    fig.patch.set_facecolor("white")

    ax1.imshow(asm_c)
    ax1.set_xticks([])
    ax1.set_yticks([])
    for s in ax1.spines.values():
        s.set_edgecolor("#e5e7eb")
        s.set_linewidth(0.8)
    ax1.set_title("(a) Assembled R1B (5.50 kg, 168 Parts)", fontsize=7.8, fontweight="bold", pad=4)

    # Clean engineering callouts on assembled view (normalized axes coords)
    arrow_kw = dict(arrowstyle="->", color="#1e3a8a", lw=0.9, shrinkA=2, shrinkB=2)
    ax1.annotate("Flat Load Deck\n(Z = 400 mm)", xy=(0.50, 0.88), xytext=(0.04, 0.90),
                 xycoords="axes fraction", fontsize=6.6, color="#111827", arrowprops=arrow_kw)
    ax1.annotate("Rigid Mag. Ports\n(+X, ±Y, 150 N)", xy=(0.74, 0.65), xytext=(0.64, 0.86),
                 xycoords="axes fraction", fontsize=6.6, color="#111827", arrowprops=arrow_kw)
    ax1.annotate("Co-Driven Dual\nRoll Flywheels", xy=(0.31, 0.42), xytext=(0.02, 0.26),
                 xycoords="axes fraction", fontsize=6.6, color="#111827", arrowprops=arrow_kw)
    ax1.annotate("Toroidal Tire\n(175×50 mm)", xy=(0.56, 0.20), xytext=(0.67, 0.10),
                 xycoords="axes fraction", fontsize=6.6, color="#111827", arrowprops=arrow_kw)

    ax2.imshow(exp_c)
    ax2.set_xticks([])
    ax2.set_yticks([])
    for s in ax2.spines.values():
        s.set_edgecolor("#e5e7eb")
        s.set_linewidth(0.8)
    ax2.set_title("(b) Exploded View: 2-Motor Drive & Asymmetric Waist", fontsize=7.8, fontweight="bold", pad=4)

    ax2.annotate("Upper Cargo Cabin\n& Flat Deck Plate", xy=(0.50, 0.88), xytext=(0.03, 0.88),
                 xycoords="axes fraction", fontsize=6.8, color="#111827", arrowprops=arrow_kw)
    ax2.annotate("Passive Rear Hinge\n(±30° Vertical Pin)", xy=(0.31, 0.72), xytext=(0.02, 0.67),
                 xycoords="axes fraction", fontsize=6.8, color="#b91c1c",
                 arrowprops=dict(arrowstyle="->", color="#b91c1c", lw=1.0, shrinkA=2, shrinkB=2))
    ax2.annotate("6S Battery &\nCompute Bay", xy=(0.66, 0.42), xytext=(0.74, 0.56),
                 xycoords="axes fraction", fontsize=6.8, color="#111827", arrowprops=arrow_kw)
    ax2.annotate("3:1 Belt Drive\n(DD9015-1)", xy=(0.41, 0.28), xytext=(0.03, 0.16),
                 xycoords="axes fraction", fontsize=6.8, color="#111827", arrowprops=arrow_kw)
    ax2.annotate("2:1 Dual Flywheel\nBelt (M6C12)", xy=(0.24, 0.34), xytext=(0.02, 0.43),
                 xycoords="axes fraction", fontsize=6.8, color="#111827", arrowprops=arrow_kw)
    ax2.annotate("Hermaphroditic\nShear-Pin Ports", xy=(0.75, 0.63), xytext=(0.73, 0.82),
                 xycoords="axes fraction", fontsize=6.8, color="#111827", arrowprops=arrow_kw)

    plt.tight_layout(pad=0.45, w_pad=0.6)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = FIG_DIR / "fig2_hardware.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"[FIG] Saved {out}")


if __name__ == "__main__":
    build_fig1_overview()
    build_fig2_hardware()
