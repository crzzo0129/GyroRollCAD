"""Generate compact, publication-ready 3-panel Fig. 2 for SwarmCycle:
  (a) Assembled module
  (b) Exploded view (front)
  (c) Exploded view (rear)

Strict formatting rules:
  - Physical width matches IEEEtran two-column \textwidth = 7.16 in (1:1 scale, zero LaTeX rescaling).
  - Pure white (#FFFFFF) background in all three panels (no floor plane, no skybox gradient, no ground shadow).
  - Identical low-saturation studio material palette and camera-consistent studio lighting across all three panels
    so (a), (b), and (c) have 100% unified part colors and tonal brightness.
  - Panel titles "(a) ...", "(b) ...", "(c) ..." are centered, 9 pt Arial.
  - 4 concise, jargon-free 8 pt Arial functional labels per panel (12 total, zero repetition), tucked into the
    upper/lower concave pockets of the T-shaped silhouette for a compact layout with zero overlap.
"""

from __future__ import annotations

import json
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "magnetic_flat"))
sys.path.insert(0, str(ROOT / "src" / "mujoco"))

OUT_SIM = ROOT / "runs" / "paper_sims"
OUT_FIG = ROOT / "paper" / "swarmcycles" / "figures"
STUDIO_DIR = ROOT / "mujoco" / "studio_renders"
MESH_DIR = STUDIO_DIR / "meshes_fig2"
META_JSON = MESH_DIR / "buckets_meta.json"

# Unified low-saturation industrial palette (matching Fig. 4d)
PALETTE = {
    "SLATE_LIGHT": "0.60 0.67 0.73 1",   # outer deck/cabin roof
    "SLATE_MID":   "0.54 0.61 0.68 1",   # cabin walls / doors / drawer
    "SLATE_FRAME": "0.46 0.53 0.60 1",   # structural PETG forks / dock arms
    "SLATE_DEEP":  "0.40 0.47 0.54 1",   # inner structural mounts
    "BRASS_MUTED": "0.75 0.67 0.48 1",   # dual reaction flywheels & hinge bushing
    "COPPER_RING": "0.70 0.56 0.43 1",   # magnet isolation ring
    "SILVER_ALU":  "0.77 0.79 0.82 1",   # machined aluminum pulleys, shafts, pole faces
    "DARK_MOTOR":  "0.28 0.31 0.35 1",   # brushless motor housings & magnet pots
    "CHARCOAL":    "0.18 0.20 0.23 1",   # toroidal rubber tire & timing belts
    "BATT_SLATE":  "0.35 0.39 0.46 1",   # LiPo battery pack (muted slate-indigo)
    "PCB_SAGE":    "0.40 0.50 0.45 1",   # controller & driver PCBs (muted sage)
}


def classify_unified_bucket(group: str, name: str, com_y: float) -> tuple[str, str, list[float], float, float]:
    """Return (bucket_key, rgba_str, explode_vec_m, shininess, specular) with unified muted palette."""
    P = PALETTE
    # 1. Wheel & axle assembly -> drops straight down (-Z)
    if group == "wheel":
        if "橡胶胎" in name:
            return ("wheel_tire", P["CHARCOAL"], [0.0, 0.0, -0.088], 0.14, 0.10)
        return ("wheel_metal", P["SILVER_ALU"], [0.0, 0.0, -0.088], 0.45, 0.28)

    # 2. Wheel belt & DD9015 drive
    if group == "drive":
        if "同步带" in name:
            return ("wheel_belt", P["CHARCOAL"], [0.0, -0.035, -0.036], 0.14, 0.08)
        if "60T" in name:
            return ("wheel_pulley60", P["SILVER_ALU"], [0.0, -0.025, -0.088], 0.45, 0.28)
        if "SteadyWin" in name:
            return ("dd9015", P["DARK_MOTOR"], [0.0, 0.015, 0.015], 0.38, 0.22)
        return ("dd_drive_metal", P["BRASS_MUTED"], [0.0, -0.035, 0.015], 0.45, 0.28)

    # 3. Modular Fork & Frame (M1~M6)
    if group == "frame":
        if "M1_左" in name:
            return ("M1_left", P["SLATE_DEEP"], [0.0, -0.042, 0.0], 0.25, 0.14)
        if "M1_右" in name:
            return ("M1_right", P["SLATE_DEEP"], [0.0, 0.042, 0.0], 0.25, 0.14)
        if "M2_" in name:
            return ("M2_cradle", P["SLATE_FRAME"], [-0.052, 0.0, 0.0], 0.28, 0.16)
        if "M3_" in name:
            return ("M3_front", P["SLATE_FRAME"], [0.062, 0.0, 0.0], 0.28, 0.16)
        if "M4_左" in name:
            return ("M4_left", P["SLATE_FRAME"], [0.0, -0.086, 0.0], 0.26, 0.15)
        if "M4_右" in name:
            return ("M4_right", P["SLATE_FRAME"], [0.0, 0.086, 0.0], 0.26, 0.15)
        if "M5_" in name:
            return ("M5_dd_mount", P["SLATE_DEEP"], [0.0, 0.025, 0.015], 0.25, 0.14)
        if "M6_" in name:
            return ("M6_ring", P["SLATE_MID"], [0.0, 0.0, 0.080], 0.28, 0.16)
        if "左飞轮轴承座" in name:
            return ("fly_blk_l", P["SLATE_FRAME"], [0.0, -0.086, 0.015], 0.26, 0.15)
        if "右飞轮轴承座" in name:
            return ("fly_blk_r", P["SLATE_FRAME"], [0.0, 0.086, 0.015], 0.26, 0.15)
        if "M4×20" in name:
            return ("roof_bolts", P["SILVER_ALU"], [0.0, 0.0, 0.145], 0.45, 0.25)
        return ("frame_misc", P["SLATE_DEEP"], [0.0, -0.042, 0.015], 0.25, 0.14)

    # 4. Dual Flywheels -> explode outward along +-Y
    if group == "fly":
        side = "l" if com_y < 0 else "r"
        dy = -0.132 if side == "l" else 0.132
        if "惯性轮盘" in name or "轮毂" in name:
            return (f"fly_gold_{side}", P["BRASS_MUTED"], [0.0, dy, 0.0], 0.48, 0.30)
        return (f"fly_steel_{side}", P["SILVER_ALU"], [0.0, dy, 0.0], 0.45, 0.28)

    # 5. M6C12 & Flywheel Drive
    if group == "flyDrive":
        if "MAD M6C12" in name:
            return ("m6c12_motor", P["DARK_MOTOR"], [-0.108, 0.0, 0.0], 0.38, 0.22)
        if "编码器" in name or "磁铁" in name:
            return ("m6_encoder", P["PCB_SAGE"], [-0.142, 0.0, 0.0], 0.28, 0.15)
        if "左" in name and ("同步带" in name or "40T" in name):
            col = P["CHARCOAL"] if "同步带" in name else P["SILVER_ALU"]
            return (f"fly_drv_l_{'b' if '同步带' in name else 'p'}", col, [0.0, -0.106, 0.0], 0.32, 0.18)
        if "右" in name and ("同步带" in name or "40T" in name):
            col = P["CHARCOAL"] if "同步带" in name else P["SILVER_ALU"]
            return (f"fly_drv_r_{'b' if '同步带' in name else 'p'}", col, [0.0, 0.106, 0.0], 0.32, 0.18)
        return ("fly_shaft_mid", P["SILVER_ALU"], [0.035, 0.0, 0.0], 0.45, 0.28)

    # 6. Electronics -> battery slides forward (+X), PCBs stage cleanly in rear/side
    if group == "electronics":
        if "Tattu" in name:
            return ("elec_batt", P["BATT_SLATE"], [0.112, 0.0, 0.025], 0.22, 0.12)
        if "MOS" in name:
            return ("elec_mos", P["PCB_SAGE"], [0.0, 0.072, 0.020], 0.28, 0.15)
        if "ODrive" in name or "IMU" in name or "后舱" in name:
            return ("elec_rear", P["PCB_SAGE"], [-0.055, 0.0, 0.048], 0.28, 0.15)
        return ("elec_mid", P["PCB_SAGE"], [0.0, 0.0, 0.055], 0.28, 0.15)

    # 7. Covers (M7 slide-out battery holder & M2 encoder dust cap)
    if group == "cover":
        if "M7_" in name:
            return ("M7_drawer", P["SLATE_MID"], [0.112, 0.0, 0.025], 0.28, 0.16)
        return ("M2_enc_cap", P["SLATE_FRAME"], [-0.168, 0.0, 0.0], 0.28, 0.16)

    # 8. Flat-Top Cabin, Floor & Front Hatch Door
    if group == "body":
        return ("cabin_floor", P["SLATE_MID"], [0.0, 0.0, 0.132], 0.28, 0.16)
    if group == "roof":
        return ("cabin_roof", P["SLATE_LIGHT"], [0.0, 0.0, 0.186], 0.30, 0.18)
    if group == "door":
        return ("cabin_door", P["SLATE_MID"], [0.098, 0.0, 0.186], 0.30, 0.18)

    # 9. 4-Way Magnetic Docks -> explode outward along port normal
    if group == "dock":
        if name.startswith("左"):
            vec = [0.0, -0.106, 0.080]
            tag = "l"
        elif name.startswith("右"):
            vec = [0.0, 0.106, 0.080]
            tag = "r"
        elif name.startswith("前"):
            vec = [0.110, 0.0, 0.080]
            tag = "f"
        else:
            vec = [-0.090, 0.0, 0.088]
            tag = "b"
        if "磁极面" in name:
            return (f"dock_{tag}_pole", P["SILVER_ALU"], vec, 0.50, 0.30)
        if "隔磁环" in name:
            return (f"dock_{tag}_ins", P["COPPER_RING"], vec, 0.35, 0.20)
        if "电磁铁本体" in name:
            return (f"dock_{tag}_mag", P["DARK_MOTOR"], vec, 0.38, 0.22)
        return (f"dock_{tag}_arm", P["SLATE_FRAME"], vec, 0.28, 0.16)

    # 10. Rear Articulated Magnetic Head -> explodes cleanly back (-X) along hinge axis
    if group == "rearHead":
        vec = [-0.168, 0.0, 0.088]
        if "磁极面" in name:
            return ("rhead_pole", P["SILVER_ALU"], vec, 0.50, 0.30)
        if "隔磁环" in name:
            return ("rhead_ins", P["COPPER_RING"], vec, 0.35, 0.20)
        if "电磁铁本体" in name:
            return ("rhead_mag", P["DARK_MOTOR"], vec, 0.38, 0.22)
        if "衬套" in name:
            return ("rhead_bush", P["BRASS_MUTED"], [-0.128, 0.0, 0.088], 0.50, 0.30)
        return ("rhead_arm", P["SLATE_FRAME"], vec, 0.28, 0.16)

    return ("other", P["SLATE_FRAME"], [0.0, 0.0, 0.0], 0.25, 0.14)


def load_or_build_buckets(rebuild: bool = False) -> dict[str, dict]:
    if not rebuild and META_JSON.is_file():
        meta = json.loads(META_JSON.read_text(encoding="utf-8"))
        if all((MESH_DIR / f"{k}.stl").is_file() for k in meta):
            for k, info in meta.items():
                _, rgba, exp, shin, spec = classify_unified_bucket(info["group"], info["sample_name"], info["com_y"])
                info["rgba"] = rgba
                info["exp"] = exp
                info["shin"] = shin
                info["spec"] = spec
            return meta

    import build as base
    import build_magnetic_flat as mf
    import build_mujoco as bm

    base.configure_flywheel_transmission(20, 40, 273, 8)
    base.PARTS.clear()
    base.make_wheel()
    mf.make_drive_with_fallback(base, ROOT / "src")
    base.make_frame()
    base.make_flywheels(base.stock_flywheel_parts())
    base.make_electronics()
    mf.install_dock_anchors(base)
    mf.add_mosfet_driver_board(base)
    mf.build_flat_cabin(base)
    mf.build_docks(base)

    MESH_DIR.mkdir(parents=True, exist_ok=True)
    for old in MESH_DIR.glob("*.stl"):
        old.unlink()

    buckets: dict[str, dict] = {}
    shapes_map: dict[str, list] = {}
    for g, n, s, _ in base.PARTS:
        b = base.shape_bounds(s)
        cy = 0.5 * (b[1] + b[4])
        key, rgba, exp, shin, spec = classify_unified_bucket(g, n, cy)
        if key not in buckets:
            buckets[key] = {
                "group": g,
                "sample_name": n,
                "com_y": cy,
                "rgba": rgba,
                "exp": exp,
                "shin": shin,
                "spec": spec,
            }
            shapes_map[key] = []
        shapes_map[key].append(s)

    zero = np.zeros(3)
    for key, shapes in shapes_map.items():
        bm.tessellate_shapes_to_stl(shapes, zero, MESH_DIR / f"{key}.stl", deflection_mm=0.32)

    META_JSON.write_text(json.dumps(buckets, ensure_ascii=False, indent=2), encoding="utf-8")
    return buckets


def build_xml(
    buckets: dict[str, dict],
    exploded: bool,
    offw: int,
    offh: int,
    cam_pos: str,
    cam_xyaxes: str,
    rear_view: bool = False,
) -> str:
    mats, meshes, geoms = [], [], []
    for k, info in buckets.items():
        mats.append(
            f'    <material name="mat_{k}" rgba="{info["rgba"]}" '
            f'shininess="{info["shin"]:.2f}" specular="{info["spec"]:.2f}" reflectance="0.0"/>'
        )
        meshes.append(f'    <mesh name="m_{k}" file="{k}.stl"/>')
        pos = " ".join(f"{v:.4f}" for v in (info["exp"] if exploded else [0.0, 0.0, 0.0]))
        geoms.append(
            f'    <geom name="g_{k}" type="mesh" mesh="m_{k}" material="mat_{k}" '
            f'pos="{pos}" contype="0" conaffinity="0"/>'
        )

    # Rotate horizontal light directions by 180 deg for rear_view so key/fill studio lighting
    # hits the visible faces identically in front-iso and rear-iso views (100% color/brightness parity!)
    s = -1.0 if rear_view else 1.0
    return f"""<mujoco model="fig2_studio">
  <compiler angle="radian" meshdir="{MESH_DIR.name}"/>
  <visual>
    <headlight diffuse="0.48 0.48 0.49" ambient="0.33 0.34 0.35" specular="0.14 0.14 0.15"/>
    <global offwidth="{offw}" offheight="{offh}" fovy="32"/>
    <quality shadowsize="4096" offsamples="4"/>
    <rgba fog="1 1 1 1" haze="1 1 1 1"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="flat" rgb1="1 1 1" rgb2="1 1 1" width="64" height="64"/>
{chr(10).join(mats)}
{chr(10).join(meshes)}
  </asset>
  <worldbody>
    <light pos="{0.95*s:.2f} {-0.85*s:.2f} 1.85" dir="{-0.42*s:.2f} {0.36*s:.2f} -1.0" directional="true" castshadow="true" diffuse="0.60 0.60 0.59" specular="0.14 0.14 0.14"/>
    <light pos="{-1.05*s:.2f} {0.95*s:.2f} 1.35" dir="{0.48*s:.2f} {-0.44*s:.2f} -0.80" directional="true" castshadow="false" diffuse="0.32 0.33 0.35" specular="0.05 0.05 0.05"/>
    <light pos="0.0 {-0.95*s:.2f} -0.40" dir="0.0 {0.85*s:.2f} 0.50" directional="true" castshadow="false" diffuse="0.18 0.19 0.20" specular="0.0 0.0 0.0"/>
    <camera name="studio_cam" pos="{cam_pos}" xyaxes="{cam_xyaxes}"/>
{chr(10).join(geoms)}
  </worldbody>
</mujoco>"""


def render_view(
    buckets: dict[str, dict],
    exploded: bool,
    width: int,
    height: int,
    cam_pos: str,
    cam_xyaxes: str,
    rear_view: bool = False,
):
    """Render 2x supersampled view on mathematically pure #FFFFFF background + return segmentation-verified anchor finder."""
    W2, H2 = width * 2, height * 2
    xml_path = STUDIO_DIR / "_tmp_fig2.xml"
    xml_path.write_text(
        build_xml(buckets, exploded, W2, H2, cam_pos, cam_xyaxes, rear_view=rear_view),
        encoding="utf-8",
    )
    m = mujoco.MjModel.from_xml_path(str(xml_path))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)

    r = mujoco.Renderer(m, height=H2, width=W2)
    r.update_scene(d, camera="studio_cam")
    rgb2 = r.render().copy()

    r.enable_segmentation_rendering()
    r.update_scene(d, camera="studio_cam")
    seg2 = r.render().copy()
    r.close()
    xml_path.unlink(missing_ok=True)

    bg_mask2 = seg2[:, :, 0] < 0
    rgb2[bg_mask2] = [255, 255, 255]

    img = Image.fromarray(rgb2).resize((width, height), Image.Resampling.LANCZOS)
    arr = np.array(img, dtype=np.uint8)
    bg_small = Image.fromarray((bg_mask2.astype(np.uint8) * 255)).resize((width, height), Image.Resampling.BOX)
    pure_bg = np.array(bg_small) == 255
    arr[pure_bg] = [255, 255, 255]

    seg1 = seg2[1::2, 1::2, 0]
    geom_id_map = {
        k: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"g_{k}")
        for k in buckets
    }

    def anchor_on_part(
        bucket_keys: list[str] | str,
        u_quant: float = 0.5,
        v_quant: float = 0.5,
    ) -> tuple[float, float]:
        keys = [bucket_keys] if isinstance(bucket_keys, str) else bucket_keys
        gids = [geom_id_map[k] for k in keys if k in geom_id_map]
        mask = np.isin(seg1, gids)
        ys, xs = np.where(mask)
        if len(xs) == 0:
            raise RuntimeError(f"Bucket(s) {keys} have 0 visible pixels in view (exploded={exploded}, rear={rear_view})!")
        u_target = float(np.quantile(xs, u_quant))
        v_target = float(np.quantile(ys, v_quant))
        dist2 = (xs - u_target) ** 2 + (ys - v_target) ** 2
        idx = int(np.argmin(dist2))
        return (float(xs[idx]), float(ys[idx]))

    def band_bounds(y0: float, y1: float) -> tuple[int, int]:
        """Return foreground [xmin, xmax] inside vertical band [y0, y1] so labels tuck cleanly into pockets!"""
        ya = max(0, int(y0))
        yb = min(height, int(y1))
        sub = ~pure_bg[ya:yb, :]
        _, xs = np.where(sub)
        if len(xs) == 0:
            return (width // 2, width // 2)
        return (int(xs.min()), int(xs.max()))

    fg_y, fg_x = np.where(~pure_bg)
    fg_box = (int(fg_x.min()), int(fg_y.min()), int(fg_x.max()), int(fg_y.max()))
    return arr, anchor_on_part, band_bounds, fg_box


def main() -> None:
    OUT_SIM.mkdir(parents=True, exist_ok=True)
    OUT_FIG.mkdir(parents=True, exist_ok=True)
    parts = load_or_build_buckets(rebuild="--rebuild" in sys.argv)
    for part in parts.values():
        dx, dy, dz = part["exp"]
        part["exp"] = [1.05 * dx, 1.05 * dy, 0.62 * dz]

    width = 7.16 * 72
    panel = width / 3
    height = 112
    plt.rcParams.update({"font.family": "Arial", "pdf.fonttype": 42})
    fig = plt.figure(figsize=(width / 72, height / 72), dpi=350)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    ax.imshow([[[1., 1., 1.]]], extent=(0, width, height, 0), zorder=0)

    # Label positions in PDF points within each panel. Leaders start on the side
    # facing the model and terminate on a visible pixel of the specified part.
    views = [
        ("(a) Assembled module", "0.54 -0.48 0.365", "0.66 0.75 0.0 -0.20 0.18 0.96", [
            ("Flat load\ndeck", "cabin_roof", .21, .08, 45, 28),
            ("Front frustum\nport", "dock_f_arm", .77, .70, 123, 71),
            ("V-groove\nport", "dock_l_arm", .18, .83, 44, 64),
            ("Drive wheel", "wheel_tire", .79, .75, 120, 98)]),
        ("(b) Front exploded view", "0.80 -0.75 0.54", "0.69 0.72 0.0 -0.23 0.22 0.95", [
            ("Deck shell\n& hatch", "cabin_roof", .18, .3, 43, 26),
            ("Battery\npack", ["M7_drawer", "elec_batt"], .82, .44, 132, 72),
            ("Roll flywheels\n(2:1 belt)", "fly_gold_l", .22, .76, 44, 99),
            ("Wheel motor\n& 3:1 belt", "wheel_belt", .71, .72, 117, 98)]),
        ("(c) Rear exploded view", "-0.80 0.75 0.54", "-0.69 -0.72 0.0 0.23 -0.22 0.95", [
            ("Electromagnet", ["dock_r_pole", "dock_r_ins"], .20, .38, 33, 33),
            ("Rear swivel\nhead (±30°)", ["rhead_arm", "rhead_bush"], .80, .24, 128, 28),
            ("Control\nPCBs", "elec_mos", .22, .55, 37, 66),
            ("Flywheel\nmotor", "m6c12_motor", .70, .62, 132, 92)])]

    for i, (title, pos, axes, labels) in enumerate(views):
        image, anchor, _, (x0, y0, x1, y1) = render_view(
            parts, i > 0, 760, 620, pos, axes, rear_view=(i == 2))
        left = i * panel
        center = left + panel / 2
        scale = 94 / (y1 - y0)
        ox = center - (x0 + x1) / 2 * scale
        oy = 62 - (y0 + y1) / 2 * scale
        crop = image[y0:y1+1, x0:x1+1]
        ax.imshow(crop, extent=(ox+x0*scale, ox+(x1+1)*scale,
                                oy+(y1+1)*scale, oy+y0*scale), zorder=0)
        ax.text(center, 5.5, title, size=9, ha="center", va="center")
        for name, keys, uq, vq, label_x, ty in labels:
            u, v = anchor(keys, uq, vq)
            tx = left + label_x
            px, py = ox + u * scale, oy + v * scale
            inward = 1 if tx < center else -1
            if name.startswith("Rear swivel"):
                ax.plot([tx + 8, px], [ty + 9, py], color="#475569", lw=.52, zorder=2)
            else:
                ax.plot([tx + 2 * inward, tx + 5 * inward, px], [ty, ty, py],
                        color="#475569", lw=.52, zorder=2)
            ax.plot(px, py, "o", ms=2.2, mfc="#28394a", mec="white", mew=.42, zorder=3)
            ax.text(tx, ty, name, size=8, ha="right" if inward == 1 else "left",
                    va="center", linespacing=1)
    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)
    fig.savefig(OUT_FIG / "fig2_hardware.pdf", dpi=420)
    fig.savefig(OUT_SIM / "fig2_hardware.png", dpi=350)
    plt.close(fig)


if __name__ == "__main__":
    main()
