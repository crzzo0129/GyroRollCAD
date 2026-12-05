"""Generate compact, publication-ready 4-panel Fig. 2 for SwarmCycle:
  (a) Assembled module
  (b) Front exploded view
  (c) Rear exploded view
  (d) Top kinematic view (3D CAD top-down cutaway render + exact kinematic overlays)

Strict formatting rules:
  - Physical width matches IEEEtran two-column \textwidth = 7.16 in (515.52 pt, 1:1 scale).
  - Physical height strictly 113.5 pt (within 112-115 pt budget so manuscript stays 6 pages).
  - Pure white (#FFFFFF) background across all 4 panels; unified industrial PALETTE colors.
  - Panel titles "(a) ...", "(b) ...", "(c) ...", "(d) ..." centered, 9 pt Arial; labels 7.5-8 pt Arial.
"""

from __future__ import annotations

import json
import math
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

# Unified low-saturation industrial palette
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

# Clean 3D top-view bucket subset: keeps chassis ring, central drive wheel, dual flywheel discs,
# and all 4 magnetic waist ports (hiding upper cabin shell, PCBs, motors, and outer bearing blocks)
TOP_VIEW_BUCKETS = {
    "wheel_tire", "wheel_metal",
    "M1_left", "M1_right", "M6_ring",
    "fly_gold_l", "fly_gold_r",
    "dock_l_arm", "dock_l_mag", "dock_l_ins", "dock_l_pole",
    "dock_r_arm", "dock_r_mag", "dock_r_ins", "dock_r_pole",
    "dock_f_arm", "dock_f_mag", "dock_f_ins", "dock_f_pole",
    "dock_b_arm",
    "rhead_arm", "rhead_bush", "rhead_mag", "rhead_ins", "rhead_pole",
}
RHEAD_SWING_BUCKETS = {"rhead_arm", "rhead_mag", "rhead_ins", "rhead_pole"}
TRAILING_GHOST_BUCKETS = {
    "wheel_tire", "wheel_metal",
    "dock_f_arm", "dock_f_mag", "dock_f_ins", "dock_f_pole",
}


def classify_unified_bucket(group: str, name: str, com_y: float) -> tuple[str, str, list[float], float, float]:
    """Return (bucket_key, rgba_str, explode_vec_m, shininess, specular) with unified muted palette."""
    P = PALETTE
    if group == "wheel":
        if "橡胶胎" in name:
            return ("wheel_tire", P["CHARCOAL"], [0.0, 0.0, -0.088], 0.14, 0.10)
        return ("wheel_metal", P["SILVER_ALU"], [0.0, 0.0, -0.088], 0.45, 0.28)

    if group == "drive":
        if "同步带" in name:
            return ("wheel_belt", P["CHARCOAL"], [0.0, -0.035, -0.036], 0.14, 0.08)
        if "60T" in name:
            return ("wheel_pulley60", P["SILVER_ALU"], [0.0, -0.025, -0.088], 0.45, 0.28)
        if "SteadyWin" in name:
            return ("dd9015", P["DARK_MOTOR"], [0.0, 0.015, 0.015], 0.38, 0.22)
        return ("dd_drive_metal", P["BRASS_MUTED"], [0.0, -0.035, 0.015], 0.45, 0.28)

    if group == "frame":
        if "M1_左" in name:
            return ("M1_left", P["SLATE_DEEP"], [0.0, -0.042, 0.0], 0.25, 0.14)
        if "M1_右" in name:
            return ("M1_right", P["SLATE_DEEP"], [0.0, -0.042, 0.0] if False else [0.0, 0.042, 0.0], 0.25, 0.14)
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

    if group == "fly":
        side = "l" if com_y < 0 else "r"
        dy = -0.132 if side == "l" else 0.132
        if "惯性轮盘" in name or "轮毂" in name:
            return (f"fly_gold_{side}", P["BRASS_MUTED"], [0.0, dy, 0.0], 0.48, 0.30)
        return (f"fly_steel_{side}", P["SILVER_ALU"], [0.0, dy, 0.0], 0.45, 0.28)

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

    if group == "electronics":
        if "Tattu" in name:
            return ("elec_batt", P["BATT_SLATE"], [0.112, 0.0, 0.025], 0.22, 0.12)
        if "MOS" in name:
            return ("elec_mos", P["PCB_SAGE"], [0.0, 0.072, 0.020], 0.28, 0.15)
        if "ODrive" in name or "IMU" in name or "后舱" in name:
            return ("elec_rear", P["PCB_SAGE"], [-0.055, 0.0, 0.048], 0.28, 0.15)
        return ("elec_mid", P["PCB_SAGE"], [0.0, 0.0, 0.055], 0.28, 0.15)

    if group == "cover":
        if "M7_" in name:
            return ("M7_drawer", P["SLATE_MID"], [0.112, 0.0, 0.025], 0.28, 0.16)
        return ("M2_enc_cap", P["SLATE_FRAME"], [-0.168, 0.0, 0.0], 0.28, 0.16)

    if group == "body":
        return ("cabin_floor", P["SLATE_MID"], [0.0, 0.0, 0.132], 0.28, 0.16)
    if group == "roof":
        return ("cabin_roof", P["SLATE_LIGHT"], [0.0, 0.0, 0.186], 0.30, 0.18)
    if group == "door":
        return ("cabin_door", P["SLATE_MID"], [0.098, 0.0, 0.186], 0.30, 0.18)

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
    """Render 2x supersampled view on mathematically pure #FFFFFF background + segmentation anchor finder."""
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
            raise RuntimeError(f"Bucket(s) {keys} have 0 visible pixels in view!")
        u_target = float(np.quantile(xs, u_quant))
        v_target = float(np.quantile(ys, v_quant))
        dist2 = (xs - u_target) ** 2 + (ys - v_target) ** 2
        idx = int(np.argmin(dist2))
        return (float(xs[idx]), float(ys[idx]))

    fg_y, fg_x = np.where(~pure_bg)
    fg_box = (int(fg_x.min()), int(fg_y.min()), int(fg_x.max()), int(fg_y.max()))
    return arr, anchor_on_part, fg_box


# ---------------------------------------------------------------------------
# Panel (d): 3D CAD Top-Down Cutaway View (Option B) + Exact Vector Kinematics
# ---------------------------------------------------------------------------
def _render_top_pass(
    buckets: dict[str, dict],
    active_keys: set[str],
    W2: int,
    H2: int,
    cam_pos: str,
    fovy: float,
    body_offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
    hinge_yaw_deg: float = 0.0,
):
    """Render one 2x supersampled orthographic-telephoto top-down CAD pass + foreground mask + 3D projector."""
    mats, meshes, static_geoms, swing_geoms = [], [], [], []
    used = sorted(k for k in active_keys if k in buckets)
    for k in used:
        info = buckets[k]
        mats.append(
            f'    <material name="mat_{k}" rgba="{info["rgba"]}" '
            f'shininess="{info["shin"]:.2f}" specular="{info["spec"]:.2f}" reflectance="0.0"/>'
        )
        meshes.append(f'    <mesh name="m_{k}" file="{k}.stl"/>')
        if k in RHEAD_SWING_BUCKETS:
            # Shift mesh by +0.128 m in X so its local origin sits at the (-0.128, 0) hinge pin!
            swing_geoms.append(
                f'        <geom name="g_{k}" type="mesh" mesh="m_{k}" material="mat_{k}" '
                f'pos="0.1280 0.0000 0.0000" contype="0" conaffinity="0"/>'
            )
        else:
            static_geoms.append(
                f'      <geom name="g_{k}" type="mesh" mesh="m_{k}" material="mat_{k}" '
                f'pos="0 0 0" contype="0" conaffinity="0"/>'
            )

    bx, by, bz = body_offset
    hr = math.radians(hinge_yaw_deg)
    hq = f"{math.cos(0.5 * hr):.6f} 0 0 {math.sin(0.5 * hr):.6f}"

    xml = f"""<mujoco model="fig2_top_3d">
  <compiler angle="radian" meshdir="{MESH_DIR.name}"/>
  <statistic center="-0.10 0.00 0.20" extent="0.90"/>
  <visual>
    <headlight diffuse="0.14 0.14 0.15" ambient="0.25 0.26 0.27" specular="0.10 0.10 0.11"/>
    <map znear="0.05" zfar="30.0"/>
    <global offwidth="{W2}" offheight="{H2}" fovy="{fovy:.2f}"/>
    <quality shadowsize="4096" offsamples="4"/>
    <rgba fog="1 1 1 1" haze="1 1 1 1"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="flat" rgb1="1 1 1" rgb2="1 1 1" width="64" height="64"/>
{chr(10).join(mats)}
{chr(10).join(meshes)}
  </asset>
  <worldbody>
    <light pos="1.40 -1.20 1.80" dir="-0.62 0.52 -0.78" directional="true" castshadow="true" diffuse="0.52 0.52 0.51" specular="0.16 0.16 0.16"/>
    <light pos="-1.30 1.10 1.60" dir="0.58 -0.48 -0.82" directional="true" castshadow="false" diffuse="0.26 0.27 0.29" specular="0.05 0.05 0.05"/>
    <camera name="top_cam" pos="{cam_pos}" xyaxes="1 0 0 0 1 0" fovy="{fovy:.3f}"/>
    <body name="mod_root" pos="{bx:.4f} {by:.4f} {bz:.4f}">
{chr(10).join(static_geoms)}
      <body name="rear_swivel" pos="-0.1280 0.0000 0.0000" quat="{hq}">
{chr(10).join(swing_geoms)}
      </body>
    </body>
  </worldbody>
</mujoco>"""

    xml_path = STUDIO_DIR / "_tmp_fig2_top.xml"
    xml_path.write_text(xml, encoding="utf-8")
    try:
        m = mujoco.MjModel.from_xml_path(str(xml_path))
    finally:
        xml_path.unlink(missing_ok=True)

    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)

    r = mujoco.Renderer(m, height=H2, width=W2)
    r.update_scene(d, camera="top_cam")
    rgb2 = r.render().copy()

    c0, c1 = r.scene.camera[0], r.scene.camera[1]
    cpos = 0.5 * (np.array(c0.pos, dtype=float) + np.array(c1.pos, dtype=float))
    cfwd = 0.5 * (np.array(c0.forward, dtype=float) + np.array(c1.forward, dtype=float))
    cfwd /= np.linalg.norm(cfwd)
    cup = 0.5 * (np.array(c0.up, dtype=float) + np.array(c1.up, dtype=float))
    cright = np.cross(cfwd, cup)
    cright /= np.linalg.norm(cright)
    cup = np.cross(cright, cfwd)
    fy = (H2 / 2.0) * float(c0.frustum_near / c0.frustum_top)
    fx = fy

    r.enable_segmentation_rendering()
    r.update_scene(d, camera="top_cam")
    seg2 = r.render().copy()
    r.close()

    fg2 = seg2[:, :, 0] >= 0
    rgb2[~fg2] = [255, 255, 255]

    W1, H1 = W2 // 2, H2 // 2
    rgb1 = np.array(Image.fromarray(rgb2).resize((W1, H1), Image.Resampling.LANCZOS), dtype=np.float32)
    alpha1 = np.array(
        Image.fromarray((fg2.astype(np.uint8) * 255)).resize((W1, H1), Image.Resampling.BOX),
        dtype=np.float32,
    ) / 255.0

    def proj1(pts3: np.ndarray) -> np.ndarray:
        pts3 = np.atleast_2d(np.asarray(pts3, dtype=float))
        rel = pts3 - cpos
        zc = rel @ cfwd
        u = (W2 / 2.0 + fx * (rel @ cright) / zc) * 0.5
        v = (H2 / 2.0 - fy * (rel @ cup) / zc) * 0.5
        return np.column_stack([u, v])

    return rgb1, alpha1, proj1


def draw_top_kinematic_panel_3d(
    ax: plt.Axes,
    buckets: dict[str, dict],
    left_x: float,
    right_x: float,
    height: float,
    title_y: float,
) -> None:
    """Render 3D CAD top cutaway view + translucent 3D +-30 deg hinge & trailing ghosts + zero-crossing typography."""
    ax.plot([left_x + 1.0, left_x + 1.0], [14.0, height - 3.5], color="#e2e8f0", lw=0.75, zorder=1)
    ax.text(
        0.5 * (left_x + right_x), title_y,
        "(d) Top kinematic cutaway",
        size=9.0, ha="center", va="center", color="#0f172a",
    )

    W1, H1 = 1120, 720
    W2, H2 = W1 * 2, H1 * 2
    # Near-orthographic telephoto 2.25 deg fovy at z=10.5 m (~830 DPI effective resolution in PDF!)
    cam_pos = "-0.115 0.000 10.500"
    fovy = 2.25

    # Pass 1: Main 3D module (deck shell cut away -> wheel, flywheels, chassis ring, and all 4 ports visible!)
    rgb_main, a_main, proj1 = _render_top_pass(buckets, TOP_VIEW_BUCKETS, W2, H2, cam_pos, fovy)
    # Pass 2 & 3: Real 3D CAD rear swivel head swung to +30 deg and -30 deg
    rgb_p30, a_p30, _ = _render_top_pass(buckets, RHEAD_SWING_BUCKETS, W2, H2, cam_pos, fovy, hinge_yaw_deg=+30.0)
    rgb_m30, a_m30, _ = _render_top_pass(buckets, RHEAD_SWING_BUCKETS, W2, H2, cam_pos, fovy, hinge_yaw_deg=-30.0)
    # Pass 4: Real 3D CAD mated trailing wheel + front frustum at x = -0.320 m = -(La + Lb)
    rgb_tr, a_tr, _ = _render_top_pass(
        buckets, TRAILING_GHOST_BUCKETS, W2, H2, cam_pos, fovy, body_offset=(-0.320, 0.0, 0.0)
    )

    # Composite with TRUE RGBA transparency so Panel (d) NEVER paints white over Panels (a)-(c)!
    comp_rgb = np.full((H1, W1, 3), 255.0, dtype=np.float32)
    comp_a = np.zeros((H1, W1), dtype=np.float32)
    for g_rgb, g_a, opacity in ((rgb_tr, a_tr, 0.25), (rgb_p30, a_p30, 0.54), (rgb_m30, a_m30, 0.54), (rgb_main, a_main, 1.0)):
        src_a = g_a * opacity
        out_a = src_a + comp_a * (1.0 - src_a)
        mask_nz = out_a > 1e-6
        for c_i in range(3):
            comp_rgb[:, :, c_i] = np.where(
                mask_nz,
                (g_rgb[:, :, c_i] * src_a + comp_rgb[:, :, c_i] * comp_a * (1.0 - src_a)) / np.maximum(out_a, 1e-6),
                255.0,
            )
        comp_a = out_a

    comp_rgba = np.zeros((H1, W1, 4), dtype=np.uint8)
    comp_rgba[:, :, :3] = np.clip(np.round(comp_rgb), 0, 255).astype(np.uint8)
    comp_rgba[:, :, 3] = np.clip(np.round(comp_a * 255.0), 0, 255).astype(np.uint8)

    # Map rendered RGBA image into Panel (d) so lateral span U=320 mm maps to 46.8 pt with generous label margins
    p_top_px = proj1([0.0, +0.160, 0.295])[0]
    p_bot_px = proj1([0.0, -0.160, 0.295])[0]
    p_orig_px = proj1([0.0, 0.0, 0.295])[0]

    u_span_px = float(abs(p_bot_px[1] - p_top_px[1]))
    scale_pt = 46.8 / u_span_px

    cx_target = 439.0
    cy_target = 56.8
    ox = cx_target - p_orig_px[0] * scale_pt
    oy = cy_target - p_orig_px[1] * scale_pt

    # Zero out any alpha outside Panel (d)'s x-interval [left_x + 2, right_x] and crop to active foreground
    u_min_keep = max(0, int(math.ceil((left_x + 2.0 - ox) / scale_pt)))
    if u_min_keep > 0:
        comp_rgba[:, :u_min_keep, 3] = 0
    nz_y, nz_x = np.where(comp_rgba[:, :, 3] > 0)
    cx0, cy0, cx1, cy1 = int(nz_x.min()), int(nz_y.min()), int(nz_x.max()), int(nz_y.max())

    ax.imshow(
        comp_rgba[cy0 : cy1 + 1, cx0 : cx1 + 1],
        extent=(ox + cx0 * scale_pt, ox + (cx1 + 1) * scale_pt, oy + (cy1 + 1) * scale_pt, oy + cy0 * scale_pt),
        interpolation="antialiased",
        zorder=0.6,
    )

    def pt3(x_m: float, y_m: float, z_m: float = 0.295) -> tuple[float, float]:
        u, v = proj1([x_m, y_m, z_m])[0]
        return (ox + float(u) * scale_pt, oy + float(v) * scale_pt)

    cx, cy = pt3(0.0, 0.0)
    piv_x, piv_y = pt3(-0.128, 0.0)
    gx, gy = pt3(-0.320, 0.0, 0.0875)
    x_f_face, _ = pt3(+0.160, 0.0)
    _, y_vtop = pt3(0.0, +0.160)
    _, y_vbot = pt3(0.0, -0.160)

    def elbow_callout(
        text: str,
        tx: float,
        ty: float,
        px: float,
        py: float,
        ha: str,
        col_txt: str = "#0f172a",
        col_ln: str = "#475569",
        halo: bool = False,
        fsize: float = 7.4,
    ) -> None:
        inward = 1.0 if ha == "right" else -1.0
        xs_l = [tx + 1.4 * inward, tx + 3.8 * inward, px]
        ys_l = [ty, ty, py]
        if halo:
            ax.plot(xs_l, ys_l, color="white", lw=1.6, alpha=0.92, zorder=4.8)
        ax.plot(xs_l, ys_l, color=col_ln, lw=0.52, zorder=5.0)
        ax.plot(px, py, "o", ms=2.0, mfc="#28394a", mec="white", mew=0.40, zorder=5.2)
        ax.text(tx, ty, text, size=fsize, color=col_txt, ha=ha, va="center", linespacing=1.04, zorder=6.0)

    # --- Vector kinematic overlays locked to exact 3D CAD coordinates ---
    # 1. Coaxial y-axle line capped cleanly at top by "$y$-axle" (frees bottom span completely!)
    ax.plot([cx, cx], [25.2, y_vbot + 2.6], color="white", lw=1.6, alpha=0.65, zorder=2.8)
    ax.plot([cx, cx], [25.2, y_vbot + 2.6], color="#1e293b", lw=0.75, ls="-.", zorder=3.0)
    ax.text(cx, 20.6, "$y$-axle", size=7.3, color="#334155", ha="center", va="center", zorder=6.0)

    # 2. Trailing module ghost wheel axle dashed line capped cleanly at top
    ax.plot([gx, gx], [cy - 13.0, cy + 13.0], color="#94a3b8", lw=0.72, ls=(0, (2.2, 1.5)), zorder=2.5)
    ax.text(gx, 36.8, "Trailing\naxle", size=7.2, color="#64748b", ha="center", va="center", linespacing=1.02, zorder=6.0)

    # 3. Fixed "+x" forward wheel rolling arrow right on the 3D rubber tire
    ax.annotate(
        "", xy=(cx + 10.4, cy), xytext=(cx - 8.6, cy),
        arrowprops=dict(arrowstyle="-|>,head_length=0.33,head_width=0.18", color="white", lw=2.3, shrinkA=0, shrinkB=0),
        zorder=3.8,
    )
    ax.annotate(
        "", xy=(cx + 10.4, cy), xytext=(cx - 8.6, cy),
        arrowprops=dict(arrowstyle="-|>,head_length=0.33,head_width=0.18", color="#2563eb", lw=1.30, shrinkA=0, shrinkB=0),
        zorder=4.0,
    )

    # 4. +-30 deg passive yaw sweep arc around the 3D rear hinge pin (-128 mm, 0)
    r_sw = 7.0
    ths = np.linspace(math.radians(143.0), math.radians(217.0), 40)
    arc_x = piv_x + r_sw * np.cos(ths)
    arc_y = piv_y + r_sw * np.sin(ths)
    ax.plot(arc_x, arc_y, color="white", lw=1.7, alpha=0.85, zorder=4.2)
    ax.plot(arc_x, arc_y, color="#b45309", lw=0.95, zorder=4.4)
    for idx_e, sgn_a in ((0, -1), (-1, +1)):
        ax.plot(arc_x[idx_e], arc_y[idx_e], marker=(3, 0, -37 if sgn_a < 0 else 217), ms=3.0, color="#b45309", zorder=4.5)

    # 5. Vertical lateral pitch U = 2 d_f = 320 mm on far right (zero line crossings!)
    x_udim = 483.2
    x_vport_r, _ = pt3(+0.022, +0.160)
    ax.plot([x_vport_r, x_udim + 1.6], [y_vtop, y_vtop], color="#64748b", lw=0.48, ls=":", zorder=2.2)
    ax.plot([x_vport_r, x_udim + 1.6], [y_vbot, y_vbot], color="#64748b", lw=0.48, ls=":", zorder=2.2)
    ax.annotate(
        "", xy=(x_udim, y_vtop), xytext=(x_udim, y_vbot),
        arrowprops=dict(arrowstyle="<->,head_length=0.25,head_width=0.14", color="#334155", lw=0.70, shrinkA=0, shrinkB=0),
        zorder=5.0,
    )
    ax.text(
        x_udim + 2.5, cy, "$U = 2d_f$\n320 mm",
        size=7.4, color="#0f172a", ha="left", va="center", linespacing=1.06, zorder=6.0,
    )

    # 6. Horizontal longitudinal baseline at bottom: Lb = 192 | La = 128 | df = 160 (mm)
    y_xdim = 98.4
    stations = [
        (gx,       cy + 13.0, "#94a3b8"),
        (piv_x,    piv_y + 3.2, "#64748b"),
        (cx,       y_vbot + 2.6, "#64748b"),
        (x_f_face, cy + 4.2, "#64748b"),
    ]
    for xs_i, y_from, col_w in stations:
        ax.plot([xs_i, xs_i], [y_from, y_xdim + 2.0], color=col_w, lw=0.48, ls=":", zorder=2.0)

    spans_x = [
        (gx,    piv_x,    "$L_b$", "192", "#475569"),
        (piv_x, cx,       "$L_a$", "128", "#0f172a"),
        (cx,    x_f_face, "$d_f$", "160", "#0f172a"),
    ]
    for xa, xb, sym_s, num_s, col_s in spans_x:
        xm = 0.5 * (xa + xb)
        ax.annotate(
            "", xy=(xb, y_xdim), xytext=(xa, y_xdim),
            arrowprops=dict(arrowstyle="<->,head_length=0.21,head_width=0.13", color=col_s, lw=0.68, shrinkA=0, shrinkB=0),
            zorder=5.0,
        )
        ax.text(xm, y_xdim - 5.1, sym_s, size=7.4, color=col_s, ha="center", va="center", zorder=6.0)
        ax.text(xm, y_xdim + 5.7, num_s, size=7.4, color=col_s, ha="center", va="center", zorder=6.0)
    ax.text(x_f_face + 2.2, y_xdim + 5.7, "(mm)", size=7.2, color="#475569", ha="left", va="center", zorder=6.0)

    # 7. Symmetrical, elbow-aligned functional callouts matching Panels (a)-(c) house style
    # Top-left: Passive yaw hinge (+-30 deg)
    elbow_callout("Passive yaw\nhinge (±30°)", tx=414.0, ty=20.6, px=piv_x, py=piv_y, ha="right")

    # Top-right: Rigid V-groove (0-DoF)
    p_vtop_anchor = pt3(+0.012, +0.156)
    elbow_callout("Rigid V-groove\n(0-DoF)", tx=456.2, ty=20.6, px=p_vtop_anchor[0], py=p_vtop_anchor[1], ha="left")

    # Upper-right bay (strictly inside [M6_ring..x_udim] x [y_vtop..frustum], zero line crossings!): Front frustum
    p_ff = pt3(+0.164, +0.014)
    ax.plot([466.5, p_ff[0]], [49.8, p_ff[1]], color="#475569", lw=0.52, zorder=5.0)
    ax.plot(p_ff[0], p_ff[1], "o", ms=2.0, mfc="#28394a", mec="white", mew=0.40, zorder=5.2)
    ax.text(466.5, 42.6, "Front\nfrustum", size=7.4, color="#0f172a", ha="center", va="center", linespacing=1.02, zorder=6.0)

    # Lower-left bay (strictly inside [gx..piv_x] without touching either dotted line): Fixed +x wheel
    elbow_callout(
        "Fixed $+x$\nwheel",
        tx=419.0, ty=76.5, px=cx - 5.8, py=cy + 2.4,
        ha="right", col_txt="#0f172a", col_ln="#475569", halo=True, fsize=7.0,
    )


def main() -> None:
    OUT_SIM.mkdir(parents=True, exist_ok=True)
    OUT_FIG.mkdir(parents=True, exist_ok=True)
    parts = load_or_build_buckets(rebuild="--rebuild" in sys.argv)
    for part in parts.values():
        dx, dy, dz = part["exp"]
        part["exp"] = [1.05 * dx, 1.05 * dy, 0.62 * dz]

    width = 7.16 * 72        # Exact 515.52 pt (\textwidth)
    height = 113.5           # Strictly inside 112-115 pt budget!
    title_y = 6.4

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
    fig = plt.figure(figsize=(width / 72, height / 72), dpi=350)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    ax.imshow([[[1.0, 1.0, 1.0]]], extent=(0, width, height, 0), zorder=0)

    col_bounds = [
        (0.0,   118.0),
        (118.0, 243.0),
        (243.0, 367.0),
    ]

    views = [
        ("(a) Assembled module", "0.54 -0.48 0.365", "0.66 0.75 0.0 -0.20 0.18 0.96", [
            ("Flat load\ndeck",     "cabin_roof",               0.21, 0.08, -26.5, 25.0),
            ("V-groove\nport",      "dock_l_arm",               0.18, 0.83, -32.0, 70.5),
            ("Drive\nwheel",        "wheel_tire",               0.26, 0.76, -19.5, 98.5),
            ("Front\nfrustum",      "dock_f_arm",               0.77, 0.70, +24.5, 77.5),
        ]),
        ("(b) Front exploded view", "0.80 -0.75 0.54", "0.69 0.72 0.0 -0.23 0.22 0.95", [
            ("Deck shell\n& hatch",        "cabin_roof",               0.18, 0.30, -30.0, 26.0),
            ("Roll flywheels\n(2:1 belt)", "fly_gold_l",               0.22, 0.78, -30.5, 100.5),
            ("Battery\npack",              ["M7_drawer", "elec_batt"], 0.82, 0.44, +34.0, 70.5),
            ("Wheel motor\n& 3:1 belt",    "wheel_belt",               0.71, 0.72, +19.0, 99.5),
        ]),
        ("(c) Rear exploded view", "-0.80 0.75 0.54", "-0.69 -0.72 0.0 0.23 -0.22 0.95", [
            ("Electro-\nmagnet",        ["dock_r_pole", "dock_r_ins"], 0.22, 0.36, -39.0, 28.0),
            ("Control\nPCBs",           "elec_mos",                    0.22, 0.55, -38.0, 67.5),
            ("Rear yaw\nhinge (±30°)",  ["rhead_arm", "rhead_bush"],   0.80, 0.24, +24.0, 27.5),
            ("Flywheel\nmotor",         "m6c12_motor",                 0.70, 0.62, +30.5, 93.5),
        ]),
    ]

    for i, ((x_left, x_right), (title, pos, axes, labels)) in enumerate(zip(col_bounds, views)):
        image, anchor, (x0, y0, x1, y1) = render_view(
            parts, i > 0, 760, 620, pos, axes, rear_view=(i == 2)
        )
        center = 0.5 * (x_left + x_right) + (5.5 if i == 0 else 0.0)
        scale = 89.5 / (y1 - y0)
        ox = center - 0.5 * (x0 + x1) * scale
        oy = 62.5 - 0.5 * (y0 + y1) * scale
        crop = image[y0 : y1 + 1, x0 : x1 + 1]
        ax.imshow(
            crop,
            extent=(ox + x0 * scale, ox + (x1 + 1) * scale, oy + (y1 + 1) * scale, oy + y0 * scale),
            zorder=0.5,
        )
        ax.text(0.5 * (x_left + x_right), title_y, title, size=9.0, ha="center", va="center", color="#0f172a")

        for name, keys, uq, vq, dx_lbl, ty in labels:
            u, v = anchor(keys, uq, vq)
            tx = center + dx_lbl
            px, py = ox + u * scale, oy + v * scale
            inward = 1 if dx_lbl < 0 else -1
            if name.startswith("Rear yaw"):
                ax.plot([tx + 8.0, px], [ty + 8.5, py], color="#475569", lw=0.52, zorder=2.5)
            else:
                ax.plot([tx + 1.8 * inward, tx + 4.8 * inward, px], [ty, ty, py], color="#475569", lw=0.52, zorder=2.5)
            ax.plot(px, py, "o", ms=2.1, mfc="#28394a", mec="white", mew=0.42, zorder=3.0)
            ax.text(
                tx, ty, name,
                size=7.6, color="#0f172a",
                ha="right" if inward == 1 else "left",
                va="center", linespacing=1.02, zorder=4.0,
            )

    draw_top_kinematic_panel_3d(ax, parts, left_x=371.0, right_x=width, height=height, title_y=title_y)

    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)
    fig.savefig(OUT_FIG / "fig2_hardware.pdf", dpi=450)
    fig.savefig(OUT_SIM / "fig2_hardware.png", dpi=380)
    plt.close(fig)
    print(f"Saved {OUT_FIG / 'fig2_hardware.pdf'} and {OUT_SIM / 'fig2_hardware.png'}")


if __name__ == "__main__":
    main()
