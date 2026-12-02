"""Render studio-lit assembled & logically exploded views of the latest GyroRoll R1B Flat-Top CAD."""

from __future__ import annotations

import pathlib
import sys
import numpy as np
import mujoco
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "magnetic_flat"))
sys.path.insert(0, str(ROOT / "src" / "mujoco"))

import build as base  # noqa: E402
import build_magnetic_flat as mf  # noqa: E402
import build_mujoco as bm  # noqa: E402


def classify_studio_bucket(group: str, name: str, com_y: float) -> tuple[str, str, list[float], float, float]:
    """Return (bucket_key, rgba_str, explode_vec_m, shininess, specular) along TRUE assembly axes."""
    # 1. Wheel & axle assembly -> drops straight down (-Z)
    if group == "wheel":
        if "橡胶胎" in name:
            return ("wheel_tire", "0.13 0.15 0.18 1", [0.0, 0.0, -0.095], 0.15, 0.12)
        return ("wheel_metal", "0.76 0.80 0.84 1", [0.0, 0.0, -0.095], 0.65, 0.55)

    # 2. Wheel belt & DD9015 drive
    if group == "drive":
        if "同步带" in name:
            return ("wheel_belt", "0.16 0.18 0.21 1", [0.0, -0.035, -0.040], 0.15, 0.10)
        if "60T" in name:
            return ("wheel_pulley60", "0.78 0.82 0.86 1", [0.0, -0.025, -0.095], 0.60, 0.50)
        if "SteadyWin" in name:
            return ("dd9015", "0.28 0.34 0.40 1", [0.0, 0.015, 0.015], 0.50, 0.40)
        return ("dd_drive_metal", "0.80 0.68 0.42 1", [0.0, -0.035, 0.015], 0.60, 0.50)

    # 3. Modular Fork & Frame (M1~M6)
    if group == "frame":
        if "M1_左" in name:
            return ("M1_left", "0.24 0.34 0.43 1", [0.0, -0.045, 0.0], 0.30, 0.22)
        if "M1_右" in name:
            return ("M1_right", "0.24 0.34 0.43 1", [0.0, 0.045, 0.0], 0.30, 0.22)
        if "M2_" in name:
            return ("M2_cradle", "0.28 0.42 0.54 1", [-0.075, 0.0, 0.0], 0.35, 0.25)
        if "M3_" in name:
            return ("M3_front", "0.28 0.42 0.54 1", [0.065, 0.0, 0.0], 0.35, 0.25)
        if "M4_左" in name:
            return ("M4_left", "0.31 0.46 0.58 1", [0.0, -0.090, 0.0], 0.32, 0.24)
        if "M4_右" in name:
            return ("M4_right", "0.31 0.46 0.58 1", [0.0, 0.090, 0.0], 0.32, 0.24)
        if "M5_" in name:
            return ("M5_dd_mount", "0.30 0.42 0.52 1", [0.0, 0.025, 0.015], 0.30, 0.22)
        if "M6_" in name:
            return ("M6_ring", "0.30 0.47 0.56 1", [0.0, 0.0, 0.090], 0.35, 0.26)
        if "左飞轮轴承座" in name:
            return ("fly_blk_l", "0.34 0.44 0.52 1", [0.0, -0.090, 0.015], 0.30, 0.22)
        if "右飞轮轴承座" in name:
            return ("fly_blk_r", "0.34 0.44 0.52 1", [0.0, 0.090, 0.015], 0.30, 0.22)
        if "M4×20" in name:
            return ("roof_bolts", "0.72 0.76 0.80 1", [0.0, 0.0, 0.160], 0.65, 0.55)
        return ("frame_misc", "0.28 0.38 0.48 1", [0.0, -0.045, 0.015], 0.30, 0.22)

    # 4. Dual Flywheels -> explode cleanly outward along +-Y!
    if group == "fly":
        side = "l" if com_y < 0 else "r"
        dy = -0.145 if side == "l" else 0.145
        if "惯性轮盘" in name or "轮毂" in name:
            return (f"fly_gold_{side}", "0.84 0.69 0.32 1", [0.0, dy, 0.0], 0.72, 0.65)
        return (f"fly_steel_{side}", "0.74 0.78 0.82 1", [0.0, dy, 0.0], 0.65, 0.55)

    # 5. M6C12 & Flywheel Drive
    if group == "flyDrive":
        if "MAD M6C12" in name:
            return ("m6c12_motor", "0.22 0.28 0.35 1", [-0.075, 0.0, 0.0], 0.55, 0.45)
        if "编码器" in name or "磁铁" in name:
            return ("m6_encoder", "0.24 0.62 0.45 1", [-0.115, 0.0, 0.0], 0.40, 0.30)
        if "左" in name and ("同步带" in name or "40T" in name):
            col = "0.16 0.18 0.21 1" if "同步带" in name else "0.78 0.82 0.86 1"
            return (f"fly_drv_l_{'b' if '同步带' in name else 'p'}", col, [0.0, -0.115, 0.0], 0.45, 0.35)
        if "右" in name and ("同步带" in name or "40T" in name):
            col = "0.16 0.18 0.21 1" if "同步带" in name else "0.78 0.82 0.86 1"
            return (f"fly_drv_r_{'b' if '同步带' in name else 'p'}", col, [0.0, 0.115, 0.0], 0.45, 0.35)
        return ("fly_shaft_mid", "0.76 0.80 0.84 1", [0.035, 0.0, 0.0], 0.65, 0.55)

    # 6. Electronics -> battery slides forward with M7 drawer (+X), others stay cleanly staged!
    if group == "electronics":
        if "Tattu" in name:
            return ("elec_batt", "0.38 0.30 0.56 1", [0.115, 0.0, 0.035], 0.25, 0.18)
        if "MOS" in name:
            return ("elec_mos", "0.18 0.48 0.36 1", [0.0, 0.068, 0.020], 0.35, 0.25)
        if "ODrive" in name or "IMU" in name or "后舱" in name:
            return ("elec_rear", "0.20 0.45 0.42 1", [-0.045, 0.0, 0.050], 0.35, 0.25)
        return ("elec_mid", "0.24 0.52 0.40 1", [0.0, 0.0, 0.055], 0.35, 0.25)

    # 7. Covers (M7 L-shaped slide-out battery drawer & M2 encoder dust cap)
    if group == "cover":
        if "M7_" in name:
            return ("M7_drawer", "0.24 0.44 0.54 1", [0.115, 0.0, 0.035], 0.35, 0.26)
        return ("M2_enc_cap", "0.32 0.46 0.56 1", [-0.145, 0.0, 0.0], 0.35, 0.25)

    # 8. Flat-Top Cabin, Floor & Front Hatch Door -> lift cleanly upward (+Z) & door forward (+X)
    if group == "body":
        return ("cabin_floor", "0.32 0.50 0.59 1", [0.0, 0.0, 0.145], 0.35, 0.25)
    if group == "roof":
        return ("cabin_roof", "0.36 0.54 0.64 1", [0.0, 0.0, 0.205], 0.38, 0.28)
    if group == "door":
        return ("cabin_door", "0.32 0.50 0.60 1", [0.105, 0.0, 0.205], 0.38, 0.28)

    # 9. 4-Way Magnetic Docks -> explode cleanly outward along their own dock normal!
    if group == "dock":
        if name.startswith("左"):
            vec = [0.0, -0.110, 0.090]
            tag = "l"
        elif name.startswith("右"):
            vec = [0.0, 0.110, 0.090]
            tag = "r"
        elif name.startswith("前"):
            vec = [0.115, 0.0, 0.090]
            tag = "f"
        else:
            vec = [-0.095, 0.0, 0.090]
            tag = "b"
        if "磁极面" in name:
            return (f"dock_{tag}_pole", "0.78 0.82 0.85 1", vec, 0.75, 0.65)
        if "隔磁环" in name:
            return (f"dock_{tag}_ins", "0.82 0.54 0.30 1", vec, 0.45, 0.35)
        if "电磁铁本体" in name:
            return (f"dock_{tag}_mag", "0.25 0.29 0.33 1", vec, 0.55, 0.45)
        if "抗剪止口" in name:
            return (f"dock_{tag}_col", "0.34 0.46 0.54 1", vec, 0.35, 0.25)
        return (f"dock_{tag}_arm", "0.22 0.34 0.44 1", vec, 0.32, 0.24)

    # 10. Rear Articulated Magnetic Head -> explodes straight back (-X) behind rear fixed fork!
    if group == "rearHead":
        vec = [-0.165, 0.0, 0.090]
        if "磁极面" in name:
            return ("rhead_pole", "0.78 0.82 0.85 1", vec, 0.75, 0.65)
        if "隔磁环" in name:
            return ("rhead_ins", "0.82 0.54 0.30 1", vec, 0.45, 0.35)
        if "电磁铁本体" in name:
            return ("rhead_mag", "0.25 0.29 0.33 1", vec, 0.55, 0.45)
        if "衬套" in name:
            return ("rhead_bush", "0.84 0.66 0.34 1", [-0.130, 0.0, 0.090], 0.70, 0.60)
        return ("rhead_arm", "0.28 0.40 0.50 1", vec, 0.34, 0.25)

    return ("other", "0.5 0.5 0.5 1", [0.0, 0.0, 0.0], 0.3, 0.2)


def main() -> None:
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

    out_dir = ROOT / "mujoco" / "studio_renders"
    mesh_dir = out_dir / "meshes"
    mesh_dir.mkdir(parents=True, exist_ok=True)

    buckets: dict[str, dict] = {}
    for g, n, s, _ in base.PARTS:
        b = base.shape_bounds(s)
        cy = 0.5 * (b[1] + b[4])
        key, rgba, exp, shin, spec = classify_studio_bucket(g, n, cy)
        if key not in buckets:
            buckets[key] = {"shapes": [], "rgba": rgba, "exp": exp, "shin": shin, "spec": spec}
        buckets[key]["shapes"].append(s)

    zero = np.zeros(3)
    for key, info in buckets.items():
        bm.tessellate_shapes_to_stl(info["shapes"], zero, mesh_dir / f"{key}.stl", deflection_mm=0.35)

    def build_xml(exploded: bool) -> str:
        mats = []
        meshes = []
        geoms = []
        for k, info in buckets.items():
            mats.append(
                f'    <material name="mat_{k}" rgba="{info["rgba"]}" '
                f'shininess="{info["shin"]:.2f}" specular="{info["spec"]:.2f}" reflectance="0.06"/>'
            )
            meshes.append(f'    <mesh name="m_{k}" file="{k}.stl"/>')
            pos = " ".join(f"{v:.4f}" for v in (info["exp"] if exploded else [0.0, 0.0, 0.0]))
            geoms.append(f'    <geom type="mesh" mesh="m_{k}" material="mat_{k}" pos="{pos}" contype="0" conaffinity="0"/>')
        floor_z = -0.115 if exploded else 0.0
        return f"""<mujoco model="studio_showcase">
  <compiler angle="radian" meshdir="meshes"/>
  <visual>
    <headlight diffuse="0.62 0.62 0.64" ambient="0.30 0.31 0.33" specular="0.22 0.22 0.24"/>
    <global offwidth="1024" offheight="768"/>
    <quality shadowsize="4096"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.95 0.96 0.98" rgb2="0.82 0.86 0.91" width="256" height="1024"/>
    <texture type="2d" name="studio_floor" builtin="checker" mark="edge"
             rgb1="0.94 0.95 0.97" rgb2="0.90 0.92 0.95" markrgb="0.84 0.87 0.91" width="300" height="300"/>
    <material name="studio_floor" texture="studio_floor" texuniform="true" texrepeat="6 6" reflectance="0.08"/>
{chr(10).join(mats)}
{chr(10).join(meshes)}
  </asset>
  <worldbody>
    <light pos="0.9 -0.8 1.9" dir="-0.4 0.35 -1" directional="true" castshadow="true" diffuse="0.72 0.72 0.70"/>
    <light pos="-1.0 0.9 1.4" dir="0.5 -0.45 -0.8" directional="false" diffuse="0.38 0.40 0.44"/>
    <light pos="0.0 0.2 2.2" dir="0.0 -0.1 -1" directional="false" diffuse="0.25 0.26 0.28"/>
    <geom name="floor" type="plane" pos="0 0 {floor_z:.3f}" size="0 0 0.05" material="studio_floor"/>
    <camera name="asm_front" pos="0.52 -0.46 0.36" xyaxes="0.66 0.75 0.0 -0.20 0.18 0.96"/>
    <camera name="asm_rear"  pos="-0.52 0.46 0.35" xyaxes="-0.66 -0.75 0.0 0.20 -0.18 0.96"/>
    <camera name="exp_front" pos="0.82 -0.78 0.56" xyaxes="0.69 0.72 0.0 -0.23 0.22 0.95"/>
    <camera name="exp_rear"  pos="-0.82 0.76 0.54" xyaxes="-0.68 -0.73 0.0 0.23 -0.21 0.95"/>
{chr(10).join(geoms)}
  </worldbody>
</mujoco>"""

    for fname, exploded, cam in [
        ("studio_assembled_front.png", False, "asm_front"),
        ("studio_assembled_rear.png",  False, "asm_rear"),
        ("studio_exploded_front.png",  True,  "exp_front"),
        ("studio_exploded_rear.png",   True,  "exp_rear"),
    ]:
        xml_path = out_dir / "tmp.xml"
        xml_path.write_text(build_xml(exploded), encoding="utf-8")
        m = mujoco.MjModel.from_xml_path(str(xml_path))
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        r = mujoco.Renderer(m, height=580, width=780)
        r.update_scene(d, camera=cam)
        Image.fromarray(r.render()).save(out_dir / fname)
        r.close()
    (out_dir / "tmp.xml").unlink(missing_ok=True)
    print(f"Rendered 4 studio views ({len(buckets)} material/explosion groups) -> {out_dir.resolve()}")


if __name__ == "__main__":
    main()
