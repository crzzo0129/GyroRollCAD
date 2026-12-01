"""Audit modular fork/frame tire clearances and render 4 standalone color-coded showcase views."""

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
from OCP.BRepExtrema import BRepExtrema_DistShapeShape  # noqa: E402


def main() -> None:
    base.configure_flywheel_transmission(20, 40, 273, 8)
    base.PARTS.clear()
    base.make_wheel()
    mf.make_drive_with_fallback(base, ROOT / "src")
    base.make_frame()
    base.make_flywheels(base.stock_flywheel_parts())
    base.make_electronics()
    mf.install_dock_anchors(base)

    tire = next(s for g, n, s, _ in base.PARTS if "橡胶胎" in n)
    frames = [(n, s) for g, n, s, _ in base.PARTS if g == "frame"]
    print(f"=== MODULAR FRAME AUDIT ({len(frames)} parts) ===")
    min_gap = 999.0
    for n, s in frames:
        b = base.shape_bounds(s)
        d = BRepExtrema_DistShapeShape(s, tire).Value()
        min_gap = min(min_gap, d)
        print(f"  {n:36s} | size=({b[3]-b[0]:5.1f},{b[4]-b[1]:5.1f},{b[5]-b[2]:5.1f}) | tire_gap={d:5.2f} mm")
    print(f"MINIMUM TIRE CLEARANCE ACROSS ALL FRAME PARTS: {min_gap:.2f} mm")

    out_dir = ROOT / "mujoco" / "frame_showcase"
    mesh_dir = out_dir / "meshes"
    mesh_dir.mkdir(parents=True, exist_ok=True)

    groups = {
        "M1_left":  ([s for n, s in frames if "M1_左" in n], "0.24 0.54 0.82 1", [0, -0.055, 0]),
        "M1_right": ([s for n, s in frames if "M1_右" in n], "0.24 0.54 0.82 1", [0,  0.055, 0]),
        "M2_rear":  ([s for n, s in frames if "M2_" in n],   "0.90 0.46 0.22 1", [-0.075, 0, 0]),
        "M3_front": ([s for n, s in frames if "M3_" in n],   "0.18 0.72 0.54 1", [ 0.075, 0, 0]),
        "M4_left":  ([s for n, s in frames if "M4_左" in n], "0.88 0.72 0.20 1", [0, -0.105, -0.015]),
        "M4_right": ([s for n, s in frames if "M4_右" in n], "0.88 0.72 0.20 1", [0,  0.105, -0.015]),
        "M5_dd":    ([s for n, s in frames if "M5_" in n or "主动轮外支承" in n], "0.68 0.42 0.84 1", [0, 0, 0.035]),
        "M6_ring":  ([s for n, s in frames if "M6_" in n],   "0.34 0.62 0.72 1", [0, 0, 0.085]),
        "fly_blk":  ([s for n, s in frames if "飞轮轴承座" in n], "0.55 0.62 0.68 1", [0, 0, 0.025]),
    }

    zero = np.zeros(3)
    for key, (shps, _, _) in groups.items():
        bm.tessellate_shapes_to_stl(shps, zero, mesh_dir / f"{key}.stl", deflection_mm=0.35)
    bm.tessellate_shapes_to_stl([tire], zero, mesh_dir / "tire_ref.stl", deflection_mm=0.35)

    def build_xml(exploded: bool = False, show_tire: bool = False) -> str:
        assets = "\n".join(f'    <mesh name="m_{k}" file="{k}.stl"/>' for k in groups)
        if show_tire:
            assets += '\n    <mesh name="m_tire" file="tire_ref.stl"/>'
        geoms = []
        for k, (_, rgba, exp) in groups.items():
            pos = " ".join(f"{v:.4f}" for v in (exp if exploded else [0, 0, 0]))
            geoms.append(f'    <geom type="mesh" mesh="m_{k}" pos="{pos}" rgba="{rgba}" contype="0" conaffinity="0"/>')
        if show_tire:
            geoms.append('    <geom type="mesh" mesh="m_tire" pos="0 0 0" rgba="0.12 0.14 0.18 0.45" contype="0" conaffinity="0"/>')
        return f"""<mujoco model="frame_showcase">
  <compiler angle="radian" meshdir="meshes"/>
  <visual>
    <headlight diffuse="0.72 0.72 0.72" ambient="0.36 0.36 0.36" specular="0.18 0.18 0.18"/>
    <global offwidth="960" offheight="720"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.94 0.96 0.98" rgb2="0.80 0.85 0.91" width="256" height="1024"/>
{assets}
  </asset>
  <worldbody>
    <light pos="0.8 -0.8 1.8" dir="-0.3 0.3 -1" directional="true"/>
    <light pos="-0.8 0.8 1.5" dir="0.3 -0.3 -1" directional="false" diffuse="0.4 0.4 0.42"/>
    <camera name="iso_front" pos="0.44 -0.42 0.34" xyaxes="0.69 0.72 0.0 -0.22 0.21 0.95"/>
    <camera name="iso_explode" pos="0.58 -0.58 0.46" xyaxes="0.70 0.71 0.0 -0.22 0.21 0.95"/>
    <camera name="side_tire" pos="0.0 -0.44 0.175" xyaxes="1 0 0 0 0 1"/>
    <camera name="iso_rear" pos="-0.44 0.42 0.32" xyaxes="-0.69 -0.72 0.0 0.22 -0.21 0.95"/>
{chr(10).join(geoms)}
  </worldbody>
</mujoco>"""

    for fname, exp, st, cam in [
        ("frame_assembled_iso.png", False, False, "iso_front"),
        ("frame_exploded_iso.png",  True,  False, "iso_explode"),
        ("frame_tire_clearance_side.png", False, True, "side_tire"),
        ("frame_rear_iso.png",      False, False, "iso_rear"),
    ]:
        xml_path = out_dir / "tmp.xml"
        xml_path.write_text(build_xml(exp, st), encoding="utf-8")
        m = mujoco.MjModel.from_xml_path(str(xml_path))
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        r = mujoco.Renderer(m, height=540, width=720)
        r.update_scene(d, camera=cam)
        Image.fromarray(r.render()).save(out_dir / fname)
        r.close()
    (out_dir / "tmp.xml").unlink(missing_ok=True)
    print("Rendered 4 standalone frame showcase views to", out_dir.resolve())


if __name__ == "__main__":
    main()
