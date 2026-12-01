"""Build and verify the 2-Robot (1x2) Ultra-Thin Bridge + Planar Thrust Turntable STEP & Viewer.

Mounts directly onto two side-by-side GyroRoll R1B Flat-Top 4-Way Magnetic robots (y = ±160 mm):
  - 10 mm ultra-thin 1x2 bridge plate (180 x 470 mm, Z = 400..410 mm) with 2x locating bosses & 8x dowels
  - Ø170 x 10 mm low-profile planar thrust turntable (Z = 410..420 mm)
  - Ø176 x 5 mm Shore 50A elastomer anti-slip pad (Z = 420..425 mm)
Total cargo deck height = 425.0 mm (height-compatible with the 2x2 SPMT bridge).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent
ROOT = HERE.parents[1]
OUTPUT = ROOT / "cad" / "magnetic_flat"
THREE_JS = SOURCE / "viewer_lib" / "three.min.js"
STEP_NAME = "GyroRoll_R1B_1x2_Bridge.step"

ROOF_TOP = 400.0
BRIDGE_THK = 10.0
TURNTABLE_R = 85.0    # Ø170 mm fits cleanly inside 180 mm X-depth with 5 mm margin
TURNTABLE_H = 10.0
PAD_R = 88.0          # Ø176 mm
PAD_H = 5.0
TOP_Z = ROOF_TOP + BRIDGE_THK + TURNTABLE_H + PAD_H  # 425.0 mm


def main() -> None:
    sys.path.insert(0, str(SOURCE))
    sys.path.insert(0, str(HERE))
    import build as base
    import build_magnetic_flat as flat

    OUTPUT.mkdir(parents=True, exist_ok=True)
    base.configure_flywheel_transmission(20, 40, 273, 8)
    base.PARTS.clear()
    base.GROUPS.update({
        "roof": ("齐平承力顶机身与载荷沉槽", flat.ROOF_COLOR, (0, 0, 95)),
        "dock": ("四向电磁连接件与抗剪止口", flat.ARM, (0, 55, 10)),
        "rearHead": ("后侧转动磁头与抗剪止口", flat.ARM, (-52, 0, 10)),
        "bridge": ("超薄 1×2 双车跨桥板 (180×470×10)", flat.BRIDGE_COLOR, (0, 0, 80)),
        "turntable": ("低矮平面推力转盘 Ø170×10", flat.TURNTABLE_COLOR, (0, 0, 140)),
        "pad": ("5mm Shore 50A 弹性防滑垫 Ø176×5", flat.PAD_COLOR, (0, 0, 190)),
    })

    print("Building 2-robot (1x2) Flat-Top Magnetic assembly + Ultra-Thin Bridge...", flush=True)
    base.make_wheel()
    flat.make_drive_with_fallback(base, SOURCE)
    base.make_frame()
    base.make_flywheels(base.stock_flywheel_parts())
    base.make_electronics()
    base.GROUPS.pop("deck", None)
    flat.install_dock_anchors(base)
    flat.build_flat_cabin(base)
    flat.build_docks(base)

    box, cyl, cut, fuse = base.box, base.cylinder, base.cut, base.fuse
    z_axis = base.Z
    coords = [(0.0, -160.0), (0.0, 160.0)]

    # 1. Ultra-thin 1x2 bridge plate (180 x 470 x 10 mm, Z = 400..410 mm)
    plate = flat.rounded_prism(90.0, 235.0, 12.0, ROOF_TOP, BRIDGE_THK)
    for rx, ry in coords:
        boss = flat.rounded_prism(flat.RECESS_L / 2 - 0.6, flat.RECESS_W / 2 - 0.6, flat.RECESS_R - 0.5, ROOF_TOP - 2.1, 2.1)
        plate = fuse(plate, flat.place(boss, rx, ry, 0))
        for dx in (-flat.DOWEL_X, flat.DOWEL_X):
            for dy in (-flat.DOWEL_Y, flat.DOWEL_Y):
                pin = cyl((rx + dx, ry + dy, ROOF_TOP - flat.RECESS_DEPTH - 3.6), z_axis, 2.85, 6.1)
                plate = fuse(plate, pin)
        # Weight-relief cutouts on outer wings (staying outside Ø170 central turntable)
        relief = cyl((rx, ry + (32.0 if ry > 0 else -32.0), ROOF_TOP - 3.0), z_axis, 26.0, BRIDGE_THK + 4.0)
        plate = cut(plate, relief)

    # 2. Low-profile planar thrust turntable (Ø170 x 10 mm, Z = 410..420 mm)
    turntable = cut(
        cyl((0, 0, ROOF_TOP + BRIDGE_THK), z_axis, TURNTABLE_R, TURNTABLE_H),
        cyl((0, 0, ROOF_TOP + BRIDGE_THK - 1), z_axis, 42.0, TURNTABLE_H + 2),
    )

    # 3. 5 mm Shore 50A elastomer anti-slip pad (Ø176 x 5 mm, Z = 420..425 mm)
    pad = cyl((0, 0, ROOF_TOP + BRIDGE_THK + TURNTABLE_H), z_axis, PAD_R, PAD_H)

    # OCP Static & 15-pose Dynamic Interference Checks
    robot_roof = next(s for _, n, s, _ in base.PARTS if "齐平承力顶机身" in n)
    bridge_bounds = base.shape_bounds(plate)
    static_ov = 0.0
    for rx, ry in coords:
        rf = flat.place(robot_roof, rx, ry, 0)
        static_ov += flat.volume_overlap(base, plate, rf, bridge_bounds, base.shape_bounds(rf))

    cargo_plate = box(-260, -280, TOP_Z, 520, 560, 25.0)
    dyn_checks = []
    for yaw_deg in (0, 30, -30, 45, -45):
        for tilt_deg in (0, 2.5, -2.5):
            rot_c = flat.place(cargo_plate, rot_x=tilt_deg, yaw=yaw_deg, pivot=(0, 0, TOP_Z))
            ov = flat.volume_overlap(base, rot_c, plate, base.shape_bounds(rot_c), bridge_bounds)
            dyn_checks.append({
                "turntable_yaw_deg": yaw_deg,
                "cargo_tilt_deg": tilt_deg,
                "overlap_mm3": round(ov, 4),
                "pass": ov < 0.05,
            })

    # Export full 2-robot (1x2) STEP assembly
    keep_groups = {"wheel", "drive", "frame", "fly", "flyDrive", "body", "roof", "door", "dock", "rearHead"}
    parts_1x2 = []
    for idx, (rx, ry) in enumerate(coords, 1):
        for grp, name, shp, col in base.PARTS:
            if grp in keep_groups:
                parts_1x2.append((grp, f"R{idx}_{name}", flat.place(shp, rx, ry, 0), col))
    parts_1x2.append(("bridge", "超薄 1×2 双车跨桥板 (Z400-410)", plate, flat.BRIDGE_COLOR))
    parts_1x2.append(("turntable", "低矮平面推力转盘 Ø170×10 (Z410-420)", turntable, flat.TURNTABLE_COLOR))
    parts_1x2.append(("pad", "5mm Shore 50A 弹性防滑垫 Ø176×5 (Z420-425)", pad, flat.PAD_COLOR))

    comp = base.compound(p[2] for p in parts_1x2)
    base.write_step(OUTPUT / STEP_NAME, "GyroRoll R1B 1x2 Two-Robot Ultra-Thin Bridge (425 mm)", comp, parts_1x2)

    bridge_vol_cm3 = base.volume(plate) * 1e-3
    summary = {
        "step_file": STEP_NAME,
        "robot_count_per_unit": 2,
        "spmt_dual_total_robots": 4,
        "bridge_dimensions_mm": [180.0, 470.0, BRIDGE_THK],
        "turntable_diameter_mm": TURNTABLE_R * 2,
        "cargo_deck_height_mm": TOP_Z,
        "bridge_mass_g_petg_cf": round(bridge_vol_cm3 * 1.27 * 0.85, 1),
        "bridge_mass_g_al6061": round(bridge_vol_cm3 * 2.70, 1),
        "static_bridge_vs_roof_overlap_mm3": round(static_ov, 4),
        "all_dynamic_checks_passed": all(c["pass"] for c in dyn_checks),
        "dynamic_checks_count": len(dyn_checks),
        "dynamic_checks": dyn_checks,
    }
    (OUTPUT / "bridge_1x2_verification.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # Build interactive 3D viewer HTML
    tpl = (HERE / "bridge_1x2_viewer.html.in").read_text(encoding="utf-8")
    three = THREE_JS.read_text(encoding="utf-8")
    out_html = OUTPUT / "bridge_1x2_viewer.html"
    out_html.write_text(tpl.replace("/* THREE_BUNDLE */", three, 1), encoding="utf-8")

    print(f"Wrote {OUTPUT / STEP_NAME}")
    print(f"Wrote {out_html} ({out_html.stat().st_size:,} bytes)")
    print(json.dumps({k: v for k, v in summary.items() if k != "dynamic_checks"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
