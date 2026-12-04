"""Simplified CAD + Mechanics Verification for GyroRoll R1B 2x2 Cargo Support.

Verifies the recommended two-stage decoupled cargo support on exact R1B Magnetic Dome
dimensions (from src/magnetic/build_magnetic.py):
  1. Ring-Shoulder Centering Saddle resting on Z=400 flat shoulder (zero load on R=77 dome apex)
  2. Lightweight 2x2 Bridge Frame clearing dome apex by 9.0 mm
  3. Passive Thrust Turntable (Yaw release) + 5 mm Shore 50A Elastomer Pad (Pitch/Roll compliance + high friction)

Outputs:
  - cad/cargo_support_verify/GyroRoll_R1B_2x2_Turntable_Simplified.step
  - cad/cargo_support_verify/verification_report.json
  - cad/cargo_support_verify/index.html (interactive 3D + live mechanics verifier)
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np

from OCP.BRepAlgoAPI import BRepAlgoAPI_Common, BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
from OCP.BRepBuilderAPI import (
    BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakeWire,
    BRepBuilderAPI_Transform,
)
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.BRepGProp import BRepGProp
from OCP.BRepPrimAPI import (
    BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder, BRepPrimAPI_MakePrism,
    BRepPrimAPI_MakeSphere, BRepPrimAPI_MakeTorus,
)
from OCP.GProp import GProp_GProps
from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer
from OCP.TopoDS import TopoDS_Compound
from OCP.BRep import BRep_Builder
from OCP.gp import gp_Ax1, gp_Ax2, gp_Dir, gp_Elips, gp_Pnt, gp_Trsf, gp_Vec

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUTPUT = ROOT / "cad" / "cargo_support_verify"
THREE_JS = ROOT / "src" / "viewer_lib" / "three.min.js"

# ============================================================================
# Exact GyroRoll R1B Magnetic Dome constants (mm, kg)
# ============================================================================
ROBOT_MASS_KG = 5.01
FACE_OFFSET = 160.0       # Center to magnetic face (320 mm pitch)
PITCH = 320.0
DOCK_Z = 295.0
MAGNET_R = 16.0           # Ø32 x 18 mm electromagnet
MAGNET_HOLD_N = 150.0     # Typical Ø32x18 holding force budget (N)
WHEEL_R = 87.5            # Ø175 x 50 mm wheel
WHEEL_W = 50.0
BELT_RATIO = 3.0          # 20T -> 60T wheel drive reduction
MOTOR_PEAK_NM = 1.8       # SteadyWin DD9015-1 conservative peak torque budget (N·m)
BODY_L = 180.0            # X: -90..+90
BODY_W = 154.0            # Y: -77..+77
CORNER_R = 12.0
ROOF_EQ = 400.0           # Flat shoulder plane Z
ROOF_R = 77.0             # Hemisphere radius -> apex at Z = 477.0 mm
DOME_APEX_Z = ROOF_EQ + ROOF_R

# Support assembly parameters (mm)
SADDLE_BORE_R = 77.6      # 0.6 mm radial centering clearance around R=77 dome base
SADDLE_H = 86.0           # Z = 400..486 -> 9.0 mm vertical clearance above 477 mm apex!
BRIDGE_Z0 = ROOF_EQ + SADDLE_H  # 486.0 mm
BRIDGE_THK = 12.0         # Z = 486..498 mm
TURNTABLE_R = 115.0       # Ø230 mm planar thrust bearing
TURNTABLE_H = 16.0        # Z = 498..514 mm
ELASTOMER_THK = 5.0       # 5 mm Shore 50A PU/Silicone compliance + anti-slip pad
TOP_PAD_Z = BRIDGE_Z0 + BRIDGE_THK + TURNTABLE_H + ELASTOMER_THK  # 519.0 mm
DOME_CLEARANCE_MM = BRIDGE_Z0 - DOME_APEX_Z  # 9.0 mm


# ============================================================================
# 1. OCP Parametric Simplified CAD & Clearance Verification
# ============================================================================
def solid_volume(shape) -> float:
    props = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape, props)
    return float(props.Mass())


def move(shape, x=0.0, y=0.0, z=0.0, rot_x_deg=0.0, rot_y_deg=0.0, rot_z_deg=0.0, pivot=(0.0, 0.0, 0.0)):
    tr = gp_Trsf()
    if rot_z_deg:
        r = gp_Trsf()
        r.SetRotation(gp_Ax1(gp_Pnt(*pivot), gp_Dir(0, 0, 1)), math.radians(rot_z_deg))
        tr.Multiply(r)
    if rot_y_deg:
        r = gp_Trsf()
        r.SetRotation(gp_Ax1(gp_Pnt(*pivot), gp_Dir(0, 1, 0)), math.radians(rot_y_deg))
        tr.Multiply(r)
    if rot_x_deg:
        r = gp_Trsf()
        r.SetRotation(gp_Ax1(gp_Pnt(*pivot), gp_Dir(1, 0, 0)), math.radians(rot_x_deg))
        tr.Multiply(r)
    if x or y or z:
        t = gp_Trsf()
        t.SetTranslation(gp_Vec(x, y, z))
        t.Multiply(tr)
        tr = t
    return BRepBuilderAPI_Transform(shape, tr, True).Shape()


def rounded_rect_face(half_x: float, half_y: float, r: float, z: float):
    wire = BRepBuilderAPI_MakeWire()
    corners = [
        (half_x - r, half_y - r),
        (-half_x + r, half_y - r),
        (-half_x + r, -half_y + r),
        (half_x - r, -half_y + r),
    ]
    next_corners = [corners[1], corners[2], corners[3], corners[0]]
    for i, (cx, cy) in enumerate(corners):
        a0 = i * math.pi / 2
        a1 = a0 + math.pi / 2
        el = gp_Elips(gp_Ax2(gp_Pnt(cx, cy, z), gp_Dir(0, 0, 1)), r, r)
        wire.Add(BRepBuilderAPI_MakeEdge(el, a0, a1).Edge())
        p_end = gp_Pnt(cx + r * math.cos(a1), cy + r * math.sin(a1), z)
        nx, ny = next_corners[i]
        p_next = gp_Pnt(nx + r * math.cos(a1), ny + r * math.sin(a1), z)
        if p_end.Distance(p_next) > 1e-6:
            wire.Add(BRepBuilderAPI_MakeEdge(p_end, p_next).Edge())
    return BRepBuilderAPI_MakeFace(wire.Wire()).Face()


def make_cyl(origin, axis_dir, radius, height):
    ax = gp_Ax2(gp_Pnt(*origin), gp_Dir(*axis_dir))
    return BRepPrimAPI_MakeCylinder(ax, radius, height).Shape()


def make_box(x0, y0, z0, dx, dy, dz):
    return BRepPrimAPI_MakeBox(gp_Pnt(x0, y0, z0), dx, dy, dz).Shape()


def cut(a, b):
    return BRepAlgoAPI_Cut(a, b).Shape()


def fuse(a, b):
    return BRepAlgoAPI_Fuse(a, b).Shape()


def common_volume(a, b) -> float:
    res = BRepAlgoAPI_Common(a, b).Shape()
    return max(0.0, solid_volume(res))


def build_simplified_robot():
    """Build simplified R1B Magnetic Dome solid envelope (analytic circular-crown tire + body + dome + 4 docks)."""
    half_w = WHEEL_W / 2.0
    tread = BRepPrimAPI_MakeTorus(
        gp_Ax2(gp_Pnt(0, 0, WHEEL_R), gp_Dir(0, 1, 0)),
        WHEEL_R - half_w,  # R_major = 62.5 mm
        half_w,            # r_crown = 25.0 mm (analytic circular crown, Ø175 x 50 mm)
    ).Shape()
    tire = cut(tread, make_cyl((0, -half_w - 1.0, WHEEL_R), (0, 1, 0), 64.0, WHEEL_W + 2.0))
    hub = make_cyl((0, -half_w, WHEEL_R), (0, 1, 0), 64.0, WHEEL_W)
    wheel = fuse(tire, hub)
    body = BRepPrimAPI_MakePrism(
        rounded_rect_face(BODY_L / 2, BODY_W / 2, CORNER_R, 155.0),
        gp_Vec(0, 0, ROOF_EQ - 155.0),
    ).Shape()
    dome = BRepPrimAPI_MakeSphere(gp_Pnt(0, 0, ROOF_EQ), ROOF_R, 0.0, math.pi / 2).Shape()
    arm_x = make_box(-FACE_OFFSET, -12, DOCK_Z - 10, FACE_OFFSET * 2, 24, 20)
    arm_y = make_box(-12, -FACE_OFFSET, DOCK_Z - 10, 24, FACE_OFFSET * 2, 20)
    s = fuse(body, dome)
    s = fuse(s, wheel)
    s = fuse(s, arm_x)
    s = fuse(s, arm_y)
    return s, dome


def build_ring_saddle():
    """Build Ring-Shoulder Centering Saddle resting on Z=400 flat shoulder, clearing R=77 dome."""
    outer = BRepPrimAPI_MakePrism(
        rounded_rect_face(BODY_L / 2, BODY_W / 2, CORNER_R, ROOF_EQ),
        gp_Vec(0, 0, SADDLE_H),
    ).Shape()
    # Centering bore: R=77.6 mm cylinder cleanly clears hemisphere base and leaves flat-shoulder bearing ledges
    bore = make_cyl((0, 0, ROOF_EQ - 1.0), (0, 0, 1), SADDLE_BORE_R, SADDLE_H + 2.0)
    # Cut side weight-relief windows while keeping the 4 corner pillars & front/rear shoulder ledges intact
    window_y = make_box(-48, -BODY_W / 2 - 2, ROOF_EQ + 14, 96, BODY_W + 4, SADDLE_H - 26)
    saddle = cut(outer, bore)
    saddle = cut(saddle, window_y)
    return saddle


def run_cad_verification():
    robot_unit, dome_unit = build_simplified_robot()
    saddle_unit = build_ring_saddle()

    # Exact flat-shoulder contact area per robot (mm^2):
    # Rounded 180x154 rect minus circle R=77.6 mm
    rect_area = BODY_L * BODY_W - (4.0 - math.pi) * (CORNER_R ** 2)
    # Note: circle R=77.6 slightly exceeds half-width 77.0 on Y sides by 0.6 mm,
    # so measure exact footprint via a 1 mm thin slice of the saddle bottom in OCP!
    slice_1mm = cut(
        BRepPrimAPI_MakePrism(rounded_rect_face(BODY_L / 2, BODY_W / 2, CORNER_R, ROOF_EQ), gp_Vec(0, 0, 1.0)).Shape(),
        make_cyl((0, 0, ROOF_EQ - 0.5), (0, 0, 1), SADDLE_BORE_R, 2.0),
    )
    shoulder_contact_area_mm2 = solid_volume(slice_1mm) / 1.0

    # Assemble 2x2 closed-loop unit at (±160, ±160)
    positions = [(-160.0, -160.0), (-160.0, 160.0), (160.0, -160.0), (160.0, 160.0)]
    robots_2x2 = None
    domes_2x2 = None
    saddles_2x2 = None
    for rx, ry in positions:
        r_m = move(robot_unit, rx, ry, 0)
        d_m = move(dome_unit, rx, ry, 0)
        s_m = move(saddle_unit, rx, ry, 0)
        robots_2x2 = r_m if robots_2x2 is None else fuse(robots_2x2, r_m)
        domes_2x2 = d_m if domes_2x2 is None else fuse(domes_2x2, d_m)
        saddles_2x2 = s_m if saddles_2x2 is None else fuse(saddles_2x2, s_m)

    # Lightweight 2x2 Bridge Plate (500 x 474 x 12 mm with 4 dome-inspection holes)
    bridge_outer = make_box(-250, -237, BRIDGE_Z0, 500, 474, BRIDGE_THK)
    bridge = bridge_outer
    for rx, ry in positions:
        hole = make_cyl((rx, ry, BRIDGE_Z0 - 1), (0, 0, 1), 58.0, BRIDGE_THK + 2)
        bridge = cut(bridge, hole)

    # Passive Planar Thrust Turntable (Ø230 x 16 mm) + 5 mm Elastomer Pad (Ø240 x 5 mm)
    turntable = make_cyl((0, 0, BRIDGE_Z0 + BRIDGE_THK), (0, 0, 1), TURNTABLE_R, TURNTABLE_H)
    elastomer = make_cyl((0, 0, BRIDGE_Z0 + BRIDGE_THK + TURNTABLE_H), (0, 0, 1), TURNTABLE_R + 5.0, ELASTOMER_THK)

    # Cargo representative plate resting on elastomer pad (620 x 620 x 30 mm)
    cargo_plate = make_box(-310, -310, TOP_PAD_Z, 620, 620, 30.0)

    # Validate B-Rep solidity
    for name, shp in [("saddle", saddle_unit), ("bridge", bridge), ("turntable", turntable), ("elastomer", elastomer)]:
        if not BRepCheck_Analyzer(shp).IsValid() or solid_volume(shp) <= 0:
            raise RuntimeError(f"Invalid OCP solid: {name}")

    # Run Boolean intersection clearance checks across static & dynamic poses
    support_upper = fuse(fuse(saddles_2x2, bridge), turntable)
    static_dome_overlap = common_volume(domes_2x2, support_upper)

    dynamic_checks = []
    for yaw_deg in (0, 30, -30, 45, -45):
        for tilt_deg in (0, 3, -3):
            # Pivot cargo plate + elastomer about turntable center (0, 0, TOP_PAD_Z)
            rot_cargo = move(
                cargo_plate,
                rot_x_deg=tilt_deg,
                rot_z_deg=yaw_deg,
                pivot=(0, 0, TOP_PAD_Z),
            )
            ov_dome = common_volume(rot_cargo, domes_2x2)
            ov_bridge = common_volume(rot_cargo, bridge)
            dynamic_checks.append({
                "turntable_yaw_deg": yaw_deg,
                "cargo_tilt_deg": tilt_deg,
                "cargo_vs_dome_overlap_mm3": round(ov_dome, 4),
                "cargo_vs_bridge_overlap_mm3": round(ov_bridge, 4),
                "pass": (ov_dome < 0.01 and ov_bridge < 0.01),
            })

    # Export simplified STEP assembly
    builder = BRep_Builder()
    comp = TopoDS_Compound()
    builder.MakeCompound(comp)
    for shp in (robots_2x2, saddles_2x2, bridge, turntable, elastomer):
        builder.Add(comp, shp)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    step_path = OUTPUT / "GyroRoll_R1B_2x2_Turntable_Simplified.step"
    writer = STEPControl_Writer()
    writer.Transfer(comp, STEPControl_AsIs)
    status = writer.Write(str(step_path))
    if status != 1:
        raise RuntimeError(f"STEP export failed with status {status}")

    saddle_mass_g = solid_volume(saddle_unit) * 1e-3 * 1.27 * 0.85  # PETG 1.27 g/cm^3 @ 85% effective fill
    bridge_mass_g = solid_volume(bridge) * 1e-3 * 2.70 * 0.45      # 6061-T6 pocketed/ribbed aluminum (~45% solid)

    return {
        "step_file": step_path.name,
        "dome_apex_clearance_mm": DOME_CLEARANCE_MM,
        "saddle_radial_clearance_mm": round(SADDLE_BORE_R - ROOF_R, 2),
        "shoulder_contact_area_per_robot_mm2": round(shoulder_contact_area_mm2, 1),
        "saddle_est_mass_g": round(saddle_mass_g, 1),
        "bridge_est_mass_g": round(bridge_mass_g, 1),
        "total_top_height_mm": TOP_PAD_Z,
        "static_dome_interference_mm3": round(static_dome_overlap, 4),
        "all_dynamic_checks_passed": all(c["pass"] for c in dynamic_checks),
        "dynamic_checks_count": len(dynamic_checks),
        "dynamic_checks": dynamic_checks,
    }


# ============================================================================
# 2. Quantitative Simplified Mechanics Solver (Uneven Ground, Slip, Tipping, Torque)
# ============================================================================
def solve_uneven_ground_2x2(
    cargo_mass_kg: float,
    bump_mm: float,
    k_pad_n_per_mm: float,
    k_frame_n_per_mm: float = 180.0,
):
    """Hyperstatic 4-wheel vertical load solver for a 2x2 unit over a single-wheel floor bump Δh.

    Model:
      - Rigid cargo rests on 4 equivalent vertical springs at (±160, ±160) mm:
        1 / k_eq = 1 / k_pad + 1 / k_frame (series stiffness of elastomer pad + tire/frame).
      - Floor height h = [bump_mm, 0, 0, 0] under wheel 1.
      - Equilibrium of rigid top deck (heave z0, roll rx, pitch ry) with non-negative wheel contact F_i >= 0.
      - Returns wheel loads F[0..3] (N), max magnet bending moment M_mag (N·m), and peel force F_peel (N).
    """
    g = 9.81
    total_w = (cargo_mass_kg + 4.0 * ROBOT_MASS_KG + 2.2) * g
    k_eq = 1.0 / (1.0 / k_pad_n_per_mm + 1.0 / k_frame_n_per_mm)
    h = np.array([bump_mm, 0.0, 0.0, 0.0], dtype=float)
    coords = np.array([[-160.0, -160.0], [-160.0, 160.0], [160.0, -160.0], [160.0, 160.0]])

    # Active-set solver for non-negative contact forces
    active = np.array([True, True, True, True])
    F = np.zeros(4)
    for _ in range(5):
        A = np.zeros((3, 3))
        b = np.zeros(3)
        for i in range(4):
            if not active[i]:
                continue
            xi, yi = coords[i]
            v = np.array([1.0, xi, yi])
            A += k_eq * np.outer(v, v)
            b += k_eq * h[i] * v
        b[0] -= total_w
        if np.linalg.cond(A) > 1e12:
            # Degenerate (<3 active wheels)
            F = np.where(active, total_w / max(1, active.sum()), 0.0)
            break
        sol = np.linalg.solve(A, b)
        z0, tx, ty = sol
        F_try = np.array([k_eq * (h[i] - (z0 + tx * coords[i, 0] + ty * coords[i, 1])) for i in range(4)])
        if np.all(F_try >= -1e-6):
            F = np.maximum(0.0, F_try)
            break
        # Drop most negative wheel (wheel lifts off ground -> unloaded!)
        drop = int(np.argmin(F_try))
        active[drop] = False
        F = np.maximum(0.0, F_try)

    # Diagonal twist load transferred across the 2x2 closed-loop magnetic frame:
    # Deviation from uniform load F_nom = total_w / 4 creates shear & bending across the 160 mm magnetic arm
    f_nom = total_w / 4.0
    delta_f = float(np.max(np.abs(F - f_nom)))
    # Two adjacent magnetic bridges share the twist shear from the bumped corner
    shear_per_mag = delta_f * 0.5
    # Bending moment at the Ø32 magnetic face (lever arm ~0.08 m from body wall to magnet face)
    m_mag_nm = shear_per_mag * 0.080
    # Equivalent peel force at Ø32 mm rim (r = 0.016 m): F_peel = M / (0.016 * 1.5)
    f_peel_n = m_mag_nm / 0.020
    return {
        "wheel_loads_N": [round(float(x), 1) for x in F],
        "max_wheel_load_N": round(float(np.max(F)), 1),
        "min_wheel_load_N": round(float(np.min(F)), 1),
        "load_imbalance_pct": round(float((np.max(F) - np.min(F)) / f_nom * 100.0), 1),
        "magnet_bending_Nm": round(m_mag_nm, 2),
        "magnet_peel_N": round(f_peel_n, 1),
        "magnet_safe": bool(f_peel_n < MAGNET_HOLD_N * 0.7),
    }


def run_mechanics_verification(shoulder_area_mm2: float):
    g = 9.81
    cases = []
    # Compare Hard Rigid Mount (k_pad = 2500 N/mm) vs 5 mm Shore 50A Elastomer Pad (k_pad = 35 N/mm)
    for cargo_kg in (20.0, 40.0, 60.0):
        for bump_mm in (0.0, 3.0, 5.0):
            rigid = solve_uneven_ground_2x2(cargo_kg, bump_mm, k_pad_n_per_mm=2500.0)
            compliant = solve_uneven_ground_2x2(cargo_kg, bump_mm, k_pad_n_per_mm=35.0)
            # Peak compressive stress on PETG flat shoulder (MPa = N / mm^2)
            sigma_compliant = compliant["max_wheel_load_N"] / shoulder_area_mm2
            # Braking anti-slip (a = 2.0 m/s^2)
            a_brake = 2.0
            sf_slide_pu = (0.75 * g) / a_brake
            sf_slide_bare_dome = (0.18 * g) / a_brake
            # Anti-tipping of 2x2 unit (wheelbase 320 mm -> half-span 160 mm, cargo CG at Z = 660 mm)
            cg_h = 0.66
            sf_tip = (0.160 * g) / (a_brake * cg_h)
            # Skid-steering torque per wheel (turning in place, μ_ground = 0.45 smooth indoor floor)
            # Each wheel at r = sqrt(160^2 + 160^2) = 226.3 mm from center; lateral skid force = μ * F_wheel
            f_wheel_avg = (cargo_kg + 4 * ROBOT_MASS_KG + 2.2) * g / 4.0
            t_wheel_skid = 0.45 * f_wheel_avg * (WHEEL_R / 1000.0) * 0.707
            t_motor_req = t_wheel_skid / BELT_RATIO
            cases.append({
                "cargo_kg_per_unit": cargo_kg,
                "spmt_dual_total_cargo_kg": cargo_kg * 2.0,
                "floor_bump_mm": bump_mm,
                "rigid_mount": rigid,
                "elastomer_5mm_mount": compliant,
                "petg_shoulder_stress_MPa": round(sigma_compliant, 3),
                "petg_yield_MPa": 45.0,
                "sf_slide_pu_2ms2": round(sf_slide_pu, 2),
                "sf_slide_bare_dome_2ms2": round(sf_slide_bare_dome, 2),
                "sf_tip_2ms2": round(sf_tip, 2),
                "skid_motor_torque_Nm": round(t_motor_req, 2),
                "motor_torque_margin": round(MOTOR_PEAK_NM / max(t_motor_req, 1e-4), 2),
            })

    return {
        "assumptions": {
            "robot_mass_kg": ROBOT_MASS_KG,
            "magnet_hold_N": MAGNET_HOLD_N,
            "elastomer_pad": "5 mm Shore 50A PU/Silicone (k_pad = 35 N/mm, mu = 0.75)",
            "bare_dome_mu": 0.18,
            "indoor_floor_skid_mu": 0.45,
            "belt_reduction": BELT_RATIO,
            "motor_peak_torque_Nm": MOTOR_PEAK_NM,
        },
        "cases": cases,
    }


def main():
    print("Running OCP simplified CAD + clearance verification...", flush=True)
    cad_res = run_cad_verification()
    print("Running simplified mechanics verification...", flush=True)
    mech_res = run_mechanics_verification(cad_res["shoulder_contact_area_per_robot_mm2"])

    report = {"cad": cad_res, "mechanics": mech_res}
    report_path = OUTPUT / "verification_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    # Build interactive HTML verification viewer
    tpl = (HERE / "viewer.html.in").read_text(encoding="utf-8")
    three = THREE_JS.read_text(encoding="utf-8")
    html = tpl.replace("/* THREE_BUNDLE */", three, 1)
    html = html.replace("/* REPORT_DATA */", json.dumps(report, ensure_ascii=False, separators=(",", ":")), 1)
    html_path = OUTPUT / "index.html"
    html_path.write_text(html, encoding="utf-8")

    print(f"STEP:   {OUTPUT / cad_res['step_file']}")
    print(f"Report: {report_path}")
    print(f"HTML:   {html_path} ({html_path.stat().st_size:,} bytes)")
    print(json.dumps({
        "dome_clearance_mm": cad_res["dome_apex_clearance_mm"],
        "shoulder_area_mm2": cad_res["shoulder_contact_area_per_robot_mm2"],
        "static_interference_mm3": cad_res["static_dome_interference_mm3"],
        "dynamic_checks_passed": cad_res["all_dynamic_checks_passed"],
        "case_40kg_5mm_bump": next(
            c for c in mech_res["cases"]
            if c["cargo_kg_per_unit"] == 40.0 and c["floor_bump_mm"] == 5.0
        ),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
