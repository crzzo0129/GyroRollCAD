"""Extract exact mass, CoM, and 3x3 inertia tensors from the R1B Flat-Top STEP assembly.

Reads:
  - cad/magnetic_flat/GyroRoll_R1B_magnetic_flat.step
  - cad/magnetic_flat/mass_properties.json

For every solid in the STEP file, computes its volume, centre of mass, and
3x3 inertia tensor (via OpenCascade BRepGProp.VolumeProperties_s), scales each
part's inertia tensor by (mass_from_json / geometric_volume), and aggregates
the exact rigid-body parameters for:
  1. Wheel rotor assembly (1:1 with wheel spin alpha_w about Y at (0, 0, R_w))
  2. Wheel motor-side rotor assembly (N_w = 3.0 speed ratio about Y at (0, 0, z_drive))
  3. Dual flywheel rotor assembly (1:1 with flywheel spin alpha_f about X at Y=+-90, Z=z_fly)
  4. Flywheel motor-side shared shaft assembly (N_f = 2.0 speed ratio about X at Y=0, Z=z_fly_motor)
  5. Stationary chassis / body assembly
  6. Full robot rigid assembly (all parts locked)

All output positions are in the GROUND-CONTACT frame (SI units: kg, m, kg*m^2):
  - Origin O_g at (0, 0, 0) on the ground directly beneath the wheel center
    (CAD Z_ground = WHEEL_Z - WHEEL_DIAMETER/2 = 90 - 87.5 = 2.5 mm, so z = (Z_cad - 2.5)/1000)
  - +X: forward (longitudinal, flywheel spin axis)
  - +Y: left (lateral, wheel spin axis)
  - +Z: upward (vertical, yaw axis)
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np

from OCP.BRepGProp import BRepGProp
from OCP.GProp import GProp_GProps
from OCP.STEPCAFControl import STEPCAFControl_Reader
from OCP.TCollection import TCollection_ExtendedString
from OCP.TDF import TDF_LabelSequence
from OCP.TDataStd import TDataStd_Name
from OCP.TDocStd import TDocStd_Document
from OCP.XCAFDoc import XCAFDoc_DocumentTool

ROOT = Path(__file__).resolve().parents[2]
STEP_PATH = ROOT / "cad" / "magnetic_flat" / "GyroRoll_R1B_magnetic_flat.step"
MASS_JSON_PATH = ROOT / "cad" / "magnetic_flat" / "mass_properties.json"
OUT_JSON_PATH = Path(__file__).resolve().parent / "robot_params.json"

GROUND_Z_MM = 2.5  # WHEEL_Z (90.0) - WHEEL_DIAMETER/2 (87.5)


def classify_part(group: str, name: str) -> str:
    """Classify each CAD part into its kinematic rotor/body subsystem."""
    # Wheel rotor (rotates 1:1 with rolling wheel about Y)
    if group == "wheel":
        if "外圈" in name or "密封圈" in name:
            return "chassis"
        return "wheel_rotor"
    if group == "drive":
        if "60T 从动轮" in name:
            return "wheel_rotor"
        if any(k in name for k in ("20T 主动轮", "输出法兰至20T", "6900轴承内圈")):
            return "wheel_motor_rotor"
        return "chassis"
    # Dual flywheel rotors (rotate 1:1 with flywheels about X)
    if group == "fly":
        if "外圈" in name or "密封圈" in name:
            return "chassis"
        return "flywheel_rotor"
    if group == "flyDrive":
        if "40T 从动带轮" in name:
            return "flywheel_rotor"
        if any(k in name for k in (
            "取力联轴件", "飞轮主动中间轴", "轴用挡圈", "20T 主动轮",
            "6900轴承内圈", "轴端磁铁"
        )):
            return "flywheel_motor_rotor"
        return "chassis"
    return "chassis"


def parallel_axis_shift(I_com: np.ndarray, mass: float, r: np.ndarray) -> np.ndarray:
    """Shift inertia tensor from CoM to a point displaced by r = com - ref."""
    r = np.asarray(r, dtype=float)
    return I_com + mass * (np.dot(r, r) * np.eye(3) - np.outer(r, r))


def load_step_shapes(step_path: Path):
    """Return list of (name, shape) for all leaf solids in the STEP assembly."""
    doc = TDocStd_Document(TCollection_ExtendedString("MDTV-XCAF"))
    reader = STEPCAFControl_Reader()
    reader.SetNameMode(True)
    if reader.ReadFile(str(step_path)) != 1 or not reader.Transfer(doc):
        raise RuntimeError(f"Failed to read {step_path}")
    st = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())

    def get_name(lbl) -> str:
        n = TDataStd_Name()
        return n.Get().ToExtString() if lbl.FindAttribute(TDataStd_Name.GetID_s(), n) else ""

    free = TDF_LabelSequence()
    st.GetFreeShapes(free)

    from OCP.TDF import TDF_Label
    from OCP.TopLoc import TopLoc_Location

    items = []

    def visit(lbl, parent_loc: TopLoc_Location):
        loc = parent_loc.Multiplied(st.GetLocation_s(lbl))
        ref_lbl = TDF_Label()
        target = ref_lbl if st.GetReferredShape_s(lbl, ref_lbl) else lbl
        if st.IsAssembly_s(target):
            sub = TDF_LabelSequence()
            st.GetComponents_s(target, sub)
            for idx in range(1, sub.Length() + 1):
                visit(sub.Value(idx), loc)
        else:
            name = get_name(lbl) or get_name(target)
            shape = st.GetShape_s(target)
            if not loc.IsIdentity():
                shape = shape.Moved(loc)
            items.append((name, shape))

    for i in range(1, free.Length() + 1):
        visit(free.Value(i), TopLoc_Location())
    return items


def shape_inertia_at_com(shape, mass_kg: float):
    """Compute (com_m_ground_frame, I_com_kg_m2) from an OCP shape scaled to mass_kg."""
    props = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape, props)
    vol_mm3 = abs(float(props.Mass()))
    c_mm = props.CentreOfMass()
    com_m = np.array([
        c_mm.X() / 1000.0,
        c_mm.Y() / 1000.0,
        (c_mm.Z() - GROUND_Z_MM) / 1000.0,
    ], dtype=float)

    if vol_mm3 <= 1e-12 or mass_kg <= 0.0:
        return com_m, np.zeros((3, 3), dtype=float)

    # MatrixOfInertia() returns inertia about CentreOfMass for unit density in mm^5
    mat = props.MatrixOfInertia()
    I_unit_mm5 = np.array([
        [mat.Value(1, 1), mat.Value(1, 2), mat.Value(1, 3)],
        [mat.Value(2, 1), mat.Value(2, 2), mat.Value(2, 3)],
        [mat.Value(3, 1), mat.Value(3, 2), mat.Value(3, 3)],
    ], dtype=float)
    # Scale: (mass_kg / vol_mm3) * 1e-6 (converting mm^2 to m^2)
    I_com_kg_m2 = I_unit_mm5 * (mass_kg / vol_mm3) * 1e-6
    # Symmetrize tiny numerical noise
    I_com_kg_m2 = 0.5 * (I_com_kg_m2 + I_com_kg_m2.T)
    return com_m, I_com_kg_m2


def aggregate_parts(parts_data):
    """Aggregate mass, CoM, and inertia tensor about aggregate CoM."""
    total_mass = sum(p["mass_kg"] for p in parts_data)
    if total_mass <= 0:
        return {"mass_kg": 0.0, "com_m": [0.0, 0.0, 0.0], "I_com": np.zeros((3, 3)).tolist()}
    com = sum(p["mass_kg"] * p["com_m"] for p in parts_data) / total_mass
    I_tot = np.zeros((3, 3), dtype=float)
    for p in parts_data:
        I_tot += parallel_axis_shift(p["I_com"], p["mass_kg"], p["com_m"] - com)
    return {
        "mass_kg": float(total_mass),
        "com_m": com.tolist(),
        "I_com": I_tot.tolist(),
    }


def main():
    mp = json.loads(MASS_JSON_PATH.read_text(encoding="utf-8"))
    rows = mp["after"]["rows"]
    step_items = load_step_shapes(STEP_PATH)

    # Expect 170 CAD parts + 1 synthetic budget row ("紧固件与零散线束预算")
    cad_rows = [r for r in rows if r["part"] != "紧固件与零散线束预算"]
    budget_rows = [r for r in rows if r["part"] == "紧固件与零散线束预算"]
    if len(step_items) != len(cad_rows):
        raise RuntimeError(f"Mismatch: {len(step_items)} STEP components vs {len(cad_rows)} JSON CAD rows")

    subsystems: dict[str, list[dict]] = {
        "wheel_rotor": [],
        "wheel_motor_rotor": [],
        "flywheel_rotor": [],
        "flywheel_motor_rotor": [],
        "chassis": [],
    }
    all_parts = []
    # Also track left vs right flywheel and articulated rear head separately
    fly_left = []
    fly_right = []
    rear_head = []
    chassis_fixed = []

    # Match each STEP solid 1-to-1 to its JSON row by nearest CoM (STEP is grouped by sub-assembly)
    unmatched_indices = set(range(len(cad_rows)))
    json_coms = [
        np.array([
            r["center_mm"][0] / 1000.0,
            r["center_mm"][1] / 1000.0,
            (r["center_mm"][2] - GROUND_Z_MM) / 1000.0,
        ])
        for r in cad_rows
    ]

    for step_name, shape in step_items:
        # Compute geometric CoM first (mass_kg=1.0 placeholder)
        com_m, _ = shape_inertia_at_com(shape, 1.0)
        # Prefer exact name match if available, otherwise nearest CoM
        best_idx = None
        best_dist = float("inf")
        for idx in unmatched_indices:
            d = float(np.linalg.norm(com_m - json_coms[idx]))
            # Slight tie-break bonus if name matches
            score = d - (1e-6 if cad_rows[idx]["part"] == step_name else 0.0)
            if score < best_dist:
                best_dist = score
                best_idx = idx
        actual_dist = float(np.linalg.norm(com_m - json_coms[best_idx]))
        if actual_dist > 1e-3:
            raise RuntimeError(
                f"CoM mismatch for STEP '{step_name}' -> JSON '{cad_rows[best_idx]['part']}': "
                f"dist={actual_dist*1000:.3f} mm"
            )
        unmatched_indices.remove(best_idx)
        row = cad_rows[best_idx]
        mass_kg = row["mass_g"] / 1000.0
        com_m, I_com = shape_inertia_at_com(shape, mass_kg)

        cat = classify_part(row["group"], row["part"])
        rec = {
            "group": row["group"],
            "part": row["part"],
            "category": cat,
            "mass_kg": mass_kg,
            "com_m": com_m,
            "I_com": I_com,
        }
        subsystems[cat].append(rec)
        all_parts.append(rec)
        if cat == "flywheel_rotor":
            if com_m[1] < 0:
                fly_left.append(rec)
            else:
                fly_right.append(rec)
        if cat == "chassis":
            if row["group"] == "rearHead":
                rear_head.append(rec)
            else:
                chassis_fixed.append(rec)

    # Add synthetic fastener/harness budget as a small sphere (r=50 mm) in chassis
    for br in budget_rows:
        m = br["mass_g"] / 1000.0
        c = np.array([
            br["center_mm"][0] / 1000.0,
            br["center_mm"][1] / 1000.0,
            (br["center_mm"][2] - GROUND_Z_MM) / 1000.0,
        ])
        I_sphere = (2.0 / 5.0) * m * (0.05 ** 2) * np.eye(3)
        rec = {
            "group": br["group"],
            "part": br["part"],
            "category": "chassis",
            "mass_kg": m,
            "com_m": c,
            "I_com": I_sphere,
        }
        subsystems["chassis"].append(rec)
        chassis_fixed.append(rec)
        all_parts.append(rec)

    agg = {k: aggregate_parts(v) for k, v in subsystems.items()}
    agg["full_robot"] = aggregate_parts(all_parts)
    agg["flywheel_left"] = aggregate_parts(fly_left)
    agg["flywheel_right"] = aggregate_parts(fly_right)
    agg["rear_head"] = aggregate_parts(rear_head)
    agg["chassis_fixed"] = aggregate_parts(chassis_fixed)

    # Compute exact spin-axis moments of inertia about each rotor's actual rotation axis!
    # 1. Wheel rotor spin axis: Y-axis passing through (0, y, 0.0875)
    wheel_axis_xz = np.array([0.0, 0.0, 0.0875])
    Iw_spin_cad = 0.0
    for p in subsystems["wheel_rotor"]:
        dx = p["com_m"][0] - wheel_axis_xz[0]
        dz = p["com_m"][2] - wheel_axis_xz[2]
        Iw_spin_cad += p["I_com"][1, 1] + p["mass_kg"] * (dx * dx + dz * dz)

    # 2. Wheel motor-side rotor spin axis: Y-axis passing through (0, y, (258.416-2.5)/1000)
    wheel_drive_z = (258.41593192302366 - GROUND_Z_MM) / 1000.0
    Iwm_spin_cad = 0.0
    for p in subsystems["wheel_motor_rotor"]:
        dx = p["com_m"][0]
        dz = p["com_m"][2] - wheel_drive_z
        Iwm_spin_cad += p["I_com"][1, 1] + p["mass_kg"] * (dx * dx + dz * dz)

    # 3. Dual flywheel spin axes: X-axis passing through (x, +-0.090, (186.6-2.5)/1000)
    fly_z = (186.6 - GROUND_Z_MM) / 1000.0
    If_left_spin_cad = 0.0
    for p in fly_left:
        dy = p["com_m"][1] - (-0.090)
        dz = p["com_m"][2] - fly_z
        If_left_spin_cad += p["I_com"][0, 0] + p["mass_kg"] * (dy * dy + dz * dz)
    If_right_spin_cad = 0.0
    for p in fly_right:
        dy = p["com_m"][1] - (+0.090)
        dz = p["com_m"][2] - fly_z
        If_right_spin_cad += p["I_com"][0, 0] + p["mass_kg"] * (dy * dy + dz * dz)
    If_total_spin_cad = If_left_spin_cad + If_right_spin_cad

    # 4. Flywheel motor shared shaft spin axis: X-axis passing through (x, 0, (200.0-2.5)/1000)
    fly_motor_z = (200.0 - GROUND_Z_MM) / 1000.0
    Ifm_spin_cad = 0.0
    for p in subsystems["flywheel_motor_rotor"]:
        dy = p["com_m"][1]
        dz = p["com_m"][2] - fly_motor_z
        Ifm_spin_cad += p["I_com"][0, 0] + p["mass_kg"] * (dy * dy + dz * dz)

    # Motor internal rotor inertia estimates (BLDC outer-rotor bells, not separated in supplier STEP)
    # DD9015-1: 534 g total, ~180 g outer rotor bell at mean radius ~40 mm -> 2.88e-4 kg*m^2
    I_dd9015_rotor_est = 2.8e-4
    # MAD M6C12: 257 g total, ~105 g outer rotor bell at mean radius ~31 mm -> 1.0e-4 kg*m^2
    I_m6c12_rotor_est = 1.0e-4

    N_w = 60.0 / 20.0  # 3.0
    N_f = 40.0 / 20.0  # 2.0

    # Body-locked vs decoupled inertia tensors for Pitch & Roll models
    # For Pitch (2-DOF: theta, alpha_w):
    #   Body = everything EXCEPT wheel_rotor (wheel_rotor mass moves with wheel axle;
    #   wheel_motor_rotor rotates at N_w * alpha_w relative to body).
    #   Let's compute body_pitch = all parts except wheel_rotor (and subtract wheel_motor_rotor spin I_yy)
    body_pitch_parts = [p for p in all_parts if p["category"] != "wheel_rotor"]
    agg_body_pitch = aggregate_parts(body_pitch_parts)

    # For Roll (2-DOF: phi, alpha_f):
    #   Full robot moves together in Roll EXCEPT the spin of the two flywheels (and motor shaft)
    #   about their own X-axes!
    #   So total Roll inertia about ground contact O_g with flywheels FREE (alpha_f independent):
    #   I_roll_free_Og = I_full_xx_Og - (If_total_spin_cad + Ifm_spin_cad)
    full_com = np.array(agg["full_robot"]["com_m"])
    full_mass = agg["full_robot"]["mass_kg"]
    I_full_com = np.array(agg["full_robot"]["I_com"])
    I_full_Og = parallel_axis_shift(I_full_com, full_mass, full_com)
    # About wheel center (0, 0, R_w)
    I_full_Ow = parallel_axis_shift(I_full_com, full_mass, full_com - np.array([0.0, 0.0, 0.0875]))
    # About toroidal crown center (0, 0, r_c = 0.025)
    I_full_Oc = parallel_axis_shift(I_full_com, full_mass, full_com - np.array([0.0, 0.0, 0.025]))

    # Effective reflected rotor inertias seen at wheel shaft (alpha_w) and flywheel shaft (alpha_f)
    Iw_eff_cad = Iw_spin_cad + (N_w ** 2) * Iwm_spin_cad
    Iw_eff_total = Iw_eff_cad + (N_w ** 2) * I_dd9015_rotor_est

    If_eff_cad = If_total_spin_cad + (N_f ** 2) * Ifm_spin_cad
    If_eff_total = If_eff_cad + (N_f ** 2) * I_m6c12_rotor_est

    # Angular momentum coupling term for flywheels:
    # Note: motor shaft spins in SAME direction as flywheels (open belt drive), at N_f * dot_alpha_f
    # So total angular momentum of flywheel drivetrain relative to body about +X:
    # H_f_rel = (If_total_spin_cad + N_f * (Ifm_spin_cad + I_m6c12_rotor_est)) * dot_alpha_f
    # Wait: let's check both kinetic energy coupling (M_12) and gyroscopic H_f!
    # Kinetic energy of motor rotor: 0.5 * I_m * (dot_phi + N_f * dot_alpha_f)^2
    #   -> M_{phi, phi} gets +I_m, M_{phi, alpha_f} gets +N_f * I_m, M_{alpha_f, alpha_f} gets +N_f^2 * I_m
    # Kinetic energy of flywheels: 0.5 * I_f * (dot_phi + dot_alpha_f)^2
    #   -> M_{phi, phi} gets +I_f, M_{phi, alpha_f} gets +I_f, M_{alpha_f, alpha_f} gets +I_f
    # Notice! The cross-coupling term is I_f_cross = If_total_spin_cad + N_f * (Ifm_spin_cad + I_m6c12_rotor_est)!
    If_cross_cad = If_total_spin_cad + N_f * Ifm_spin_cad
    If_cross_total = If_cross_cad + N_f * I_m6c12_rotor_est

    Iw_cross_cad = Iw_spin_cad + N_w * Iwm_spin_cad
    Iw_cross_total = Iw_cross_cad + N_w * I_dd9015_rotor_est

    result = {
        "model": "GyroRoll R1B Flat-Top 4-Way Magnetic (cad/magnetic_flat/GyroRoll_R1B_magnetic_flat.step)",
        "units": {"mass": "kg", "length": "m", "inertia": "kg*m^2", "torque": "N*m", "angle": "rad"},
        "geometry": {
            "wheel_radius_R_w": 0.0875,
            "tire_crown_radius_r_c": 0.025,
            "tire_major_radius_R_m": 0.0625,
            "tire_width": 0.050,
            "wheel_drive_ratio_N_w": N_w,
            "flywheel_drive_ratio_N_f": N_f,
            "flywheel_radius": 0.050,
            "flywheel_y_offset": 0.090,
            "flywheel_z_above_ground": round(fly_z, 5),
            "flywheel_motor_z_above_ground": round(fly_motor_z, 5),
            "wheel_motor_z_above_ground": round(wheel_drive_z, 5),
            "dock_face_offset_half_pitch": 0.160,
            "coupled_axle_pitch_U": 0.320,
            "dock_z_above_ground": (295.0 - GROUND_Z_MM) / 1000.0,
            "rear_yaw_pivot_x": -0.128,
            "rear_yaw_limit_deg": 30.0,
            "flat_roof_z_above_ground": (400.0 - GROUND_Z_MM) / 1000.0,
            "cad_ground_z_mm": GROUND_Z_MM,
        },
        "actuators": {
            "wheel_motor": {
                "name": "SteadyWin DD9015-1",
                "bus_voltage_V": 22.2,
                "peak_torque_motor_Nm": 1.8,
                "peak_torque_wheel_Nm": 1.8 * N_w,
                "max_rpm_motor": 600.0,
                "max_rad_s_wheel": (600.0 / N_w) * 2.0 * math.pi / 60.0,
                "rotor_inertia_est_kg_m2": I_dd9015_rotor_est,
            },
            "flywheel_motor": {
                "name": "MAD M6C12 EEE 150KV",
                "kv_rpm_per_V": 150.0,
                "bus_voltage_V": 22.2,
                "no_load_rpm_motor": 150.0 * 22.2,
                "max_rpm_flywheel_noload": (150.0 * 22.2) / N_f,
                "max_rad_s_flywheel_usable": 0.85 * ((150.0 * 22.2) / N_f) * 2.0 * math.pi / 60.0,
                "peak_torque_motor_Nm": 1.6,
                "peak_torque_flywheel_Nm": 1.6 * N_f,
                "rotor_inertia_est_kg_m2": I_m6c12_rotor_est,
            },
        },
        "subsystems": agg,
        "pitch_body_excluding_wheel_rotor": agg_body_pitch,
        "rotors_spin_inertia": {
            "Iw_spin_cad": Iw_spin_cad,
            "Iwm_spin_cad": Iwm_spin_cad,
            "Iw_eff_cad": Iw_eff_cad,
            "Iw_eff_total": Iw_eff_total,
            "Iw_cross_total": Iw_cross_total,
            "If_left_spin_cad": If_left_spin_cad,
            "If_right_spin_cad": If_right_spin_cad,
            "If_total_spin_cad": If_total_spin_cad,
            "Ifm_spin_cad": Ifm_spin_cad,
            "If_eff_cad": If_eff_cad,
            "If_eff_total": If_eff_total,
            "If_cross_total": If_cross_total,
        },
        "full_robot_inertia_tensors": {
            "I_com": I_full_com.tolist(),
            "I_ground_contact_Og": I_full_Og.tolist(),
            "I_wheel_center_Ow": I_full_Ow.tolist(),
            "I_crown_center_Oc": I_full_Oc.tolist(),
        },
    }

    OUT_JSON_PATH.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=== GyroRoll R1B Flat-Top Exact Inertia Extraction ===")
    print(f"Total mass: {full_mass:.4f} kg, CoM (ground frame): {[round(x*1000, 2) for x in full_com]} mm")
    for k in ("chassis", "wheel_rotor", "wheel_motor_rotor", "flywheel_rotor", "flywheel_motor_rotor"):
        s = agg[k]
        print(f"  {k:22s}: m = {s['mass_kg']*1000:7.1f} g, CoM = {[round(x*1000, 1) for x in s['com_m']]} mm")
    print(f"Full robot I_com diag [Ixx, Iyy, Izz]: {[round(I_full_com[i,i], 6) for i in range(3)]} kg*m^2")
    print(f"Full robot I_Og  diag [Ixx, Iyy, Izz]: {[round(I_full_Og[i,i], 6) for i in range(3)]} kg*m^2")
    print(f"Pitch body (excl. wheel_rotor): m_b = {agg_body_pitch['mass_kg']:.4f} kg, "
          f"l_b = {agg_body_pitch['com_m'][2] - 0.0875:.4f} m above axle, "
          f"I_b_yy_com = {agg_body_pitch['I_com'][1][1]:.6f} kg*m^2")
    print(f"Wheel spin I_w (CAD): {Iw_spin_cad:.6f}, reflected motor CAD+est: {Iw_eff_total:.6f} kg*m^2")
    print(f"Dual flywheels spin I_f (CAD L+R): {If_left_spin_cad:.6f} + {If_right_spin_cad:.6f} = {If_total_spin_cad:.6f} kg*m^2")
    print(f"Flywheel drivetrain I_f_eff (incl. N_f^2*I_m): {If_eff_total:.6f}, cross I_f_cross: {If_cross_total:.6f} kg*m^2")


if __name__ == "__main__":
    main()
