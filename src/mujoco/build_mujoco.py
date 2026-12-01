"""Build an accurate MuJoCo MJCF model from the latest GyroRoll R1B Flat-Top CAD.

Reads:
  - cad/magnetic_flat/GyroRoll_R1B_magnetic_flat.step
  - cad/magnetic_flat/mass_properties.json

Generates:
  - mujoco/gyroroll_r1b.xml      (standalone robot MJCF, include-ready)
  - mujoco/scene.xml             (ready-to-simulate scene with floor, lights, cameras)
  - mujoco/meshes/*.stl          (binary STL visual meshes in meters + exact convex toroidal tire collision mesh)
  - mujoco/inertia_summary.json  (complete 7-body mass, CoM, full 3x3 inertia & principal moments)

Kinematic structure (ground-contact frame: +X forward, +Y left, +Z up, Z=0 at tire contact):
  1. chassis               (freejoint; fixed frame, cabin, electronics, front/left/right docks, motor stators)
  2. ├── wheel             (hinge Y at (0, 0, 0.0875); 1:1 rolling wheel + 60T pulley + axle)
  3. ├── wheel_motor_rotor (hinge Y at (0, -0.028644, 0.255916); coupled 3:1 to wheel, incl. DD9015 outer rotor)
  4. ├── flywheel_left     (hinge X at (0, -0.090, 0.184057); coupled 1:2 to flywheel_motor_rotor)
  5. ├── flywheel_right    (hinge X at (0, +0.090, 0.184057); coupled 1:2 to flywheel_motor_rotor)
  6. ├── flywheel_motor_rotor (hinge X at (0, 0, 0.1975); shared 20T shaft + M6C12 outer rotor)
  7. └── rear_head         (hinge Z at (-0.128, 0, 0.2925), limited +-30 deg; articulated rear P34/18 magnet head)
"""

from __future__ import annotations

import json
import math
import struct
import sys
from pathlib import Path
import numpy as np

from OCP.BRep import BRep_Tool
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED
from OCP.TopExp import TopExp_Explorer
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "dynamics"))
import extract_inertia as ei  # noqa: E402

STEP_PATH = ei.STEP_PATH
MASS_JSON_PATH = ei.MASS_JSON_PATH
GROUND_Z_MM = ei.GROUND_Z_MM

OUT_DIR = ROOT / "mujoco"
MESH_DIR = OUT_DIR / "meshes"

# Motor outer-rotor bell inertia estimates (transferred from chassis stator+rotor solid to rotor body)
I_DD9015_SPIN = 2.8e-4  # kg*m^2 about Y (outer rotor bell ~180 g, r ~ 40 mm)
I_M6C12_SPIN = 1.0e-4   # kg*m^2 about X (outer rotor bell ~105 g, r ~ 31 mm)

# Tire geometry (m)
R_W = 0.0875   # outer wheel radius
R_C = 0.0250   # toroidal crown radius
R_M = R_W - R_C  # 0.0625 m major radius


def write_binary_stl(path: Path, triangles: list[tuple[np.ndarray, np.ndarray, np.ndarray]]) -> None:
    """Write a list of (v0, v1, v2) triangles (each shape (3,)) as binary STL."""
    path.parent.mkdir(parents=True, exist_ok=True)
    header = b"GyroRoll R1B MuJoCo Mesh (SI meters)".ljust(80, b"\x00")
    buf = bytearray()
    buf.extend(header)
    buf.extend(struct.pack("<I", len(triangles)))
    for v0, v1, v2 in triangles:
        n = np.cross(v1 - v0, v2 - v0)
        norm = float(np.linalg.norm(n))
        if norm > 1e-12:
            n = n / norm
        else:
            n = np.array([0.0, 0.0, 1.0])
        buf.extend(struct.pack(
            "<12fH",
            float(n[0]), float(n[1]), float(n[2]),
            float(v0[0]), float(v0[1]), float(v0[2]),
            float(v1[0]), float(v1[1]), float(v1[2]),
            float(v2[0]), float(v2[1]), float(v2[2]),
            0,
        ))
    path.write_bytes(bytes(buf))


def tessellate_shapes_to_stl(
    shapes: list,
    origin_m: np.ndarray,
    out_path: Path,
    deflection_mm: float = 0.45,
) -> int:
    """Tessellate OCP shapes (mm) into a single binary STL in meters relative to origin_m."""
    tris: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    ox, oy, oz = float(origin_m[0]), float(origin_m[1]), float(origin_m[2])
    for shape in shapes:
        BRepMesh_IncrementalMesh(shape, deflection_mm, False, 0.35, True)
        exp = TopExp_Explorer(shape, TopAbs_FACE)
        while exp.More():
            face = TopoDS.Face_s(exp.Current())
            loc = TopLoc_Location()
            tri = BRep_Tool.Triangulation_s(face, loc)
            if tri is not None:
                trsf = loc.Transformation()
                rev = face.Orientation() == TopAbs_REVERSED
                n_nodes = tri.NbNodes()
                verts = np.empty((n_nodes, 3), dtype=np.float64)
                for i in range(1, n_nodes + 1):
                    p = tri.Node(i).Transformed(trsf)
                    verts[i - 1, 0] = p.X() * 0.001 - ox
                    verts[i - 1, 1] = p.Y() * 0.001 - oy
                    verts[i - 1, 2] = (p.Z() - GROUND_Z_MM) * 0.001 - oz
                for t_idx in range(1, tri.NbTriangles() + 1):
                    i1, i2, i3 = tri.Triangle(t_idx).Get()
                    if rev:
                        i2, i3 = i3, i2
                    v0, v1, v2 = verts[i1 - 1], verts[i2 - 1], verts[i3 - 1]
                    if np.linalg.norm(np.cross(v1 - v0, v2 - v0)) > 1e-14:
                        tris.append((v0, v1, v2))
            exp.Next()
    write_binary_stl(out_path, tris)
    return len(tris)


def generate_toroidal_tire_collision_stl(
    out_path: Path,
    r_major: float = R_M,
    r_crown: float = R_C,
    n_theta: int = 96,
    n_phi: int = 20,
) -> int:
    """Generate an exact strictly-convex toroidal crown mesh for smooth roll/pitch ground contact.

    Wheel spin axis is +Y. Outer crown spans u in [-pi/2, +pi/2]:
      r(u) = r_major + r_crown * cos(u)
      y(u) = r_crown * sin(u)
      x(theta, u) = r(u) * cos(theta)
      z(theta, u) = r(u) * sin(theta)
    Closed with flat circular side caps at y = +-r_crown (purely convex hull!).
    """
    thetas = np.linspace(0.0, 2.0 * math.pi, n_theta, endpoint=False)
    us = np.linspace(-0.5 * math.pi, 0.5 * math.pi, n_phi + 1)

    rings = []
    for u in us:
        rad = r_major + r_crown * math.cos(u)
        y = r_crown * math.sin(u)
        ring = np.stack([rad * np.cos(thetas), np.full_like(thetas, y), rad * np.sin(thetas)], axis=1)
        rings.append(ring)

    tris: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    # Side surface quads -> 2 triangles each (outward normal)
    for j in range(n_phi):
        r0 = rings[j]
        r1 = rings[j + 1]
        for i in range(n_theta):
            i_next = (i + 1) % n_theta
            p00, p01 = r0[i], r0[i_next]
            p10, p11 = r1[i], r1[i_next]
            # Check outward orientation relative to origin
            c_mid = 0.25 * (p00 + p01 + p10 + p11)
            n = np.cross(p01 - p00, p10 - p00)
            if np.dot(n, c_mid) >= 0:
                tris.append((p00, p01, p11))
                tris.append((p00, p11, p10))
            else:
                tris.append((p00, p11, p01))
                tris.append((p00, p10, p11))

    # Flat cap at y = -r_crown (normal -Y)
    c_neg = np.array([0.0, -r_crown, 0.0])
    r_neg = rings[0]
    for i in range(n_theta):
        i_next = (i + 1) % n_theta
        v0, v1, v2 = c_neg, r_neg[i], r_neg[i_next]
        if np.cross(v1 - v0, v2 - v0)[1] < 0:
            tris.append((v0, v1, v2))
        else:
            tris.append((v0, v2, v1))

    # Flat cap at y = +r_crown (normal +Y)
    c_pos = np.array([0.0, +r_crown, 0.0])
    r_pos = rings[-1]
    for i in range(n_theta):
        i_next = (i + 1) % n_theta
        v0, v1, v2 = c_pos, r_pos[i], r_pos[i_next]
        if np.cross(v1 - v0, v2 - v0)[1] > 0:
            tris.append((v0, v1, v2))
        else:
            tris.append((v0, v2, v1))

    write_binary_stl(out_path, tris)
    return len(tris)


def check_physical_inertia(name: str, I: np.ndarray) -> np.ndarray:
    """Validate positive definiteness & triangle inequality for MuJoCo fullinertia."""
    I_sym = 0.5 * (I + I.T)
    eigvals = np.linalg.eigvalsh(I_sym)
    if np.any(eigvals <= 0):
        raise ValueError(f"{name}: non-positive inertia eigenvalues {eigvals}")
    if eigvals[0] + eigvals[1] < eigvals[2] - 1e-12:
        raise ValueError(f"{name}: inertia violates triangle inequality {eigvals}")
    return eigvals


def fmt_vec(v, prec: int = 6) -> str:
    return " ".join(f"{float(x):.{prec}f}" for x in v)


def fmt_fullinertia(I: np.ndarray) -> str:
    """MuJoCo fullinertia order: Ixx Iyy Izz Ixy Ixz Iyz."""
    vals = [I[0, 0], I[1, 1], I[2, 2], I[0, 1], I[0, 2], I[1, 2]]
    return " ".join(f"{float(v):.8e}" for v in vals)


def classify_visual_bucket(body_name: str, group: str, part_name: str) -> str:
    if body_name == "chassis":
        if group in ("roof", "door"):
            return "chassis_roof"
        if "电磁铁" in part_name and "紧固件" not in part_name:
            return "chassis_magnets"
        if group == "dock":
            return "chassis_docks"
        if group in ("electronics", "drive", "flyDrive"):
            return "chassis_electronics"
        return "chassis_frame"
    if body_name == "wheel":
        if "橡胶胎" in part_name:
            return "wheel_tire_visual"
        return "wheel_hub_visual"
    if body_name == "rear_head":
        if "电磁铁" in part_name and "紧固件" not in part_name:
            return "rear_head_magnet"
        return "rear_head_arm"
    return body_name


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    MESH_DIR.mkdir(parents=True, exist_ok=True)

    mp = json.loads(MASS_JSON_PATH.read_text(encoding="utf-8"))
    rows = mp["after"]["rows"]
    step_items = ei.load_step_shapes(STEP_PATH)

    cad_rows = [r for r in rows if r["part"] != "紧固件与零散线束预算"]
    budget_rows = [r for r in rows if r["part"] == "紧固件与零散线束预算"]
    if len(step_items) != len(cad_rows):
        raise RuntimeError(f"Mismatch: {len(step_items)} STEP solids vs {len(cad_rows)} JSON rows")

    json_coms = [
        np.array([
            r["center_mm"][0] / 1000.0,
            r["center_mm"][1] / 1000.0,
            (r["center_mm"][2] - GROUND_Z_MM) / 1000.0,
        ])
        for r in cad_rows
    ]
    unmatched = set(range(len(cad_rows)))

    bodies_parts: dict[str, list[dict]] = {
        "chassis": [],
        "wheel": [],
        "wheel_motor_rotor": [],
        "flywheel_left": [],
        "flywheel_right": [],
        "flywheel_motor_rotor": [],
        "rear_head": [],
    }
    visual_shapes: dict[str, list] = {}
    imu_pos_m = np.array([0.0, 0.0, 0.25])

    for step_name, shape in step_items:
        com_m, _ = ei.shape_inertia_at_com(shape, 1.0)
        best_idx = None
        best_score = float("inf")
        for idx in unmatched:
            d = float(np.linalg.norm(com_m - json_coms[idx]))
            score = d - (1e-6 if cad_rows[idx]["part"] == step_name else 0.0)
            if score < best_score:
                best_score = score
                best_idx = idx
        actual_dist = float(np.linalg.norm(com_m - json_coms[best_idx]))
        if actual_dist > 1e-3:
            raise RuntimeError(f"CoM mismatch for '{step_name}': {actual_dist*1000:.3f} mm")
        unmatched.remove(best_idx)
        row = cad_rows[best_idx]
        mass_kg = row["mass_g"] / 1000.0
        com_m, I_com = ei.shape_inertia_at_com(shape, mass_kg)

        if row["part"].startswith("IMU"):
            imu_pos_m = com_m.copy()

        cat = ei.classify_part(row["group"], row["part"])
        if cat == "wheel_rotor":
            body = "wheel"
        elif cat == "wheel_motor_rotor":
            body = "wheel_motor_rotor"
        elif cat == "flywheel_rotor":
            body = "flywheel_left" if com_m[1] < 0 else "flywheel_right"
        elif cat == "flywheel_motor_rotor":
            body = "flywheel_motor_rotor"
        elif row["group"] == "rearHead":
            body = "rear_head"
        else:
            body = "chassis"

        bodies_parts[body].append({
            "group": row["group"],
            "part": row["part"],
            "mass_kg": mass_kg,
            "com_m": com_m,
            "I_com": I_com,
        })
        bucket = classify_visual_bucket(body, row["group"], row["part"])
        visual_shapes.setdefault(bucket, []).append(shape)

    # Add synthetic fastener/harness budget to chassis
    for br in budget_rows:
        m = br["mass_g"] / 1000.0
        c = np.array([
            br["center_mm"][0] / 1000.0,
            br["center_mm"][1] / 1000.0,
            (br["center_mm"][2] - GROUND_Z_MM) / 1000.0,
        ])
        bodies_parts["chassis"].append({
            "group": br["group"],
            "part": br["part"],
            "mass_kg": m,
            "com_m": c,
            "I_com": (2.0 / 5.0) * m * (0.05 ** 2) * np.eye(3),
        })

    # Aggregate raw CAD inertia per body
    agg = {b: ei.aggregate_parts(parts) for b, parts in bodies_parts.items()}

    # Transfer physical 3D motor outer-rotor bell tensors from chassis to motor rotor bodies
    # so locked-rotor total inertia equals CAD full_robot inertia to machine precision,
    # AND every motor rotor body satisfies MuJoCo's strict 3D triangle inequality.
    I_dd9015_bell = np.diag([0.55 * I_DD9015_SPIN, I_DD9015_SPIN, 0.55 * I_DD9015_SPIN])
    I_m6c12_bell = np.diag([I_M6C12_SPIN, 0.55 * I_M6C12_SPIN, 0.55 * I_M6C12_SPIN])

    I_wm = np.array(agg["wheel_motor_rotor"]["I_com"]) + I_dd9015_bell
    I_fm = np.array(agg["flywheel_motor_rotor"]["I_com"]) + I_m6c12_bell
    I_ch = np.array(agg["chassis"]["I_com"]) - I_dd9015_bell - I_m6c12_bell

    agg["wheel_motor_rotor"]["I_com"] = I_wm.tolist()
    agg["flywheel_motor_rotor"]["I_com"] = I_fm.tolist()
    agg["chassis"]["I_com"] = I_ch.tolist()

    # Validate all 7 body inertia tensors
    body_origins = {
        "chassis": np.array([0.0, 0.0, 0.0]),
        "wheel": np.array([0.0, 0.0, R_W]),
        "wheel_motor_rotor": np.array([0.0, -0.028644, (258.41593192302366 - GROUND_Z_MM) / 1000.0]),
        "flywheel_left": np.array([0.0, -0.090, (186.55658289631478 - GROUND_Z_MM) / 1000.0]),
        "flywheel_right": np.array([0.0, +0.090, (186.55658289631478 - GROUND_Z_MM) / 1000.0]),
        "flywheel_motor_rotor": np.array([0.0, 0.0, (200.0 - GROUND_Z_MM) / 1000.0]),
        "rear_head": np.array([-0.128, 0.0, (295.0 - GROUND_Z_MM) / 1000.0]),
    }

    summary = {"units": {"mass": "kg", "length": "m", "inertia": "kg*m^2"}, "bodies": {}}
    total_mass = 0.0
    total_com_num = np.zeros(3)
    for b, data in agg.items():
        I_mat = np.array(data["I_com"])
        eigs = check_physical_inertia(b, I_mat)
        com_world = np.array(data["com_m"])
        com_local = com_world - body_origins[b]
        total_mass += data["mass_kg"]
        total_com_num += data["mass_kg"] * com_world
        summary["bodies"][b] = {
            "body_origin_world_m": body_origins[b].tolist(),
            "mass_kg": data["mass_kg"],
            "com_world_m": com_world.tolist(),
            "com_local_m": com_local.tolist(),
            "I_com_kg_m2": I_mat.tolist(),
            "principal_moments_kg_m2": eigs.tolist(),
            "part_count": len(bodies_parts[b]),
        }

    total_com = total_com_num / total_mass
    I_total_com = np.zeros((3, 3))
    for b, data in agg.items():
        r = np.array(data["com_m"]) - total_com
        I_total_com += ei.parallel_axis_shift(np.array(data["I_com"]), data["mass_kg"], r)

    summary["total_locked"] = {
        "mass_kg": total_mass,
        "com_world_m": total_com.tolist(),
        "I_com_kg_m2": I_total_com.tolist(),
        "I_ground_contact_Og_kg_m2": ei.parallel_axis_shift(I_total_com, total_mass, total_com).tolist(),
    }
    summary["imu_site_world_m"] = imu_pos_m.tolist()
    (OUT_DIR / "inertia_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # Export visual STL meshes in each body's local frame (meters)
    bucket_to_body = {
        "chassis_frame": "chassis",
        "chassis_roof": "chassis",
        "chassis_docks": "chassis",
        "chassis_magnets": "chassis",
        "chassis_electronics": "chassis",
        "wheel_tire_visual": "wheel",
        "wheel_hub_visual": "wheel",
        "wheel_motor_rotor": "wheel_motor_rotor",
        "flywheel_left": "flywheel_left",
        "flywheel_right": "flywheel_right",
        "flywheel_motor_rotor": "flywheel_motor_rotor",
        "rear_head_arm": "rear_head",
        "rear_head_magnet": "rear_head",
    }
    print("Exporting visual & collision STL meshes (meters)...", flush=True)
    for bucket, body in bucket_to_body.items():
        shapes = visual_shapes.get(bucket, [])
        if not shapes:
            raise RuntimeError(f"Empty visual mesh bucket: {bucket}")
        n_tri = tessellate_shapes_to_stl(shapes, body_origins[body], MESH_DIR / f"{bucket}.stl")
        print(f"  {bucket:24s}: {len(shapes):3d} solids -> {n_tri:6d} tris", flush=True)

    n_tire = generate_toroidal_tire_collision_stl(MESH_DIR / "wheel_tire_collision.stl")
    print(f"  {'wheel_tire_collision':24s}: exact convex torus (96x20) -> {n_tire:6d} tris", flush=True)

    # Helper to format <inertial> element
    def inertial_xml(body: str, indent: str = "      ") -> str:
        d = summary["bodies"][body]
        return (
            f'{indent}<inertial pos="{fmt_vec(d["com_local_m"])}" '
            f'mass="{d["mass_kg"]:.6f}" '
            f'fullinertia="{fmt_fullinertia(np.array(d["I_com_kg_m2"]))}"/>'
        )

    # Generate mujoco/gyroroll_r1b.xml (standalone include-ready robot model)
    robot_xml = f"""<!--
  GyroRoll R1B (Flat-Top 4-Way Magnetic) — High-Fidelity MuJoCo MJCF Model
  Auto-generated by src/mujoco/build_mujoco.py from:
    - cad/magnetic_flat/GyroRoll_R1B_magnetic_flat.step (181 CAD solids)
    - cad/magnetic_flat/mass_properties.json (5.4883 kg total)

  Coordinate frame (ground-contact frame, SI units):
    +X: forward (flywheel & M6C12 spin axis)
    +Y: left    (rolling wheel & DD9015 spin axis)
    +Z: upward  (yaw axis; Z=0 at nominal tire contact point)

  Actuators (motor shaft torques, N*m):
    - wheel_motor    : SteadyWin DD9015-1, +-1.8 N*m -> +-5.4 N*m at wheel (N_w = 3.0)
    - flywheel_motor : MAD M6C12 150KV,    +-1.6 N*m -> +-3.2 N*m at dual flywheels (N_f = 2.0)
-->
<mujoco model="gyroroll_r1b_magnetic_flat">
  <compiler angle="radian" meshdir="meshes" autolimits="true"/>

  <option timestep="0.001" gravity="0 0 -9.81" integrator="implicitfast" cone="elliptic" impratio="10">
    <flag warmstart="enable"/>
  </option>

  <default>
    <default class="visual">
      <geom type="mesh" contype="0" conaffinity="0" group="2"/>
    </default>
    <default class="collision_chassis">
      <geom contype="2" conaffinity="1" group="3" friction="0.6 0.005 0.0001" rgba="0.8 0.3 0.2 0.25"/>
    </default>
    <default class="collision_wheel">
      <geom contype="4" conaffinity="1" group="3" condim="4"
            friction="1.0 0.005 0.0005" solref="0.004 1.0" solimp="0.95 0.99 0.001"
            rgba="0.15 0.15 0.15 0.35"/>
    </default>
  </default>

  <asset>
    <!-- Visual materials -->
    <material name="mat_frame" rgba="0.314 0.490 0.569 1"/>
    <material name="mat_roof" rgba="0.369 0.553 0.631 1"/>
    <material name="mat_dock" rgba="0.259 0.380 0.463 1"/>
    <material name="mat_magnet" rgba="0.616 0.671 0.698 1"/>
    <material name="mat_electronics" rgba="0.220 0.290 0.340 1"/>
    <material name="mat_tire" rgba="0.130 0.135 0.145 1"/>
    <material name="mat_metal" rgba="0.740 0.770 0.800 1"/>
    <material name="mat_flywheel" rgba="0.820 0.680 0.340 1"/>

    <!-- Visual STL meshes (SI meters, body-local frames) -->
    <mesh name="m_chassis_frame" file="chassis_frame.stl"/>
    <mesh name="m_chassis_roof" file="chassis_roof.stl"/>
    <mesh name="m_chassis_docks" file="chassis_docks.stl"/>
    <mesh name="m_chassis_magnets" file="chassis_magnets.stl"/>
    <mesh name="m_chassis_electronics" file="chassis_electronics.stl"/>
    <mesh name="m_wheel_tire_visual" file="wheel_tire_visual.stl"/>
    <mesh name="m_wheel_hub_visual" file="wheel_hub_visual.stl"/>
    <mesh name="m_wheel_motor_rotor" file="wheel_motor_rotor.stl"/>
    <mesh name="m_flywheel_left" file="flywheel_left.stl"/>
    <mesh name="m_flywheel_right" file="flywheel_right.stl"/>
    <mesh name="m_flywheel_motor_rotor" file="flywheel_motor_rotor.stl"/>
    <mesh name="m_rear_head_arm" file="rear_head_arm.stl"/>
    <mesh name="m_rear_head_magnet" file="rear_head_magnet.stl"/>

    <!-- Exact convex toroidal crown tire collision mesh (R_m=62.5 mm, r_c=25.0 mm) -->
    <mesh name="m_wheel_tire_collision" file="wheel_tire_collision.stl"/>
  </asset>

  <worldbody>
    <body name="chassis" pos="0 0 0">
      <freejoint name="root"/>
{inertial_xml("chassis")}

      <!-- Visual meshes -->
      <geom name="vis_chassis_frame" class="visual" mesh="m_chassis_frame" material="mat_frame"/>
      <geom name="vis_chassis_roof" class="visual" mesh="m_chassis_roof" material="mat_roof"/>
      <geom name="vis_chassis_docks" class="visual" mesh="m_chassis_docks" material="mat_dock"/>
      <geom name="vis_chassis_magnets" class="visual" mesh="m_chassis_magnets" material="mat_magnet"/>
      <geom name="vis_chassis_electronics" class="visual" mesh="m_chassis_electronics" material="mat_electronics"/>

      <!-- Simplified chassis collision primitives (for tip-over & obstacle contact; no self-collision with wheel) -->
      <geom name="col_upper_cabin" class="collision_chassis" type="box" pos="0 0 0.3515" size="0.090 0.077 0.046"/>
      <geom name="col_fork_left" class="collision_chassis" type="box" pos="0 -0.052 0.215" size="0.068 0.008 0.090"/>
      <geom name="col_fork_right" class="collision_chassis" type="box" pos="0 0.052 0.215" size="0.068 0.008 0.090"/>
      <geom name="col_dock_front" class="collision_chassis" type="box" pos="0.125 0 0.2925" size="0.035 0.024 0.020"/>
      <geom name="col_dock_left" class="collision_chassis" type="box" pos="0 -0.118 0.2925" size="0.024 0.042 0.020"/>
      <geom name="col_dock_right" class="collision_chassis" type="box" pos="0 0.118 0.2925" size="0.024 0.042 0.020"/>

      <!-- Sensor & docking sites -->
      <site name="imu_site" pos="{fmt_vec(imu_pos_m)}" size="0.008" rgba="0.9 0.2 0.2 0.9"/>
      <site name="payload_deck" pos="0 0 0.3975" size="0.010" rgba="0.2 0.8 0.4 0.7"/>
      <site name="dock_front" pos="0.160 0 0.2925" size="0.008" rgba="0.2 0.6 1.0 0.8"/>
      <site name="dock_left" pos="0 -0.160 0.2925" size="0.008" rgba="0.2 0.6 1.0 0.8"/>
      <site name="dock_right" pos="0 0.160 0.2925" size="0.008" rgba="0.2 0.6 1.0 0.8"/>

      <!-- 1. Main Rolling Wheel (1:1 about +Y) -->
      <body name="wheel" pos="{fmt_vec(body_origins['wheel'])}">
        <joint name="wheel_joint" type="hinge" axis="0 1 0" damping="0.002"/>
{inertial_xml("wheel", "        ")}
        <geom name="vis_wheel_tire" class="visual" mesh="m_wheel_tire_visual" material="mat_tire"/>
        <geom name="vis_wheel_hub" class="visual" mesh="m_wheel_hub_visual" material="mat_metal"/>
        <geom name="col_wheel_tire" class="collision_wheel" type="mesh" mesh="m_wheel_tire_collision"/>
      </body>

      <!-- 2. Wheel Motor Rotor (DD9015-1 + 20T pulley, coupled 3:1 to wheel_joint) -->
      <body name="wheel_motor_rotor" pos="{fmt_vec(body_origins['wheel_motor_rotor'])}">
        <joint name="wheel_motor_joint" type="hinge" axis="0 1 0" damping="0.0005"/>
{inertial_xml("wheel_motor_rotor", "        ")}
        <geom name="vis_wheel_motor_rotor" class="visual" mesh="m_wheel_motor_rotor" material="mat_metal"/>
      </body>

      <!-- 3. Left Reaction Flywheel (Ø100 + 40T pulley, coupled 1:2 to flywheel_motor_joint) -->
      <body name="flywheel_left" pos="{fmt_vec(body_origins['flywheel_left'])}">
        <joint name="flywheel_left_joint" type="hinge" axis="1 0 0" damping="0.0002"/>
{inertial_xml("flywheel_left", "        ")}
        <geom name="vis_flywheel_left" class="visual" mesh="m_flywheel_left" material="mat_flywheel"/>
      </body>

      <!-- 4. Right Reaction Flywheel (Ø100 + 40T pulley, coupled 1:2 to flywheel_motor_joint) -->
      <body name="flywheel_right" pos="{fmt_vec(body_origins['flywheel_right'])}">
        <joint name="flywheel_right_joint" type="hinge" axis="1 0 0" damping="0.0002"/>
{inertial_xml("flywheel_right", "        ")}
        <geom name="vis_flywheel_right" class="visual" mesh="m_flywheel_right" material="mat_flywheel"/>
      </body>

      <!-- 5. Flywheel Motor Shared Drive Shaft (M6C12 outer rotor + dual 20T pulleys) -->
      <body name="flywheel_motor_rotor" pos="{fmt_vec(body_origins['flywheel_motor_rotor'])}">
        <joint name="flywheel_motor_joint" type="hinge" axis="1 0 0" damping="0.0002"/>
{inertial_xml("flywheel_motor_rotor", "        ")}
        <geom name="vis_flywheel_motor_rotor" class="visual" mesh="m_flywheel_motor_rotor" material="mat_metal"/>
      </body>

      <!-- 6. Articulated Rear Magnetic Head (+-30 deg yaw about Z at X=-128 mm) -->
      <body name="rear_head" pos="{fmt_vec(body_origins['rear_head'])}">
        <joint name="rear_head_joint" type="hinge" axis="0 0 1"
               limited="true" range="-0.523599 0.523599" damping="0.01" frictionloss="0.005"/>
{inertial_xml("rear_head", "        ")}
        <geom name="vis_rear_head_arm" class="visual" mesh="m_rear_head_arm" material="mat_dock"/>
        <geom name="vis_rear_head_magnet" class="visual" mesh="m_rear_head_magnet" material="mat_magnet"/>
        <geom name="col_rear_head" class="collision_chassis" type="box" pos="-0.016 0 0" size="0.018 0.024 0.020"/>
        <site name="dock_rear" pos="-0.032 0 0" size="0.008" rgba="0.2 0.6 1.0 0.8"/>
      </body>
    </body>
  </worldbody>

  <equality>
    <!-- HTD 3M timing belt constraints (open belt: motor and driven pulley spin in SAME direction) -->
    <!-- wheel_motor_joint = 3.0 * wheel_joint (20T -> 60T, N_w = 3.0) -->
    <joint name="wheel_belt_ratio" joint1="wheel_motor_joint" joint2="wheel_joint"
           polycoef="0 3.0 0 0 0" solref="0.002 1" solimp="0.99 0.999 0.0001"/>
    <!-- flywheel_motor_joint = 2.0 * flywheel_left_joint (20T -> 40T, N_f = 2.0) -->
    <joint name="flywheel_left_belt_ratio" joint1="flywheel_motor_joint" joint2="flywheel_left_joint"
           polycoef="0 2.0 0 0 0" solref="0.002 1" solimp="0.99 0.999 0.0001"/>
    <!-- flywheel_motor_joint = 2.0 * flywheel_right_joint (20T -> 40T, N_f = 2.0) -->
    <joint name="flywheel_right_belt_ratio" joint1="flywheel_motor_joint" joint2="flywheel_right_joint"
           polycoef="0 2.0 0 0 0" solref="0.002 1" solimp="0.99 0.999 0.0001"/>
  </equality>

  <actuator>
    <!-- Direct motor-shaft torques matching real SteadyWin DD9015-1 and MAD M6C12 150KV limits -->
    <motor name="wheel_motor" joint="wheel_motor_joint" gear="1" ctrllimited="true" ctrlrange="-1.8 1.8"/>
    <motor name="flywheel_motor" joint="flywheel_motor_joint" gear="1" ctrllimited="true" ctrlrange="-1.6 1.6"/>
  </actuator>

  <sensor>
    <framequat name="imu_quat" objtype="site" objname="imu_site"/>
    <gyro name="imu_gyro" site="imu_site"/>
    <accelerometer name="imu_accel" site="imu_site"/>
    <jointpos name="wheel_pos" joint="wheel_joint"/>
    <jointvel name="wheel_vel" joint="wheel_joint"/>
    <jointpos name="wheel_motor_pos" joint="wheel_motor_joint"/>
    <jointvel name="wheel_motor_vel" joint="wheel_motor_joint"/>
    <jointpos name="flywheel_left_pos" joint="flywheel_left_joint"/>
    <jointvel name="flywheel_left_vel" joint="flywheel_left_joint"/>
    <jointpos name="flywheel_right_pos" joint="flywheel_right_joint"/>
    <jointvel name="flywheel_right_vel" joint="flywheel_right_joint"/>
    <jointpos name="flywheel_motor_pos" joint="flywheel_motor_joint"/>
    <jointvel name="flywheel_motor_vel" joint="flywheel_motor_joint"/>
    <jointpos name="rear_head_pos" joint="rear_head_joint"/>
    <jointvel name="rear_head_vel" joint="rear_head_joint"/>
  </sensor>
</mujoco>
"""
    (OUT_DIR / "gyroroll_r1b.xml").write_text(robot_xml, encoding="utf-8")

    scene_xml = """<!--
  GyroRoll R1B Flat-Top — Ready-to-Run MuJoCo Simulation Scene
  Launch interactive viewer:
    python -m mujoco.viewer --mjcf=mujoco/scene.xml
-->
<mujoco model="gyroroll_r1b_scene">
  <include file="gyroroll_r1b.xml"/>

  <statistic center="0 0 0.22" extent="0.65"/>

  <visual>
    <headlight diffuse="0.65 0.65 0.65" ambient="0.32 0.32 0.32" specular="0.15 0.15 0.15"/>
    <rgba haze="0.15 0.25 0.35 1"/>
    <global azimuth="135" elevation="-20" offwidth="1280" offheight="960"/>
    <quality shadowsize="2048"/>
  </visual>

  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.88 0.92 0.96" rgb2="0.65 0.72 0.80" width="512" height="3072"/>
    <texture type="2d" name="groundplane" builtin="checker" mark="edge"
             rgb1="0.92 0.94 0.96" rgb2="0.84 0.87 0.90" markrgb="0.72 0.76 0.82"
             width="300" height="300"/>
    <material name="groundplane" texture="groundplane" texuniform="true" texrepeat="5 5" reflectance="0.12"/>
  </asset>

  <worldbody>
    <light pos="0.8 -0.8 2.2" dir="-0.3 0.3 -1" directional="true" castshadow="true"/>
    <light pos="-1.0 1.0 1.8" dir="0.4 -0.4 -1" directional="false" diffuse="0.35 0.35 0.38"/>
    <geom name="floor" size="0 0 0.05" type="plane" material="groundplane"
          contype="1" conaffinity="7" condim="4" friction="1.0 0.005 0.0005"/>
    <camera name="iso_front" pos="0.58 -0.52 0.42" xyaxes="0.67 0.74 0.0 -0.22 0.20 0.95"/>
    <camera name="side_left" pos="0.0 -0.78 0.25" xyaxes="1 0 0 0 0 1"/>
    <camera name="iso_rear" pos="-0.58 0.50 0.42" xyaxes="-0.65 -0.76 0.0 0.22 -0.19 0.96"/>
  </worldbody>
</mujoco>
"""
    (OUT_DIR / "scene.xml").write_text(scene_xml, encoding="utf-8")

    print("\n=== MuJoCo Model Built Successfully ===")
    print(f"Total mass: {total_mass:.6f} kg, CoM: {[round(x*1000, 3) for x in total_com]} mm")
    for b, d in summary["bodies"].items():
        I = np.array(d["I_com_kg_m2"])
        print(f"  {b:22s}: m={d['mass_kg']*1000:7.2f} g | "
              f"diag(I)=[{I[0,0]:.6f}, {I[1,1]:.6f}, {I[2,2]:.6f}] kg*m^2")
    print(f"Wrote: {OUT_DIR / 'gyroroll_r1b.xml'}")
    print(f"Wrote: {OUT_DIR / 'scene.xml'}")
    print(f"Wrote: {OUT_DIR / 'inertia_summary.json'}")


if __name__ == "__main__":
    main()
