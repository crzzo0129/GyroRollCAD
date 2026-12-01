"""Verify GyroRoll R1B MuJoCo model against CAD inertia & analytical Lagrangian dynamics.

Checks:
  1. Model compilation, total mass, CoM, and composite inertia tensor vs CAD.
  2. Open-loop Pitch divergence rate vs analytical omega_np (~9.24 rad/s).
  3. Open-loop Roll divergence rate & toroidal crown contact shift (r_c=25 mm) vs analytical omega_nr (~5.64 rad/s).
  4. Timing belt equality constraints (N_w = 3.0, N_f = 2.0, left/right flywheel sync).
  5. Simultaneous 3D Pitch + Roll closed-loop LQR upright stabilization from (pitch=3 deg, roll=2 deg).
  6. Offscreen 3-view render -> mujoco/preview.png.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np
from scipy.linalg import solve_continuous_are
import mujoco

ROOT = Path(__file__).resolve().parents[2]
SCENE_XML = ROOT / "mujoco" / "scene.xml"
INERTIA_JSON = ROOT / "mujoco" / "inertia_summary.json"
DYNAMICS_JSON = ROOT / "src" / "dynamics" / "dynamics_results.json"
OUT_VERIFY_JSON = ROOT / "mujoco" / "verification_report.json"
OUT_PREVIEW_PNG = ROOT / "mujoco" / "preview.png"


def quat_to_euler_xyz(q: np.ndarray) -> tuple[float, float, float]:
    """Convert MuJoCo [w, x, y, z] quaternion to intrinsic ZYX (roll, pitch, yaw) radians."""
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)

    sinp = 2.0 * (w * y - z * x)
    pitch = math.asin(max(-1.0, min(1.0, sinp)))

    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    return roll, pitch, yaw


def euler_to_quat(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Convert (roll, pitch, yaw) radians to MuJoCo [w, x, y, z] quaternion."""
    cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
    cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
    cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
    return np.array([
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    ], dtype=float)


def fit_cosh_rate(times: np.ndarray, angles: np.ndarray, eq_angle: float = 0.0) -> float:
    """Fit (angle(t) - eq_angle) = (angle(0) - eq_angle) * cosh(omega * t) via 1D golden-section search."""
    shifted = angles - eq_angle
    a0 = float(shifted[0])
    if abs(a0) < 1e-8:
        return 0.0

    def loss(w: float) -> float:
        pred = a0 * np.cosh(w * times)
        return float(np.mean((shifted - pred) ** 2))

    lo, hi = 1.0, 20.0
    gr = (math.sqrt(5.0) - 1.0) / 2.0
    for _ in range(60):
        c = hi - gr * (hi - lo)
        d = lo + gr * (hi - lo)
        if loss(c) < loss(d):
            hi = d
        else:
            lo = c
    return 0.5 * (lo + hi)


def set_upright_pose(model: mujoco.MjModel, data: mujoco.MjData, roll: float = 0.0, pitch: float = 0.0):
    """Place robot on ground with toroidal crown tangent to Z=0 at given (roll, pitch)."""
    mujoco.mj_resetData(model, data)
    # Toroidal crown: rolling by `roll` about +X lifts wheel center to z = r_c + R_m * cos(roll),
    # and shifts wheel center y = -r_c * roll. Chassis origin is at (0, 0, -R_w) in wheel-centered offset.
    # For small angles, chassis origin z_0 keeps lowest tire point right at z = 0:
    r_c, r_m, r_w = 0.025, 0.0625, 0.0875
    # In chassis frame, wheel center is at (0, 0, R_w). After rotating chassis by (roll, pitch),
    # wheel center world z relative to chassis origin is R_w * cos(roll) * cos(pitch).
    # Lowest point of toroidal crown is r_c + R_m * cos(roll) below wheel center.
    z_wheel_target = r_c + r_m * math.cos(roll)
    z_chassis = z_wheel_target - r_w * math.cos(roll) * math.cos(pitch)
    data.qpos[0:3] = [0.0, 0.0, z_chassis]
    data.qpos[3:7] = euler_to_quat(roll, pitch, 0.0)
    mujoco.mj_forward(model, data)


def main() -> None:
    model = mujoco.MjModel.from_xml_path(str(SCENE_XML))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    inertia_ref = json.loads(INERTIA_JSON.read_text(encoding="utf-8"))
    dyn_ref = json.loads(DYNAMICS_JSON.read_text(encoding="utf-8"))

    # 1. Mass, CoM, and composite locked inertia verification
    mj_mass = float(np.sum(model.body_mass))
    ref_mass = float(inertia_ref["total_locked"]["mass_kg"])
    chassis_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "chassis")
    mj_com = data.subtree_com[chassis_id].copy()
    ref_com = np.array(inertia_ref["total_locked"]["com_world_m"])

    # Full mass matrix M at nominal upright pose (first 6x6 is freejoint at chassis origin = O_g)
    M_full = np.zeros((model.nv, model.nv))
    if hasattr(data, "qM"):
        mujoco.mj_fullM(model, M_full, data.qM)
    else:
        mujoco.mj_fullM(model, data, M_full)
    # Freejoint rotational block M[3:6, 3:6] is composite inertia about chassis origin (0, 0, 0) = O_g
    mj_I_Og = M_full[3:6, 3:6].copy()
    mj_I_com = mj_I_Og - mj_mass * (np.dot(mj_com, mj_com) * np.eye(3) - np.outer(mj_com, mj_com))
    ref_I_com = np.array(inertia_ref["total_locked"]["I_com_kg_m2"])
    I_err_max = float(np.max(np.abs(mj_I_com - ref_I_com)))

    print("=== 1. Mass, CoM & Composite Inertia Verification ===")
    print(f"  Mass: MuJoCo={mj_mass:.6f} kg vs CAD={ref_mass:.6f} kg (err={abs(mj_mass-ref_mass):.2e} kg)")
    print(f"  CoM : MuJoCo={[round(x*1000,3) for x in mj_com]} mm vs CAD={[round(x*1000,3) for x in ref_com]} mm")
    print(f"  I_com diag: MuJoCo={[round(mj_I_com[i,i],6) for i in range(3)]} vs CAD={[round(ref_I_com[i,i],6) for i in range(3)]}")
    print(f"  Max |M[3:6,3:6] - I_CAD_com| = {I_err_max:.2e} kg*m^2")
    assert abs(mj_mass - ref_mass) < 1e-5
    assert np.linalg.norm(mj_com - ref_com) < 1e-5
    assert I_err_max < 1e-5

    # Joint & actuator indices
    j_w = model.joint("wheel_joint").qposadr[0]
    j_wm = model.joint("wheel_motor_joint").qposadr[0]
    j_fl = model.joint("flywheel_left_joint").qposadr[0]
    j_fr = model.joint("flywheel_right_joint").qposadr[0]
    j_fm = model.joint("flywheel_motor_joint").qposadr[0]
    v_w = model.joint("wheel_joint").dofadr[0]
    v_fl = model.joint("flywheel_left_joint").dofadr[0]

    # 2. Open-loop Pitch divergence rate test (account for static CoM x-offset equilibrium angle!)
    p_nom = dyn_ref["nominal_params"]
    pitch_eq = -float(ref_com[0]) / float(p_nom["l_b"])  # body leans slightly +X so CoM sits over axle
    roll_eq = float(ref_com[1]) / float(p_nom["h_c"])    # +roll moves CoM toward -Y, so eq is y_com / h_c
    set_upright_pose(model, data, roll=roll_eq, pitch=pitch_eq + 0.03)
    ts_p, thetas = [], []
    for _ in range(180):
        mujoco.mj_step(model, data)
        _, pitch, _ = quat_to_euler_xyz(data.qpos[3:7])
        ts_p.append(data.time)
        thetas.append(pitch)
    omega_p_mj = fit_cosh_rate(np.array(ts_p), np.array(thetas), eq_angle=pitch_eq)
    omega_p_ref = float(dyn_ref["pitch_linear"]["omega_np_rad_s"])
    belt_w_err = abs(data.qpos[j_wm] - 3.0 * data.qpos[j_w])

    # 3. Open-loop Roll divergence rate & toroidal rolling contact test
    set_upright_pose(model, data, roll=roll_eq + 0.03, pitch=pitch_eq)
    ts_r, phis, ys = [], [], []
    for _ in range(250):
        mujoco.mj_step(model, data)
        roll, _, _ = quat_to_euler_xyz(data.qpos[3:7])
        ts_r.append(data.time)
        phis.append(roll)
        wheel_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "wheel")
        ys.append(float(data.xpos[wheel_id, 1]))
    omega_r_mj = fit_cosh_rate(np.array(ts_r), np.array(phis), eq_angle=roll_eq)
    omega_r_ref = float(max(abs(p) for p in dyn_ref["roll_linear"]["open_loop_poles"]))
    # Check toroidal crown rolling: wheel center y_w(phi) = -r_c * phi - R_m * sin(phi) ~ -R_w * phi,
    # while contact point y_c(phi) = -r_c * phi. Let's check actual contact point shift!
    contact_y_shift_per_rad = None
    if data.ncon > 0:
        cy = float(data.contact[0].pos[1])
        contact_y_shift_per_rad = cy / (phis[-1] - phis[0]) if abs(phis[-1] - phis[0]) > 1e-3 else 0.0

    print("\n=== 2. Open-Loop Natural Frequency Verification ===")
    print(f"  Pitch omega_np: MuJoCo={omega_p_mj:.3f} rad/s vs Analytical={omega_p_ref:.3f} rad/s "
          f"(diff={100*(omega_p_mj-omega_p_ref)/omega_p_ref:+.2f}%)")
    print(f"  Roll  omega_nr: MuJoCo={omega_r_mj:.3f} rad/s vs Analytical={omega_r_ref:.3f} rad/s "
          f"(diff={100*(omega_r_mj-omega_r_ref)/omega_r_ref:+.2f}%)")
    print(f"  Wheel belt constraint error |q_wm - 3*q_w| = {belt_w_err:.2e} rad")

    # 4. Simultaneous Pitch + Roll LQR upright balance verification
    A_p = np.array(dyn_ref["pitch_linear"]["A"])
    B_p = np.array(dyn_ref["pitch_linear"]["B"]).reshape(4, 1)
    Q_p = np.diag([200.0, 20.0, 15.0, 8.0])
    R_p = np.array([[1.0]])
    P_p = solve_continuous_are(A_p, B_p, Q_p, R_p)
    K_p = (np.linalg.inv(R_p) @ B_p.T @ P_p).ravel()  # outputs tau_w (wheel torque); motor torque = tau_w / 3.0

    A_r = np.array(dyn_ref["roll_linear"]["A"])
    B_r = np.array(dyn_ref["roll_linear"]["B"]).reshape(3, 1)
    Q_r = np.diag([400.0, 25.0, 0.02])
    R_r = np.array([[0.5]])
    P_r = solve_continuous_are(A_r, B_r, Q_r, R_r)
    K_r = (np.linalg.inv(R_r) @ B_r.T @ P_r).ravel()  # outputs tau_f (flywheel torque); motor torque = tau_f / 2.0

    set_upright_pose(model, data, roll=math.radians(2.0), pitch=math.radians(3.0))
    max_belt_w, max_belt_fl, max_belt_fr = 0.0, 0.0, 0.0
    max_tau_wm, max_tau_fm = 0.0, 0.0
    r_w = 0.0875

    for _ in range(3000):  # 3.0 seconds at 1000 Hz
        roll, pitch, _ = quat_to_euler_xyz(data.qpos[3:7])
        # Body-frame angular velocity from freejoint qvel[3:6]
        wx, wy, _ = float(data.qvel[3]), float(data.qvel[4]), float(data.qvel[5])
        xw = r_w * (pitch + float(data.qpos[j_w]))
        vxw = r_w * (wy + float(data.qvel[v_w]))
        omega_f = float(data.qvel[v_fl])

        x_p = np.array([pitch, wy, xw, vxw])
        tau_w_cmd = float(-K_p @ x_p)
        tau_wm_cmd = np.clip(tau_w_cmd / 3.0, -1.8, 1.8)

        x_r = np.array([roll, wx, omega_f])
        tau_f_cmd = float(-K_r @ x_r)
        tau_fm_cmd = np.clip(tau_f_cmd / 2.0, -1.6, 1.6)

        data.ctrl[0] = tau_wm_cmd
        data.ctrl[1] = tau_fm_cmd
        mujoco.mj_step(model, data)

        max_tau_wm = max(max_tau_wm, abs(tau_wm_cmd))
        max_tau_fm = max(max_tau_fm, abs(tau_fm_cmd))
        max_belt_w = max(max_belt_w, abs(data.qpos[j_wm] - 3.0 * data.qpos[j_w]))
        max_belt_fl = max(max_belt_fl, abs(data.qpos[j_fm] - 2.0 * data.qpos[j_fl]))
        max_belt_fr = max(max_belt_fr, abs(data.qpos[j_fm] - 2.0 * data.qpos[j_fr]))

    final_roll, final_pitch, final_yaw = quat_to_euler_xyz(data.qpos[3:7])
    final_fly_rpm = float(data.qvel[v_fl]) * 60.0 / (2.0 * math.pi)
    lqr_ok = (
        abs(math.degrees(final_pitch - pitch_eq)) < 0.2
        and abs(math.degrees(final_roll - roll_eq)) < 0.2
    )

    print("\n=== 3. Closed-Loop 3D LQR Balance Test (Init: pitch=+3.0 deg, roll=+2.0 deg, 3.0 s) ===")
    print(f"  Final Pitch={math.degrees(final_pitch):+.4f} deg, Roll={math.degrees(final_roll):+.4f} deg, "
          f"Flywheel={final_fly_rpm:+.1f} RPM -> {'PASS' if lqr_ok else 'FAIL'}")
    print(f"  Peak Motor Torques: DD9015={max_tau_wm:.3f} Nm (<=1.8), M6C12={max_tau_fm:.3f} Nm (<=1.6)")
    print(f"  Max Belt Constraint Errors: wheel={max_belt_w:.2e}, fly_L={max_belt_fl:.2e}, fly_R={max_belt_fr:.2e} rad")

    # 5. Offscreen 3-view render -> mujoco/preview.png
    render_ok = False
    try:
        from PIL import Image
        set_upright_pose(model, data, roll=0.0, pitch=0.0)
        renderer = mujoco.Renderer(model, height=480, width=540)
        imgs = []
        for cam in ("iso_front", "side_left", "iso_rear"):
            renderer.update_scene(data, camera=cam)
            imgs.append(renderer.render())
        renderer.close()
        combined = np.concatenate(imgs, axis=1)
        Image.fromarray(combined).save(OUT_PREVIEW_PNG)
        render_ok = True
        print(f"\n=== 4. Rendered 3-view MuJoCo preview -> {OUT_PREVIEW_PNG} ===")
    except Exception as exc:
        print(f"\n[WARN] Offscreen render skipped: {exc}")

    report = {
        "mass_kg_mujoco": round(mj_mass, 6),
        "mass_kg_cad": round(ref_mass, 6),
        "com_mm_mujoco": [round(x * 1000.0, 3) for x in mj_com],
        "com_mm_cad": [round(x * 1000.0, 3) for x in ref_com],
        "max_inertia_tensor_error_kg_m2": I_err_max,
        "pitch_omega_np_mujoco_rad_s": round(omega_p_mj, 4),
        "pitch_omega_np_analytical_rad_s": round(omega_p_ref, 4),
        "pitch_omega_error_pct": round(100.0 * (omega_p_mj - omega_p_ref) / omega_p_ref, 2),
        "roll_omega_nr_mujoco_rad_s": round(omega_r_mj, 4),
        "roll_omega_nr_analytical_rad_s": round(omega_r_ref, 4),
        "roll_omega_error_pct": round(100.0 * (omega_r_mj - omega_r_ref) / omega_r_ref, 2),
        "lqr_3d_balance_pass": lqr_ok,
        "lqr_final_pitch_deg": round(math.degrees(final_pitch), 4),
        "lqr_final_roll_deg": round(math.degrees(final_roll), 4),
        "lqr_peak_dd9015_torque_Nm": round(max_tau_wm, 3),
        "lqr_peak_m6c12_torque_Nm": round(max_tau_fm, 3),
        "max_belt_constraint_err_rad": {
            "wheel_3to1": max_belt_w,
            "flywheel_left_2to1": max_belt_fl,
            "flywheel_right_2to1": max_belt_fr,
        },
        "preview_rendered": render_ok,
    }
    OUT_VERIFY_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    assert lqr_ok, "Closed-loop 3D LQR balance test did not converge!"


if __name__ == "__main__":
    main()
