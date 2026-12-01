"""Analytical dynamic modeling & linearization for GyroRoll R1B (Flat-Top 4-Way Magnetic).

Reads exact CAD mass/CoM/inertia tensors from robot_params.json (extracted from
cad/magnetic_flat/GyroRoll_R1B_magnetic_flat.step via extract_inertia.py).

Focuses on the physics & structure of the model (fast, pure analytical, <0.2 s):
  1. Pitch-Wheel 2-DOF Lagrangian matrices M_p(q), C_p(q, dq), G_p(q) & linearization (A_p, B_p)
  2. Roll-Flywheel 2-DOF Lagrangian matrices M_r(q), C_r(q, dq), G_r(q) with exact
     toroidal crown tire rolling kinematics (r_c = 25 mm) & linearization (A_r, B_r)
  3. Analytical open-loop poles, torque coupling efficiency, and momentum/torque bounds
  4. 3D gyroscopic cross-coupling & banked-turn steady-state equilibrium
  5. Payload & flywheel belt-ratio sensitivity (analytical, no slow ODE sweeps)
  6. Multi-robot coupled dynamics reduction (1x2, 4-robot T-shape, 2x2 closed-loop)
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
PARAMS_PATH = HERE / "robot_params.json"
OUT_RESULTS_PATH = HERE / "dynamics_results.json"
G = 9.81


def load_params() -> dict:
    return json.loads(PARAMS_PATH.read_text(encoding="utf-8"))


def make_variant_params(
    base: dict,
    payload_kg: float = 0.0,
    payload_h_above_deck: float = 0.06,
    N_f_override: float | None = None,
) -> dict:
    """Compute effective Pitch & Roll dynamic parameters for given payload and flywheel ratio."""
    geom = base["geometry"]
    act = base["actuators"]
    rot = base["rotors_spin_inertia"]

    R_w = geom["wheel_radius_R_w"]       # 0.0875 m
    r_c = geom["tire_crown_radius_r_c"]  # 0.0250 m
    R_m = geom["tire_major_radius_R_m"]  # 0.0625 m
    N_w = geom["wheel_drive_ratio_N_w"]  # 3.0
    N_f = N_f_override if N_f_override is not None else geom["flywheel_drive_ratio_N_f"]

    m_w = base["subsystems"]["wheel_rotor"]["mass_kg"]
    m_b0 = base["pitch_body_excluding_wheel_rotor"]["mass_kg"]
    com_b0 = np.array(base["pitch_body_excluding_wheel_rotor"]["com_m"])
    I_b0_com = np.array(base["pitch_body_excluding_wheel_rotor"]["I_com"])

    M0 = base["subsystems"]["full_robot"]["mass_kg"]
    com_0 = np.array(base["subsystems"]["full_robot"]["com_m"])
    I_0_com = np.array(base["full_robot_inertia_tensors"]["I_com"])

    z_pay = geom["flat_roof_z_above_ground"] + payload_h_above_deck
    com_pay = np.array([0.0, 0.0, z_pay])
    lx, ly, lz = 0.16, 0.13, 2.0 * payload_h_above_deck
    I_pay_com = np.diag([
        payload_kg * (ly**2 + lz**2) / 12.0,
        payload_kg * (lx**2 + lz**2) / 12.0,
        payload_kg * (lx**2 + ly**2) / 12.0,
    ])

    def combine(m1, c1, I1, m2, c2, I2):
        mt = m1 + m2
        ct = (m1 * c1 + m2 * c2) / mt
        r1 = c1 - ct
        r2 = c2 - ct
        It = (
            I1 + m1 * (np.dot(r1, r1) * np.eye(3) - np.outer(r1, r1))
            + I2 + m2 * (np.dot(r2, r2) * np.eye(3) - np.outer(r2, r2))
        )
        return mt, ct, It

    m_b, com_b, I_b_com = combine(m_b0, com_b0, I_b0_com, payload_kg, com_pay, I_pay_com)
    l_b = float(com_b[2] - R_w)

    M_tot, com_tot, I_tot_com = combine(M0, com_0, I_0_com, payload_kg, com_pay, I_pay_com)
    h_G = float(com_tot[2])
    h_c = h_G - r_c

    I_w_spin = rot["Iw_spin_cad"]
    I_wm_spin = rot["Iwm_spin_cad"] + act["wheel_motor"]["rotor_inertia_est_kg_m2"]
    I_w_eff = I_w_spin + (N_w ** 2) * I_wm_spin
    I_w_cross = I_w_spin + N_w * I_wm_spin

    I_f_spin = rot["If_total_spin_cad"]
    I_fm_spin = rot["Ifm_spin_cad"] + act["flywheel_motor"]["rotor_inertia_est_kg_m2"]
    I_f_eff = I_f_spin + (N_f ** 2) * I_fm_spin
    I_f_cross = I_f_spin + N_f * I_fm_spin

    I_b_yy = float(I_b_com[1, 1] - rot["Iwm_spin_cad"])
    I_r_xx_com_free = float(I_tot_com[0, 0] - (rot["If_total_spin_cad"] + rot["Ifm_spin_cad"]))
    I_r_xx_Og_free = I_r_xx_com_free + M_tot * (h_G ** 2)
    I_zz_com = float(I_tot_com[2, 2])

    tau_w_max = act["wheel_motor"]["peak_torque_motor_Nm"] * N_w
    omega_w_max = act["wheel_motor"]["max_rad_s_wheel"]
    tau_f_max = act["flywheel_motor"]["peak_torque_motor_Nm"] * N_f
    omega_f_noload = (act["flywheel_motor"]["no_load_rpm_motor"] / N_f) * 2.0 * math.pi / 60.0
    omega_f_max = 0.85 * omega_f_noload

    return {
        "payload_kg": payload_kg,
        "R_w": R_w, "r_c": r_c, "R_m": R_m,
        "N_w": N_w, "N_f": N_f,
        "m_w": m_w, "m_b": m_b, "M_tot": M_tot,
        "l_b": l_b, "h_G": h_G, "h_c": h_c,
        "I_b_yy": I_b_yy,
        "I_w_spin": I_w_spin, "I_wm_spin": I_wm_spin,
        "I_w_eff": I_w_eff, "I_w_cross": I_w_cross,
        "I_r_xx_com_free": I_r_xx_com_free, "I_r_xx_Og_free": I_r_xx_Og_free,
        "I_f_spin": I_f_spin, "I_fm_spin": I_fm_spin,
        "I_f_eff": I_f_eff, "I_f_cross": I_f_cross,
        "I_zz_com": I_zz_com,
        "tau_w_max": tau_w_max, "omega_w_max": omega_w_max,
        "tau_f_max": tau_f_max, "omega_f_max": omega_f_max,
    }


def pitch_matrices(p: dict, theta: float, dtheta: float):
    """Pitch-Wheel 2-DOF Lagrangian matrices for q_p = [theta, alpha_w]."""
    R, lb = p["R_w"], p["l_b"]
    Mtot, mb = p["M_tot"], p["m_b"]
    Ib, Iw, Iwm, Nw = p["I_b_yy"], p["I_w_spin"], p["I_wm_spin"], p["N_w"]
    ct, st = math.cos(theta), math.sin(theta)

    M11 = Mtot * R * R + mb * lb * lb + 2.0 * mb * R * lb * ct + Ib + Iw + Iwm
    M12 = Mtot * R * R + mb * R * lb * ct + Iw + Nw * Iwm
    M22 = Mtot * R * R + Iw + (Nw ** 2) * Iwm
    M = np.array([[M11, M12], [M12, M22]], dtype=float)
    C_vec = np.array([-mb * R * lb * st * dtheta**2, -mb * R * lb * st * dtheta**2], dtype=float)
    G_vec = np.array([-mb * G * lb * st, 0.0], dtype=float)
    return M, C_vec, G_vec


def pitch_linearize(p: dict):
    """Linearize Pitch-Wheel around upright equilibrium. State: x = [theta, dtheta, x_w, dx_w]."""
    M0, _, _ = pitch_matrices(p, 0.0, 0.0)
    Minv = np.linalg.inv(M0)
    dG = np.array([-p["m_b"] * G * p["l_b"], 0.0])
    Bq = np.array([0.0, 1.0])

    A_qa = np.zeros((4, 4))
    A_qa[0, 1] = 1.0
    A_qa[2, 3] = 1.0
    A_qa[1, 0], A_qa[3, 0] = -Minv @ dG

    B_qa = np.zeros((4, 1))
    B_qa[1, 0], B_qa[3, 0] = Minv @ Bq

    R = p["R_w"]
    T = np.array([
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [R,   0.0, R,   0.0],
        [0.0, R,   0.0, R  ],
    ])
    A = T @ A_qa @ np.linalg.inv(T)
    B = T @ B_qa
    return A, B, M0


def roll_matrices(p: dict, phi: float, dphi: float):
    """Roll-Flywheel 2-DOF Lagrangian matrices for q_r = [phi, alpha_f] with toroidal tire r_c."""
    Mtot, rc, hc = p["M_tot"], p["r_c"], p["h_c"]
    Ir_com, If, Ifm, Nf = p["I_r_xx_com_free"], p["I_f_spin"], p["I_fm_spin"], p["N_f"]
    cp, sp = math.cos(phi), math.sin(phi)

    M11 = Ir_com + Mtot * (rc * rc + hc * hc + 2.0 * rc * hc * cp) + If + Ifm
    M12 = If + Nf * Ifm
    M22 = If + (Nf ** 2) * Ifm
    M = np.array([[M11, M12], [M12, M22]], dtype=float)
    C_vec = np.array([-Mtot * rc * hc * sp * dphi**2, 0.0], dtype=float)
    G_vec = np.array([-Mtot * G * hc * sp, 0.0], dtype=float)
    return M, C_vec, G_vec


def roll_linearize(p: dict):
    """Linearize Roll-Flywheel around upright equilibrium. State: x = [phi, dphi, dalpha_f]."""
    M0, _, _ = roll_matrices(p, 0.0, 0.0)
    Minv = np.linalg.inv(M0)
    dG = np.array([-p["M_tot"] * G * p["h_c"], 0.0])
    Bq = np.array([0.0, 1.0])

    a_col = -Minv @ dG
    b_col = Minv @ Bq
    A = np.array([
        [0.0,      1.0, 0.0],
        [a_col[0], 0.0, 0.0],
        [a_col[1], 0.0, 0.0],
    ], dtype=float)
    B = np.array([[0.0], [b_col[0]], [b_col[1]]], dtype=float)
    return A, B, M0


def analytical_pitch_metrics(p: dict):
    A, B, M0 = pitch_linearize(p)
    eigs = sorted(float(np.real(e)) for e in np.linalg.eigvals(A))
    omega_np = max(eigs)
    # Static torque equilibrium: tau_w_max balances m_b * g * l_b * sin(theta)
    # Wait: at dd_theta = 0, from row 0 & row 1 of M0:
    # M12 * dd_alpha_w = m_b*g*l_b*sin(theta) and M22 * dd_alpha_w = tau_w
    # => max recoverable static-hold pitch angle: sin(theta_max) = (M12 / M22) * tau_w_max / (m_b * g * l_b)
    ratio = min(1.0, (M0[0, 1] / M0[1, 1]) * p["tau_w_max"] / (p["m_b"] * G * p["l_b"]))
    theta_max_deg = math.degrees(math.asin(ratio))
    # Max flat-ground longitudinal acceleration (without wheel slip, mu=0.8)
    a_max_torque = p["tau_w_max"] / (p["R_w"] * p["M_tot"])
    return {
        "M0": np.round(M0, 6).tolist(),
        "A": np.round(A, 4).tolist(),
        "B": np.round(B, 4).tolist(),
        "open_loop_poles": [round(e, 4) for e in eigs],
        "omega_np_rad_s": round(omega_np, 3),
        "tau_unstable_s": round(1.0 / omega_np, 4),
        "theta_max_torque_deg": round(theta_max_deg, 2),
        "a_max_torque_m_s2": round(a_max_torque, 2),
    }


def analytical_roll_metrics(p: dict):
    A, B, M0 = roll_linearize(p)
    eigs = sorted(float(np.real(e)) for e in np.linalg.eigvals(A))
    omega_nr = max(eigs)
    # Unstable mode impulse bound: phi_max_mom = (I_f_cross * omega_f_max) / (M0[0,0] * omega_nr)
    phi_max_mom_rad = (p["I_f_cross"] * p["omega_f_max"]) / (M0[0, 0] * omega_nr)
    # Torque coupling efficiency M12 / M22 (fraction of motor torque reacting on body vs rotor)
    coupling_eff = M0[0, 1] / M0[1, 1]
    eff_body_tau = coupling_eff * p["tau_f_max"]
    ratio = min(1.0, eff_body_tau / (p["M_tot"] * G * p["h_c"]))
    phi_max_torque_rad = math.asin(ratio)
    return {
        "M0": np.round(M0, 6).tolist(),
        "A": np.round(A, 4).tolist(),
        "B": np.round(B, 4).tolist(),
        "open_loop_poles": [round(e, 4) for e in eigs],
        "omega_nr_rad_s": round(omega_nr, 3),
        "tau_unstable_s": round(1.0 / omega_nr, 4),
        "toroidal_gravity_reduction_pct": round((p["r_c"] / p["h_G"]) * 100.0, 2),
        "torque_coupling_eff_M12_M22": round(coupling_eff, 4),
        "effective_body_torque_max_Nm": round(eff_body_tau, 3),
        "phi_max_momentum_deg": round(math.degrees(phi_max_mom_rad), 2),
        "phi_max_torque_deg": round(math.degrees(phi_max_torque_rad), 2),
        "bottleneck": "flywheel_angular_momentum" if phi_max_mom_rad < phi_max_torque_rad else "motor_torque",
    }


def analyze_3d_gyroscopic_and_turning(p: dict):
    omega_f_nom = 1000.0 * 2.0 * math.pi / 60.0
    H_f = p["I_f_cross"] * omega_f_nom
    v_nom = 1.0
    H_w = p["I_w_cross"] * (v_nom / p["R_w"])

    turns = []
    for v in (0.5, 1.0, 1.5):
        for R_turn in (1.0, 2.0):
            psi_dot = v / R_turn
            H_w_v = p["I_w_cross"] * (v / p["R_w"])
            rhs = (p["M_tot"] * (v * v / R_turn) * p["h_G"] + H_w_v * psi_dot) / (p["M_tot"] * G * p["h_c"])
            turns.append({
                "v_m_s": v, "R_turn_m": R_turn, "psi_dot_rad_s": round(psi_dot, 3),
                "bank_angle_phi_deg": round(math.degrees(math.asin(min(1.0, rhs))), 2),
                "wheel_gyro_roll_Nm": round(H_w_v * psi_dot, 4),
            })

    return {
        "flywheel_H_at_1000rpm_Nms": round(H_f, 4),
        "pitch_torque_per_1rads_yaw_at_1000rpm_Nm": round(H_f, 4),
        "yaw_torque_per_1rads_pitch_at_1000rpm_Nm": round(H_f, 4),
        "wheel_H_at_1ms_Nms": round(H_w, 4),
        "roll_torque_per_1rads_yaw_at_1ms_Nm": round(H_w, 4),
        "steady_banked_turns": turns,
    }


def analyze_coupled_configs(base: dict, p0: dict):
    U = base["geometry"]["coupled_axle_pitch_U"]
    I_zz_1x2 = 2.0 * (p0["I_zz_com"] + p0["M_tot"] * (U / 2.0) ** 2)
    M_yaw_1x2_max = (p0["tau_w_max"] / p0["R_w"]) * U
    M_4 = 4.0 * p0["M_tot"]
    F_2w = 2.0 * (p0["tau_w_max"] / p0["R_w"])
    F_4w = 4.0 * (p0["tau_w_max"] / p0["R_w"])
    return {
        "side_by_side_1x2": {
            "active_DOFs": "Pitch (倒立摆) + 平面 (v, psi_dot); Roll 机械锁死 (0 W 飞轮)",
            "track_width_m": U,
            "total_mass_kg": round(2.0 * p0["M_tot"], 3),
            "I_zz_kg_m2": round(I_zz_1x2, 4),
            "max_yaw_torque_Nm": round(M_yaw_1x2_max, 2),
            "max_yaw_accel_rad_s2": round(M_yaw_1x2_max / I_zz_1x2, 2),
        },
        "symmetric_T_4robot": {
            "active_DOFs": "平面差速 (v, psi_dot); Pitch & Roll 全锁死 (0 W 飞轮)",
            "active_motors": "2 / 8 (前排左右外轮)",
            "outer_track_width_m": round(2.0 * U, 3),
            "empty_mass_kg": round(M_4, 3),
            "max_accel_empty_m_s2": round(F_2w / M_4, 2),
            "max_accel_20kg_cargo_m_s2": round(F_2w / (M_4 + 20.0), 2),
        },
        "closed_loop_2x2": {
            "active_DOFs": "平面刚性板 (滑移转向); Pitch, Roll & 后置 Yaw 全锁死",
            "active_motors": "4 / 8 (四主轮)",
            "max_accel_40kg_cargo_m_s2": round(F_4w / (M_4 + 40.0), 2),
        },
    }


def main():
    base = load_params()
    p0 = make_variant_params(base, payload_kg=0.0)
    pitch0 = analytical_pitch_metrics(p0)
    roll0 = analytical_roll_metrics(p0)

    sweep = []
    for N_f_val, label in [(2.0, "20T→40T (N_f=2.0, 当前磁吸版)"), (1.0, "24T→24T (N_f=1.0, 原1:1比)")]:
        for pay in (0.0, 2.0, 5.0):
            pv = make_variant_params(base, payload_kg=pay, N_f_override=N_f_val)
            pm = analytical_pitch_metrics(pv)
            rm = analytical_roll_metrics(pv)
            sweep.append({
                "ratio_label": label,
                "N_f": N_f_val,
                "payload_kg": pay,
                "M_tot_kg": round(pv["M_tot"], 3),
                "h_G_mm": round(pv["h_G"] * 1000.0, 1),
                "omega_np_rad_s": pm["omega_np_rad_s"],
                "theta_max_torque_deg": pm["theta_max_torque_deg"],
                "omega_nr_rad_s": rm["omega_nr_rad_s"],
                "phi_max_momentum_deg": rm["phi_max_momentum_deg"],
                "phi_max_torque_deg": rm["phi_max_torque_deg"],
                "omega_f_max_rpm": round(pv["omega_f_max"] * 60.0 / (2.0 * math.pi), 0),
                "tau_f_max_Nm": round(pv["tau_f_max"], 2),
                "bottleneck": rm["bottleneck"],
            })

    gyro_3d = analyze_3d_gyroscopic_and_turning(p0)
    coupled = analyze_coupled_configs(base, p0)

    output = {
        "nominal_params": {k: (round(v, 6) if isinstance(v, float) else v) for k, v in p0.items()},
        "pitch_linear": pitch0,
        "roll_linear": roll0,
        "parametric_sweep": sweep,
        "gyro_3d_and_turning": gyro_3d,
        "coupled_formations": coupled,
    }
    OUT_RESULTS_PATH.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=== Pitch-Wheel Analytical Model (Empty) ===")
    print("  M0 =", pitch0["M0"])
    print("  Open-loop poles:", pitch0["open_loop_poles"], f"(tau_u = {pitch0['tau_unstable_s']} s)")
    print(f"  Static torque limit theta_max = {pitch0['theta_max_torque_deg']} deg, a_max = {pitch0['a_max_torque_m_s2']} m/s^2")
    print("\n=== Roll-Flywheel Analytical Model (Empty, N_f=2.0) ===")
    print("  M0 =", roll0["M0"])
    print("  Open-loop poles:", roll0["open_loop_poles"], f"(tau_u = {roll0['tau_unstable_s']} s)")
    print(f"  Toroidal tire gravity reduction: -{roll0['toroidal_gravity_reduction_pct']}%")
    print(f"  Torque coupling eff (M12/M22): {roll0['torque_coupling_eff_M12_M22']} -> eff body tau_max = {roll0['effective_body_torque_max_Nm']} Nm")
    print(f"  Analytical bounds: phi_max_momentum = {roll0['phi_max_momentum_deg']} deg, "
          f"phi_max_torque = {roll0['phi_max_torque_deg']} deg (bottleneck: {roll0['bottleneck']})")
    print("\n=== Parametric Sweep (Payload & Flywheel Ratio) ===")
    for row in sweep:
        print(f"  N_f={row['N_f']:.1f} | pay={row['payload_kg']:.0f}kg | M={row['M_tot_kg']:.2f}kg | "
              f"h_G={row['h_G_mm']:5.1f}mm | w_np={row['omega_np_rad_s']:.2f} | theta_max={row['theta_max_torque_deg']:5.1f}deg | "
              f"w_nr={row['omega_nr_rad_s']:.2f} | phi_mom={row['phi_max_momentum_deg']:4.2f}deg | "
              f"phi_tau={row['phi_max_torque_deg']:5.2f}deg ({row['bottleneck']})")
    print("\n=== 3D Gyroscopic Coupling ===")
    print(" ", {k: v for k, v in gyro_3d.items() if k != "steady_banked_turns"})
    print("\n=== Multi-Robot Coupled Reduction ===")
    print(json.dumps(coupled, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
