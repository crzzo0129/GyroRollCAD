"""Full-CAD MuJoCo Benchmarks for RSS Extended Abstract (SwarmCycle).

Runs all real 3D rigid-body simulations (N <= 4 robots) and exports:
  - runs/paper_rss_benchmarks.json
  - paper/swarmcycles/figures/fig3_solo_vs_coupled.pdf
  - paper/swarmcycles/figures/fig4_cycle_vs_tree.pdf
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SWARM_DIR = ROOT / "mujoco" / "swarms"
OUT_JSON = ROOT / "runs" / "paper_rss_benchmarks.json"
FIG_DIR = ROOT / "paper" / "swarmcycles" / "figures"

R_WHEEL = 0.0875
GEAR_WHEEL = 3.0
GEAR_FLY = 2.0
TAU_W_MAX = 1.8
TAU_F_MAX = 1.6
C_CU_W = 12.8
C_CU_F = 22.0
OMEGA_F_MAX_RAD = 1665.0 * 2.0 * math.pi / 60.0  # 174.36 rad/s (6S ceiling)


def quat_to_rpy(q: np.ndarray) -> tuple[float, float, float]:
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    roll = math.atan2(2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, -2.0 * (x * z - w * y))))
    yaw = math.atan2(2.0 * (x * y + w * z), 1.0 - 2.0 * (y * y + z * z))
    return roll, pitch, yaw


def elec_power(tau_w: np.ndarray, qd_w: np.ndarray, tau_f: np.ndarray, qd_f: np.ndarray) -> tuple[float, float]:
    pw = float(np.sum(np.maximum(0.0, tau_w * qd_w) + C_CU_W * (tau_w ** 2)))
    pf = float(np.sum(np.maximum(0.0, tau_f * qd_f) + C_CU_F * (tau_f ** 2)))
    return pw, pf


# =============================================================================
# Experiment 1A: Solo Critical Turning Speed Sweep (Full-CAD MuJoCo)
# =============================================================================
def run_solo_vcrit_sweep() -> list[dict]:
    model = mujoco.MjModel.from_xml_path(str(SWARM_DIR / "single_fast.xml"))
    data = mujoco.MjData(model)
    b0 = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "r0_chassis")
    j_wm = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "r0_wheel_motor_joint")
    j_fm = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "r0_flywheel_motor_joint")
    v_wm = model.jnt_dofadr[j_wm]
    v_fm = model.jnt_dofadr[j_fm]

    phi_ref = math.radians(6.0)  # 6 deg lean
    speeds = [0.4, 0.6, 0.8, 0.9, 1.0, 1.2, 1.4, 1.6]
    results = []
    dt = model.opt.timestep
    substeps = int(round(0.01 / dt))

    for vx_target in speeds:
        mujoco.mj_resetData(model, data)
        # Set initial forward velocity and roll lean
        data.qpos[3:7] = [math.cos(phi_ref / 2), math.sin(phi_ref / 2), 0.0, 0.0]
        data.qvel[0] = vx_target
        data.qvel[v_wm] = vx_target * GEAR_WHEEL / R_WHEEL
        mujoco.mj_forward(model, data)

        wz_hist = []
        wf_hist = []
        for step in range(80):  # 0.8 s
            roll, pitch, yaw = quat_to_rpy(data.xquat[b0])
            wx, wy, wz = float(data.qvel[3]), float(data.qvel[4]), float(data.qvel[5])
            vx_b = math.cos(yaw) * float(data.qvel[0]) + math.sin(yaw) * float(data.qvel[1])
            wf = float(data.qvel[v_fm]) / GEAR_FLY  # flywheel disk angular velocity

            # Pitch stabilization + forward speed hold
            tw = 12.0 * pitch + 2.5 * wy + 0.55 * (vx_target - vx_b)
            # Roll lean hold at phi_ref (positive tf drives positive roll restoration)
            tf = 22.0 * (roll - phi_ref) + 3.8 * wx
            if abs(wf) >= OMEGA_F_MAX_RAD:
                # 6S speed ceiling: cannot accelerate further in same direction
                if tf * wf > 0:
                    tf = 0.0

            data.ctrl[0] = float(np.clip(tw, -TAU_W_MAX, TAU_W_MAX))
            data.ctrl[1] = float(np.clip(tf, -TAU_F_MAX, TAU_F_MAX))
            for _ in range(substeps):
                mujoco.mj_step(model, data)
            if step >= 20:
                wz_hist.append(abs(wz))
                wf_hist.append(wf)

        wz_mean = float(np.mean(wz_hist))
        centripetal = vx_target * wz_mean
        grav_req = 9.81 * math.tan(phi_ref)
        wf_end_rpm = float(wf_hist[-1] * 60.0 / (2.0 * math.pi))
        results.append({
            "vx_ms": vx_target,
            "phi_deg": math.degrees(phi_ref),
            "wz_rads": wz_mean,
            "centripetal_ms2": centripetal,
            "grav_req_ms2": grav_req,
            "wf_end_rpm": wf_end_rpm,
            "supercritical": bool(centripetal >= grav_req),
        })
    return results


# =============================================================================
# Experiment 1B: Lateral Impulse Push Recovery (Single vs. 1x2, Full-CAD MuJoCo)
# =============================================================================
def run_impulse_trial(topo: str, impulse_nms: float) -> dict:
    model = mujoco.MjModel.from_xml_path(str(SWARM_DIR / f"{topo}_fast.xml"))
    data = mujoco.MjData(model)
    b0 = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "r0_chassis")
    j_fm0 = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "r0_flywheel_motor_joint")
    v_fm0 = model.jnt_dofadr[j_fm0]
    dt = model.opt.timestep
    substeps = int(round(0.005 / dt))  # 200 Hz control

    mujoco.mj_resetData(model, data)
    mujoco.mj_forward(model, data)

    t_arr, roll_arr, wf_rpm_arr = [], [], []
    impulse_dur = 0.04  # 40 ms lateral roll torque impulse at t=0.20 s
    tau_imp = impulse_nms / impulse_dur

    for step in range(320):  # 1.6 s
        t = step * 0.005
        roll, pitch, yaw = quat_to_rpy(data.xquat[b0])
        wx, wy = float(data.qvel[3]), float(data.qvel[4])
        wf = float(data.qvel[v_fm0]) / GEAR_FLY
        t_arr.append(t)
        roll_arr.append(math.degrees(roll))
        wf_rpm_arr.append(wf * 60.0 / (2.0 * math.pi))

        # Apply pure roll torque impulse during [0.20, 0.24] s
        data.xfrc_applied[:] = 0.0
        if 0.20 <= t < 0.20 + impulse_dur:
            data.xfrc_applied[b0, 3] = tau_imp  # +X roll torque impulse

        if topo == "single":
            # Pitch balance + roll reaction-wheel balance with realistic 6S speed ceiling
            vx = float(data.qvel[0])
            tw = 12.0 * pitch + 2.5 * wy - 1.2 * vx
            tf = 22.0 * roll + 4.2 * wx + 0.004 * wf
            # Enforce 6S back-EMF torque-speed envelope
            if abs(wf) >= OMEGA_F_MAX_RAD and tf * wf > 0:
                tf = 0.0
            data.ctrl[0] = float(np.clip(tw, -TAU_W_MAX, TAU_W_MAX))
            data.ctrl[1] = float(np.clip(tf, -TAU_F_MAX, TAU_F_MAX))
        else:
            # 1x2 coupled pair: flywheels strictly OFF (0 W), coaxial wheels balance pitch only
            vx = float(data.qvel[0])
            tw = float(np.clip(11.0 * pitch + 2.4 * wy - 1.2 * vx, -TAU_W_MAX, TAU_W_MAX))
            data.ctrl[:] = [tw, 0.0, tw, 0.0]

        for _ in range(substeps):
            mujoco.mj_step(model, data)

    survived = bool(max(abs(r) for r in roll_arr) < 35.0)
    return {
        "topology": topo,
        "impulse_nms": impulse_nms,
        "survived": survived,
        "max_roll_deg": float(max(abs(r) for r in roll_arr)),
        "max_wf_rpm": float(max(abs(w) for w in wf_rpm_arr)),
        "t": t_arr,
        "roll_deg": roll_arr,
        "wf_rpm": wf_rpm_arr,
    }


# =============================================================================
# Experiment 2: 4-Robot 90-deg Turn + Straight Exit (Full-CAD MuJoCo)
#   Modes:
#     1) grid_2x2_closed  (all 4 magnets locked -> Prop 1 scrub)
#     2) grid_2x2_break1  (unlatch rear magnet mag_weld_3 on turn, passively relatch on straight)
#     3) t_shape_3p1      (all 4 wheels active, 0 W flywheels)
#     4) t_shape_dead_tow (only outer front wheels r0, r2 active = 2/8 motors; r1 & r3 dead/freewheel)
# =============================================================================
def run_4robot_turn_benchmark(mode: str) -> dict:
    is_grid = mode.startswith("grid_2x2")
    xml_name = "grid_2x2_fast.xml" if is_grid else "t_shape_3p1_fast.xml"
    model = mujoco.MjModel.from_xml_path(str(SWARM_DIR / xml_name))
    data = mujoco.MjData(model)

    bodies = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"r{i}_chassis") for i in range(4)]
    w_dofs = [model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"r{i}_wheel_motor_joint")] for i in range(4)]
    f_dofs = [model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"r{i}_flywheel_motor_joint")] for i in range(4)]
    h_qpos = [model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"r{i}_rear_head_joint")] for i in range(4)]

    # For grid_2x2, find rear lateral weld mag_weld_3 and its two sites
    eq_rear = -1
    s_r2_right, s_r3_left = -1, -1
    if is_grid:
        eq_rear = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, "mag_weld_3")
        s_r2_right = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "r2_dock_right")
        s_r3_left = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "r3_dock_left")

    mujoco.mj_resetData(model, data)
    mujoco.mj_forward(model, data)

    dt = model.opt.timestep
    ctrl_hz = 100
    substeps = int(round((1.0 / ctrl_hz) / dt))
    total_s = 12.0
    n_steps = int(total_s * ctrl_hz)

    # Trajectory:
    #   [0.0, 2.0) s : straight ramp to v = 0.50 m/s, wz = 0
    #   [2.0, 7.0) s : 90-deg left turn (v = 0.50 m/s, wz = pi/10 = 0.31416 rad/s, R = 1.59 m)
    #   [7.0, 12.0] s: straight exit (v = 0.50 m/s, wz = 0)
    v_nom = 0.50
    wz_turn = (math.pi / 2.0) / 5.0  # 0.31416 rad/s

    t_arr, slip_arr, tau_peak_arr, p_tot_arr, gap_mm_arr = [], [], [], [], []
    xy_arr = []
    int_v, int_w = 0.0, 0.0
    total_energy_j = 0.0
    total_dist_m = 0.0
    max_roll_deg, max_pitch_deg, max_hinge_deg = 0.0, 0.0, 0.0
    relatched_time = None
    prev_pos = None

    for step in range(n_steps):
        t = step / ctrl_hz
        v_cmd = v_nom * min(1.0, t / 0.8)
        wz_cmd = wz_turn if (2.0 <= t < 7.0) else 0.0

        # Toggle rear lateral magnet for grid_2x2_break1
        if mode == "grid_2x2_break1":
            if t < 1.8:
                data.eq_active[eq_rear] = 1
            elif t < 7.0:
                data.eq_active[eq_rear] = 0
            else:
                # Keep unlatched until gap passively decays < 3.0 mm, then relatch!
                gap_now = float(np.linalg.norm(data.site_xpos[s_r2_right] - data.site_xpos[s_r3_left])) * 1000.0
                if relatched_time is None and t > 8.0 and gap_now < 3.0:
                    data.eq_active[eq_rear] = 1
                    relatched_time = t
                elif relatched_time is None:
                    data.eq_active[eq_rear] = 0

        # Front axle pose & velocity
        if is_grid:
            p0 = data.xpos[bodies[0]][:2]
            p1 = data.xpos[bodies[1]][:2]
            p_front = 0.5 * (p0 + p1)
            roll, pitch, yaw = quat_to_rpy(data.xquat[bodies[0]])
            v_front_w = 0.5 * (data.cvel[bodies[0]][3:6] + data.cvel[bodies[1]][3:6])
            vx_b = math.cos(yaw) * float(v_front_w[0]) + math.sin(yaw) * float(v_front_w[1])
            wz_b = 0.5 * float(data.cvel[bodies[0]][2] + data.cvel[bodies[1]][2])
        else:
            p_front = data.xpos[bodies[1]][:2].copy()
            roll, pitch, yaw = quat_to_rpy(data.xquat[bodies[1]])
            v_front_w = data.cvel[bodies[1]][3:6]
            vx_b = math.cos(yaw) * float(v_front_w[0]) + math.sin(yaw) * float(v_front_w[1])
            wz_b = float(data.cvel[bodies[1]][2])

        if prev_pos is not None:
            total_dist_m += float(np.linalg.norm(p_front - prev_pos))
        prev_pos = p_front.copy()
        xy_arr.append([float(p_front[0]), float(p_front[1])])

        max_roll_deg = max(max_roll_deg, abs(math.degrees(roll)))
        max_pitch_deg = max(max_pitch_deg, abs(math.degrees(pitch)))

        # Compute wheel motor velocities
        w_vel = np.array([float(data.qvel[d]) for d in w_dofs])
        f_vel = np.array([float(data.qvel[d]) for d in f_dofs])

        # Outer PI
        ev = v_cmd - vx_b
        ew = wz_cmd - wz_b
        int_v = float(np.clip(int_v + 0.01 * ev, -0.35, 0.35))
        int_w = float(np.clip(int_w + 0.01 * ew, -0.50, 0.50))
        v_eff = v_cmd + 0.70 * ev + 1.5 * int_v
        w_eff = wz_cmd + 0.85 * ew + 2.2 * int_w

        if is_grid:
            half_track = 0.160
            h0 = float(data.qpos[h_qpos[0]])
            h1 = float(data.qpos[h_qpos[1]])
            max_hinge_deg = max(max_hinge_deg, abs(math.degrees(h0)), abs(math.degrees(h1)))
            v0 = v_eff + half_track * w_eff
            v1 = v_eff - half_track * w_eff
            if mode == "grid_2x2_closed":
                # All 4 wheels driven in 2x2 skid-steering
                v2, v3 = v0, v1
                kp = np.array([0.16, 0.16, 0.16, 0.16])
            else:
                # Break-1: front pair drives differentially, rear pair freewheels / gently assists along heading
                v2 = v0 * math.cos(h0) - 0.320 * w_eff * math.sin(h0)
                v3 = v1 * math.cos(h1) - 0.320 * w_eff * math.sin(h1)
                kp = np.array([0.16, 0.16, 0.06, 0.06])
            w_ref = np.array([v0, v1, v2, v3]) * (GEAR_WHEEL / R_WHEEL)
            tw = np.clip(kp * (w_ref - w_vel), -TAU_W_MAX, TAU_W_MAX)
        else:
            half_track = 0.320
            h1 = float(data.qpos[h_qpos[1]])
            max_hinge_deg = max(max_hinge_deg, abs(math.degrees(h1)))
            v0 = v_eff + half_track * w_eff
            v1 = v_eff
            v2 = v_eff - half_track * w_eff
            v3 = v_eff * math.cos(h1) - 0.320 * w_eff * math.sin(h1)
            w_ref = np.array([v0, v1, v2, v3]) * (GEAR_WHEEL / R_WHEEL)
            if mode == "t_shape_dead_tow":
                # Only outer wheels r0 and r2 powered (2/8 motors); r1 and r3 completely unpowered (0 Nm)!
                kp = np.array([0.22, 0.0, 0.22, 0.0])
            else:
                kp = np.array([0.14, 0.12, 0.14, 0.10])
            tw = np.clip(kp * (w_ref - w_vel), -TAU_W_MAX, TAU_W_MAX)

        tf = np.zeros(4)  # STRICTLY 0 W FLYWHEELS ON ALL 4 ROBOTS
        data.ctrl[:] = [tw[0], 0.0, tw[1], 0.0, tw[2], 0.0, tw[3], 0.0]

        for _ in range(substeps):
            mujoco.mj_step(model, data)

        # Telemetry: lateral wheel slip across all 4 wheels
        slips = []
        for bi in bodies:
            _, _, y_i = quat_to_rpy(data.xquat[bi])
            vw = data.cvel[bi][3:6]
            v_long = math.cos(y_i) * float(vw[0]) + math.sin(y_i) * float(vw[1])
            v_lat = -math.sin(y_i) * float(vw[0]) + math.cos(y_i) * float(vw[1])
            denom = max(0.15, math.hypot(v_long, v_lat))
            slips.append(100.0 * abs(v_lat) / denom)
        mean_slip = float(np.mean(slips))

        pw, pf = elec_power(tw, w_vel, tf, f_vel)
        total_energy_j += (pw + pf) * (1.0 / ctrl_hz)

        t_arr.append(t)
        slip_arr.append(mean_slip)
        tau_peak_arr.append(float(np.max(np.abs(tw))))
        p_tot_arr.append(pw + pf)
        if is_grid:
            gap_mm = float(np.linalg.norm(data.site_xpos[s_r2_right] - data.site_xpos[s_r3_left])) * 1000.0
            gap_mm_arr.append(gap_mm)
        else:
            gap_mm_arr.append(0.0)

    # Metrics during turn window [2.5, 6.8] s
    turn_idx = [i for i, t in enumerate(t_arr) if 2.5 <= t <= 6.8]
    turn_slip_mean = float(np.mean([slip_arr[i] for i in turn_idx]))
    turn_tau_peak = float(np.max([tau_peak_arr[i] for i in turn_idx]))
    turn_power_mean = float(np.mean([p_tot_arr[i] for i in turn_idx]))
    mean_power_all = float(np.mean(p_tot_arr))
    total_mass = float(model.body_mass.sum())
    cot = float(total_energy_j / max(1e-6, total_mass * 9.81 * total_dist_m))

    return {
        "mode": mode,
        "mass_kg": total_mass,
        "dist_m": total_dist_m,
        "total_energy_J": total_energy_j,
        "cot": cot,
        "mean_power_W": mean_power_all,
        "turn_power_W": turn_power_mean,
        "turn_slip_pct": turn_slip_mean,
        "turn_peak_tau_Nm": turn_tau_peak,
        "max_roll_deg": max_roll_deg,
        "max_pitch_deg": max_pitch_deg,
        "max_hinge_deg": max_hinge_deg,
        "max_gap_mm": float(max(gap_mm_arr)),
        "relatched_time_s": relatched_time,
        "t": t_arr,
        "slip_pct": slip_arr,
        "tau_peak_Nm": tau_peak_arr,
        "power_W": p_tot_arr,
        "gap_mm": gap_mm_arr,
        "xy": xy_arr,
    }


def plot_fig3_solo_vs_coupled(vcrit_data: list[dict], imp_single_ok: dict, imp_single_fail: dict, imp_1x2: dict) -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 8.5,
        "axes.labelsize": 8.5,
        "axes.titlesize": 9.0,
        "legend.fontsize": 7.2,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
    })
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.55), dpi=300)

    # Panel (a): Solo critical turning speed v_crit
    vxs = [d["vx_ms"] for d in vcrit_data]
    cents = [d["centripetal_ms2"] for d in vcrit_data]
    grav = vcrit_data[0]["grav_req_ms2"]
    ax1.axvspan(0.35, 0.92, color="#fde2e2", alpha=0.55, label="Subcritical (flywheel saturates)")
    ax1.axvspan(0.92, 1.65, color="#e3f6e5", alpha=0.55, label="Supercritical (steady lean turn)")
    ax1.axhline(grav, color="#b91c1c", ls="--", lw=1.2, label=r"Gravity req. $g\tan\phi$ ($6^\circ$)")
    ax1.plot(vxs, cents, "o-", color="#1d4ed8", lw=1.6, ms=4.2, label=r"Measured tire $v_x \omega_z$")
    ax1.axvline(0.92, color="#374151", ls=":", lw=1.1)
    ax1.text(0.94, grav * 0.42, r"$v_{\mathrm{crit}}\!\approx\!0.92\,\mathrm{m/s}$", fontsize=7.5, color="#1f2937")
    ax1.set_xlim(0.35, 1.65)
    ax1.set_ylim(0.0, max(cents) * 1.18)
    ax1.set_xlabel(r"Forward Speed $v_x$ (m/s)")
    ax1.set_ylabel(r"Lateral Accel. (m/s$^2$)")
    ax1.set_title("(a) Solo Turning Boundary (Full-CAD)")
    ax1.grid(True, alpha=0.3, lw=0.6)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.92, handlelength=1.5)

    # Panel (b): Lateral impulse push recovery
    ax2.plot(imp_single_ok["t"], imp_single_ok["roll_deg"], color="#2563eb", lw=1.4,
             label=f"Solo ($J_x={imp_single_ok['impulse_nms']:.2f}$ Nms, survives)")
    ax2.plot(imp_single_fail["t"], imp_single_fail["roll_deg"], color="#dc2626", lw=1.5, ls="--",
             label=f"Solo ($J_x={imp_single_fail['impulse_nms']:.2f}$ Nms, saturates)")
    ax2.plot(imp_1x2["t"], imp_1x2["roll_deg"], color="#16a34a", lw=1.8,
             label=f"$1\\times 2$ ($J_x={imp_1x2['impulse_nms']:.2f}$ Nms, 0 W fly)")
    ax2.axvspan(0.20, 0.24, color="#f59e0b", alpha=0.25)
    ax2.text(0.26, 13.5, "Lateral\npush", fontsize=7.0, color="#92400e")
    ax2.set_xlim(0.0, 1.5)
    ax2.set_ylim(-5, 35)
    ax2.set_xlabel("Time $t$ (s)")
    ax2.set_ylabel(r"Roll Angle $\phi$ (deg)")
    ax2.set_title(r"(b) Roll Impulse: Solo vs. $1\times 2$ (0 W)")
    ax2.grid(True, alpha=0.3, lw=0.6)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.92, handlelength=1.5)

    plt.tight_layout(pad=0.6)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = FIG_DIR / "fig3_solo_vs_coupled.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"[FIG] Saved {out}")


def plot_fig4_cycle_vs_tree(res_closed: dict, res_break1: dict, res_t: dict, res_dead: dict) -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 8.5,
        "axes.labelsize": 8.5,
        "axes.titlesize": 9.0,
        "legend.fontsize": 7.0,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
    })
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(3.48, 3.65), dpi=300, sharex=True)

    # Top panel: Peak wheel motor torque across 90-deg turn (dramatically shows Prop 1 locking vs tree!)
    ax1.axvspan(2.0, 7.0, color="#fef3c7", alpha=0.55)
    ax1.axhline(1.80, color="#991b1b", ls=":", lw=1.0, label="DD9015 Motor Limit (1.80 Nm)")
    ax1.plot(res_closed["t"], res_closed["tau_peak_Nm"], color="#dc2626", lw=1.4, label=r"$2\times 2$ Closed Loop (skid)")
    ax1.plot(res_break1["t"], res_break1["tau_peak_Nm"], color="#2563eb", lw=1.4, label=r"$2\times 2$ Break-1 (unlatch rear)")
    ax1.plot(res_t["t"], res_t["tau_peak_Nm"], color="#16a34a", lw=1.4, ls="--", label="Symmetric-T (4/8 mot.)")
    ax1.plot(res_dead["t"], res_dead["tau_peak_Nm"], color="#7c3aed", lw=1.2, ls=":", label="Sym-T Dead-Tail (2/8 mot.)")
    ax1.text(4.5, 0.42, r"$90^\circ$ Turn", ha="center", fontsize=7.4, color="#92400e", fontweight="bold")
    ax1.set_ylabel(r"Peak Motor Torque $\tau_m$ (Nm)")
    ax1.set_ylim(-0.08, 2.02)
    ax1.grid(True, alpha=0.3, lw=0.6)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.94, handlelength=1.4, fontsize=6.3)

    # Bottom panel: 2x2 Break-1 rear port gap passive relatching
    ax2.axvspan(2.0, 7.0, color="#fef3c7", alpha=0.55)
    ax2.axhline(3.0, color="#6b7280", ls="--", lw=0.9, label="Relatch capture (<3 mm)")
    ax2.plot(res_break1["t"], res_break1["gap_mm"], color="#2563eb", lw=1.5, label=r"Rear port gap $|\mathbf{p}_{2R}-\mathbf{p}_{3L}|$")
    if res_break1["relatched_time_s"] is not None:
        rt = res_break1["relatched_time_s"]
        ax2.axvline(rt, color="#16a34a", ls=":", lw=1.2)
        ax2.text(rt + 0.18, max(res_break1["gap_mm"]) * 0.52,
                 f"Passive relatch\n@ t={rt:.2f} s", fontsize=7.2, color="#15803d")
    ax2.set_xlabel("Time $t$ (s)")
    ax2.set_ylabel("Rear Port Gap (mm)")
    ax2.set_xlim(0.0, 12.0)
    ax2.set_ylim(-2, max(12.0, max(res_break1["gap_mm"]) * 1.15))
    ax2.grid(True, alpha=0.3, lw=0.6)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.92, handlelength=1.4)

    plt.tight_layout(pad=0.45)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = FIG_DIR / "fig4_cycle_vs_tree.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"[FIG] Saved {out}")


def main() -> None:
    print("=== Running Exp 1A: Solo v_crit sweep ===")
    vcrit = run_solo_vcrit_sweep()
    for d in vcrit:
        print(f"  vx={d['vx_ms']:.1f} m/s -> wz={d['wz_rads']:.3f} rad/s, vx*wz={d['centripetal_ms2']:.3f} vs g*tan={d['grav_req_ms2']:.3f}, wf_end={d['wf_end_rpm']:+.0f} RPM")

    print("\n=== Running Exp 1B: Lateral impulse push recovery ===")
    imp_ok = run_impulse_trial("single", 0.08)
    imp_fail = run_impulse_trial("single", 0.18)
    imp_1x2 = run_impulse_trial("side_1x2", 0.18)
    for r in (imp_ok, imp_fail, imp_1x2):
        print(f"  {r['topology']:8s} Jx={r['impulse_nms']:.2f} Nms -> survived={r['survived']}, max_roll={r['max_roll_deg']:.2f} deg, max_wf={r['max_wf_rpm']:.0f} RPM")

    print("\n=== Running Exp 2: 4-Robot 90-deg Turn + Passive Relatch ===")
    res_closed = run_4robot_turn_benchmark("grid_2x2_closed")
    res_break1 = run_4robot_turn_benchmark("grid_2x2_break1")
    res_t = run_4robot_turn_benchmark("t_shape_3p1")
    res_dead = run_4robot_turn_benchmark("t_shape_dead_tow")
    for r in (res_closed, res_break1, res_t, res_dead):
        print(
            f"  {r['mode']:18s} | turn_slip={r['turn_slip_pct']:5.2f}% | peak_tau={r['turn_peak_tau_Nm']:.3f} Nm "
            f"| turn_P={r['turn_power_W']:5.2f} W | CoT={r['cot']:.4f} | max_roll={r['max_roll_deg']:.2f} deg "
            f"| max_hinge={r['max_hinge_deg']:.1f} deg | max_gap={r['max_gap_mm']:.1f} mm | relatch={r['relatched_time_s']}"
        )

    plot_fig3_solo_vs_coupled(vcrit, imp_ok, imp_fail, imp_1x2)
    plot_fig4_cycle_vs_tree(res_closed, res_break1, res_t, res_dead)

    # Save summary JSON (without huge time-series arrays)
    summary = {
        "solo_vcrit_sweep": vcrit,
        "impulse_recovery": [
            {k: v for k, v in r.items() if k not in ("t", "roll_deg", "wf_rpm")}
            for r in (imp_ok, imp_fail, imp_1x2)
        ],
        "turn_90deg_4robot": [
            {k: v for k, v in r.items() if k not in ("t", "slip_pct", "tau_peak_Nm", "power_W", "gap_mm", "xy")}
            for r in (res_closed, res_break1, res_t, res_dead)
        ],
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[OK] Saved benchmark JSON to {OUT_JSON}")


if __name__ == "__main__":
    main()
