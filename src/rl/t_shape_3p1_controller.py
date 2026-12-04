"""0-Flywheel Differential + Passive-Tail Controller for GyroRoll R1B T-Shape (3+1).

Topology (`mujoco/swarms/t_shape_3p1.xml`, 4 robots, 23.48 kg total, 100% unmodified R1B):
  - Front 3-wide crossbar: r0 (y=-0.32 m, right), r1 (y=0.0, center), r2 (y=+0.32 m, left)
    rigidly welded left-right (640 mm outer wheel track).
  - Rear +1 tail: r3 (x=-0.32 m, y=0.0) coupled to r1's 100% passive +-30 deg rear yaw hinge.
  - Support polygon: 640 mm x 320 mm triangle (1024 cm^2) -> statically stable in BOTH roll and pitch!

Control Architecture:
  - ALL FOUR reaction flywheels strictly OFF (`tau_fly = [0, 0, 0, 0]`, `0.00 W` flywheel power).
  - ZERO extra hinge actuators (uses R1B's exact passive `r1_rear_head_joint`).
  - 4-wheel closed-loop differential velocity controller tracks arbitrary `(vx_cmd, wz_cmd)`
    from 0 m/s in-place spin to high-speed forward/reverse turning.

Outputs:
  - `runs/videos/t_shape_3p1_0flywheel_eval.mp4` (12.0 s 4-phase full-CAD render)
  - `runs/videos/t_shape_3p1_0flywheel_traj.npz` (25 fps qpos + telemetry)
  - `runs/videos/t_shape_3p1_0flywheel_metrics.json` (8-command + 12 s metrics)
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import mujoco
import numpy as np

from render_local_cad_videos import compose_2x2_grid, render_trajectory_video

ROOT = Path(__file__).resolve().parents[2]
SWARM_DIR = ROOT / "mujoco" / "swarms"
VID_DIR = ROOT / "runs" / "videos"

R_WHEEL = 0.0875       # m
GEAR_WHEEL = 3.0       # 3:1 timing belt (motor_vel = 3 * wheel_vel)
TRACK_HALF = 0.320     # m (r0 at y=-0.32, r2 at y=+0.32)
WHEELBASE = 0.320      # m (r3 at x=-0.32)
TAU_WHEEL_MAX = 1.8    # N*m motor shaft
C_CU_WHEEL = 12.8      # W / (N*m)^2

EVAL_COMMANDS_8 = [
    (0.0, 0.0),
    (0.5, 0.0),
    (-0.5, 0.0),
    (0.9, 0.0),
    (-0.9, 0.0),
    (0.5, 0.4),
    (0.5, -0.4),
    (-0.5, 0.4),
]


def _get_r1_kinematics(model: mujoco.MjModel, data: mujoco.MjData, b1: int):
    q = data.xquat[b1]
    w, x, y, z = q
    roll = math.atan2(2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, -2.0 * (x * z - w * y))))
    yaw = math.atan2(2.0 * (x * y + w * z), 1.0 - 2.0 * (y * y + z * z))
    # r1 freejoint qvel starts at dof 12: [vx_w, vy_w, vz_w, wx_b, wy_b, wz_b]
    vx_b = math.cos(yaw) * float(data.qvel[12]) + math.sin(yaw) * float(data.qvel[13])
    wz_b = float(data.qvel[17])
    return vx_b, wz_b, roll, pitch, yaw


def _compute_wheel_torques(
    data: mujoco.MjData,
    vx_cmd: float,
    wz_cmd: float,
    vx_b: float,
    wz_b: float,
    pitch: float,
    int_v: float,
    int_w: float,
    vx_slew: float,
) -> tuple[np.ndarray, float, float, float]:
    # Motor shaft velocities (rad/s): r0=7, r1=19, r2=31, r3=43
    w_vel = np.array([data.qvel[7], data.qvel[19], data.qvel[31], data.qvel[43]], dtype=np.float64)
    h1 = float(data.qpos[25])  # r1_rear_head_joint angle (rad)

    # Smooth acceleration ramp prevents nose-dive / tail-lift on abrupt step reversals
    max_dv = 0.025  # 2.5 m/s^2 at 100 Hz
    vx_slew = float(vx_slew + np.clip(vx_cmd - vx_slew, -max_dv, max_dv))

    # Outer velocity + yaw PI
    ev = vx_slew - vx_b
    ew = wz_cmd - wz_b
    int_v = float(np.clip(int_v + 0.01 * ev, -0.35, 0.35))
    int_w = float(np.clip(int_w + 0.01 * ew, -0.45, 0.45))

    v_eff = vx_slew + 0.65 * ev + 1.4 * int_v
    w_eff = wz_cmd + 0.70 * ew + 2.0 * int_w

    # Trailer-backup anti-jackknife: when reversing, gently steer crossbar to keep passive tail hinge h1 near target
    if vx_slew < -0.05:
        h1_target = float(np.clip(0.55 * wz_cmd / max(0.35, abs(vx_slew)), -0.35, 0.35))
        w_eff += float(np.clip(-1.6 * (h1 - h1_target), -0.35, 0.35))

    # Differential crossbar wheel linear velocities:
    # r0 (y=-0.32, right): v + W/2 * wz;  r1 (center): v;  r2 (y=+0.32, left): v - W/2 * wz
    v0 = v_eff + TRACK_HALF * w_eff
    v1 = v_eff
    v2 = v_eff - TRACK_HALF * w_eff
    # Rear passive tail wheel r3 kinematic projection onto r3 heading (psi1 + h1)
    v3 = v_eff * math.cos(h1) - WHEELBASE * w_eff * math.sin(h1)

    w_ref = np.array([v0, v1, v2, v3], dtype=np.float64) * (GEAR_WHEEL / R_WHEEL)
    kp_m = np.array([0.14, 0.12, 0.14, 0.10], dtype=np.float64)
    tw = kp_m * (w_ref - w_vel)
    # Anti-pitch-lift guard: if reversing accelerates hard enough to lift tail (pitch > 0.04 rad),
    # soften front crossbar reverse torque while r3 keeps pulling smoothly
    if pitch > 0.04:
        tw[0:3] = np.maximum(tw[0:3], -0.35)
    elif pitch < -0.04:
        tw[0:3] = np.minimum(tw[0:3], 0.35)
    tw = np.clip(tw, -TAU_WHEEL_MAX, TAU_WHEEL_MAX)
    return tw, int_v, int_w, vx_slew


def evaluate_8_commands(model: mujoco.MjModel) -> dict:
    data = mujoco.MjData(model)
    b1 = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "r1_chassis")
    ctrl_hz = 100
    substeps = int(round((1.0 / ctrl_hz) / model.opt.timestep))
    steps = 10 * ctrl_hz  # 10 s per command

    per_cmd = []
    survived_count = 0
    vx_sq_all, wz_sq_all = [], []
    p_tot_all, p_w_all, p_f_all = [], [], []
    max_roll_all, max_pitch_all, max_h_all = 0.0, 0.0, 0.0

    for vx_cmd, wz_cmd in EVAL_COMMANDS_8:
        mujoco.mj_resetData(model, data)
        mujoco.mj_forward(model, data)
        int_v, int_w, vx_slew = 0.0, 0.0, 0.0
        survived = True
        vx_sq, wz_sq = [], []
        pw_list = []

        for step in range(steps):
            vx_b, wz_b, roll, pitch, _ = _get_r1_kinematics(model, data, b1)
            max_roll_all = max(max_roll_all, abs(math.degrees(roll)))
            max_pitch_all = max(max_pitch_all, abs(math.degrees(pitch)))
            max_h_all = max(max_h_all, abs(math.degrees(float(data.qpos[25]))))
            if abs(roll) > 0.6 or abs(pitch) > 0.6:
                survived = False
                break

            tw, int_v, int_w, vx_slew = _compute_wheel_torques(
                data, vx_cmd, wz_cmd, vx_b, wz_b, pitch, int_v, int_w, vx_slew
            )
            # STRICTLY ZERO FLYWHEEL TORQUE ON ALL 4 ROBOTS
            data.ctrl[:] = [tw[0], 0.0, tw[1], 0.0, tw[2], 0.0, tw[3], 0.0]
            assert data.ctrl[1] == 0.0 and data.ctrl[3] == 0.0 and data.ctrl[5] == 0.0 and data.ctrl[7] == 0.0

            for _ in range(substeps):
                mujoco.mj_step(model, data)

            w_vel = [data.qvel[7], data.qvel[19], data.qvel[31], data.qvel[43]]
            p_w = sum(max(0.0, tw[i] * w_vel[i]) + C_CU_WHEEL * (tw[i] ** 2) for i in range(4))
            pw_list.append(p_w)
            # Skip first 0.5s acceleration transient? No, match exact train_ppo.py (all steps!)
            vx_sq.append((vx_b - vx_cmd) ** 2)
            wz_sq.append((wz_b - wz_cmd) ** 2)

        if survived:
            survived_count += 1
        vx_sq_all.extend(vx_sq)
        wz_sq_all.extend(wz_sq)
        p_w_all.extend(pw_list)
        p_tot_all.extend(pw_list)
        p_f_all.append(0.0)
        per_cmd.append({
            "vx_cmd": vx_cmd,
            "wz_cmd": wz_cmd,
            "survived": survived,
            "vx_rmse": round(math.sqrt(float(np.mean(vx_sq))), 4),
            "wz_rmse": round(math.sqrt(float(np.mean(wz_sq))), 4),
            "mean_power_W": round(float(np.mean(pw_list)), 2),
        })

    mean_p = float(np.mean(p_tot_all))
    return {
        "topology": "t_shape_3p1",
        "n_robots": 4,
        "survival_rate_pct": round(100.0 * survived_count / len(EVAL_COMMANDS_8), 1),
        "vx_rmse_ms": round(math.sqrt(float(np.mean(vx_sq_all))), 4),
        "wz_rmse_rads": round(math.sqrt(float(np.mean(wz_sq_all))), 4),
        "mean_total_power_W": round(mean_p, 2),
        "mean_power_per_robot_W": round(mean_p / 4.0, 2),
        "mean_wheel_power_per_robot_W": round(mean_p / 4.0, 2),
        "mean_flywheel_power_per_robot_W": 0.0,
        "mean_flywheel_rpm": 0.0,
        "max_abs_roll_deg": round(max_roll_all, 2),
        "max_abs_pitch_deg": round(max_pitch_all, 2),
        "max_abs_hinge_deg": round(max_h_all, 2),
        "per_command": per_cmd,
    }


def run_12s_4phase_rollout(model: mujoco.MjModel, fps: int = 25):
    data = mujoco.MjData(model)
    b1 = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "r1_chassis")
    mujoco.mj_resetData(model, data)
    mujoco.mj_forward(model, data)

    ctrl_hz = 100
    substeps = int(round((1.0 / ctrl_hz) / model.opt.timestep))
    total_steps = 12 * ctrl_hz
    stride = ctrl_hz // fps

    int_v, int_w, vx_slew = 0.0, 0.0, 0.0
    qpos_seq = []
    t_arr, vx_arr, vxc_arr, wz_arr, wzc_arr = [], [], [], [], []
    roll_arr, h0_arr, pw_arr, pf_arr, phase_arr = [], [], [], [], []

    vx_sq, wz_sq, pw_all = [], [], []
    max_roll, max_pitch = 0.0, 0.0
    survived = True

    for step in range(total_steps):
        t = step / float(ctrl_hz)
        if t < 3.0:
            vx_cmd, wz_cmd = 0.50, 0.00
            phase = "Phase 1: Forward Cruise (+0.50 m/s)"
        elif t < 6.0:
            vx_cmd, wz_cmd = 0.50, 0.45
            phase = "Phase 2: Left Turn (+0.50 m/s, +0.45 rad/s)"
        elif t < 9.0:
            vx_cmd, wz_cmd = 0.50, -0.45
            phase = "Phase 3: Right Turn (+0.50 m/s, -0.45 rad/s)"
        else:
            vx_cmd, wz_cmd = -0.50, 0.00
            phase = "Phase 4: Symmetric Reverse (-0.50 m/s)"

        vx_b, wz_b, roll, pitch, _ = _get_r1_kinematics(model, data, b1)
        max_roll = max(max_roll, abs(math.degrees(roll)))
        max_pitch = max(max_pitch, abs(math.degrees(pitch)))
        if abs(roll) > 0.6 or abs(pitch) > 0.6:
            survived = False
            break

        tw, int_v, int_w, vx_slew = _compute_wheel_torques(
            data, vx_cmd, wz_cmd, vx_b, wz_b, pitch, int_v, int_w, vx_slew
        )
        data.ctrl[:] = [tw[0], 0.0, tw[1], 0.0, tw[2], 0.0, tw[3], 0.0]
        for _ in range(substeps):
            mujoco.mj_step(model, data)

        w_vel = [data.qvel[7], data.qvel[19], data.qvel[31], data.qvel[43]]
        p_w = float(sum(max(0.0, tw[i] * w_vel[i]) + C_CU_WHEEL * (tw[i] ** 2) for i in range(4)))
        vx_sq.append((vx_b - vx_cmd) ** 2)
        wz_sq.append((wz_b - wz_cmd) ** 2)
        pw_all.append(p_w)

        if step % stride == 0:
            qpos_seq.append(data.qpos.copy())
            t_arr.append(t)
            vx_arr.append(vx_b)
            vxc_arr.append(vx_cmd)
            wz_arr.append(wz_b)
            wzc_arr.append(wz_cmd)
            roll_arr.append(math.degrees(roll))
            h0_arr.append(math.degrees(float(data.qpos[25])))
            pw_arr.append(p_w)
            pf_arr.append(0.0)
            phase_arr.append(phase)

    rollout_metrics = {
        "survived_12s": survived,
        "vx_rmse_12s": round(math.sqrt(float(np.mean(vx_sq))), 4),
        "wz_rmse_12s": round(math.sqrt(float(np.mean(wz_sq))), 4),
        "mean_total_power_12s_W": round(float(np.mean(pw_all)), 2),
        "mean_power_per_robot_12s_W": round(float(np.mean(pw_all)) / 4.0, 2),
        "mean_flywheel_power_12s_W": 0.0,
        "max_abs_roll_12s_deg": round(max_roll, 2),
        "max_abs_pitch_12s_deg": round(max_pitch, 2),
    }
    telemetry = {
        "t": np.array(t_arr, dtype=np.float32),
        "vx": np.array(vx_arr, dtype=np.float32),
        "vx_cmd": np.array(vxc_arr, dtype=np.float32),
        "wz": np.array(wz_arr, dtype=np.float32),
        "wz_cmd": np.array(wzc_arr, dtype=np.float32),
        "roll_deg": np.array(roll_arr, dtype=np.float32),
        "h0_deg": np.array(h0_arr, dtype=np.float32),
        "p_wheel_W": np.array(pw_arr, dtype=np.float32),
        "p_fly_W": np.array(pf_arr, dtype=np.float32),
        "phase": np.array(phase_arr),
    }
    return np.array(qpos_seq, dtype=np.float64), telemetry, rollout_metrics


def main():
    VID_DIR.mkdir(parents=True, exist_ok=True)
    xml_path = SWARM_DIR / "t_shape_3p1.xml"
    model = mujoco.MjModel.from_xml_path(str(xml_path))

    metrics_8 = evaluate_8_commands(model)
    qpos_seq, telemetry, metrics_12s = run_12s_4phase_rollout(model, fps=25)

    full_metrics = {"eval_8_commands": metrics_8, "eval_12s_4phase": metrics_12s}
    print(json.dumps(full_metrics, indent=2))

    (VID_DIR / "t_shape_3p1_0flywheel_metrics.json").write_text(json.dumps(full_metrics, indent=2), encoding="utf-8")
    np.savez_compressed(VID_DIR / "t_shape_3p1_0flywheel_traj.npz", qpos=qpos_seq, **telemetry)

    out_mp4 = VID_DIR / "t_shape_3p1_0flywheel_eval.mp4"
    render_trajectory_video(
        topology="t_shape_3p1",
        qpos_seq=qpos_seq,
        telemetry=telemetry,
        output_path=out_mp4,
        title="GyroRoll R1B  |  T-Shape (3+1) 0-Flywheel Diff-Drive + Passive Tail",
        fps=25,
        width=960,
        height=540,
        cam_distance=2.15,
        cam_elevation=-24.0,
        cam_azimuth_base=132.0,
        cam_orbit_deg=16.0,
        badge="FLYWHEEL OFF (0.00 W)",
        badge_color=(52, 211, 153),
    )
    print(f"SAVED VIDEO: {out_mp4} ({out_mp4.stat().st_size:,} bytes)")

    # Re-compose 1920x1080 2x2 grid: single v3, side_1x2 v3, snake_3x1 0W, t_shape_3p1 0W
    grid_sources = [
        VID_DIR / "single_v3_eval.mp4",
        VID_DIR / "side_1x2_v3_eval.mp4",
        VID_DIR / "snake_3x1_serpentine_0flywheel.mp4",
        out_mp4,
    ]
    if all(p.is_file() for p in grid_sources):
        grid_mp4 = VID_DIR / "all4_fullcad_comparison.mp4"
        compose_2x2_grid(grid_sources, grid_mp4, fps=25)
        print(f"UPDATED 2x2 GRID: {grid_mp4} ({grid_mp4.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
