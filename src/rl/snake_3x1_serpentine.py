"""0-Flywheel Serpentine Slither Controller for GyroRoll R1B 3x1 Snake.

Implements a roll-stabilized sinusoidal serpentine forward gait for `snake_3x1`
with ALL THREE reaction flywheels strictly disabled (`tau_fly = [0, 0, 0]`,
`0.00 W` flywheel power).

Control Architecture:
  - 3 Wheel Motors (DD9015-1, +-1.8 N*m): Smooth forward cruise velocity PI
    ramping from rest to `v_des = 0.85 m/s` (3:1 belt drive).
  - 3 Flywheel Motors (M6C12): STRICTLY OFF (`0.0 N*m`, `0.00 W`).
  - 2 Yaw-Hinge Steering Actuators (`r0_rear_head_joint`, `r1_rear_head_joint`,
    +-3.5 N*m, rigid +-30 deg mechanical stops):
      Combines a phase-lagged sinusoidal serpentine wave `h_w0(t), h_w1(t)`
      with bicycle-style steer-into-fall roll stabilization (`k_r * roll + k_dr * droll`)
      and gentle `+X` path centering (`k_yaw * yaw + k_y * y`).

Generates:
  - `runs/videos/snake_3x1_serpentine_0flywheel.mp4` (Full-CAD 13-STL visual render)
  - `runs/videos/snake_3x1_serpentine_0flywheel_traj.npz` (25 fps qpos + telemetry)
  - `runs/videos/snake_3x1_serpentine_0flywheel_metrics.json` (verified SI metrics)
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import mujoco
import numpy as np

from render_local_cad_videos import render_trajectory_video

ROOT = Path(__file__).resolve().parents[2]
SWARM_DIR = ROOT / "mujoco" / "swarms"
OUT_DIR = ROOT / "runs" / "videos"

# Motor copper loss constants (SI)
C_CU_WHEEL = 12.8   # DD9015-1 W / (N*m)^2
C_CU_HINGE = 0.50   # Compact geared yaw-hinge servo W / (N*m)^2

# CEM-optimized roll-coupled serpentine gains (rigid +-30 deg stops, 0.00 W flywheel)
GAINS = np.array(
    [93.332, 12.373, 7.969, 0.136, 4.508, 3.447, 3.017, -3.416, 8.637, -0.919],
    dtype=np.float64,
)


def _build_serpentine_model() -> mujoco.MjModel:
    xml_path = SWARM_DIR / "snake_3x1.xml"
    xml = xml_path.read_text(encoding="utf-8")
    # Resolve meshdir to absolute path so MjModel.from_xml_string finds all 13 visual STLs
    mesh_abs = (ROOT / "mujoco" / "meshes").resolve().as_posix()
    xml = xml.replace('meshdir="../meshes"', f'meshdir="{mesh_abs}"')
    # Rigid +-30 deg mechanical stop compliance (matching weld/wheel solref)
    xml = xml.replace(
        'range="-0.523599 0.523599" damping="0.01"',
        'range="-0.523599 0.523599" solreflimit="0.004 1.0" solimplimit="0.95 0.99 0.001" damping="0.01"',
    )
    add_act = (
        '    <motor name="r0_hinge_motor" joint="r0_rear_head_joint" gear="1" ctrllimited="true" ctrlrange="-3.5 3.5" />\n'
        '    <motor name="r1_hinge_motor" joint="r1_rear_head_joint" gear="1" ctrllimited="true" ctrlrange="-3.5 3.5" />\n'
        "  </actuator>"
    )
    xml = xml.replace("  </actuator>", add_act)
    return mujoco.MjModel.from_xml_string(xml)


def _reset_initial_carve(model: mujoco.MjModel, data: mujoco.MjData, h_deg: float = 18.0, yaw1_deg: float = 10.0):
    mujoco.mj_resetData(model, data)
    h0 = math.radians(h_deg)
    h1 = math.radians(h_deg)
    psi1 = math.radians(yaw1_deg)
    psi0 = psi1 - h0
    psi2 = psi1 + h1

    def zq(a: float) -> np.ndarray:
        return np.array([math.cos(a / 2.0), 0.0, 0.0, math.sin(a / 2.0)], dtype=np.float64)

    c1, s1 = math.cos(psi1), math.sin(psi1)
    c0, s0 = math.cos(psi0), math.sin(psi0)
    c2, s2 = math.cos(psi2), math.sin(psi2)

    data.qpos[0:3] = [0.192 * c1 + 0.128 * c0, 0.192 * s1 + 0.128 * s0, 0.0]
    data.qpos[3:7] = zq(psi0)
    data.qpos[12] = h0
    data.qpos[13:16] = [0.0, 0.0, 0.0]
    data.qpos[16:20] = zq(psi1)
    data.qpos[25] = h1
    data.qpos[26:29] = [-0.128 * c1 - 0.192 * c2, -0.128 * s1 - 0.192 * s2, 0.0]
    data.qpos[29:33] = zq(psi2)
    mujoco.mj_forward(model, data)


def run_serpentine_rollout(
    duration_s: float = 12.0,
    v_des: float = 0.80,
    wave_period_s: float = 3.6,
    wave_amp_deg: float = 22.0,
    fps: int = 25,
):
    model = _build_serpentine_model()
    data = mujoco.MjData(model)
    b1 = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "r1_chassis")

    _reset_initial_carve(model, data, h_deg=18.0, yaw1_deg=10.0)

    ctrl_hz = 100
    substeps = int(round((1.0 / ctrl_hz) / model.opt.timestep))  # 10 substeps @ 1 kHz
    total_steps = int(round(duration_s * ctrl_hz))
    record_stride = ctrl_hz // fps  # every 4 control steps -> 25 fps

    p = GAINS
    A = math.radians(wave_amp_deg)
    w_freq = 2.0 * math.pi / wave_period_s

    qpos_frames = []
    t_arr, vx_arr, wz_arr, roll_arr, h0_arr, h1_arr = [], [], [], [], [], []
    pw_arr, pf_arr, ph_arr, phase_arr = [], [], [], []

    max_roll_deg = 0.0
    max_h_deg = 0.0
    y_min, y_max = 0.0, 0.0
    flips = 0
    prev_s = 1
    survived = True

    pw_sum = 0.0
    pf_sum = 0.0
    ph_sum = 0.0
    vx_sum = 0.0
    n_steps_done = 0

    for step in range(total_steps):
        t = step / float(ctrl_hz)
        q = data.xquat[b1]
        w, x, y, z = q
        roll = math.atan2(2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y))
        yaw = math.atan2(2.0 * (x * y + w * z), 1.0 - 2.0 * (y * y + z * z))
        droll = float(data.qvel[15])
        wz = float(data.qvel[17])
        vx_b = math.cos(yaw) * float(data.qvel[12]) + math.sin(yaw) * float(data.qvel[13])
        y_pos = float(data.xpos[b1][1])

        h0_now = float(data.qpos[12])
        h1_now = float(data.qpos[25])
        dh0 = float(data.qvel[11])
        dh1 = float(data.qvel[23])

        roll_deg = math.degrees(roll)
        h0_deg = math.degrees(h0_now)
        h1_deg = math.degrees(h1_now)
        max_roll_deg = max(max_roll_deg, abs(roll_deg))
        max_h_deg = max(max_h_deg, abs(h0_deg), abs(h1_deg))
        y_min = min(y_min, y_pos)
        y_max = max(y_max, y_pos)

        if abs(roll_deg) > 28.0:
            survived = False
            break

        if h0_deg > 10.0 and prev_s == -1:
            flips += 1
            prev_s = 1
        elif h0_deg < -10.0 and prev_s == 1:
            flips += 1
            prev_s = -1

        # Serpentine traveling wave + roll-coupled stabilization + bounded +X centering
        h_w0 = A * math.cos(w_freq * t)
        h_w1 = A * math.cos(w_freq * t - 0.35)
        path_fb = float(np.clip(p[4] * yaw + p[5] * y_pos, -0.8, 0.8))
        tau_h0 = float(np.clip(p[0] * roll + p[1] * droll + p[2] * (h_w0 - h0_now) + p[3] * dh0 + path_fb, -3.5, 3.5))
        tau_h1 = float(np.clip(p[6] * roll + p[7] * droll + p[8] * (h_w1 - h1_now) + p[9] * dh1 + path_fb, -3.5, 3.5))

        # Wheel velocity ramp + PI
        v_now = min(v_des, 0.25 + 0.9 * t)
        v_m = v_now * 3.0 / 0.0875
        w_vel = np.array([data.qvel[7], data.qvel[19], data.qvel[31]], dtype=np.float64)
        tw = np.clip(0.10 * (v_m - w_vel), -1.5, 1.5)

        # STRICTLY ZERO FLYWHEEL TORQUE (0.00 W)
        data.ctrl[:] = [tw[0], 0.0, tw[1], 0.0, tw[2], 0.0, tau_h0, tau_h1]
        assert data.ctrl[1] == 0.0 and data.ctrl[3] == 0.0 and data.ctrl[5] == 0.0

        for _ in range(substeps):
            mujoco.mj_step(model, data)

        p_wheel = float(sum(max(0.0, tw[i] * w_vel[i]) + C_CU_WHEEL * (tw[i] ** 2) for i in range(3)))
        p_fly = 0.0
        p_hinge = float(max(0.0, tau_h0 * dh0) + max(0.0, tau_h1 * dh1) + C_CU_HINGE * (tau_h0 ** 2 + tau_h1 ** 2))

        pw_sum += p_wheel
        pf_sum += p_fly
        ph_sum += p_hinge
        vx_sum += vx_b
        n_steps_done += 1

        if step % record_stride == 0:
            qpos_frames.append(data.qpos.copy())
            t_arr.append(t)
            vx_arr.append(vx_b)
            wz_arr.append(wz)
            roll_arr.append(roll_deg)
            h0_arr.append(h0_deg)
            h1_arr.append(h1_deg)
            pw_arr.append(p_wheel)
            pf_arr.append(p_fly)
            ph_arr.append(p_hinge)
            phase_arr.append("Serpentine Slither (0W Flywheel)" if t >= 0.8 else "Launch & Carve")

    pos_end = data.xpos[b1].copy()
    n = max(1, n_steps_done)
    metrics = {
        "controller": "snake_3x1_serpentine_0flywheel",
        "survived": survived,
        "duration_s": round(n / float(ctrl_hz), 2),
        "net_forward_x_m": round(float(pos_end[0]), 3),
        "final_lateral_y_m": round(float(pos_end[1]), 3),
        "lateral_weave_amp_m": round(0.5 * (y_max - y_min), 3),
        "mean_vx_ms": round(vx_sum / n, 3),
        "serpentine_flips": int(flips),
        "max_abs_roll_deg": round(max_roll_deg, 2),
        "max_abs_hinge_deg": round(max_h_deg, 2),
        "mean_flywheel_power_W": 0.0,
        "mean_wheel_power_W": round(pw_sum / n, 2),
        "mean_hinge_servo_power_W": round(ph_sum / n, 2),
        "mean_total_power_W": round((pw_sum + ph_sum) / n, 2),
        "mean_power_per_robot_W": round((pw_sum + ph_sum) / (3.0 * n), 2),
    }

    telemetry = {
        "t": np.array(t_arr, dtype=np.float32),
        "vx": np.array(vx_arr, dtype=np.float32),
        "wz": np.array(wz_arr, dtype=np.float32),
        "roll_deg": np.array(roll_arr, dtype=np.float32),
        "h0_deg": np.array(h0_arr, dtype=np.float32),
        "h1_deg": np.array(h1_arr, dtype=np.float32),
        "p_wheel_W": np.array(pw_arr, dtype=np.float32),
        "p_fly_W": np.array(pf_arr, dtype=np.float32),
        "p_hinge_W": np.array(ph_arr, dtype=np.float32),
        "phase": np.array(phase_arr),
    }
    return np.array(qpos_frames, dtype=np.float64), telemetry, metrics


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    qpos_seq, telemetry, metrics = run_serpentine_rollout(duration_s=12.0, fps=25)
    print("METRICS:", json.dumps(metrics, indent=2))

    traj_path = OUT_DIR / "snake_3x1_serpentine_0flywheel_traj.npz"
    np.savez_compressed(traj_path, qpos=qpos_seq, **telemetry)

    metrics_path = OUT_DIR / "snake_3x1_serpentine_0flywheel_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    mp4_path = OUT_DIR / "snake_3x1_serpentine_0flywheel.mp4"
    render_trajectory_video(
        topology="snake_3x1",
        qpos_seq=qpos_seq,
        telemetry=telemetry,
        output_path=mp4_path,
        title="GyroRoll R1B  |  Snake 3x1 Serpentine Forward Controller",
        fps=25,
        width=960,
        height=540,
        cam_distance=2.05,
        cam_elevation=-24.0,
        cam_azimuth_base=128.0,
        cam_orbit_deg=15.0,
        badge="FLYWHEEL OFF (0.00 W)",
        badge_color=(52, 211, 153),
    )
    print(f"SAVED VIDEO: {mp4_path} ({mp4_path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
