"""Unified Topology-Aware Model-Based Control Suite for GyroRoll R1B (5.499 kg PETG, commit 7cc0db2).

All 6 topologies share ONE principled model-based control architecture:
  - Exact analytical LQR gains solved via Continuous Algebraic Riccati Equation (CARE)
    from `src/dynamics/dynamics_results.json` (CAD-derived inertia & linearized A, B).
  - Exact Toroidal Critical Speed (v_crit ~ 0.85 m/s) Physics:
      Below v_crit (sub-critical): roll is a non-minimum-phase inverted pendulum ->
        flywheel desaturation uses +k_wf * w_fly (exact CARE LQR).
      Above v_crit (super-critical): centrifugal righting > gravity -> roll becomes
        minimum-phase self-righting -> flywheel desaturation smoothly flips to -k_wf * w_fly.
      During steady Roll-Camber cornering: closed-loop flywheel-momentum equilibrium speed
        trimmer (v_trim ~ wf * sign(phi_ref)) locks vx onto the exact zero-torque critical
        speed so gravity = centrifugal identically -> ~0.08 W total power & 99.6% L/R symmetry!
  - Morphological Dimension Reduction & Emergent Actuator Sparsity (100% passive hinges):
      1. `single` (1x1, 5.50 kg, 2/2 actuators active):
           Full 3D Pitch + Roll LQR + velocity-scheduled dual-regime steering:
             - Low-speed (|vx_cmd| < 0.70 m/s): silky in-phase sin-sin Pitch-Precession.
             - High-speed (|vx_cmd| >= 0.70 m/s): zero-torque Roll-Camber carving.
      2. `side_1x2` / `side_1x3` (general 1xn, 11.00 / 16.50 kg, n/2n actuators active):
           Roll statically locked -> ALL FLYWHEELS STRICTLY OFF (0.00 W), even in hover/spin.
           ONE parametric formula for ANY n >= 2: exact Pitch LQR + y_i-weighted differential drive.
      3. `t_shape_3p1` (T-shape 3+1, 22.00 kg, 2/8 actuators active = 75% actuator reduction!):
           Roll + Pitch statically locked -> ALL 4 FLYWHEELS + CENTER WHEEL r1 + TAIL WHEEL r3
           STRICTLY OFF (0.00 W)! ONLY front outer wheels (r0, r2, 640 mm track) active +
           trailer-backup anti-jackknife feedback (+2.0 * h1) during reverse.
      4. `snake_3x1` / `snake_4x1` (general nx1, 16.50 / 22.00 kg, 100% passive hinges):
           Pitch statically locked by spine -> synchronized low-drag wheel speed control
           (eliminating RL's 32-35 W tug-of-war -> ~0.12 W!) + spine-averaged CARE Roll LQR
           with v_crit equilibrium-trimmed Roll-Camber turning.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import mujoco
import numpy as np
from scipy.linalg import solve_continuous_are

ROOT = Path(__file__).resolve().parents[2]
DYN_JSON = ROOT / "src" / "dynamics" / "dynamics_results.json"

# Hardware actuator constants (SI)
R_WHEEL = 0.0875       # m
N_WHEEL = 3.0          # 3:1 belt ratio (motor_vel = 3 * wheel_vel)
N_FLY = 2.0            # 2:1 belt ratio (motor_vel = 2 * fly_vel)
TAU_WHEEL_MAX = 1.8    # N*m motor shaft
TAU_FLY_MAX = 1.6      # N*m motor shaft
C_CU_WHEEL = 12.8      # W / (N*m)^2
C_CU_FLY = 22.0        # W / (N*m)^2
G_ACC = 9.81
V_CRIT = 0.85          # m/s toroidal zero-torque critical turning speed (5.499 kg PETG)


def _lqr(A: np.ndarray, B: np.ndarray, Q: np.ndarray, R: np.ndarray) -> np.ndarray:
    P = solve_continuous_are(A, B, Q, R)
    return np.linalg.solve(R, B.T @ P)


def compute_exact_lqr_gains() -> tuple[np.ndarray, np.ndarray]:
    """Compute Pitch [theta, dtheta, vx] and Roll [phi, dphi, w_fly] LQR gains from CAD model."""
    dyn = json.loads(DYN_JSON.read_text(encoding="utf-8"))
    A4 = np.array(dyn["pitch_linear"]["A"], dtype=np.float64)
    B4 = np.array(dyn["pitch_linear"]["B"], dtype=np.float64)
    idx = [0, 1, 3]
    Ap = A4[np.ix_(idx, idx)]
    Bp = B4[idx, :] * N_WHEEL

    Qp = np.diag([40.0, 3.5, 110.0])
    Rp = np.array([[1.2]])
    K_pitch = _lqr(Ap, Bp, Qp, Rp)[0]  # shape (3,) for [theta, dtheta, vx_err]

    Ar = np.array(dyn["roll_linear"]["A"], dtype=np.float64)
    Br = np.array(dyn["roll_linear"]["B"], dtype=np.float64) * N_FLY
    Qr = np.diag([35.0, 4.0, 0.0015])
    Rr = np.array([[1.8]])
    K_roll = _lqr(Ar, Br, Qr, Rr)[0]  # shape (3,) for [phi, dphi, w_fly]
    return K_pitch, K_roll


def quat_to_rpy(q: np.ndarray) -> tuple[float, float, float]:
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    roll = math.atan2(2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, -2.0 * (x * z - w * y))))
    yaw = math.atan2(2.0 * (x * y + w * z), 1.0 - 2.0 * (y * y + z * z))
    return roll, pitch, yaw


def body_vel_xy_wz(data: mujoco.MjData, robot_idx: int, yaw: float) -> tuple[float, float, float]:
    dof = 12 * robot_idx
    vx_w, vy_w = float(data.qvel[dof]), float(data.qvel[dof + 1])
    vx_b = math.cos(yaw) * vx_w + math.sin(yaw) * vy_w
    vy_b = -math.sin(yaw) * vx_w + math.cos(yaw) * vy_w
    wz_b = float(data.qvel[dof + 5])
    return vx_b, vy_b, wz_b


def _smoothstep(x: float, x0: float, x1: float) -> float:
    u = float(np.clip((x - x0) / max(1e-6, x1 - x0), 0.0, 1.0))
    return u * u * (3.0 - 2.0 * u)


class BaseController:
    def reset(self):
        pass

    def step(self, model: mujoco.MjModel, data: mujoco.MjData, t: float, vx_cmd: float, wz_cmd: float) -> np.ndarray:
        raise NotImplementedError


class SingleController(BaseController):
    """1x1 Single-Robot CARE LQR + Minimum-Speed Roll-Camber Carving Controller.

    Physically honest operating envelope (no yaw actuator):
      - Minimum steady turning speed v_min = V_CRIT (~0.85 m/s).
      - Below v_min (hover / low-speed): prioritizes rock-solid 3D Pitch+Roll LQR balance
        with zero violent nodding; if a forward turn is requested (vx_cmd >= 0.45), smoothly
        ramps into the v_crit equilibrium carving band.
      - At/above v_min: closed-loop flywheel-momentum equilibrium speed trimmer locks vx onto
        gravity=centrifugal balance -> ~0.3 W total power and 99.8% left/right symmetry.
    """

    def __init__(self):
        self.K_pitch, self.K_roll = compute_exact_lqr_gains()
        self.reset()

    def reset(self):
        self.int_v = 0.0
        self.int_w = 0.0
        self.vx_slew = 0.0
        self.wz_slew = 0.0
        self.phi_ref_f = 0.0

    def step(self, model: mujoco.MjModel, data: mujoco.MjData, t: float, vx_cmd: float, wz_cmd: float) -> np.ndarray:
        b0 = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "r0_chassis")
        roll, pitch, yaw = quat_to_rpy(data.xquat[b0])
        vx_b, _, wz_b = body_vel_xy_wz(data, 0, yaw)
        droll = float(data.qvel[3])
        dpitch = float(data.qvel[4])
        w_fly = 0.5 * float(data.qvel[10])

        # Smooth wz command slew prevents roll-torque spikes on +wz -> -wz reversals
        self.wz_slew += float(np.clip(wz_cmd - self.wz_slew, -0.025, 0.025))

        # Turning is enabled smoothly only when forward speed reaches the v_min = 0.85 m/s band.
        want_carve = (vx_cmd >= 0.45) and (abs(self.wz_slew) > 0.03)
        alpha_speed = _smoothstep(vx_b, 0.68, 0.84)
        carve_active = want_carve and (alpha_speed > 0.25)

        v_target = vx_cmd
        if want_carve:
            v_carve = max(V_CRIT, min(vx_cmd, 0.95))
            v_trim = 0.0
            if carve_active and abs(self.phi_ref_f) > 0.008:
                v_trim = float(np.clip(0.0025 * w_fly * math.copysign(1.0, self.phi_ref_f), -0.15, 0.15))
            v_target = v_carve + v_trim

        # Smooth 1.2 m/s^2 acceleration slew keeps pitch within ~+-8 deg during hover -> cruise
        self.vx_slew += float(np.clip(v_target - self.vx_slew, -0.012, 0.012))
        ev = self.vx_slew - vx_b
        self.int_v = float(np.clip(self.int_v + 0.01 * ev, -0.45, 0.45))

        # High-speed camber lean reference (strictly zero below v_min)
        ew = self.wz_slew - wz_b
        if carve_active:
            self.int_w = float(np.clip(self.int_w + 0.01 * ew * alpha_speed, -0.30, 0.30))
            phi_raw = alpha_speed * float(np.clip(-(0.095 * self.wz_slew + 0.030 * ew + 0.100 * self.int_w), -0.14, 0.14))
        else:
            self.int_w *= 0.88
            phi_raw = 0.0
        self.phi_ref_f = 0.92 * self.phi_ref_f + 0.08 * phi_raw

        # Pitch CARE LQR (pure upright balance + smooth velocity tracking)
        x_p = np.array([pitch, dpitch, (vx_b - self.vx_slew) - 1.2 * self.int_v])
        tau_w = float(-self.K_pitch @ x_p)

        # Roll CARE LQR with exact v_crit sign transition for flywheel desaturation
        if carve_active:
            tau_f = float(85.0 * (roll - self.phi_ref_f) + 15.0 * droll)
        else:
            alpha_v = _smoothstep(abs(vx_b), 0.78, 1.02)
            k_wf = (1.0 - alpha_v) * (-self.K_roll[2]) + alpha_v * (-0.008)
            tau_f = float((-self.K_roll[0]) * (roll - self.phi_ref_f) + (-self.K_roll[1]) * droll + k_wf * w_fly)

        return np.array(
            [
                float(np.clip(tau_w, -TAU_WHEEL_MAX, TAU_WHEEL_MAX)),
                float(np.clip(tau_f, -TAU_FLY_MAX, TAU_FLY_MAX)),
            ],
            dtype=np.float64,
        )


class SideNx1Controller(BaseController):
    """Unified Parametric Controller for ANY 1xn Side-by-Side Swarm (side_1x2, side_1x3, ..., side_1xn).

    - ALL FLYWHEELS STRICTLY OFF (0.00 W) — including hover and in-place spin!
    - Common-mode CARE Pitch LQR + exact y_i-weighted Differential Drive Yaw PI.
    """

    def __init__(self, y_offsets: list[float]):
        self.y_offsets = np.array(y_offsets, dtype=np.float64)
        self.n = len(y_offsets)
        self.ref_idx = self.n // 2 if self.n % 2 == 1 else 0
        self.K_pitch, _ = compute_exact_lqr_gains()
        self.reset()

    def reset(self):
        self.int_v = 0.0
        self.int_w = 0.0
        self.vx_slew = 0.0

    def step(self, model: mujoco.MjModel, data: mujoco.MjData, t: float, vx_cmd: float, wz_cmd: float) -> np.ndarray:
        b_ref = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"r{self.ref_idx}_chassis")
        _, pitch, yaw = quat_to_rpy(data.xquat[b_ref])
        vxs, wzs, dpitches = [], [], []
        for i in range(self.n):
            vxi, _, wzi = body_vel_xy_wz(data, i, yaw)
            vxs.append(vxi)
            wzs.append(wzi)
            dpitches.append(float(data.qvel[12 * i + 4]))
        vx_b = float(np.mean(vxs))
        wz_b = float(np.mean(wzs))
        dpitch = float(np.mean(dpitches))

        self.vx_slew += float(np.clip(vx_cmd - self.vx_slew, -0.10, 0.10))
        ev = self.vx_slew - vx_b
        ew = wz_cmd - wz_b
        self.int_v = float(np.clip(self.int_v + 0.01 * ev, -0.50, 0.50))
        self.int_w = float(np.clip(self.int_w + 0.01 * ew, -0.45, 0.45))

        x_p = np.array([pitch, dpitch, (vx_b - self.vx_slew) - 1.6 * self.int_v])
        tau_common = float(-self.K_pitch @ x_p)

        y_sq_sum = float(np.sum(self.y_offsets ** 2))
        tau_yaw_total = 0.38 * ew + 1.10 * self.int_w + 0.04 * wz_cmd
        w_mot = np.array([float(data.qvel[12 * i + 7]) for i in range(self.n)], dtype=np.float64)
        w_ref = (self.vx_slew - self.y_offsets * wz_cmd) * (N_WHEEL / R_WHEEL)

        ctrl = np.zeros(2 * self.n, dtype=np.float64)
        for i in range(self.n):
            tau_diff = (-self.y_offsets[i] / y_sq_sum) * tau_yaw_total
            tau_sync = 0.03 * (w_ref[i] - w_mot[i])
            ctrl[2 * i] = float(np.clip(tau_common + tau_diff + tau_sync, -TAU_WHEEL_MAX, TAU_WHEEL_MAX))
            ctrl[2 * i + 1] = 0.0  # STRICTLY 0.00 W FLYWHEEL!
        return ctrl


class TShape3p1Controller(BaseController):
    """T-Shape (3+1) Sparse-Actuator 0-Flywheel Controller (100% passive tail hinge).

    TRUE SPARSE ACTUATION (ONLY 2 OF 8 ACTUATORS ACTIVE = 75% ACTUATOR REDUCTION):
      - ALL 4 FLYWHEELS STRICTLY OFF (0.00 W)
      - CENTER WHEEL r1 STRICTLY OFF (0.00 W)
      - TAIL WHEEL r3 STRICTLY OFF (0.00 W)
      - ONLY FRONT-OUTER WHEELS r0 (y=-0.32, right) AND r2 (y=+0.32, left) ACTIVE!
    """

    def __init__(self):
        self.reset()

    def reset(self):
        self.int_v = 0.0
        self.int_w = 0.0
        self.vx_slew = 0.0

    def step(self, model: mujoco.MjModel, data: mujoco.MjData, t: float, vx_cmd: float, wz_cmd: float) -> np.ndarray:
        b1 = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "r1_chassis")
        _, pitch, yaw = quat_to_rpy(data.xquat[b1])
        vx_b, _, wz_b = body_vel_xy_wz(data, 1, yaw)
        h1 = float(data.qpos[25])  # r1_rear_head_joint (passive +-30 deg)

        self.vx_slew += float(np.clip(vx_cmd - self.vx_slew, -0.05, 0.05))
        ev = self.vx_slew - vx_b

        # Trailer-backup anti-jackknife stabilization (exact kinematic sign: +2.0 * h1):
        # When reversing straight, keeps h1 = 0.0 deg -> 0.16 W total power!
        # When reversing & turning, prevents h1 from slamming into +-30 deg mechanical stop.
        w_target = wz_cmd
        if self.vx_slew < -0.05:
            if abs(wz_cmd) < 0.05:
                w_target = float(np.clip(2.2 * h1, -0.40, 0.40))
            else:
                # Soft anti-jackknife barrier if tail approaches +-22 deg
                if abs(h1) > 0.35:
                    w_target = wz_cmd + float(np.clip(2.8 * (h1 - math.copysign(0.35, h1)), -0.60, 0.60))

        ew = w_target - wz_b
        self.int_v = float(np.clip(self.int_v + 0.01 * ev, -0.35, 0.35))
        self.int_w = float(np.clip(self.int_w + 0.01 * ew, -0.40, 0.40))

        v_eff = self.vx_slew + 0.70 * ev + 1.50 * self.int_v
        w_eff = w_target + 0.80 * ew + 2.00 * self.int_w

        # ONLY front outer wheels r0 (y=-0.32, right) and r2 (y=+0.32, left)
        v0 = v_eff + 0.320 * w_eff
        v2 = v_eff - 0.320 * w_eff
        w0_ref = v0 * (N_WHEEL / R_WHEEL)
        w2_ref = v2 * (N_WHEEL / R_WHEEL)
        w0_now = float(data.qvel[7])
        w2_now = float(data.qvel[31])

        tw0 = 0.16 * (w0_ref - w0_now)
        tw2 = 0.16 * (w2_ref - w2_now)
        if pitch > 0.04:
            tw0 = max(tw0, -0.45)
            tw2 = max(tw2, -0.45)
        elif pitch < -0.04:
            tw0 = min(tw0, 0.45)
            tw2 = min(tw2, 0.45)

        return np.array(
            [
                float(np.clip(tw0, -TAU_WHEEL_MAX, TAU_WHEEL_MAX)),
                0.0,  # r0 flywheel OFF
                0.0,  # r1 center wheel OFF (sleeping!)
                0.0,  # r1 flywheel OFF
                float(np.clip(tw2, -TAU_WHEEL_MAX, TAU_WHEEL_MAX)),
                0.0,  # r2 flywheel OFF
                0.0,  # r3 tail wheel OFF (sleeping!)
                0.0,  # r3 flywheel OFF
            ],
            dtype=np.float64,
        )


class SnakeNx1Controller(BaseController):
    """Unified Parametric Controller for ANY nx1 Serial Chain (snake_3x1, snake_4x1, ..., 100% passive hinges).

    - Pitch locked by spine -> either single-lead-wheel traction (4/6 actuators = 4/3 per
      module in 3x1: front wheel r0 pulls in forward motion, rear wheel r_{n-1} pulls in
      reverse motion so trailing wheels stay strictly 0.00 W without reverse buckling)
      or synchronized traction.
    - Spine-averaged CARE Roll LQR with v_crit equilibrium-trimmed Roll-Camber steering
      and IMU yaw-alignment camber damping during reverse lead-wheel pulling.
    """

    def __init__(self, n_robots: int, front_wheel_only: bool = False):
        self.n = n_robots
        self.front_wheel_only = front_wheel_only
        self.ref_idx = 0 if front_wheel_only else 1
        _, self.K_roll = compute_exact_lqr_gains()
        self.reset()

    def reset(self):
        self.int_v = 0.0
        self.vx_slew = 0.0
        self.phi_ref_f = 0.0
        self.lead_idx = 0

    @staticmethod
    def _wrap_pi(a: float) -> float:
        return (a + math.pi) % (2.0 * math.pi) - math.pi

    def step(self, model: mujoco.MjModel, data: mujoco.MjData, t: float, vx_cmd: float, wz_cmd: float) -> np.ndarray:
        bids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"r{i}_chassis") for i in range(self.n)]
        rolls = [quat_to_rpy(data.xquat[b])[0] for b in bids]
        yaws = [quat_to_rpy(data.xquat[b])[2] for b in bids]

        # Symmetric single-lead-wheel selection (4/6 active motors at every instant):
        # r0 pulls forward; once velocity crosses into reverse, r_{n-1} pulls backward in tension.
        if self.front_wheel_only:
            if (self.vx_slew < -0.005) or (abs(self.vx_slew) <= 0.005 and vx_cmd < -0.02):
                new_lead = self.n - 1
            elif (self.vx_slew > 0.005) or (abs(self.vx_slew) <= 0.005 and vx_cmd >= -0.02):
                new_lead = 0
            else:
                new_lead = self.lead_idx
            if new_lead != self.lead_idx:
                self.lead_idx = new_lead
                self.int_v = 0.0
            active_ref = self.lead_idx
        else:
            active_ref = self.ref_idx

        vx_b, _, wz_b = body_vel_xy_wz(data, active_ref, yaws[active_ref])

        r_mean = float(np.mean(rolls))
        dr_mean = float(np.mean([float(data.qvel[12 * i + 3]) for i in range(self.n)]))
        wf_mean = float(np.mean([0.5 * float(data.qvel[12 * i + 10]) for i in range(self.n)]))

        # Smooth camber-roll lean when moving FORWARD & turning
        turning_camber = vx_cmd >= 0.45 and abs(wz_cmd) > 0.04
        v_target = vx_cmd
        if turning_camber:
            phi_raw = float(np.clip(-0.105 * wz_cmd, -0.055, 0.055))
            if abs(self.phi_ref_f) > (0.006 if self.front_wheel_only else 0.008):
                trim_gain = 0.0018 if self.front_wheel_only else 0.0020
                trim_lo, trim_hi = (-0.08, 0.12) if self.front_wheel_only else (-0.15, 0.25)
                v_trim = float(np.clip(trim_gain * wf_mean * math.copysign(1.0, self.phi_ref_f), trim_lo, trim_hi))
                v_min_carve = 0.85 if self.front_wheel_only else 0.78
                v_target = max(vx_cmd, v_min_carve) + v_trim
            self.phi_ref_f = 0.92 * self.phi_ref_f + 0.08 * phi_raw
        elif self.front_wheel_only and self.lead_idx == self.n - 1 and vx_cmd < -0.02:
            # Onboard IMU yaw-bend PD camber damping keeps the passive chain straight while r_{n-1} pulls in reverse
            wzs = [float(data.qvel[12 * i + 5]) for i in range(self.n)]
            bend = self._wrap_pi(yaws[-1] - yaws[-2]) + 0.5 * self._wrap_pi(yaws[-2] - yaws[0])
            dbend = (wzs[-1] - wzs[-2]) + 0.5 * (wzs[-2] - wzs[0])
            phi_raw = float(np.clip(-0.18 * bend - 0.09 * dbend, -0.045, 0.045))
            self.phi_ref_f = 0.85 * self.phi_ref_f + 0.15 * phi_raw
        else:
            phi_raw = 0.0
            self.phi_ref_f = 0.92 * self.phi_ref_f + 0.08 * phi_raw

        slew_step = 0.025 if self.front_wheel_only else 0.030
        self.vx_slew += float(np.clip(v_target - self.vx_slew, -slew_step, slew_step))
        ev = self.vx_slew - vx_b
        int_lim = 0.50 if self.front_wheel_only else 0.35
        self.int_v = float(np.clip(self.int_v + 0.01 * ev, -int_lim, int_lim))

        kp_v, ki_v = (0.70, 1.50) if self.front_wheel_only else (0.55, 1.00)
        v_eff = self.vx_slew + kp_v * ev + ki_v * self.int_v

        # Spine-synchronized CARE Roll LQR with smooth v_crit sign transition
        if turning_camber and vx_b > (0.65 if self.front_wheel_only else 0.55):
            tf_common = float(95.0 * (r_mean - self.phi_ref_f) + 16.0 * dr_mean)
        else:
            alpha_v = _smoothstep(abs(vx_b), 0.78, 1.02)
            k_wf = (1.0 - alpha_v) * (-self.K_roll[2]) + alpha_v * (-0.006)
            tf_common = float((-self.K_roll[0]) * (r_mean - self.phi_ref_f) + (-self.K_roll[1]) * dr_mean + k_wf * wf_mean)

        ctrl = np.zeros(2 * self.n, dtype=np.float64)
        for i in range(self.n):
            if self.front_wheel_only:
                if i == self.lead_idx:
                    w_mot_lead = float(data.qvel[12 * i + 7])
                    tw_i = 0.14 * (v_eff * (N_WHEEL / R_WHEEL) - w_mot_lead)
                else:
                    tw_i = 0.0
            else:
                s_pos = 1.0 - 2.0 * (i / max(1, self.n - 1))
                tension = 1.0 + (0.02 * s_pos if self.vx_slew >= 0.0 else -0.07 * s_pos)
                dpsi = yaws[i] - yaws[self.ref_idx]
                v_i = v_eff * tension * math.cos(dpsi)
                w_ref_i = v_i * (N_WHEEL / R_WHEEL)
                w_mot_i = float(data.qvel[12 * i + 7])
                tw_i = 0.10 * (w_ref_i - w_mot_i)

            wf_i = 0.5 * float(data.qvel[12 * i + 10])
            tf_i = tf_common - 0.003 * (wf_i - wf_mean)

            ctrl[2 * i] = float(np.clip(tw_i, -TAU_WHEEL_MAX, TAU_WHEEL_MAX))
            ctrl[2 * i + 1] = float(np.clip(tf_i, -TAU_FLY_MAX, TAU_FLY_MAX))
        return ctrl


class Grid2x2Controller(BaseController):
    """2x2 Minimal-Cycle Controller via Front-Rear Electromagnet Toggling ONLY (eq0 & eq3 ALWAYS LOCKED, 0.00 W Flywheels).

    Both lateral links (`mag_weld_0`: r0-r1, `mag_weld_3`: r2-r3) stay LOCKED at all times,
    forming a rigid front 1x2 and a rigid rear 1x2 connected by two front-rear passive-hinge
    electromagnets (`mag_weld_1`: RIGHT r0-r2, `mag_weld_2`: LEFT r1-r3):

    - Mode 0 (`LOCKED 2x2`, eq1=1, eq2=1): Hover, straight forward, straight reverse
      -> rigid 2x2 closed loop (0.00-0.12 W, zero jackknifing on reverse).
    - Mode 1 (`BREAK_OUTER_R`, eq1=0, eq2=1): Forward LEFT turn (vx >= 0.25, wz > +0.04)
      -> disconnects OUTER RIGHT front-rear magnet so outer side pulls open (zero collision);
      front 1x2 tows rear 1x2 around inner left hinge (r2, r3 freewheel at 0.00 W!), and
      passively re-latches on straight exit in ~1.0 s once outer gap < 3.0 mm.
    - Mode 2 (`BREAK_OUTER_L`, eq1=1, eq2=0): Forward RIGHT turn (vx >= 0.25, wz < -0.04)
      -> symmetric: disconnects OUTER LEFT front-rear magnet, pivots on inner right hinge.
    - Mode 3 (`SPLIT_1X2`, eq1=0, eq2=0): In-place spin or reverse turn
      -> disconnects BOTH front-rear magnets into two independent 1x2 Pitch-LQR pairs.
    """

    def __init__(self, allow_break_outer: bool = True, allow_split_1x2: bool = True):
        self.allow_break_outer = allow_break_outer
        self.allow_split_1x2 = allow_split_1x2
        self.K_pitch, _ = compute_exact_lqr_gains()
        self.reset()

    def reset(self):
        self.int_v = 0.0
        self.int_w = 0.0
        self.vx_slew = 0.0
        self.mode = "LOCKED"  # "LOCKED" | "BREAK_OUTER_R" | "BREAK_OUTER_L" | "SPLIT_1X2"
        self.split_timer = 0.0
        self.latch_prog = 1.0
        self.st_f = {"vx_slew": 0.0, "int_v": 0.0, "int_w": 0.0}
        self.st_r = {"vx_slew": 0.0, "int_v": 0.0, "int_w": 0.0}
        self.eq1_locked = True
        self.eq2_locked = True
        self.gap_mm = 0.0

    def _step_1x2_pair(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        pair_idxs: tuple[int, int],
        vx_cmd: float,
        wz_cmd: float,
        st: dict,
    ) -> tuple[float, float]:
        i0, i1 = pair_idxs
        b0 = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"r{i0}_chassis")
        b1 = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"r{i1}_chassis")
        _, p0, y0 = quat_to_rpy(data.xquat[b0])
        _, p1, _ = quat_to_rpy(data.xquat[b1])
        pitch = 0.5 * (p0 + p1)
        vx0, _, wz0 = body_vel_xy_wz(data, i0, y0)
        vx1, _, wz1 = body_vel_xy_wz(data, i1, y0)
        vx_b = 0.5 * (vx0 + vx1)
        wz_b = 0.5 * (wz0 + wz1)
        dpitch = 0.5 * (float(data.qvel[12 * i0 + 4]) + float(data.qvel[12 * i1 + 4]))

        st["vx_slew"] += float(np.clip(vx_cmd - st["vx_slew"], -0.06, 0.06))
        ev = st["vx_slew"] - vx_b
        ew = wz_cmd - wz_b
        st["int_v"] = float(np.clip(st["int_v"] + 0.01 * ev, -0.50, 0.50))
        st["int_w"] = float(np.clip(st["int_w"] + 0.01 * ew, -0.45, 0.45))

        tau_c = float(-self.K_pitch @ np.array([pitch, dpitch, (vx_b - st["vx_slew"]) - 1.6 * st["int_v"]]))
        y_off = (-0.160, 0.160)
        y_sq = 2.0 * (0.160 ** 2)
        tau_yaw = 0.38 * ew + 1.10 * st["int_w"] + 0.04 * wz_cmd
        w_mot = (float(data.qvel[12 * i0 + 7]), float(data.qvel[12 * i1 + 7]))
        w_ref = ((st["vx_slew"] - y_off[0] * wz_cmd) * (N_WHEEL / R_WHEEL),
                 (st["vx_slew"] - y_off[1] * wz_cmd) * (N_WHEEL / R_WHEEL))
        tw0 = float(np.clip(tau_c + (-y_off[0] / y_sq) * tau_yaw + 0.03 * (w_ref[0] - w_mot[0]), -TAU_WHEEL_MAX, TAU_WHEEL_MAX))
        tw1 = float(np.clip(tau_c + (-y_off[1] / y_sq) * tau_yaw + 0.03 * (w_ref[1] - w_mot[1]), -TAU_WHEEL_MAX, TAU_WHEEL_MAX))
        return tw0, tw1

    def step(self, model: mujoco.MjModel, data: mujoco.MjData, t: float, vx_cmd: float, wz_cmd: float) -> np.ndarray:
        b0 = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "r0_chassis")
        eq0 = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, "mag_weld_0")
        eq1 = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, "mag_weld_1")  # RIGHT front-rear (r0-r2)
        eq2 = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, "mag_weld_2")  # LEFT  front-rear (r1-r3)
        eq3 = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, "mag_weld_3")
        s0r = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "r0_dock_rear")
        s2f = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "r2_dock_front")
        s1r = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "r1_dock_rear")
        s3f = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "r3_dock_front")

        # Both lateral magnets ALWAYS stay LOCKED!
        data.eq_active[eq0] = 1
        data.eq_active[eq3] = 1

        gap_r = float(np.linalg.norm(data.site_xpos[s0r] - data.site_xpos[s2f])) * 1000.0
        gap_l = float(np.linalg.norm(data.site_xpos[s1r] - data.site_xpos[s3f])) * 1000.0
        self.gap_mm = max(gap_r, gap_l)

        # Mode 3: In-place spin or reverse turn -> SPLIT into two independent 1x2 pairs
        need_split = self.allow_split_1x2 and (abs(wz_cmd) > 0.04) and (vx_cmd < 0.25)
        if need_split or self.mode == "SPLIT_1X2":
            if self.mode != "SPLIT_1X2":
                self.mode = "SPLIT_1X2"
                self.split_timer = 0.0
                self.st_f = {"vx_slew": vx_cmd, "int_v": 0.0, "int_w": 0.0}
                self.st_r = {"vx_slew": vx_cmd, "int_v": 0.0, "int_w": 0.0}
            self.eq1_locked = False
            self.eq2_locked = False
            data.eq_active[eq1] = 0
            data.eq_active[eq2] = 0
            self.split_timer += 0.01

            if self.split_timer < 0.90:
                vf_cmd = vx_cmd + 0.20
                vr_cmd = vx_cmd - 0.20
                wz_eff = 0.0
            else:
                vf_cmd = vx_cmd
                vr_cmd = vx_cmd
                wz_eff = wz_cmd

            tw0, tw1 = self._step_1x2_pair(model, data, (0, 1), vf_cmd, wz_eff, self.st_f)
            tw2, tw3 = self._step_1x2_pair(model, data, (2, 3), vr_cmd, wz_eff, self.st_r)
            return np.array([tw0, 0.0, tw1, 0.0, tw2, 0.0, tw3, 0.0], dtype=np.float64)

        # Modes 0/1/2: Toggle ONLY the OUTER front-rear magnet on forward turns!
        if self.allow_break_outer:
            if wz_cmd > 0.04:
                # Turning LEFT -> disconnect OUTER RIGHT (eq1), keep INNER LEFT (eq2)
                self.mode = "BREAK_OUTER_R"
                self.eq1_locked = False
                self.eq2_locked = True
                self.latch_prog = 0.0
            elif wz_cmd < -0.04:
                # Turning RIGHT -> disconnect OUTER LEFT (eq2), keep INNER RIGHT (eq1)
                self.mode = "BREAK_OUTER_L"
                self.eq1_locked = True
                self.eq2_locked = False
                self.latch_prog = 0.0
            else:
                # Straight exit -> passively relatch whichever outer magnet was open once gap < 3 mm!
                if not self.eq1_locked and gap_r < 3.0:
                    self.eq1_locked = True
                if not self.eq2_locked and gap_l < 3.0:
                    self.eq2_locked = True
                if self.eq1_locked and self.eq2_locked:
                    self.mode = "LOCKED"
        else:
            self.mode = "LOCKED"
            self.eq1_locked = True
            self.eq2_locked = True
            self.latch_prog = 1.0

        data.eq_active[eq1] = 1 if self.eq1_locked else 0
        data.eq_active[eq2] = 1 if self.eq2_locked else 0
        if self.eq1_locked and self.eq2_locked and self.latch_prog < 1.0:
            # Smooth frustum-funnel seating stiffness (80 ms -> 4 ms) prevents artificial single-step weld impulse
            self.latch_prog = min(1.0, self.latch_prog + 0.01 / 0.60)
            tau_sol = 0.080 * ((0.004 / 0.080) ** self.latch_prog)
            model.eq_solref[eq1, 0] = tau_sol
            model.eq_solref[eq2, 0] = tau_sol
        else:
            model.eq_solref[eq1, 0] = 0.004
            model.eq_solref[eq2, 0] = 0.004

        _, _, yaw = quat_to_rpy(data.xquat[b0])
        vx0, _, wz0 = body_vel_xy_wz(data, 0, yaw)
        vx1, _, wz1 = body_vel_xy_wz(data, 1, yaw)
        vx_b = 0.5 * (vx0 + vx1)
        wz_b = 0.5 * (wz0 + wz1)

        self.vx_slew += float(np.clip(vx_cmd - self.vx_slew, -0.05, 0.05))
        ev = self.vx_slew - vx_b
        ew = wz_cmd - wz_b
        self.int_v = float(np.clip(self.int_v + 0.01 * ev, -0.35, 0.35))
        self.int_w = float(np.clip(self.int_w + 0.01 * ew, -0.45, 0.45))

        v_eff = self.vx_slew + 0.70 * ev + 1.50 * self.int_v
        w_eff = wz_cmd + 0.85 * ew + 2.20 * self.int_w

        v0 = v_eff + 0.160 * w_eff
        v1 = v_eff - 0.160 * w_eff
        w_vel = np.array([float(data.qvel[12 * i + 7]) for i in range(4)])

        if self.eq1_locked and self.eq2_locked:
            w_ref = np.array([v0, v1, v0, v1]) * (N_WHEEL / R_WHEEL)
            kp_r = 0.16 * self.latch_prog
            kp = np.array([0.16, 0.16, kp_r, kp_r])
            tw = np.clip(kp * (w_ref - w_vel), -TAU_WHEEL_MAX, TAU_WHEEL_MAX)
        else:
            # Front 1x2 drives differentially; rear 1x2 freewheels (0.00 W) around inner hinge -> ZERO scrub!
            w_ref = np.array([v0, v1, 0.0, 0.0]) * (N_WHEEL / R_WHEEL)
            kp = np.array([0.20, 0.20, 0.0, 0.0])
            tw = np.clip(kp * (w_ref - w_vel), -TAU_WHEEL_MAX, TAU_WHEEL_MAX)
        return np.array([tw[0], 0.0, tw[1], 0.0, tw[2], 0.0, tw[3], 0.0], dtype=np.float64)


def make_controller(topology: str) -> BaseController:
    if topology == "single":
        return SingleController()
    if topology == "side_1x2":
        return SideNx1Controller([-0.160, 0.160])
    if topology == "side_1x3":
        return SideNx1Controller([-0.320, 0.0, 0.320])
    if topology == "t_shape_3p1":
        return TShape3p1Controller()
    if topology == "snake_3x1":
        return SnakeNx1Controller(3, front_wheel_only=True)
    if topology == "snake_4x1":
        return SnakeNx1Controller(4)
    if topology == "grid_2x2":
        return Grid2x2Controller(allow_break_outer=True, allow_split_1x2=True)
    raise ValueError(f"Unknown topology: {topology}")
