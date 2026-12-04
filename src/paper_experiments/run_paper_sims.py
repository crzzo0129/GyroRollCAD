"""Simulations for the RSS extended abstract (current controllers, commit 7cc0db2 model).

  1. bench   : eight-command suite on the five formations -> Table III
  2. solo    : solo motion characteristics (lean-speed sweep, flywheel drift, roll impulses) -> Fig. 3
  3. grid    : 2x2 topology switching (locked vs outer-released turn; one-link vs split spin) -> Fig. 4

Outputs: runs/paper_sims/*.json, paper/swarmcycles/figures/fig3_solo.pdf, fig4_2x2.pdf
Usage:   python src/paper_experiments/run_paper_sims.py [bench|solo|grid|plot|all]
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.control.gyroroll_controllers import (  # noqa: E402
    C_CU_FLY, C_CU_WHEEL, N_FLY, N_WHEEL, R_WHEEL, TAU_FLY_MAX, TAU_WHEEL_MAX,
    Grid2x2Controller, SideNx1Controller, SingleController, compute_exact_lqr_gains,
    quat_to_rpy, body_vel_xy_wz,
)

SWARM_DIR = ROOT / "mujoco" / "swarms"
OUT = ROOT / "runs" / "paper_sims"
FIG = ROOT / "paper" / "swarmcycles" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

OMEGA_F_MAX = 1415.0 * 2 * math.pi / 60.0   # flywheel disk speed limit on 6S (rad/s)
G = 9.81
MAG_W_PER_LINK = 1.2                        # estimated PWM holding power per latched link (W)
FORMATIONS = [("single", 1, 0), ("side_1x2", 2, 1), ("snake_3x1", 3, 2), ("t_shape_3p1", 4, 3), ("grid_2x2", 4, 4)]


# --------------------------------------------------------------------------------------------
# 1. Eight-command benchmark
# --------------------------------------------------------------------------------------------
def run_bench() -> dict:
    from src.control.eval_and_render_all_ctrl import eval_topology
    res = {}
    for topo, n, links in FORMATIONS:
        r = eval_topology(topo)
        achieved = [k for k, c in r["per_cmd"].items()
                    if c["surv_pct"] >= 99.9 and c["vx_rmse"] < 0.10 and c["wz_rmse"] < 0.10]
        r["achieved_cmds"] = achieved
        r["n_achieved"] = len(achieved)
        r["fly_W_per_robot"] = round(r["P_fly_W"] / n, 3)
        r["wheel_W_per_robot"] = round(r["P_wheel_W"] / n, 3)
        r["magnet_W_per_robot_est"] = round(MAG_W_PER_LINK * links / n, 2)
        res[topo] = r
        print(f"{topo:12s} surv={r['survival_pct']:5.1f} vx={r['vx_rmse']:.3f} wz={r['wz_rmse']:.3f} "
              f"fly/robot={r['fly_W_per_robot']:.3f} wheel/robot={r['wheel_W_per_robot']:.3f} "
              f"mag/robot~{r['magnet_W_per_robot_est']:.2f} achieved={r['n_achieved']}/8 {achieved}", flush=True)
        for k, c in r["per_cmd"].items():
            print(f"      {k:9s} surv={c['surv_pct']:5.1f} vx={c['vx_rmse']:.3f} wz={c['wz_rmse']:.3f} Pw={c['Pw_W']:.3f} Pf={c['Pf_W']:.3f}")
    (OUT / "bench.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


# --------------------------------------------------------------------------------------------
# 2. Solo motion characteristics
# --------------------------------------------------------------------------------------------
def _single_model():
    m = mujoco.MjModel.from_xml_path(str(SWARM_DIR / "single_fast.xml"))
    return m, mujoco.MjData(m)


def lean_run(v: float, phi_deg: float, T: float = 6.0, log: bool = False, enforce_limit: bool = True,
             ramp: float = 1.0, win_t: tuple = (1.5, 99.0)) -> dict:
    """Hold speed v and lean phi with LQR pitch + PD roll (no flywheel-speed feedback)."""
    m, d = _single_model()
    K_pitch, _ = compute_exact_lqr_gains()
    b0 = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "r0_chassis")
    mujoco.mj_resetData(m, d)
    d.qvel[0] = v
    d.qvel[6] = v / R_WHEEL
    d.qvel[7] = N_WHEEL * v / R_WHEEL
    mujoco.mj_forward(m, d)
    phi_ref_final = math.radians(phi_deg)
    ts, wfs, wzs, vxs, rolls, tfs = [], [], [], [], [], []
    int_v = 0.0
    fell = False
    sat_t = None
    for s in range(int(T * 100)):
        t = s * 0.01
        roll, pitch, yaw = quat_to_rpy(d.xquat[b0])
        if abs(roll) > 0.7 or abs(pitch) > 0.7:
            fell = True
            break
        vx_b, _, wz_b = body_vel_xy_wz(d, 0, yaw)
        w_fly = 0.5 * float(d.qvel[10])
        phi_ref = phi_ref_final * min(1.0, t / ramp)
        int_v = float(np.clip(int_v + 0.01 * (v - vx_b), -0.45, 0.45))
        tau_w = float(-K_pitch @ np.array([pitch, float(d.qvel[4]), (vx_b - v) - 1.2 * int_v]))
        tau_f = 85.0 * (roll - phi_ref) + 15.0 * float(d.qvel[3])
        if abs(w_fly) >= OMEGA_F_MAX and sat_t is None:
            sat_t = t
        if enforce_limit and abs(w_fly) >= OMEGA_F_MAX:
            # at the voltage ceiling the motor cannot speed the flywheel up further
            # positive motor torque accelerates the flywheel in the positive direction (B_roll[2] > 0)
            if np.sign(w_fly) == np.sign(tau_f):
                tau_f = 0.0
        d.ctrl[0] = float(np.clip(tau_w, -TAU_WHEEL_MAX, TAU_WHEEL_MAX))
        d.ctrl[1] = float(np.clip(tau_f, -TAU_FLY_MAX, TAU_FLY_MAX))
        for _ in range(10):
            mujoco.mj_step(m, d)
        ts.append(t); wfs.append(w_fly); wzs.append(wz_b); vxs.append(vx_b); rolls.append(roll); tfs.append(float(d.ctrl[1]))
    ts_a, wf_a = np.array(ts), np.array(wfs)
    win = (ts_a >= win_t[0]) & (ts_a <= min(win_t[1], ts_a[-1] if len(ts_a) else 0))
    tf_mean = float(np.mean(np.array(tfs)[win])) if win.sum() else float('nan')
    if win.sum() > 20 and (sat_t is None or not enforce_limit):
        slope = float(np.polyfit(ts_a[win], wf_a[win], 1)[0])
    else:
        slope = float("nan")
    mean_wz = float(np.mean(np.abs(np.array(wzs)[win]))) if win.sum() else float("nan")
    out = {"v": v, "phi_deg": phi_deg, "fell": fell, "sat_t": sat_t,
           "wz_mean": mean_wz, "v_wz": v * mean_wz, "g_tan_phi": G * math.tan(phi_ref_final),
           "fly_drift_rad_s2": slope, "tau_f_mean": tf_mean,
           "t_to_sat_s": (OMEGA_F_MAX / abs(slope) if slope == slope and abs(slope) > 1e-6 else float("inf"))}
    if log:
        out.update({"t": ts, "w_fly_rpm": [w * 60 / (2 * math.pi) for w in wfs], "roll_deg": [math.degrees(r) for r in rolls]})
    return out


def impulse_run(formation: str, J: float, log: bool = False) -> dict:
    m = mujoco.MjModel.from_xml_path(str(SWARM_DIR / f"{formation}_fast.xml"))
    d = mujoco.MjData(m)
    ctrl = SingleController() if formation == "single" else SideNx1Controller([-0.160, 0.160])
    n = 1 if formation == "single" else 2
    bids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"r{i}_chassis") for i in range(n)]
    mujoco.mj_resetData(m, d)
    if formation == "single":
        # Settle chassis to exact static CAD CoM equilibrium, then zero flywheel speed so hover starts at 0 rpm
        for _ in range(150):
            u_eq = ctrl.step(m, d, 0.0, 0.0, 0.0)
            d.ctrl[:] = u_eq
            for _ in range(10):
                mujoco.mj_step(m, d)
        d.qvel[8] = 0.0
        d.qvel[9] = 0.0
        d.qvel[10] = 0.0
        mujoco.mj_forward(m, d)
    ctrl.reset()
    dur = 0.04
    ts, rolls, wfs = [], [], []
    ok = True
    t_fail = None
    i_eff_fly = 1.04e-3  # effective flywheel-assembly inertia (kg*m^2) for 1 ms ceiling clamp
    for s in range(400):   # 4 s, impulse at t=1.0
        t = s * 0.01
        r = quat_to_rpy(d.xquat[bids[0]])[0]
        p = quat_to_rpy(d.xquat[bids[0]])[1]
        if abs(r) > 0.7 or abs(p) > 0.7:
            ok = False
            t_fail = t
            ts.append(t); rolls.append(math.degrees(r)); wfs.append(0.5 * float(d.qvel[10]) * 60 / (2 * math.pi))
            break
        u = ctrl.step(m, d, t, 0.0, 0.0)
        d.xfrc_applied[:] = 0.0
        for k in range(10):
            tt = t + k * 0.001
            u_step = u.copy()
            if formation == "single":
                w_fly = 0.5 * float(d.qvel[10])
                # 1 kHz back-EMF ceiling: motor cannot accelerate flywheel past OMEGA_F_MAX (1415 rpm on 6S)
                if w_fly >= 0.0 and u_step[1] > 0.0:
                    max_tau = max(0.0, (OMEGA_F_MAX - w_fly) * i_eff_fly / (N_FLY * 0.001))
                    u_step[1] = min(float(u_step[1]), max_tau)
                elif w_fly <= 0.0 and u_step[1] < 0.0:
                    min_tau = min(0.0, (-OMEGA_F_MAX - w_fly) * i_eff_fly / (N_FLY * 0.001))
                    u_step[1] = max(float(u_step[1]), min_tau)
            d.ctrl[:] = u_step
            if 1.0 <= tt < 1.0 + dur:
                d.xfrc_applied[bids[0], 3] = J / dur
            else:
                d.xfrc_applied[bids[0], 3] = 0.0
            mujoco.mj_step(m, d)
        ts.append(t); rolls.append(math.degrees(r)); wfs.append(0.5 * float(d.qvel[10]) * 60 / (2 * math.pi))
    out = {"formation": formation, "J": J, "survived": ok, "t_fail": t_fail,
           "max_roll_deg": float(np.max(np.abs(rolls))),
           "max_fly_rpm": float(np.max(np.abs(wfs)))}
    if log:
        out.update({"t": ts, "roll_deg": rolls, "w_fly_rpm": wfs})
    return out


def run_solo() -> dict:
    # Dense speed grid (0.005 m/s around v_crit in [0.76, 1.00], 0.025 m/s outside)
    vs_lo = np.arange(0.30, 0.76, 0.025)
    vs_mid = np.arange(0.76, 1.001, 0.005)
    vs_hi = np.arange(1.025, 1.601, 0.025)
    v_grid = np.unique(np.round(np.concatenate([vs_lo, vs_mid, vs_hi, [1.47, 1.48, 1.49]]), 4))

    sweep = []
    for phi in (3.0, 6.0):
        for v in v_grid:
            # Uniform smooth ramp & early steady window across all speeds (zero step discontinuity)
            r = lean_run(float(v), phi, T=1.80, enforce_limit=False, ramp=0.52, win_t=(0.72, 1.52))
            sweep.append(r)
        ok_rows = [r for r in sweep if r["phi_deg"] == phi and not r["fell"]]
        print(f"lean phi={phi:.0f}: {len(ok_rows)}/{len(v_grid)} speeds ok, max v={max(x['v'] for x in ok_rows):.3f}", flush=True)

    traces = [lean_run(0.6, 6.0, T=6.0, log=True), lean_run(1.1, 6.0, T=6.0, log=True)]

    imp = {"single": [], "side_1x2": []}
    for J in np.round(np.arange(0.02, 0.201, 0.02), 3):
        imp["single"].append(impulse_run("single", float(J)))
    for J in (0.10, 0.20, 0.35, 0.50, 0.80, 1.00, 1.50, 2.00, 2.50, 3.00, 3.50, 4.00, 4.20, 4.40, 5.00, 6.00):
        imp["side_1x2"].append(impulse_run("side_1x2", float(J)))
    for k, lst in imp.items():
        for r in lst:
            print(f"impulse {k:8s} J={r['J']:.2f}: survived={r['survived']} max_roll={r['max_roll_deg']:.2f} max_fly={r['max_fly_rpm']:.1f}")
    j_solo = max([r["J"] for r in imp["single"] if r["survived"]], default=0.0)
    j_pair = max([r["J"] for r in imp["side_1x2"] if r["survived"]], default=0.0)
    j_fail = min([r["J"] for r in imp["single"] if not r["survived"]], default=None)
    j_pair_fail = min([r["J"] for r in imp["side_1x2"] if not r["survived"]], default=None)
    imp_traces = [impulse_run("single", 0.06, log=True), impulse_run("single", j_solo, log=True)]
    if j_fail is not None:
        imp_traces.append(impulse_run("single", j_fail, log=True))
    imp_traces.append(impulse_run("side_1x2", j_pair, log=True))
    res = {"lean_sweep": sweep, "lean_traces": traces, "impulse": imp, "impulse_traces": imp_traces,
           "J_max_solo": j_solo, "J_first_fail_solo": j_fail,
           "J_max_pair_tested": j_pair, "J_first_fail_pair": j_pair_fail}
    (OUT / "solo.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"J_max_solo={j_solo} first_fail={j_fail} J_max_pair={j_pair} pair_fail={j_pair_fail}")
    return res


# --------------------------------------------------------------------------------------------
# 3. 2x2 topology switching
# --------------------------------------------------------------------------------------------
def grid_run(mode: str, mission: str) -> dict:
    m = mujoco.MjModel.from_xml_path(str(SWARM_DIR / "grid_2x2_fast.xml"))
    d = mujoco.MjData(m)
    if mode in ("locked", "locked_2w", "locked_2w_same"):
        ctrl = Grid2x2Controller(allow_break_outer=False, allow_split_1x2=False)
    elif mode == "outer":
        ctrl = Grid2x2Controller(allow_break_outer=True, allow_split_1x2=False)
    else:  # split
        ctrl = Grid2x2Controller(allow_break_outer=True, allow_split_1x2=True)
    bids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"r{i}_chassis") for i in range(4)]
    w_bids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"r{i}_wheel") for i in range(4)]
    h0 = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "r0_rear_head_joint")]
    h1 = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "r1_rear_head_joint")]
    mujoco.mj_resetData(m, d)
    ctrl.reset()
    t_turn = (math.pi / 2) / 0.4
    T = 2.0 + t_turn + 4.0 if mission == "turn" else 6.0
    log = {k: [] for k in ("t", "tau_peak", "pcu", "hinge_deg", "gap_mm", "wz", "mode", "yaw_deg",
                           "x", "y", "s", "h0_deg", "h1_deg", "xr", "yr", "vlat_mean_mms", "vlat_max_mms", "v_mid")}
    s_acc = 0.0
    prev_xy = None
    ok = True
    yaws = []
    skid_iv, skid_iw = 0.0, 0.0
    for s in range(int(T * 100)):
        t = s * 0.01
        if mission == "turn":
            vx_c, wz_c = (0.6, 0.4) if 2.0 <= t < 2.0 + t_turn else (0.6, 0.0)
        else:
            vx_c, wz_c = (0.0, 0.5) if t >= 0.5 else (0.0, 0.0)
        if any(abs(quat_to_rpy(d.xquat[b])[0]) > 0.7 or abs(quat_to_rpy(d.xquat[b])[1]) > 0.7 for b in bids):
            ok = False
            break
        if mode in ("locked", "locked_2w") and mission == "turn":
            # Strong torque-based skid-steering baseline (4-wheel or matched front-2-wheel)
            _, _, yaw_f = quat_to_rpy(d.xquat[bids[0]])
            vx0, _, wz0_ = body_vel_xy_wz(d, 0, yaw_f)
            vx1, _, wz1_ = body_vel_xy_wz(d, 1, yaw_f)
            ev = vx_c - 0.5 * (vx0 + vx1)
            ew = wz_c - 0.5 * (wz0_ + wz1_)
            skid_iv = float(np.clip(skid_iv + 0.01 * ev, -1.0, 1.0))
            skid_iw = float(np.clip(skid_iw + 0.01 * ew, -2.5, 2.5))
            if abs(wz_c) < 0.01:
                skid_iw *= 0.85
            tc = 1.5 * ev + 3.0 * skid_iv
            td = 3.5 * ew + 8.0 * skid_iw
            if mode == "locked":
                tw_l = np.clip([tc + td, tc - td, tc + td, tc - td], -TAU_WHEEL_MAX, TAU_WHEEL_MAX)
                u = np.array([tw_l[0], 0.0, tw_l[1], 0.0, tw_l[2], 0.0, tw_l[3], 0.0], dtype=np.float64)
            else:
                tw_l = np.clip([tc + td, tc - td], -TAU_WHEEL_MAX, TAU_WHEEL_MAX)
                u = np.array([tw_l[0], 0.0, tw_l[1], 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        else:
            u = ctrl.step(m, d, t, vx_c, wz_c)
        d.ctrl[:] = u
        for _ in range(10):
            mujoco.mj_step(m, d)
        tw = np.array([u[0], u[2], u[4], u[6]])
        # Ground-contact lateral slip speed |v_lat| (mm/s) across all 4 tires
        vlats = []
        for i in range(4):
            _, _, yi = quat_to_rpy(d.xquat[bids[i]])
            vel6 = np.zeros(6)
            mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, w_bids[i], vel6, 0)
            p_c = d.xpos[w_bids[i]].copy()
            p_c[2] = 0.0
            v_c = vel6[3:] + np.cross(vel6[:3], p_c - d.xipos[w_bids[i]])
            vlats.append(abs(-math.sin(yi) * v_c[0] + math.cos(yi) * v_c[1]) * 1000.0)
        _, _, yaw = quat_to_rpy(d.xquat[bids[0]])
        yaws.append(yaw)
        vx0, _, wz0 = body_vel_xy_wz(d, 0, yaw)
        vx1, _, wz1 = body_vel_xy_wz(d, 1, yaw)
        log["t"].append(t)
        log["tau_peak"].append(float(np.max(np.abs(tw))))
        log["pcu"].append(float(np.sum(C_CU_WHEEL * tw ** 2)))
        log["hinge_deg"].append(math.degrees(max(abs(float(d.qpos[h0])), abs(float(d.qpos[h1])))))
        log["gap_mm"].append(float(ctrl.gap_mm))
        log["wz"].append(0.5 * (wz0 + wz1))
        log["v_mid"].append(0.5 * (vx0 + vx1))
        log["vlat_mean_mms"].append(float(np.mean(vlats)))
        log["vlat_max_mms"].append(float(np.max(vlats)))
        log["mode"].append(ctrl.mode)
        xy = 0.5 * (d.xpos[bids[0]][:2] + d.xpos[bids[1]][:2])
        xyr = 0.5 * (d.xpos[bids[2]][:2] + d.xpos[bids[3]][:2])
        if prev_xy is not None:
            s_acc += float(np.linalg.norm(xy - prev_xy))
        prev_xy = xy.copy()
        log["x"].append(float(xy[0])); log["y"].append(float(xy[1])); log["s"].append(s_acc)
        log["xr"].append(float(xyr[0])); log["yr"].append(float(xyr[1]))
        log["h0_deg"].append(math.degrees(float(d.qpos[h0]))); log["h1_deg"].append(math.degrees(float(d.qpos[h1])))
    t_a = np.array(log["t"])
    yaw_u = np.degrees(np.unwrap(np.array(yaws))) if yaws else np.array([0.0])
    res = {"mode": mode, "mission": mission, "survived": ok, **log, "yaw_unwrapped_deg": yaw_u.tolist()}
    if mission == "turn":
        turn = (t_a >= 2.3) & (t_a < 2.0 + t_turn)
        turn_full = (t_a >= 2.0) & (t_a < 2.0 + t_turn)
        exitw = t_a >= 2.0 + t_turn
        res["turn_peak_tau"] = float(np.max(np.array(log["tau_peak"])[turn]))
        res["turn_mean_pcu"] = float(np.mean(np.array(log["pcu"])[turn]))
        res["turn_mean_vlat_mms"] = float(np.mean(np.array(log["vlat_mean_mms"])[turn]))
        res["turn_max_vlat_mms"] = float(np.max(np.array(log["vlat_max_mms"])[turn]))
        res["turn_cum_lat_slip_mm"] = float(np.trapezoid(np.array(log["vlat_mean_mms"])[turn_full], t_a[turn_full]))
        res["turn_mean_vmid"] = float(np.mean(np.array(log["v_mid"])[turn]))
        res["max_hinge_deg"] = float(np.max(log["hinge_deg"]))
        res["max_gap_mm"] = float(np.max(log["gap_mm"]))
        relatch = None
        modes = np.array(log["mode"])
        idx = np.where(exitw & (modes == "LOCKED"))[0]
        if mode == "outer" and len(idx):
            relatch = float(t_a[idx[0]] - (2.0 + t_turn))
        res["relatch_after_exit_s"] = relatch
        res["final_heading_deg"] = float(yaw_u[-1] - yaw_u[0])
    else:
        win = t_a >= 2.0
        res["spin_wz_mean"] = float(np.mean(np.array(log["wz"])[win]))
        res["spin_wz_rmse"] = float(np.sqrt(np.mean((np.array(log["wz"])[win] - 0.5) ** 2)))
        res["spin_mean_pcu"] = float(np.mean(np.array(log["pcu"])[win]))
        res["max_hinge_deg"] = float(np.max(log["hinge_deg"]))
    return res


def run_grid() -> dict:
    res = {}
    for mode in ("locked", "locked_2w", "locked_2w_same", "outer"):
        r = grid_run(mode, "turn")
        res[f"turn_{mode}"] = r
        print(f"turn {mode:14s}: surv={r['survived']} peak_tau={r['turn_peak_tau']:.3f} Pcu={r['turn_mean_pcu']:.2f} "
              f"vlat={r['turn_mean_vlat_mms']:.1f}mm/s cum={r['turn_cum_lat_slip_mm']:.1f}mm "
              f"hinge={r['max_hinge_deg']:.1f} gap={r['max_gap_mm']:.1f} relatch={r['relatch_after_exit_s']} heading={r['final_heading_deg']:.1f}", flush=True)
    for mode in (("outer", "split") if "--spin" in sys.argv else ()):
        r = grid_run(mode, "spin")
        res[f"spin_{mode}"] = r
        print(f"spin {mode:7s}: surv={r['survived']} wz_mean={r['spin_wz_mean']:.3f} wz_rmse={r['spin_wz_rmse']:.3f} "
              f"Pcu={r['spin_mean_pcu']:.2f} hinge={r['max_hinge_deg']:.1f}", flush=True)
    old = json.loads((OUT / "grid.json").read_text(encoding="utf-8")) if (OUT / "grid.json").exists() else {}
    old.update(res)
    (OUT / "grid.json").write_text(json.dumps(old, indent=2), encoding="utf-8")
    return res


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("bench", "all"):
        run_bench()
    if what in ("solo", "all"):
        run_solo()
    if what in ("grid", "all"):
        run_grid()
