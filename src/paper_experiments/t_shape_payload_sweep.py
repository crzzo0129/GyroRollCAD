"""Symmetric-T (3+1) payload sweep in full-CAD MuJoCo (preliminary evidence for H3).

A rigid box rests (friction only, not fixed) on the three front decks; the tail module stays
clear of the box so its rear hinge remains free. The existing sparse 2-of-8 controller
(TShape3p1Controller, flywheels off) drives a straight / left turn / straight / right turn / stop
mission for several box masses. We log stability, tracking, wheel torque, copper loss, box slip,
and the constraint wrench carried by every magnetic weld (the quantity that has to be compared
with the measured magnet holding force).

Outputs:
  runs/paper_payload/t_shape_payload_sweep.json
  paper/swarmcycles/figures/fig_payload_sweep.pdf
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.control.gyroroll_controllers import TShape3p1Controller, quat_to_rpy  # noqa: E402

SWARM_DIR = ROOT / "mujoco" / "swarms"
OUT_DIR = ROOT / "runs" / "paper_payload"
FIG_DIR = ROOT / "paper" / "swarmcycles" / "figures"

C_CU_W = 12.8
C_CU_F = 22.0
DECK_Z = 0.3975          # top of col_upper_cabin
BOX_HALF = (0.14, 0.42, 0.075)   # 0.28 x 0.84 x 0.15 m, spans the 3 front decks only
MASSES = [0.0, 5.0, 10.0, 20.0, 30.0, 40.0]
WELD_NAMES = {0: "lat r0-r1", 1: "lat r1-r2", 2: "tail r1-r3"}


def build_payload_xml(mass: float) -> Path:
    src = (SWARM_DIR / "t_shape_3p1_fast.xml").read_text(encoding="utf-8")
    if mass > 0:
        hx, hy, hz = BOX_HALF
        body = (
            f'<body name="payload" pos="0 0 {DECK_Z + hz + 0.002:.4f}">'
            f'<freejoint name="payload_free"/>'
            f'<geom name="payload_box" type="box" size="{hx} {hy} {hz}" mass="{mass}" '
            f'contype="1" conaffinity="3" condim="4" friction="0.5 0.005 0.0001" rgba="0.8 0.6 0.3 1"/>'
            f'</body>'
        )
        src = src.replace("</worldbody>", body + "</worldbody>", 1)
    out = SWARM_DIR / "t_shape_3p1_payload_fast.xml"
    out.write_text(src, encoding="utf-8")
    return out


V_CRUISE = 0.5
T_STATIC, T_ACC = 1.0, 2.0          # settle, then 0.25 m/s^2 ramp to cruise
T_TURN_L, T_MID, T_TURN_R, T_STR = 4.0, 4.0, 4.0, 2.0
T_BRAKE0 = T_STATIC + T_ACC + T_TURN_L + T_MID + T_TURN_R + T_STR   # 17 s


def mission(t: float, a_brake: float) -> tuple[float, float, str]:
    if t < T_STATIC:
        return 0.0, 0.0, "static"
    t1 = t - T_STATIC
    if t1 < T_ACC:
        return V_CRUISE * t1 / T_ACC, 0.0, "accel"
    t1 -= T_ACC
    for dur, wz, tag in ((T_TURN_L, 0.4, "turn"), (T_MID, 0.0, "cruise"), (T_TURN_R, -0.4, "turn"), (T_STR, 0.0, "cruise")):
        if t1 < dur:
            return V_CRUISE, wz, tag
        t1 -= dur
    # braking phase with commanded deceleration a_brake (inf = step command)
    v = 0.0 if math.isinf(a_brake) else max(0.0, V_CRUISE - a_brake * t1)
    return v, 0.0, "brake"


def weld_wrench(model: mujoco.MjModel, data: mujoco.MjData, eq_id: int) -> tuple[float, float]:
    rows = [i for i in range(data.nefc)
            if data.efc_type[i] == mujoco.mjtConstraint.mjCNSTR_EQUALITY and data.efc_id[i] == eq_id]
    if not rows:
        return 0.0, 0.0
    f = np.array([data.efc_force[r] for r in rows])
    return float(np.linalg.norm(f[:3])), float(np.linalg.norm(f[3:6])) if len(f) >= 6 else 0.0


def run(mass: float, a_brake: float = 0.25) -> dict:
    model = mujoco.MjModel.from_xml_path(str(build_payload_xml(mass)))
    data = mujoco.MjData(model)
    mujoco.mj_resetData(model, data)
    mujoco.mj_forward(model, data)
    ctrl = TShape3p1Controller()
    ctrl.reset()

    b1 = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "r1_chassis")
    bodies = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"r{i}_chassis") for i in range(4)]
    b_box = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "payload") if mass > 0 else -1
    eq_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, f"mag_weld_{k}") for k in range(3)]
    h_adr = model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "r1_rear_head_joint")]
    w_dofs = [model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"r{i}_wheel_motor_joint")] for i in range(4)]

    dt = model.opt.timestep
    sub = int(round(0.01 / dt))
    t_end = T_BRAKE0 + (0.0 if math.isinf(a_brake) else V_CRUISE / a_brake) + 2.0
    n = int(t_end * 100)

    box_rel0 = None
    survived = True
    log = {k: [] for k in ("t", "phase", "roll", "pitch", "hinge", "tau", "pcu", "vx_err", "wz_err", "box_slip")}
    wF = {k: [] for k in range(3)}
    wM = {k: [] for k in range(3)}

    for s in range(n):
        t = s / 100.0
        vx_cmd, wz_cmd, phase = mission(t, a_brake)
        u = ctrl.step(model, data, t, vx_cmd, wz_cmd)
        data.ctrl[:] = u
        for _ in range(sub):
            mujoco.mj_step(model, data)

        roll, pitch, yaw = quat_to_rpy(data.xquat[b1])
        rolls = [abs(quat_to_rpy(data.xquat[b])[0]) for b in bodies]
        pitches = [abs(quat_to_rpy(data.xquat[b])[1]) for b in bodies]
        if max(rolls) > 0.6 or max(pitches) > 0.6:
            survived = False
            break
        v = data.cvel[b1][3:6]
        vx = math.cos(yaw) * float(v[0]) + math.sin(yaw) * float(v[1])
        wz = float(data.cvel[b1][2])
        tw = np.array([u[0], u[2], u[4], u[6]])
        tf = np.array([u[1], u[3], u[5], u[7]])
        pcu = float(np.sum(C_CU_W * tw ** 2) + np.sum(C_CU_F * tf ** 2))

        slip = 0.0
        if b_box >= 0:
            R = data.xmat[b1].reshape(3, 3)
            rel = R.T @ (data.xpos[b_box] - data.xpos[b1])
            if box_rel0 is None and t >= 0.3:
                box_rel0 = rel.copy()
            if box_rel0 is not None:
                slip = float(np.linalg.norm((rel - box_rel0)[:2]))

        for k, e in enumerate(eq_ids):
            F, M = weld_wrench(model, data, e)
            wF[k].append(F)
            wM[k].append(M)

        log["t"].append(t)
        log["phase"].append(phase)
        log["roll"].append(math.degrees(max(rolls)))
        log["pitch"].append(math.degrees(max(pitches)))
        log["hinge"].append(math.degrees(abs(float(data.qpos[h_adr]))))
        log["tau"].append(float(np.max(np.abs(tw))))
        log["pcu"].append(pcu)
        log["vx_err"].append(vx_cmd - vx if phase in ("cruise", "turn") else 0.0)
        log["wz_err"].append(wz_cmd - wz if phase in ("cruise", "turn") else 0.0)
        log["box_slip"].append(slip)

    ph = np.array(log["phase"])

    def sel(arr, phases, fn=np.max, default=0.0):
        a = np.array(arr)
        m = np.isin(ph[: len(a)], phases)
        return float(fn(a[m])) if m.any() else default

    moving = ("accel", "cruise", "turn")
    res = {
        "payload_kg": mass,
        "a_brake": (None if math.isinf(a_brake) else a_brake),
        "total_mass_kg": float(model.body_mass.sum()),
        "survived": survived,
        "fail_phase": (None if survived else (log["phase"][-1] if log["phase"] else "static")),
        "sim_time_s": log["t"][-1] if log["t"] else 0.0,
        "max_roll_deg_moving": sel(log["roll"], moving),
        "max_pitch_deg_moving": sel(log["pitch"], moving),
        "max_pitch_deg_brake": sel(log["pitch"], ("brake",)),
        "max_hinge_deg": sel(log["hinge"], moving),
        "vx_rmse": float(np.sqrt(np.mean(np.square([e for e, p_ in zip(log["vx_err"], ph) if p_ in ("cruise", "turn")] or [0.0])))),
        "wz_rmse": float(np.sqrt(np.mean(np.square([e for e, p_ in zip(log["wz_err"], ph) if p_ in ("cruise", "turn")] or [0.0])))),
        "p99_wheel_torque_turn_Nm": sel(log["tau"], ("cruise", "turn"), lambda a: np.percentile(a, 99)),
        "mean_pcu_W_moving": sel(log["pcu"], ("cruise", "turn"), np.mean),
        "max_box_slip_mm": float(1000.0 * max(log["box_slip"] or [0.0])),
        "weld_static_force_N": {WELD_NAMES[k]: sel(wF[k], ("static",), np.median) for k in range(3)},
        "weld_p99_force_moving_N": {WELD_NAMES[k]: sel(wF[k], ("cruise", "turn"), lambda a: np.percentile(a, 99)) for k in range(3)},
        "weld_p99_moment_moving_Nm": {WELD_NAMES[k]: sel(wM[k], ("cruise", "turn"), lambda a: np.percentile(a, 99)) for k in range(3)},
    }
    return res


def a_tip_model(mass: float) -> float:
    """Quasi-static forward-tipping deceleration: support edge = front axle line (x = 0)."""
    m_mod = 5.499
    M = 4 * m_mod + mass
    x = 0.32 * m_mod / M
    h = (4 * m_mod * 0.207 + mass * (DECK_Z + BOX_HALF[2])) / M
    return 9.81 * x / h


BRAKES = [0.25, 0.5, 1.0, 2.0, float("inf")]


def plot(grid: list[dict]) -> None:
    plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.labelsize": 8,
                         "legend.fontsize": 6.6, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5})
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.0), dpi=300)
    base = [r for r in grid if r["a_brake"] == 0.25]
    m = [r["payload_kg"] for r in base]

    ax = axes[0]
    mm = np.linspace(0, 40, 100)
    ax.plot(mm, [a_tip_model(x) for x in mm], "k--", lw=1.0, label=r"model $g\,x_{\mathrm{com}}/h_{\mathrm{com}}$")
    for r in grid:
        a = r["a_brake"] if r["a_brake"] is not None else 3.2
        ax.plot(r["payload_kg"], a, "o" if r["survived"] else "x",
                color="#16a34a" if r["survived"] else "#dc2626", ms=4)
    ax.set_yscale("log"); ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_yticks([0.25, 0.5, 1, 2, 3.2]); ax.set_yticklabels(["0.25", "0.5", "1", "2", "step"])
    ax.set_xlabel("Payload (kg)"); ax.set_ylabel(r"Braking cmd (m/s$^2$)")
    ax.set_title("(a) Forward-tip boundary", fontsize=8); ax.text(22.5, 1.42, r"model $g\,x_{\mathrm{com}}/h_{\mathrm{com}}$", fontsize=6.6); ax.grid(alpha=0.3)

    ax = axes[1]
    ax.plot(m, [r["p99_wheel_torque_turn_Nm"] for r in base], "o-", color="#1d4ed8", ms=3.5, label="p99 motor torque (turns)")
    ax.axhline(1.8, color="#991b1b", ls="--", lw=0.9, label="motor limit")
    ax.set_xlabel("Payload (kg)"); ax.set_ylabel("Torque (Nm)"); ax.legend(frameon=False); ax.grid(alpha=0.3)
    ax.set_title("(b) Drive, 2 of 8 motors", fontsize=8)

    ax = axes[2]
    for k, c in zip(WELD_NAMES.values(), ("#16a34a", "#0d9488", "#b45309")):
        ax.plot(m, [r["weld_p99_force_moving_N"][k] for r in base], "o-", color=c, ms=3.5, label=k)
    ax.set_xlabel("Payload (kg)"); ax.set_ylabel("p99 link force (N)"); ax.legend(frameon=False); ax.grid(alpha=0.3)
    ax.set_title("(c) Load on magnetic links", fontsize=8)
    plt.tight_layout(pad=0.4)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / "fig_payload_sweep.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "fig_payload_sweep.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    grid = []
    for a in BRAKES:
        for mass in MASSES:
            r = run(mass, a)
            grid.append(r)
            print(f"a={str(r['a_brake']):5s} m={mass:4.0f} surv={r['survived']!s:5s} fail={r['fail_phase']} "
                  f"pitch_mv={r['max_pitch_deg_moving']:.2f} pitch_br={r['max_pitch_deg_brake']:.2f} "
                  f"roll={r['max_roll_deg_moving']:.2f} hinge={r['max_hinge_deg']:.1f} "
                  f"tau99={r['p99_wheel_torque_turn_Nm']:.3f} Pcu={r['mean_pcu_W_moving']:.2f} "
                  f"vx={r['vx_rmse']:.3f} wz={r['wz_rmse']:.3f} slip={r['max_box_slip_mm']:.1f} "
                  f"Fst={ {k: round(v, 1) for k, v in r['weld_static_force_N'].items()} } "
                  f"F99={ {k: round(v, 1) for k, v in r['weld_p99_force_moving_N'].items()} }", flush=True)
    for mass in MASSES:
        print(f"model a_tip({mass:.0f} kg) = {a_tip_model(mass):.2f} m/s^2")
    (OUT_DIR / "t_shape_payload_sweep.json").write_text(json.dumps(grid, indent=2), encoding="utf-8")
    plot(grid)
    print("[OK] saved", OUT_DIR / "t_shape_payload_sweep.json")


if __name__ == "__main__":
    if "--replot" in sys.argv:
        plot(json.loads((OUT_DIR / "t_shape_payload_sweep.json").read_text(encoding="utf-8")))
    else:
        main()
