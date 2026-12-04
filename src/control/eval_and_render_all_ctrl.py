"""Evaluate all 6 GyroRoll R1B model-based controllers & render full-CAD-mesh MP4 videos locally.

Uses the latest 7cc0db2 (5.499 kg all-PETG) 13-STL visual MJCFs in `mujoco/swarms/*.xml`.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.control.gyroroll_controllers import (
    C_CU_FLY,
    C_CU_WHEEL,
    body_vel_xy_wz,
    make_controller,
    quat_to_rpy,
)

ROOT = Path(__file__).resolve().parents[2]
SWARM_DIR = ROOT / "mujoco" / "swarms"
OUT_DIR = ROOT / "runs" / "videos_ctrl"

TOPO_SPECS = {
    "single":      {"n": 1, "ref": 0, "dist": 1.35, "elev": -22.0, "azim": 140.0, "label": "Single (1x1, 5.50 kg) | LQR + v_min>=0.85 Carve"},
    "side_1x2":    {"n": 2, "ref": 0, "dist": 1.65, "elev": -25.0, "azim": 135.0, "label": "Side 1x2 (11.00 kg) | 0-Flywheel LQR"},
    "side_1x3":    {"n": 3, "ref": 1, "dist": 2.00, "elev": -27.0, "azim": 135.0, "label": "Side 1x3 (16.50 kg) | 1xn Scalable 0-Fly"},
    "snake_3x1":   {"n": 3, "ref": 1, "dist": 2.15, "elev": -26.0, "azim": 135.0, "label": "Snake 3x1 (16.50 kg) | Passive-Hinge LQR"},
    "snake_4x1":   {"n": 4, "ref": 1, "dist": 2.55, "elev": -28.0, "azim": 135.0, "label": "Snake 4x1 (22.00 kg) | nx1 Scalable Passive"},
    "t_shape_3p1": {"n": 4, "ref": 1, "dist": 2.25, "elev": -28.0, "azim": 135.0, "label": "T-Shape 3+1 (22.00 kg) | 2/8 Sparse Drive"},
    "grid_2x2":    {"n": 4, "ref": 0, "dist": 2.15, "elev": -30.0, "azim": 135.0, "label": "Grid 2x2 (22.00 kg) | Break-1-Keep-1 Zipper"},
}

BENCH_8_CMDS = [
    ("hover",    (0.0,  0.0)),
    ("straight", (0.5,  0.0)),
    ("fast",     (0.8,  0.0)),
    ("reverse",  (-0.4, 0.0)),
    ("turn_L",   (0.6,  0.4)),
    ("turn_R",   (0.6, -0.4)),
    ("spin",     (0.0,  0.5)),
    ("rev_turn", (-0.5, 0.4)),
]

# 12.0 s 4-phase showcase scripts (3.0 s per phase) tailored to each topology's thesis!
DEMO_PHASES = {
    "single": [
        (0.0,  3.0,  0.00,  0.00, "P1: In-Place 3D LQR Hover (vx=0.0, wz=0.0)"),
        (3.0,  6.0,  0.85,  0.00, "P2: Straight Accel to v_min=0.85 m/s (wz=0.0)"),
        (6.0,  9.0,  0.85, +0.50, "P3: High-Speed Roll-Camber Left (vx=0.85, wz=+0.50)"),
        (9.0, 12.0,  0.85, -0.50, "P4: High-Speed Roll-Camber Right (vx=0.85, wz=-0.50)"),
    ],
    "side_1x2": [
        (0.0,  3.0,  0.00,  0.00, "P1: In-Place Hover — Flywheels 0.00 W (vx=0.0, wz=0.0)"),
        (3.0,  6.0,  0.00, +0.50, "P2: In-Place Spin — Flywheels 0.00 W (vx=0.0, wz=+0.5)"),
        (6.0,  9.0,  0.60, +0.40, "P3: Differential Turn Left (vx=+0.6, wz=+0.4)"),
        (9.0, 12.0,  0.60, -0.40, "P4: Differential Turn Right (vx=+0.6, wz=-0.4)"),
    ],
    "side_1x3": [
        (0.0,  3.0,  0.00,  0.00, "P1: 1x3 Hover — All 3 Flywheels 0.00 W (vx=0.0, wz=0.0)"),
        (3.0,  6.0,  0.00, +0.50, "P2: 1x3 In-Place Spin — 0.00 W Fly (vx=0.0, wz=+0.5)"),
        (6.0,  9.0,  0.60, +0.40, "P3: 1x3 Differential Turn Left (vx=+0.6, wz=+0.4)"),
        (9.0, 12.0,  0.60, -0.40, "P4: 1x3 Differential Turn Right (vx=+0.6, wz=-0.4)"),
    ],
    "snake_3x1": [
        (0.0,  3.0,  0.80,  0.00, "P1: 3x1 Fast Straight — Passive Hinges (vx=+0.8, wz=0.0)"),
        (3.0,  6.0,  0.80, +0.40, "P2: 3x1 Camber Curve Left (vx=+0.8, wz=+0.4)"),
        (6.0,  9.0,  0.80, -0.40, "P3: 3x1 Camber Curve Right (vx=+0.8, wz=-0.4)"),
        (9.0, 12.0, -0.40,  0.00, "P4: 3x1 Straight Reverse (vx=-0.4, wz=0.0)"),
    ],
    "snake_4x1": [
        (0.0,  3.0,  0.80,  0.00, "P1: 4x1 Fast Straight — Passive Hinges (vx=+0.8, wz=0.0)"),
        (3.0,  6.0,  0.80, +0.40, "P2: 4x1 Camber Curve Left (vx=+0.8, wz=+0.4)"),
        (6.0,  9.0,  0.80, -0.40, "P3: 4x1 Camber Curve Right (vx=+0.8, wz=-0.4)"),
        (9.0, 12.0, -0.40,  0.00, "P4: 4x1 Straight Reverse (vx=-0.4, wz=0.0)"),
    ],
    "t_shape_3p1": [
        (0.0,  3.0,  0.60,  0.00, "P1: 2/8 Sparse Drive Forward — r1/r3/Fly 0.00W (vx=+0.6)"),
        (3.0,  6.0,  0.60, +0.40, "P2: 2/8 Sparse Turn Left (vx=+0.6, wz=+0.4)"),
        (6.0,  9.0,  0.60, -0.40, "P3: 2/8 Sparse Turn Right (vx=+0.6, wz=-0.4)"),
        (9.0, 12.0, -0.40,  0.00, "P4: Anti-Jackknife Trailer Reverse (vx=-0.4, wz=0.0)"),
    ],
    "grid_2x2": [
        (0.0,  2.0,  0.60,  0.00, "P1: 2x2 Locked Straight (eq1=ON, eq2=ON)"),
        (2.0,  5.0,  0.60, +0.40, "P2: Left Turn — Break OUTER-R (eq1=OFF, eq2=ON)"),
        (5.0,  7.0,  0.60,  0.00, "P3: Straight Exit — Passive Auto-Relatch (eq1->ON)"),
        (7.0, 10.0,  0.60, -0.40, "P4: Right Turn — Break OUTER-L (eq1=ON, eq2=OFF)"),
        (10.0, 12.0, 0.60,  0.00, "P5: Straight Exit — Passive Auto-Relatch (eq2->ON)"),
    ],
}


def swarm_com_vel(model: mujoco.MjModel, data: mujoco.MjData, n: int, ref_idx: int) -> tuple[float, float]:
    b_ref = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"r{ref_idx}_chassis")
    _, _, yaw = quat_to_rpy(data.xquat[b_ref])
    vxs, wzs = [], []
    for i in range(n):
        vxi, _, wzi = body_vel_xy_wz(data, i, yaw)
        vxs.append(vxi)
        wzs.append(wzi)
    return float(np.mean(vxs)), float(np.mean(wzs))


def eval_topology(topo: str, sim_s: float = 8.0) -> dict:
    spec = TOPO_SPECS[topo]
    n, ref_idx = spec["n"], spec["ref"]
    m = mujoco.MjModel.from_xml_path(str(SWARM_DIR / f"{topo}_fast.xml"))
    d = mujoco.MjData(m)
    bids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"r{i}_chassis") for i in range(n)]
    ctrl = make_controller(topo)
    steps = int(sim_s * 100)
    warmup = 150  # 1.5 s

    per_cmd = {}
    surv_all, ev2_all, ew2_all, pw_all, pf_all, rpm_all = [], [], [], [], [], []
    per_robot_pw = np.zeros(n)
    per_robot_pf = np.zeros(n)
    cnt_robot = 0

    for name, (vxc, wzc) in BENCH_8_CMDS:
        mujoco.mj_resetData(m, d)
        ctrl.reset()
        ev2, ew2, pws, pfs, rpms = [], [], [], [], []
        ok = True
        for s in range(steps):
            if any(abs(quat_to_rpy(d.xquat[b])[0]) > 0.72 or abs(quat_to_rpy(d.xquat[b])[1]) > 0.72 for b in bids):
                ok = False
                break
            u = ctrl.step(m, d, s * 0.01, vxc, wzc)
            d.ctrl[:] = u
            for _ in range(10):
                mujoco.mj_step(m, d)
            vx_c, wz_c = swarm_com_vel(m, d, n, ref_idx)
            if s >= warmup:
                ev2.append((vx_c - vxc) ** 2)
                ew2.append((wz_c - wzc) ** 2)
                pw_i = [C_CU_WHEEL * float(u[2 * i]) ** 2 for i in range(n)]
                pf_i = [C_CU_FLY * float(u[2 * i + 1]) ** 2 for i in range(n)]
                pws.append(sum(pw_i))
                pfs.append(sum(pf_i))
                per_robot_pw += np.array(pw_i)
                per_robot_pf += np.array(pf_i)
                cnt_robot += 1
                rpms.append(float(np.mean([abs(0.5 * float(d.qvel[12 * i + 10])) * 60.0 / (2.0 * math.pi) for i in range(n)])))
        surv = 100.0 if ok else (100.0 * s / steps)
        surv_all.append(surv)
        ev2_all.extend(ev2)
        ew2_all.extend(ew2)
        pw_all.extend(pws)
        pf_all.extend(pfs)
        rpm_all.extend(rpms)
        per_cmd[name] = {
            "vx_cmd": vxc, "wz_cmd": wzc, "surv_pct": round(surv, 1),
            "vx_rmse": round(math.sqrt(np.mean(ev2)) if ev2 else 9.9, 4),
            "wz_rmse": round(math.sqrt(np.mean(ew2)) if ew2 else 9.9, 4),
            "Pw_W": round(float(np.mean(pws)) if pws else 0.0, 3),
            "Pf_W": round(float(np.mean(pfs)) if pfs else 0.0, 3),
            "rpm": round(float(np.mean(rpms)) if rpms else 0.0, 1),
        }

    p_tot = float(np.mean(pw_all) + np.mean(pf_all)) if pw_all else 0.0
    return {
        "topology": topo,
        "n_robots": n,
        "survival_pct": round(float(np.mean(surv_all)), 1),
        "vx_rmse": round(math.sqrt(np.mean(ev2_all)) if ev2_all else 9.9, 4),
        "wz_rmse": round(math.sqrt(np.mean(ew2_all)) if ew2_all else 9.9, 4),
        "P_wheel_W": round(float(np.mean(pw_all)) if pw_all else 0.0, 3),
        "P_fly_W": round(float(np.mean(pf_all)) if pf_all else 0.0, 3),
        "P_total_W": round(p_tot, 3),
        "P_per_robot_W": round(p_tot / n, 3),
        "fly_rpm": round(float(np.mean(rpm_all)) if rpm_all else 0.0, 1),
        "per_robot_Pw_W": [round(float(x / max(1, cnt_robot)), 3) for x in per_robot_pw],
        "per_robot_Pf_W": [round(float(x / max(1, cnt_robot)), 3) for x in per_robot_pf],
        "per_cmd": per_cmd,
    }


def eval_single_dual_regime() -> dict:
    """Dedicated verification of Single's Low-Speed Pitch-Precession & High-Speed Roll-Camber symmetry."""
    m = mujoco.MjModel.from_xml_path(str(SWARM_DIR / "single_fast.xml"))
    d = mujoco.MjData(m)
    b0 = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "r0_chassis")
    ctrl = make_controller("single")
    tests = [
        ("low_nod_L",  (0.00, +0.35)),
        ("low_nod_R",  (0.00, -0.35)),
        ("high_carve_L", (0.85, +0.50)),
        ("high_carve_R", (0.85, -0.50)),
        ("high_straight", (1.20, 0.00)),
    ]
    out = {}
    for name, (vxc, wzc) in tests:
        mujoco.mj_resetData(m, d)
        ctrl.reset()
        yaws, vxs, wzs, ps, rpms = [], [], [], [], []
        ok = True
        for s in range(800):  # 8 s
            r, p, y = quat_to_rpy(d.xquat[b0])
            if abs(r) > 0.7 or abs(p) > 0.7:
                ok = False
                break
            u = ctrl.step(m, d, s * 0.01, vxc, wzc)
            d.ctrl[:] = u
            for _ in range(10):
                mujoco.mj_step(m, d)
            vx_b, _, wz_b = body_vel_xy_wz(d, 0, y)
            yaws.append(y)
            if s >= 200:
                vxs.append(vx_b)
                wzs.append(wz_b)
                ps.append(C_CU_WHEEL * float(u[0]) ** 2 + C_CU_FLY * float(u[1]) ** 2)
                rpms.append(abs(0.5 * float(d.qvel[10])) * 60.0 / (2.0 * math.pi))
        dyaw = float(np.unwrap(yaws)[-1] - np.unwrap(yaws)[0]) if yaws else 0.0
        out[name] = {
            "ok": ok,
            "mean_vx": round(float(np.mean(vxs)) if vxs else 0.0, 3),
            "mean_wz": round(float(np.mean(wzs)) if wzs else 0.0, 3),
            "dyaw_deg_8s": round(math.degrees(dyaw), 1),
            "P_total_W": round(float(np.mean(ps)) if ps else 0.0, 2),
            "mean_rpm": round(float(np.mean(rpms)) if rpms else 0.0, 1),
        }
    return out


def _get_font(size: int):
    for name in ("consola.ttf", "arial.ttf", "DejaVuSansMono.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except Exception:
            pass
    return ImageFont.load_default()


def render_topology_video(topo: str, width: int = 960, height: int = 540, fps: int = 25) -> list[np.ndarray]:
    """Run 12.0 s 4-phase rollout on the FULL-CAD 13-STL MJCF and render annotated RGB frames."""
    spec = TOPO_SPECS[topo]
    n, ref_idx = spec["n"], spec["ref"]
    xml_path = SWARM_DIR / f"{topo}.xml"  # FULL-CAD 13 visual STLs!
    m = mujoco.MjModel.from_xml_path(str(xml_path))
    m.vis.global_.offwidth = max(m.vis.global_.offwidth, width)
    m.vis.global_.offheight = max(m.vis.global_.offheight, height)
    d = mujoco.MjData(m)
    ctrl = make_controller(topo)
    phases = DEMO_PHASES[topo]

    renderer = mujoco.Renderer(m, height=height, width=width)
    opt = mujoco.MjvOption()
    opt.geomgroup[:] = 0
    opt.geomgroup[0] = 1  # floor
    opt.geomgroup[2] = 1  # FULL-CAD visual meshes ONLY (NO collision boxes!)

    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance = spec["dist"]
    cam.elevation = spec["elev"]
    cam.azimuth = spec["azim"]

    bids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"r{i}_chassis") for i in range(n)]
    font_title = _get_font(20)
    font_sub = _get_font(16)

    frames: list[np.ndarray] = []
    total_ctrl_steps = 1200  # 12.0 s at 100 Hz
    render_stride = 100 // fps  # 4 -> 25 fps

    for s in range(total_ctrl_steps):
        t = s * 0.01
        vxc, wzc, p_label = phases[-1][2], phases[-1][3], phases[-1][4]
        for t0, t1, vx_, wz_, lbl_ in phases:
            if t0 <= t < t1:
                vxc, wzc, p_label = vx_, wz_, lbl_
                break

        u = ctrl.step(m, d, t, vxc, wzc)
        d.ctrl[:] = u
        for _ in range(10):
            mujoco.mj_step(m, d)

        if s % render_stride == 0:
            com = np.mean([d.xpos[b] for b in bids], axis=0)
            cam.lookat[:] = [com[0], com[1], 0.16]
            renderer.update_scene(d, camera=cam, scene_option=opt)
            rgb = renderer.render()

            vx_c, wz_c = swarm_com_vel(m, d, n, ref_idx)
            pw = sum(C_CU_WHEEL * float(u[2 * i]) ** 2 for i in range(n))
            pf = sum(C_CU_FLY * float(u[2 * i + 1]) ** 2 for i in range(n))
            rpm = float(np.mean([abs(0.5 * float(d.qvel[12 * i + 10])) * 60.0 / (2.0 * math.pi) for i in range(n)]))

            img = Image.fromarray(rgb)
            draw = ImageDraw.Draw(img, "RGBA")
            draw.rectangle([(0, 0), (width, 64)], fill=(12, 16, 24, 195))
            draw.text((14, 8), f"{spec['label']}   [t = {t:4.1f}s]", fill=(255, 255, 255, 255), font=font_title)
            draw.text((14, 36), p_label, fill=(130, 225, 255, 255), font=font_sub)

            draw.rectangle([(0, height - 38), (width, height)], fill=(12, 16, 24, 195))
            hud = (
                f"vx={vx_c:+.2f} (cmd {vxc:+.2f}) m/s  |  "
                f"wz={wz_c:+.2f} (cmd {wzc:+.2f}) rad/s  |  "
                f"P_w={pw:4.2f}W  P_fly={pf:4.2f}W  |  Fly={rpm:4.0f} RPM"
            )
            if topo == "grid_2x2":
                e1 = "ON" if getattr(ctrl, "eq1_locked", True) else "OFF"
                e2 = "ON" if getattr(ctrl, "eq2_locked", True) else "OFF"
                gap_txt = f"{getattr(ctrl, 'gap_mm', 0.0):4.1f}mm"
                hud = (
                    f"vx={vx_c:+.2f} wz={wz_c:+.2f}  |  "
                    f"P_w={pw:4.2f}W P_fly=0.00W  |  "
                    f"eq1(R)={e1} eq2(L)={e2} gap={gap_txt}"
                )
            draw.text((14, height - 29), hud, fill=(235, 245, 255, 255), font=font_sub)
            frames.append(np.asarray(img))

    renderer.close()
    out_mp4 = OUT_DIR / f"{topo}_ctrl_eval.mp4"
    imageio.mimsave(str(out_mp4), frames, fps=fps, codec="libx264", quality=8)
    print(f"  [video] Saved {out_mp4.name} ({len(frames)} frames, {width}x{height}@{fps}fps)")
    return frames


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-render", action="store_true")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    print("=== 1. Standardized 8-Command Evaluation (All 6 Topologies, 7cc0db2 5.499 kg PETG) ===")
    results = {}
    for topo in TOPO_SPECS:
        res = eval_topology(topo)
        results[topo] = res
        print(
            f"  {topo:12s}: surv={res['survival_pct']:5.1f}%  "
            f"vx_rmse={res['vx_rmse']:.3f}  wz_rmse={res['wz_rmse']:.3f}  "
            f"Pw={res['P_wheel_W']:5.2f}W  Pf={res['P_fly_W']:5.2f}W  "
            f"P_tot={res['P_total_W']:5.2f}W ({res['P_per_robot_W']:.2f}W/r)  rpm={res['fly_rpm']:.0f}"
        )
        if topo == "t_shape_3p1":
            print(f"    -> t_shape_3p1 per-robot Pw={res['per_robot_Pw_W']}  Pf={res['per_robot_Pf_W']}")

    print("\n=== 2. Single Dual-Regime Turning Verification (Low-Speed Nod + High-Speed Carve) ===")
    dual = eval_single_dual_regime()
    for k, v in dual.items():
        print(f"  {k:14s}: ok={v['ok']}  vx={v['mean_vx']:+.3f}  wz={v['mean_wz']:+.3f}  dyaw(8s)={v['dyaw_deg_8s']:+6.1f}deg  P={v['P_total_W']:.2f}W  rpm={v['mean_rpm']:.0f}")

    summary = {"bench8": results, "single_dual_regime": dual}
    metrics_path = OUT_DIR / "eval_all6_ctrl_metrics.json"
    metrics_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved metrics -> {metrics_path}")

    if args.no_render:
        return

    print("\n=== 3. Rendering Full-CAD 13-STL MP4 Videos Locally ===")
    all_frames = {}
    for topo in TOPO_SPECS:
        all_frames[topo] = render_topology_video(topo)

    # Compose 1920x1080 2x2 main grid (single, side_1x2, snake_3x1, t_shape_3p1)
    n_f = len(all_frames["single"])
    grid_2x2 = []
    for k in range(n_f):
        top_row = np.concatenate([all_frames["single"][k], all_frames["side_1x2"][k]], axis=1)
        bot_row = np.concatenate([all_frames["snake_3x1"][k], all_frames["t_shape_3p1"][k]], axis=1)
        grid_2x2.append(np.concatenate([top_row, bot_row], axis=0))
    out_2x2 = OUT_DIR / "all4_main_ctrl_comparison.mp4"
    imageio.mimsave(str(out_2x2), grid_2x2, fps=25, codec="libx264", quality=8)
    print(f"  [video] Saved {out_2x2.name} (1920x1080@25fps)")

    # Compose 1920x540 1x2 scalability grid (side_1x3 | snake_4x1)
    grid_1x2 = [np.concatenate([all_frames["side_1x3"][k], all_frames["snake_4x1"][k]], axis=1) for k in range(n_f)]
    out_1x2 = OUT_DIR / "scalability_1x3_4x1_ctrl.mp4"
    imageio.mimsave(str(out_1x2), grid_1x2, fps=25, codec="libx264", quality=8)
    print(f"  [video] Saved {out_1x2.name} (1920x540@25fps)")
    print(f"\nALL DONE in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
