"""Render all 6 Unified Energy-Aware PPO v4 trajectories (7cc0db2 5.499 kg PETG model)
locally on Windows with full 13-STL visual R1B CAD meshes at 25 fps, and compose:
  - `runs/videos_v4/all4_main_v4_comparison.mp4` (1920x1080 2x2: single, side_1x2, snake_3x1, t_shape_3p1)
  - `runs/videos_v4/scalability_1x3_4x1_v4.mp4`  (1920x540 1x2: side_1x3 | snake_4x1)
"""

from __future__ import annotations

import math
from pathlib import Path

import imageio.v2 as imageio
import numpy as np

from render_local_cad_videos import compose_2x2_grid, render_trajectory_video

ROOT = Path(__file__).resolve().parents[2]
NPZ_PATH = ROOT / "runs" / "rl_energy_v4" / "trajectories_v4_12p5fps.npz"
VID_DIR = ROOT / "runs" / "videos_v4"

PHASE_STANDARD = {
    0: "Phase 1: Forward Cruise (+0.50 m/s)",
    1: "Phase 2: Left Turn (+0.50 m/s, +0.45 rad/s)",
    2: "Phase 3: Right Turn (+0.50 m/s, -0.45 rad/s)",
    3: "Phase 4: Symmetric Reverse (-0.50 m/s)",
}

PHASE_SINGLE = {
    0: "Phase 1: Low-Speed Turn (+0.30 m/s, +0.35 rad/s)",
    1: "Phase 2: High-Speed Left Camber (+1.20 m/s, +0.50)",
    2: "Phase 3: High-Speed Right Camber (+1.20 m/s, -0.50)",
    3: "Phase 4: Symmetric Reverse (-0.50 m/s)",
}

TITLES = {
    "single": "GyroRoll R1B (5.5 kg)  |  Single (1x1) Unified PPO v4",
    "side_1x2": "GyroRoll R1B (11.0 kg)  |  Side-by-Side (1x2) Unified PPO v4",
    "side_1x3": "GyroRoll R1B (16.5 kg)  |  Side-by-Side (1x3 -> 1xn) Unified PPO v4",
    "snake_3x1": "GyroRoll R1B (16.5 kg)  |  Snake (3x1, Passive Hinges) Unified PPO v4",
    "snake_4x1": "GyroRoll R1B (22.0 kg)  |  Snake (4x1 -> nx1, Passive) Unified PPO v4",
    "t_shape_3p1": "GyroRoll R1B (22.0 kg)  |  T-Shape (3+1, Passive Tail) Unified PPO v4",
}

BADGES = {
    "single": ("PPO v4  |  1.2m/s Camber", (96, 165, 250)),
    "side_1x2": ("PPO v4  |  wz 0.015  Fly 0.08W", (52, 211, 153)),
    "side_1x3": ("1xn Scale  |  wz 0.013  Fly 0.05W", (52, 211, 153)),
    "snake_3x1": ("Passive Hinges  |  Fly 0.51W/r", (251, 191, 36)),
    "snake_4x1": ("nx1 Scale  |  Fly 0.16W/r", (251, 191, 36)),
    "t_shape_3p1": ("Emergent 2-Wheel  |  wz 0.027", (167, 139, 250)),
}

N_ROBOTS = {
    "single": 1,
    "side_1x2": 2,
    "side_1x3": 3,
    "snake_3x1": 3,
    "snake_4x1": 4,
    "t_shape_3p1": 4,
}


def _upsample_2x_qpos(qpos_12: np.ndarray, n_robots: int) -> np.ndarray:
    """Upsample 150 frames @ 12.5 fps -> 300 frames @ 25 fps with normalized quat interpolation."""
    n = len(qpos_12)
    out = np.zeros((2 * n, qpos_12.shape[1]), dtype=np.float64)
    for i in range(n):
        q0 = qpos_12[i].astype(np.float64)
        q1 = qpos_12[min(i + 1, n - 1)].astype(np.float64)
        out[2 * i] = q0
        mid = 0.5 * (q0 + q1)
        # Hemisphere-aligned NLERP for each robot's freejoint quaternion [3:7]
        for r in range(n_robots):
            s = 13 * r + 3
            qa = q0[s : s + 4]
            qb = q1[s : s + 4]
            if float(np.dot(qa, qb)) < 0.0:
                qb = -qb
            qm = qa + qb
            nm = float(np.linalg.norm(qm))
            mid[s : s + 4] = qm / nm if nm > 1e-12 else qa
        out[2 * i + 1] = mid
    return out


def _upsample_2x_1d(arr: np.ndarray) -> np.ndarray:
    n = len(arr)
    out = np.zeros(2 * n, dtype=np.float32)
    for i in range(n):
        a0 = float(arr[i])
        a1 = float(arr[min(i + 1, n - 1)])
        out[2 * i] = a0
        out[2 * i + 1] = 0.5 * (a0 + a1)
    return out


def _extract_roll_deg(qpos_seq: np.ndarray, ref_robot: int = 0) -> np.ndarray:
    s = 13 * ref_robot + 3
    rolls = []
    for qpos in qpos_seq:
        w, x, y, z = qpos[s], qpos[s + 1], qpos[s + 2], qpos[s + 3]
        roll = math.atan2(2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y))
        rolls.append(math.degrees(roll))
    return np.array(rolls, dtype=np.float32)


def compose_1x2_side_by_side(video_paths: list[Path], output_path: Path, fps: int = 25) -> Path:
    readers = [imageio.get_reader(str(p)) for p in video_paths]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(
        str(output_path), fps=fps, codec="libx264", quality=8, pixelformat="yuv420p", macro_block_size=1
    )
    try:
        n_frames = min(r.count_frames() for r in readers)
        for i in range(n_frames):
            grid = np.concatenate([readers[0].get_data(i), readers[1].get_data(i)], axis=1)
            writer.append_data(grid)
    finally:
        writer.close()
        for r in readers:
            r.close()
    return output_path


def main():
    VID_DIR.mkdir(parents=True, exist_ok=True)
    d = np.load(NPZ_PATH, allow_pickle=True)
    fps_out = 25
    t_arr = _upsample_2x_1d(d["time"])
    phase_idx_12 = d["phase_idx"]
    phase_idx_25 = np.repeat(phase_idx_12, 2)

    rendered = {}
    for topo in ("single", "side_1x2", "side_1x3", "snake_3x1", "snake_4x1", "t_shape_3p1"):
        qpos_25 = _upsample_2x_qpos(d[f"{topo}__qpos"], N_ROBOTS[topo])
        ref_r = 1 if topo in ("snake_3x1", "snake_4x1", "t_shape_3p1", "side_1x3") else 0
        p_map = PHASE_SINGLE if topo == "single" else PHASE_STANDARD
        phase_arr = np.array([p_map.get(int(p), f"Phase {int(p)}") for p in phase_idx_25])

        telemetry = {
            "t": t_arr,
            "vx": _upsample_2x_1d(d[f"{topo}__vx"]),
            "vx_cmd": _upsample_2x_1d(d[f"{topo}__vx_cmd"]),
            "wz": _upsample_2x_1d(d[f"{topo}__wz"]),
            "wz_cmd": _upsample_2x_1d(d[f"{topo}__wz_cmd"]),
            "roll_deg": _extract_roll_deg(qpos_25, ref_robot=ref_r),
            "p_wheel_W": _upsample_2x_1d(d[f"{topo}__p_wheel_W"]),
            "p_fly_W": _upsample_2x_1d(d[f"{topo}__p_fly_W"]),
            "phase": phase_arr,
        }
        if topo in ("snake_3x1", "snake_4x1"):
            telemetry["h0_deg"] = np.degrees(qpos_25[:, 12]).astype(np.float32)
            telemetry["h1_deg"] = np.degrees(qpos_25[:, 25]).astype(np.float32)
        elif topo == "t_shape_3p1":
            telemetry["h0_deg"] = np.degrees(qpos_25[:, 25]).astype(np.float32)

        badge_text, badge_color = BADGES[topo]
        out_mp4 = VID_DIR / f"{topo}_v4_eval.mp4"
        render_trajectory_video(
            topology=topo,
            qpos_seq=qpos_25,
            telemetry=telemetry,
            output_path=out_mp4,
            title=TITLES[topo],
            fps=fps_out,
            width=960,
            height=540,
            badge=badge_text,
            badge_color=badge_color,
        )
        rendered[topo] = out_mp4
        print(f"Rendered {out_mp4} ({out_mp4.stat().st_size:,} bytes)")

    grid_main = VID_DIR / "all4_main_v4_comparison.mp4"
    compose_2x2_grid(
        [rendered["single"], rendered["side_1x2"], rendered["snake_3x1"], rendered["t_shape_3p1"]],
        grid_main,
        fps=fps_out,
    )
    print(f"Composed 2x2 main grid: {grid_main} ({grid_main.stat().st_size:,} bytes)")

    grid_scale = VID_DIR / "scalability_1x3_4x1_v4.mp4"
    compose_1x2_side_by_side([rendered["side_1x3"], rendered["snake_4x1"]], grid_scale, fps=fps_out)
    print(f"Composed 1x2 scalability grid: {grid_scale} ({grid_scale.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
