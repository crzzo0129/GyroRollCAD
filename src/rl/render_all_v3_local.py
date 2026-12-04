"""Render all 3 v3 RL trajectories (`single`, `side_1x2`, `snake_2x1`) with full R1B CAD meshes
locally on Windows, and compose the 1920x1080 2x2 comparison grid with `snake_3x1` 0-flywheel serpentine.
"""

from __future__ import annotations

import math
from pathlib import Path
import numpy as np

from render_local_cad_videos import compose_2x2_grid, render_trajectory_video

ROOT = Path(__file__).resolve().parents[2]
NPZ_PATH = ROOT / "runs" / "rl_energy_v3" / "trajectories_v3_25fps.npz"
VID_DIR = ROOT / "runs" / "videos"

PHASE_LABELS = {
    0: "Phase 1: Forward Cruise (+0.50 m/s)",
    1: "Phase 2: Left Turn (+0.50 m/s, +0.45 rad/s)",
    2: "Phase 3: Right Turn (+0.50 m/s, -0.45 rad/s)",
    3: "Phase 4: Symmetric Reverse (-0.50 m/s)",
}

TITLES = {
    "single": "GyroRoll R1B  |  Single (1x1) PPO v3 (5.0M steps)",
    "side_1x2": "GyroRoll R1B  |  Side-by-Side (1x2) PPO v3 (5.5M steps)",
    "snake_2x1": "GyroRoll R1B  |  Snake (2x1) PPO v3 (5.0M steps)",
}

BADGES = {
    "single": ("PPO v3  |  100% Surv", (96, 165, 250)),
    "side_1x2": ("PPO v3  |  wz RMSE 0.014", (52, 211, 153)),
    "snake_2x1": ("PPO v3  |  -46% Power", (251, 191, 36)),
}


def _extract_roll_deg(qpos_seq: np.ndarray) -> np.ndarray:
    rolls = []
    for qpos in qpos_seq:
        w, x, y, z = qpos[3], qpos[4], qpos[5], qpos[6]
        roll = math.atan2(2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y))
        rolls.append(math.degrees(roll))
    return np.array(rolls, dtype=np.float32)


def main():
    d = np.load(NPZ_PATH, allow_pickle=True)
    fps = int(d["fps"])
    t_arr = d["time"].astype(np.float32)
    phase_idx = d["phase_idx"]
    phase_arr = np.array([PHASE_LABELS.get(int(p), f"Phase {int(p)}") for p in phase_idx])

    rendered_paths = {}
    for topo in ("single", "side_1x2", "snake_2x1"):
        qpos = d[f"{topo}__qpos"].astype(np.float64)
        telemetry = {
            "t": t_arr,
            "vx": d[f"{topo}__vx"].astype(np.float32),
            "vx_cmd": d[f"{topo}__vx_cmd"].astype(np.float32),
            "wz": d[f"{topo}__wz"].astype(np.float32),
            "wz_cmd": d[f"{topo}__wz_cmd"].astype(np.float32),
            "roll_deg": _extract_roll_deg(qpos),
            "p_wheel_W": d[f"{topo}__p_wheel_W"].astype(np.float32),
            "p_fly_W": d[f"{topo}__p_fly_W"].astype(np.float32),
            "phase": phase_arr,
        }
        if topo == "snake_2x1":
            telemetry["h0_deg"] = np.degrees(qpos[:, 12]).astype(np.float32)

        badge_text, badge_color = BADGES[topo]
        out_mp4 = VID_DIR / f"{topo}_v3_eval.mp4"
        render_trajectory_video(
            topology=topo,
            qpos_seq=qpos,
            telemetry=telemetry,
            output_path=out_mp4,
            title=TITLES[topo],
            fps=fps,
            width=960,
            height=540,
            badge=badge_text,
            badge_color=badge_color,
        )
        rendered_paths[topo] = out_mp4
        print(f"Rendered {out_mp4} ({out_mp4.stat().st_size:,} bytes)")

    snake3_mp4 = VID_DIR / "snake_3x1_serpentine_0flywheel.mp4"
    grid_mp4 = VID_DIR / "all4_fullcad_comparison.mp4"
    compose_2x2_grid(
        [rendered_paths["single"], rendered_paths["side_1x2"], rendered_paths["snake_2x1"], snake3_mp4],
        grid_mp4,
        fps=fps,
    )
    print(f"Composed 2x2 grid {grid_mp4} ({grid_mp4.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
