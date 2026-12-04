"""Train and evaluate energy-aware PPO velocity-tracking policies for GyroRoll R1B topologies.

Usage:
  python src/rl/train_ppo.py --topology single    --steps 600000 --n-envs 8
  python src/rl/train_ppo.py --topology side_1x2  --steps 600000 --n-envs 8
  python src/rl/train_ppo.py --topology snake_2x1 --steps 700000 --n-envs 8
  python src/rl/train_ppo.py --topology snake_3x1 --steps 800000 --n-envs 8
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

from compose_mjcf import build_topology_xml
from gyroroll_env import GyroRollSwarmEnv

ROOT = Path(__file__).resolve().parents[2]


def make_env(topology: str, energy_weight: float, seed: int, rank: int):
    def _init():
        return GyroRollSwarmEnv(
            topology=topology,
            fast_xml=True,
            energy_weight=energy_weight,
            episode_seconds=12.0,
            seed=seed + rank * 101,
        )
    return _init


def evaluate_policy(model: PPO, vec_norm: VecNormalize, topology: str, energy_weight: float):
    """Evaluate across standardized velocity commands and log exact Watts & RMSE."""
    test_cmds = [
        (0.0, 0.0),    # Balance / station-keeping
        (0.5, 0.0),    # Straight cruise 0.5 m/s
        (0.9, 0.0),    # Fast cruise 0.9 m/s
        (0.5, 0.4),    # Left curve
        (0.5, -0.4),   # Right curve
        (-0.4, 0.0),   # Reverse
    ]
    per_cmd = []
    all_vx_err, all_wz_err = [], []
    all_p_tot, all_p_w, all_p_f, all_fly_rpm = [], [], [], []
    survived = 0

    for idx, cmd in enumerate(test_cmds):
        env = GyroRollSwarmEnv(
            topology=topology, fast_xml=True, energy_weight=energy_weight,
            episode_seconds=10.0, fixed_command=cmd, seed=1000 + idx,
        )
        obs, _ = env.reset()
        done = False
        vx_errs, wz_errs, p_tots, p_ws, p_fs, f_rpms = [], [], [], [], [], []
        steps = 0
        while not done:
            obs_n = vec_norm.normalize_obs(obs)
            action, _ = model.predict(obs_n, deterministic=True)
            obs, _, term, trunc, info = env.step(action)
            done = term or trunc
            steps += 1
            if steps > 25:  # skip 0.5 s initial acceleration transient
                vx_errs.append((info["vx"] - info["vx_cmd"]) ** 2)
                wz_errs.append((info["wz"] - info["wz_cmd"]) ** 2)
                p_tots.append(info["p_total_W"])
                p_ws.append(info["p_wheel_W"])
                p_fs.append(info["p_fly_W"])
                f_rpms.append(info["fly_rpm"])
        ok = (not term) and (steps >= env.max_steps)
        if ok:
            survived += 1
        vx_rmse = math.sqrt(float(np.mean(vx_errs))) if vx_errs else 9.9
        wz_rmse = math.sqrt(float(np.mean(wz_errs))) if wz_errs else 9.9
        p_tot = float(np.mean(p_tots)) if p_tots else 0.0
        p_w = float(np.mean(p_ws)) if p_ws else 0.0
        p_f = float(np.mean(p_fs)) if p_fs else 0.0
        rpm = float(np.mean(f_rpms)) if f_rpms else 0.0
        per_cmd.append({
            "cmd_vx_ms": cmd[0], "cmd_wz_rads": cmd[1],
            "survived_10s": ok, "steps": steps,
            "vx_rmse_ms": round(vx_rmse, 3), "wz_rmse_rads": round(wz_rmse, 3),
            "power_total_W": round(p_tot, 2),
            "power_per_robot_W": round(p_tot / env.n_robots, 2),
            "wheel_power_per_robot_W": round(p_w / env.n_robots, 2),
            "flywheel_power_per_robot_W": round(p_f / env.n_robots, 2),
            "avg_flywheel_rpm": round(rpm, 1),
        })
        all_vx_err.extend(vx_errs)
        all_wz_err.extend(wz_errs)
        all_p_tot.extend(p_tots)
        all_p_w.extend(p_ws)
        all_p_f.extend(p_fs)
        all_fly_rpm.extend(f_rpms)

    n_rob = GyroRollSwarmEnv(topology=topology, fast_xml=True).n_robots
    mean_p = float(np.mean(all_p_tot)) if all_p_tot else 0.0
    mean_pw = float(np.mean(all_p_w)) if all_p_w else 0.0
    mean_pf = float(np.mean(all_p_f)) if all_p_f else 0.0
    return {
        "topology": topology,
        "n_robots": n_rob,
        "survival_rate_pct": round(100.0 * survived / len(test_cmds), 1),
        "vx_rmse_ms": round(math.sqrt(float(np.mean(all_vx_err))) if all_vx_err else 9.9, 3),
        "wz_rmse_rads": round(math.sqrt(float(np.mean(all_wz_err))) if all_wz_err else 9.9, 3),
        "mean_total_power_W": round(mean_p, 2),
        "mean_power_per_robot_W": round(mean_p / n_rob, 2),
        "mean_wheel_power_per_robot_W": round(mean_pw / n_rob, 2),
        "mean_flywheel_power_per_robot_W": round(mean_pf / n_rob, 2),
        "mean_flywheel_rpm": round(float(np.mean(all_fly_rpm)) if all_fly_rpm else 0.0, 1),
        "per_command": per_cmd,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--topology", required=True, choices=["single", "side_1x2", "snake_2x1", "snake_3x1"])
    parser.add_argument("--steps", type=int, default=600_000)
    parser.add_argument("--n-envs", type=int, default=8)
    parser.add_argument("--energy-weight", type=float, default=0.008)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "runs" / "rl_energy")
    args = parser.parse_args()

    # Ensure MJCF exists before spawning worker processes
    build_topology_xml(args.topology, fast_headless=True)
    build_topology_xml(args.topology, fast_headless=False)

    run_dir = args.out_dir / args.topology
    run_dir.mkdir(parents=True, exist_ok=True)

    vec_cls = SubprocVecEnv if args.n_envs > 1 else DummyVecEnv
    env = vec_cls([make_env(args.topology, args.energy_weight, args.seed, i) for i in range(args.n_envs)])
    env = VecNormalize(env, norm_obs=True, norm_reward=True, clip_obs=10.0)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    print(f"[{args.topology}] Starting PPO ({args.steps:,} steps, {args.n_envs} envs, device={device}, energy_w={args.energy_weight})", flush=True)

    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=3e-4,
        n_steps=2048 // max(1, args.n_envs // 4),
        batch_size=256,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.002,
        policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256])),
        device=device,
        seed=args.seed,
        verbose=1,
    )
    model.learn(total_timesteps=args.steps, progress_bar=False)
    elapsed = time.time() - t0

    model.save(run_dir / "ppo_policy.zip")
    env.save(run_dir / "vec_normalize.pkl")
    env.training = False
    env.norm_reward = False

    metrics = evaluate_policy(model, env, args.topology, args.energy_weight)
    metrics["train_steps"] = args.steps
    metrics["train_seconds"] = round(elapsed, 1)
    metrics["energy_weight"] = args.energy_weight
    (run_dir / "eval_metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[{args.topology}] DONE in {elapsed:.1f}s -> {json.dumps({k: v for k, v in metrics.items() if k != 'per_command'}, ensure_ascii=False)}", flush=True)
    env.close()


if __name__ == "__main__":
    main()
