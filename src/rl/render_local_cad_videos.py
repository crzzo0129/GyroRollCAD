"""Local Full-CAD MuJoCo Video Renderer for GyroRoll R1B Single & Swarm Controllers.

Renders crisp MP4 videos using the full 13-mesh visual CAD MJCF models in
`mujoco/swarms/{single,side_1x2,snake_2x1,snake_3x1}.xml` (never collision boxes),
with a smooth tracking camera and clean PIL telemetry HUD overlay.

Supports:
  1. Rendering any saved trajectory dict/NPZ (`qpos` at 25 fps + telemetry arrays)
  2. Composing a 1920x1080 2x2 comparison grid from 4 MP4 videos
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
SWARM_DIR = ROOT / "mujoco" / "swarms"


def _load_font(size: int) -> ImageFont.ImageFont:
    for name in ("consola.ttf", "arial.ttf", "DejaVuSansMono.ttf", "segoeui.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _draw_hud(
    frame: np.ndarray,
    title: str,
    lines_left: list[str],
    lines_right: list[str],
    badge: str | None = None,
    badge_color: tuple[int, int, int] = (46, 204, 113),
) -> np.ndarray:
    img = Image.fromarray(frame).convert("RGBA")
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    w, h = img.size

    font_title = _load_font(19)
    font_body = _load_font(15)
    font_badge = _load_font(15)

    # Top bar
    draw.rectangle([0, 0, w, 40], fill=(12, 18, 28, 205))
    draw.text((14, 10), title, fill=(242, 247, 252, 255), font=font_title)

    if badge:
        bbox = draw.textbbox((0, 0), badge, font=font_badge)
        bw = bbox[2] - bbox[0] + 20
        bx0 = w - bw - 14
        draw.rounded_rectangle([bx0, 7, w - 14, 33], radius=6, fill=(*badge_color, 230))
        draw.text((bx0 + 10, 11), badge, fill=(10, 16, 22, 255), font=font_badge)

    # Bottom telemetry bar
    n_rows = max(len(lines_left), len(lines_right), 1)
    bar_h = 16 + n_rows * 21
    y0 = h - bar_h
    draw.rectangle([0, y0, w, h], fill=(12, 18, 28, 195))
    for i, line in enumerate(lines_left):
        draw.text((14, y0 + 8 + i * 21), line, fill=(228, 238, 248, 255), font=font_body)
    for i, line in enumerate(lines_right):
        bbox = draw.textbbox((0, 0), line, font=font_body)
        tw = bbox[2] - bbox[0]
        draw.text((w - tw - 14, y0 + 8 + i * 21), line, fill=(170, 232, 255, 255), font=font_body)

    out = Image.alpha_composite(img, overlay).convert("RGB")
    return np.asarray(out, dtype=np.uint8)


def render_trajectory_video(
    topology: str,
    qpos_seq: np.ndarray,
    telemetry: dict[str, Any],
    output_path: Path,
    title: str,
    fps: int = 25,
    width: int = 960,
    height: int = 540,
    cam_distance: float | None = None,
    cam_elevation: float = -22.0,
    cam_azimuth_base: float = 132.0,
    cam_orbit_deg: float = 18.0,
    badge: str | None = None,
    badge_color: tuple[int, int, int] = (46, 204, 113),
) -> Path:
    """Replay qpos_seq on the full-CAD visual MJCF and save an MP4 video."""
    xml_path = SWARM_DIR / f"{topology}.xml"
    if not xml_path.is_file():
        raise FileNotFoundError(f"Missing full-CAD MJCF: {xml_path}")

    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)

    # Hide collision geoms (group 3) so ONLY real CAD visual meshes (group 2) + floor (group 0) render
    opt = mujoco.MjvOption()
    opt.geomgroup[:] = 0
    opt.geomgroup[0] = 1
    opt.geomgroup[1] = 1
    opt.geomgroup[2] = 1
    opt.geomgroup[3] = 0
    opt.sitegroup[:] = 0

    if cam_distance is None:
        cam_distance = {
            "single": 1.15,
            "side_1x2": 1.45,
            "side_1x3": 1.85,
            "snake_2x1": 1.55,
            "snake_3x1": 1.95,
            "snake_4x1": 2.35,
            "t_shape_3p1": 2.05,
        }.get(topology, 1.5)

    n_robots = {
        "single": 1,
        "side_1x2": 2,
        "side_1x3": 3,
        "snake_2x1": 2,
        "snake_3x1": 3,
        "snake_4x1": 4,
        "t_shape_3p1": 4,
    }[topology]
    chassis_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"r{i}_chassis") for i in range(n_robots)]

    renderer = mujoco.Renderer(model, height=height, width=width)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance = cam_distance
    cam.elevation = cam_elevation

    n_frames = len(qpos_seq)
    lookat_smooth = None

    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(
        str(output_path),
        fps=fps,
        codec="libx264",
        quality=8,
        pixelformat="yuv420p",
        macro_block_size=1,
    )

    try:
        for idx in range(n_frames):
            data.qpos[:] = qpos_seq[idx]
            mujoco.mj_forward(model, data)

            # Smooth centroid tracking
            center = np.mean([data.xpos[cid] for cid in chassis_ids], axis=0)
            target_lookat = np.array([center[0], center[1], 0.22], dtype=np.float64)
            if lookat_smooth is None:
                lookat_smooth = target_lookat.copy()
            else:
                lookat_smooth = 0.82 * lookat_smooth + 0.18 * target_lookat

            cam.lookat[:] = lookat_smooth
            cam.azimuth = cam_azimuth_base + cam_orbit_deg * math.sin(2.0 * math.pi * idx / max(1, n_frames))

            renderer.update_scene(data, camera=cam, scene_option=opt)
            rgb = renderer.render()

            t_s = float(telemetry["t"][idx]) if "t" in telemetry else idx / float(fps)
            vx = float(telemetry["vx"][idx]) if "vx" in telemetry else 0.0
            vx_cmd = float(telemetry["vx_cmd"][idx]) if "vx_cmd" in telemetry else None
            wz = float(telemetry["wz"][idx]) if "wz" in telemetry else 0.0
            wz_cmd = float(telemetry["wz_cmd"][idx]) if "wz_cmd" in telemetry else None
            roll_deg = float(telemetry["roll_deg"][idx]) if "roll_deg" in telemetry else 0.0
            p_w = float(telemetry["p_wheel_W"][idx]) if "p_wheel_W" in telemetry else 0.0
            p_f = float(telemetry["p_fly_W"][idx]) if "p_fly_W" in telemetry else 0.0
            p_tot = p_w + p_f
            phase = str(telemetry["phase"][idx]) if "phase" in telemetry else ""

            if vx_cmd is not None and wz_cmd is not None:
                l1 = f"t={t_s:5.2f}s  |  vx={vx:+.2f} (cmd {vx_cmd:+.2f}) m/s  |  wz={wz:+.2f} (cmd {wz_cmd:+.2f}) rad/s"
            else:
                x_pos = float(center[0])
                l1 = f"t={t_s:5.2f}s  |  x={x_pos:+.2f} m  |  vx={vx:+.2f} m/s  |  roll={roll_deg:+.1f} deg"

            if "h0_deg" in telemetry and "h1_deg" in telemetry:
                l2 = f"Phase: {phase}  |  Hinges: h0={telemetry['h0_deg'][idx]:+.1f} deg, h1={telemetry['h1_deg'][idx]:+.1f} deg"
            elif "h0_deg" in telemetry:
                l2 = f"Phase: {phase}  |  Hinge: h0={telemetry['h0_deg'][idx]:+.1f} deg  |  roll={roll_deg:+.1f} deg"
            else:
                l2 = f"Phase: {phase}  |  roll={roll_deg:+.1f} deg"

            r1 = f"Wheel: {p_w:5.2f} W  |  Flywheel: {p_f:5.2f} W"
            r2 = f"Total Elec Power: {p_tot:5.2f} W  ({p_tot / n_robots:4.2f} W/robot)"

            frame_hud = _draw_hud(rgb, title, [l1, l2], [r1, r2], badge=badge, badge_color=badge_color)
            writer.append_data(frame_hud)
    finally:
        writer.close()
        renderer.close()

    return output_path


def compose_2x2_grid(video_paths: list[Path], output_path: Path, fps: int = 25) -> Path:
    """Combine 4 960x540 MP4s into a single 1920x1080 2x2 comparison MP4."""
    if len(video_paths) != 4:
        raise ValueError("compose_2x2_grid requires exactly 4 video paths")
    readers = [imageio.get_reader(str(p)) for p in video_paths]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(
        str(output_path),
        fps=fps,
        codec="libx264",
        quality=8,
        pixelformat="yuv420p",
        macro_block_size=1,
    )
    try:
        n_frames = min(r.count_frames() for r in readers)
        for i in range(n_frames):
            f = [r.get_data(i) for r in readers]
            top = np.concatenate([f[0], f[1]], axis=1)
            bot = np.concatenate([f[2], f[3]], axis=1)
            grid = np.concatenate([top, bot], axis=0)
            writer.append_data(grid)
    finally:
        writer.close()
        for r in readers:
            r.close()
    return output_path
