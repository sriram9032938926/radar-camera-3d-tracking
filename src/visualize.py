"""Visualization suite: dual-panel 3D tracking video, ablation charts, and failure snapshots."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Any

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.detector import Detection2D
from src.evaluate import FrameEvalRecord
from src.fusion import RadarPointCloud
from src.geometry import (
    bev_box_corners,
    box_corners_3d,
    project_points_to_image,
    rotate_vectors,
    transform_points,
)
from src.nuscenes_loader import KeyframeSample
from src.tracker import TrackStateSnapshot

# Deterministic high-contrast BGR palette for track IDs
_TRACK_COLORS_BGR: list[tuple[int, int, int]] = [
    (255, 196, 0),    # cyan-blue
    (80, 220, 100),   # emerald
    (0, 180, 255),    # amber
    (220, 120, 255),  # violet-pink
    (0, 235, 215),    # yellow-lime
    (255, 140, 80),   # sky-blue
    (110, 100, 255),  # coral
    (180, 255, 120),  # mint
    (255, 100, 200),  # magenta
    (0, 140, 255),    # orange
]

# 12 wireframe edges of a 3D box (corners 0..3 top, 4..7 bottom)
_BOX_EDGES = [
    (0, 1), (1, 2), (2, 3), (3, 0),  # top face
    (4, 5), (5, 6), (6, 7), (7, 4),  # bottom face
    (0, 4), (1, 5), (2, 6), (3, 7),  # vertical pillars
]

# Dark UI palette (BGR)
_BG = (20, 22, 28)
_PANEL = (28, 31, 40)
_GRID = (48, 53, 66)
_TEXT = (232, 236, 244)
_MUTED = (145, 154, 170)


def _track_color(track_id: int) -> tuple[int, int, int]:
    return _TRACK_COLORS_BGR[(track_id - 1) % len(_TRACK_COLORS_BGR)]


def _doppler_color_bgr(v_rad: float) -> tuple[int, int, int]:
    """Color radar point by signed radial speed: blue=approaching, green=static, red=receding."""
    if v_rad < -1.0:
        t = min(1.0, abs(v_rad) / 10.0)
        return (int(255), int(180 * (1 - t) + 80 * t), int(50 * (1 - t)))
    if v_rad > 1.0:
        t = min(1.0, v_rad / 10.0)
        return (int(50 * (1 - t)), int(140 * (1 - t) + 40 * t), int(255))
    return (110, 230, 130)


def _draw_dashed_line(
    img: np.ndarray,
    pt1: tuple[int, int],
    pt2: tuple[int, int],
    color: tuple[int, int, int],
    thickness: int = 1,
    dash_len: int = 6,
) -> None:
    p1 = np.array(pt1, dtype=np.float64)
    p2 = np.array(pt2, dtype=np.float64)
    dist = float(np.linalg.norm(p2 - p1))
    if dist < 1.0:
        return
    u = (p2 - p1) / dist
    n_dashes = int(dist // (dash_len * 2)) + 1
    for i in range(n_dashes):
        a = p1 + u * (i * dash_len * 2)
        b = p1 + u * min(dist, i * dash_len * 2 + dash_len)
        cv2.line(img, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), color, thickness, cv2.LINE_AA)


def render_frame(
    sample: KeyframeSample,
    rpc: RadarPointCloud,
    dets_2d: list[Detection2D],
    tracks: list[TrackStateSnapshot],
    frame_eval: FrameEvalRecord | None,
    frame_idx: int,
    total_frames: int,
    scene_title: str,
    show_gt_in_cam: bool = False,
) -> np.ndarray:
    """Render a crisp 1280x640 dual-panel visualization (Camera 3D + BEV + telemetry)."""
    W, H = 1280, 640
    CAM_W, CAM_H = 840, 472
    BEV_X, BEV_W, BEV_H = 840, 440, 640

    canvas = np.full((H, W, 3), _BG, dtype=np.uint8)

    # ---------------- LEFT TOP: FRONT CAMERA WITH 3D BOXES ----------------
    img_raw = cv2.imread(str(sample.camera.filepath))
    if img_raw is None:
        img_raw = np.zeros((sample.camera.height, sample.camera.width, 3), dtype=np.uint8)
    orig_h, orig_w = img_raw.shape[:2]
    sx = CAM_W / orig_w
    sy = CAM_H / orig_h
    cam_view = cv2.resize(img_raw, (CAM_W, CAM_H), interpolation=cv2.INTER_AREA)

    # Subtle 2D YOLO boxes
    for det in dets_2d:
        x1, y1, x2, y2 = det.bbox_xyxy
        p1 = (int(x1 * sx), int(y1 * sy))
        p2 = (int(x2 * sx), int(y2 * sy))
        cv2.rectangle(cam_view, p1, p2, (200, 200, 200), 1, cv2.LINE_AA)

    # Projected radar points colored by Doppler radial speed
    for idx in np.where(rpc.in_image)[0]:
        u, v = rpc.uv[idx]
        px, py = int(u * sx), int(v * sy)
        col = _doppler_color_bgr(float(rpc.radial_speed[idx]))
        radius = 4 if rpc.rcs[idx] > 8.0 else 3
        cv2.circle(cam_view, (px, py), radius, (15, 15, 15), -1, cv2.LINE_AA)
        cv2.circle(cam_view, (px, py), max(2, radius - 1), col, -1, cv2.LINE_AA)

    T_g2c = sample.camera.T_global_to_sensor
    K = sample.camera.K

    # Optional GT wireframe in camera (subtle gray)
    if show_gt_in_cam:
        for gt in sample.annotations:
            c3 = box_corners_3d(gt.center_global, gt.size_wlh, gt.yaw_global)
            c_cam = transform_points(c3, T_g2c)
            if np.any(c_cam[:, 2] < 1.0):
                continue
            uv, _, _ = project_points_to_image(c_cam, K, min_depth=0.5)
            pts = [(int(p[0] * sx), int(p[1] * sy)) for p in uv]
            for a, b in _BOX_EDGES:
                _draw_dashed_line(cam_view, pts[a], pts[b], (180, 180, 180), 1, 5)

    # Draw camera-only/coast first so high-confidence fused 3D boxes sit cleanly on top
    ordered_tracks = sorted(tracks, key=lambda t: (t.source == "fused", t.hits))
    for tr in ordered_tracks:
        col = _track_color(tr.track_id)
        c3 = box_corners_3d(tr.center_global, tr.size_wlh, tr.yaw_global)
        c_cam = transform_points(c3, T_g2c)
        if np.min(c_cam[:, 2]) < 1.0:
            continue
        uv, _, _ = project_points_to_image(c_cam, K, min_depth=0.5)
        pts = [(int(p[0] * sx), int(p[1] * sy)) for p in uv]

        # Skip boxes completely far outside the resized view
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        if max(xs) < -20 or min(xs) > CAM_W + 20 or max(ys) < -20 or min(ys) > CAM_H + 20:
            continue

        # Subtle front-face translucent fill (corners 0, 1, 5, 4)
        front_poly = np.array([pts[0], pts[1], pts[5], pts[4]], dtype=np.int32)
        overlay = cam_view.copy()
        cv2.fillConvexPoly(overlay, front_poly, col)
        cv2.addWeighted(overlay, 0.14, cam_view, 0.86, 0, cam_view)

        thick = 2 if tr.source == "fused" else 1
        for a, b in _BOX_EDGES:
            if tr.source == "camera_only":
                _draw_dashed_line(cam_view, pts[a], pts[b], col, thick, 6)
            else:
                cv2.line(cam_view, pts[a], pts[b], col, thick, cv2.LINE_AA)

        # Compact ID badge above box (less overlap in dense scenes)
        center_cam = transform_points(tr.center_global[None, :], T_g2c)[0]
        dist_m = float(np.hypot(center_cam[0], center_cam[2]))
        spd_mps = float(np.hypot(tr.velocity_global[0], tr.velocity_global[1]))
        tag = {"fused": "F", "camera_only": "C", "radar_only": "R", "coast": "*"}.get(tr.source, "?")
        if spd_mps >= 1.5:
            label = f"#{tr.track_id} {tag} {dist_m:.0f}m {spd_mps:.1f}m/s"
        else:
            label = f"#{tr.track_id} {tag} {dist_m:.0f}m"

        lx = int(np.clip(min(xs), 4, CAM_W - 118))
        ly = int(np.clip(min(ys) - 5, 16, CAM_H - 8))
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.36, 1)
        cv2.rectangle(cam_view, (lx - 2, ly - th - 3), (lx + tw + 3, ly + 2), (18, 20, 26), -1)
        cv2.rectangle(cam_view, (lx - 2, ly - th - 3), (lx + tw + 3, ly + 2), col, 1)
        cv2.putText(cam_view, label, (lx + 1, ly - 1), cv2.FONT_HERSHEY_SIMPLEX, 0.36, _TEXT, 1, cv2.LINE_AA)

    # Top-left scene pill on camera
    pill = f"{sample.scene_name}  |  {scene_title}  |  Frame {frame_idx + 1}/{total_frames}"
    (pw, ph), _ = cv2.getTextSize(pill, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
    cv2.rectangle(cam_view, (10, 10), (22 + pw, 18 + ph + 8), (16, 18, 24), -1)
    cv2.putText(cam_view, pill, (16, 18 + ph + 1), cv2.FONT_HERSHEY_SIMPLEX, 0.48, _TEXT, 1, cv2.LINE_AA)

    canvas[0:CAM_H, 0:CAM_W] = cam_view

    # ---------------- LEFT BOTTOM: TELEMETRY & LEGEND ----------------
    hud = canvas[CAM_H:H, 0:CAM_W]
    hud[:] = _PANEL
    cv2.line(canvas, (0, CAM_H), (CAM_W, CAM_H), _GRID, 1)

    n_fused = sum(1 for t in tracks if t.source == "fused")
    n_cam = sum(1 for t in tracks if t.source == "camera_only")
    n_rad = sum(1 for t in tracks if t.source == "radar_only")
    n_coast = sum(1 for t in tracks if t.source == "coast")

    cv2.putText(
        hud,
        "RADAR-CAMERA 3D EKF TRACKING  |  nuScenes v1.0-mini (CAM_FRONT + RADAR_FRONT)",
        (16, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        _TEXT,
        1,
        cv2.LINE_AA,
    )

    stats_line = (
        f"Active Tracks: {len(tracks)}  (Fused [F]: {n_fused}   Cam-only [C]: {n_cam}   "
        f"Radar-only [R]: {n_rad}   Coast [*]: {n_coast})   |   Radar pts in FOV: {int(np.sum(rpc.in_image))}"
    )
    cv2.putText(hud, stats_line, (16, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (200, 212, 230), 1, cv2.LINE_AA)

    if frame_eval is not None:
        m_err = f"{np.mean(frame_eval.tp_errors_m):.2f} m" if frame_eval.tp_errors_m else "N/A"
        m_verr = f"{np.mean(frame_eval.tp_vel_errors_mps):.2f} m/s" if frame_eval.tp_vel_errors_mps else "N/A"
        eval_line = (
            f"Frame Eval (@4m):  TP={len(frame_eval.tp_errors_m)}   FP={frame_eval.fp_count}   "
            f"FN={frame_eval.fn_count}   IDSW={frame_eval.idsw_count}   |   "
            f"Mean Pos Err: {m_err}   Mean Vel Err: {m_verr}"
        )
        cv2.putText(hud, eval_line, (16, 86), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (130, 225, 170), 1, cv2.LINE_AA)

    # Legend strip
    ly = 122
    cv2.putText(hud, "LEGEND:", (16, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.40, _MUTED, 1, cv2.LINE_AA)
    items = [
        ("dot", (255, 120, 30), "Radar Approaching"),
        ("dot", (110, 230, 130), "Radar Static"),
        ("dot", (30, 80, 255), "Radar Receding"),
        ("solid", (255, 196, 0), "Fused 3D Track"),
        ("dash", (175, 180, 190), "GT Box (BEV)"),
    ]
    lx = 88
    for kind, col, text in items:
        if kind == "dot":
            cv2.circle(hud, (lx + 6, ly - 4), 4, col, -1, cv2.LINE_AA)
        elif kind == "solid":
            cv2.rectangle(hud, (lx, ly - 9), (lx + 14, ly + 1), col, 2)
        else:
            cv2.rectangle(hud, (lx, ly - 9), (lx + 14, ly + 1), col, 1)
        cv2.putText(hud, text, (lx + 20, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.39, _TEXT, 1, cv2.LINE_AA)
        lx += 145

    cv2.putText(
        hud,
        "Solid box = radar+camera fused  |  Dashed colored box = camera-only fallback (higher depth uncertainty)",
        (16, 150),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.37,
        _MUTED,
        1,
        cv2.LINE_AA,
    )

    # ---------------- RIGHT: BIRD'S-EYE VIEW (BEV) ----------------
    bev = canvas[0:BEV_H, BEV_X : BEV_X + BEV_W]
    bev[:] = (16, 18, 24)
    cv2.line(canvas, (BEV_X, 0), (BEV_X, BEV_H), _GRID, 1)

    # BEV metric mapping: camera-frame X (right) in [-22, +22], Z (forward) in [-5, +65]
    x_min, x_max = -22.0, 22.0
    z_min, z_max = -5.0, 65.0

    def to_bev(x_right: float, z_fwd: float) -> tuple[int, int]:
        u = int((x_right - x_min) / (x_max - x_min) * (BEV_W - 24) + 12)
        v = int((z_max - z_fwd) / (z_max - z_min) * (BEV_H - 54) + 38)
        return (u, v)

    # Range arcs & grid lines
    origin = to_bev(0.0, 0.0)
    px_per_m = (BEV_W - 24) / (x_max - x_min)
    for r_m in [10, 20, 30, 40, 50, 60]:
        r_px = int(r_m * px_per_m)
        cv2.ellipse(bev, origin, (r_px, int(r_m * (BEV_H - 54) / (z_max - z_min))), 0, 180, 360, _GRID, 1, cv2.LINE_AA)
        cv2.putText(bev, f"{r_m}m", (origin[0] + 6, to_bev(0.0, r_m)[1] + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.36, _MUTED, 1, cv2.LINE_AA)

    # Camera horizontal FOV cone (~65 deg)
    fov_half = np.arctan2(sample.camera.width / 2.0, K[0, 0])
    fov_far = 62.0
    left_pt = to_bev(-fov_far * np.tan(fov_half), fov_far)
    right_pt = to_bev(fov_far * np.tan(fov_half), fov_far)
    fov_overlay = bev.copy()
    cv2.fillConvexPoly(fov_overlay, np.array([origin, left_pt, right_pt], dtype=np.int32), (38, 48, 64))
    cv2.addWeighted(fov_overlay, 0.35, bev, 0.65, 0, bev)
    cv2.line(bev, origin, left_pt, (70, 90, 120), 1, cv2.LINE_AA)
    cv2.line(bev, origin, right_pt, (70, 90, 120), 1, cv2.LINE_AA)

    # Radar points in BEV
    for idx in np.where(rpc.in_image)[0]:
        pc = rpc.points_cam[idx]
        pt = to_bev(float(pc[0]), float(pc[2]))
        if 0 <= pt[0] < BEV_W and 32 <= pt[1] < BEV_H:
            cv2.circle(bev, pt, 2, _doppler_color_bgr(float(rpc.radial_speed[idx])), -1, cv2.LINE_AA)

    # Helper to transform global XY point to camera XZ BEV coords
    def global_xy_to_bev(xy_g: np.ndarray, z_ref: float) -> tuple[int, int]:
        p_c = transform_points(np.array([[xy_g[0], xy_g[1], z_ref]], dtype=np.float64), T_g2c)[0]
        return to_bev(float(p_c[0]), float(p_c[2]))

    # Ground-truth boxes (dashed light gray)
    for gt in sample.annotations:
        c4_g = bev_box_corners(gt.center_global[:2], gt.size_wlh[0], gt.size_wlh[1], gt.yaw_global)
        pts_bev = [global_xy_to_bev(p, gt.center_global[2]) for p in c4_g]
        for k in range(4):
            _draw_dashed_line(bev, pts_bev[k], pts_bev[(k + 1) % 4], (155, 162, 175), 1, 4)

    # Tracked boxes, trails, and velocity arrows
    for tr in tracks:
        col = _track_color(tr.track_id)
        # Trail
        if len(tr.history_xy) >= 2:
            trail_pts = [global_xy_to_bev(np.array(p), tr.center_global[2]) for p in tr.history_xy[-10:]]
            for k in range(len(trail_pts) - 1):
                cv2.line(bev, trail_pts[k], trail_pts[k + 1], col, 1, cv2.LINE_AA)

        c4_g = bev_box_corners(tr.center_global[:2], tr.size_wlh[0], tr.size_wlh[1], tr.yaw_global)
        pts_bev = [global_xy_to_bev(p, tr.center_global[2]) for p in c4_g]
        poly = np.array(pts_bev, dtype=np.int32)
        if tr.source == "camera_only":
            for k in range(4):
                _draw_dashed_line(bev, pts_bev[k], pts_bev[(k + 1) % 4], col, 2, 4)
        else:
            cv2.polylines(bev, [poly], True, col, 2, cv2.LINE_AA)

        # Velocity vector arrow (scaled by 0.6 s horizon)
        ctr_bev = global_xy_to_bev(tr.center_global[:2], tr.center_global[2])
        spd = float(np.hypot(tr.velocity_global[0], tr.velocity_global[1]))
        if spd > 0.6:
            tip_g = tr.center_global[:2] + tr.velocity_global[:2] * 0.6
            tip_bev = global_xy_to_bev(tip_g, tr.center_global[2])
            cv2.arrowedLine(bev, ctr_bev, tip_bev, col, 1, cv2.LINE_AA, tipLength=0.25)

        cv2.putText(bev, f"#{tr.track_id}", (ctr_bev[0] + 6, ctr_bev[1] - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.36, _TEXT, 1, cv2.LINE_AA)

    # Ego vehicle icon at bottom center
    ego_pts = np.array([to_bev(-1.0, 2.0), to_bev(1.0, 2.0), to_bev(1.0, -2.0), to_bev(-1.0, -2.0)], dtype=np.int32)
    cv2.fillConvexPoly(bev, ego_pts, (230, 235, 245))
    cv2.putText(bev, "EGO", (origin[0] - 12, origin[1] + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.35, _TEXT, 1, cv2.LINE_AA)

    # BEV Header
    cv2.rectangle(bev, (0, 0), (BEV_W, 30), _PANEL, -1)
    cv2.putText(bev, "BIRD'S-EYE VIEW  (Top-down, meters)", (14, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.46, _TEXT, 1, cv2.LINE_AA)

    return canvas


def encode_frames_to_mp4(frames: list[np.ndarray], out_path: Path, fps: float = 4.0) -> None:
    """Write frames to an H.264 MP4 compatible with browsers, GitHub, and desktop players."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not frames:
        raise ValueError("No frames to encode.")
    h, w = frames[0].shape[:2]

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is not None:
        tmp_avi = out_path.with_suffix(".tmp.mp4")
        writer = cv2.VideoWriter(str(tmp_avi), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        for fr in frames:
            writer.write(fr)
        writer.release()
        cmd = [
            ffmpeg, "-y", "-i", str(tmp_avi),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "24",
            "-movflags", "+faststart", str(out_path),
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        tmp_avi.unlink(missing_ok=True)
    else:
        writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        for fr in frames:
            writer.write(fr)
        writer.release()


def plot_ablation_and_ranges(
    ablation_summary: dict[str, dict[str, Any]],
    main_range_metrics: dict[str, dict[str, Any]],
    out_dir: Path,
) -> None:
    """Generate clean summary figures for the documentation."""
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")

    # 1. Ablation comparison chart
    names = list(ablation_summary.keys())
    motas = [ablation_summary[n]["mota"] * 100.0 for n in names]
    f1s = [ablation_summary[n]["f1"] * 100.0 for n in names]
    motps = [ablation_summary[n]["motp_m"] or 0.0 for n in names]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), dpi=150)
    x = np.arange(len(names))
    w = 0.36
    b1 = axes[0].bar(x - w / 2, motas, width=w, label="MOTA (%)", color="#2563eb")
    b2 = axes[0].bar(x + w / 2, f1s, width=w, label="F1 (%)", color="#10b981")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names, rotation=18, ha="right", fontsize=8.5)
    axes[0].set_ylabel("Score (%)")
    axes[0].set_title("Tracking Accuracy Across Ablations (@4m)")
    axes[0].legend(loc="lower right", fontsize=8.5)
    axes[0].axhline(0, color="#64748b", linewidth=0.8)
    for bar in list(b1) + list(b2):
        val = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width() / 2, val + (1.5 if val >= 0 else -5.5), f"{val:.1f}", ha="center", fontsize=7.5)

    b3 = axes[1].bar(x, motps, width=0.55, color="#f59e0b")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(names, rotation=18, ha="right", fontsize=8.5)
    axes[1].set_ylabel("Mean 2D Position Error (m)  [lower = better]")
    axes[1].set_title("Localization Error (MOTP @4m)")
    for bar in b3:
        val = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width() / 2, val + 0.05, f"{val:.2f}m", ha="center", fontsize=8)

    fig.tight_layout()
    fig.savefig(out_dir / "ablation_comparison.png")
    plt.close(fig)

    # 2. Range breakdown chart
    r_keys = list(main_range_metrics.keys())
    recalls = [main_range_metrics[k]["recall"] * 100.0 for k in r_keys]
    r_motp = [main_range_metrics[k]["motp_m"] or 0.0 for k in r_keys]

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8), dpi=150)
    rx = np.arange(len(r_keys))
    axes[0].bar(rx, recalls, color="#3b82f6", width=0.55)
    axes[0].set_xticks(rx)
    axes[0].set_xticklabels(r_keys)
    axes[0].set_ylim(0, 105)
    axes[0].set_ylabel("Recall (%)")
    axes[0].set_title("Detection Recall vs. Range (Proposed Fusion)")
    for i, v in enumerate(recalls):
        axes[0].text(i, v + 2.0, f"{v:.1f}%", ha="center", fontsize=8.5)

    axes[1].bar(rx, r_motp, color="#ef4444", width=0.55)
    axes[1].set_xticks(rx)
    axes[1].set_xticklabels(r_keys)
    axes[1].set_ylabel("Mean BEV Error (m)")
    axes[1].set_title("3D Localization Error vs. Range (Proposed Fusion)")
    for i, v in enumerate(r_motp):
        axes[1].text(i, v + 0.04, f"{v:.2f}m", ha="center", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_dir / "error_by_range.png")
    plt.close(fig)
