"""Custom Radar-Camera data fusion pipeline.

Performs:
1. Multi-sweep ego- & radial-motion-compensated radar accumulation in global frame.
2. ARS408 quality & ambiguity filtering with sensor-reported RMS noise decoding.
3. Frustum-based radar-to-2D-bbox projection with configurable inner-box shrink.
4. Density clustering (DBSCAN) outlier rejection to suppress background/multipath bleed.
5. Bumper-to-center radial offset correction using class-prior box dimensions.
6. Explicit uncertainty modeling for fused, camera-only fallback, and radar-only detections.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from sklearn.cluster import DBSCAN

from src.detector import Detection2D
from src.geometry import (
    camera_bearing_ray,
    pinhole_depth_from_bbox_height,
    project_points_to_image,
    rotate_vectors,
    transform_points,
)
from src.nuscenes_loader import (
    ARS408_RMS_STD,
    CLASS_PRIORS_WLH,
    KeyframeSample,
    load_radar_pcd,
)

FusionMode = Literal["fusion", "camera_only", "radar_only"]


@dataclass
class FusionConfig:
    """Hyperparameters controlling radar filtering, association, and ablation modes."""

    mode: FusionMode = "fusion"
    num_radar_sweeps: int = 5
    compensate_sweep_motion: bool = True
    filter_radar_quality: bool = True
    min_rcs: float = -10.0
    max_range_m: float = 65.0
    min_range_m: float = 1.5
    inner_box_shrink_x: float = 0.12  # Shrink left/right edges to reject adjacent clutter
    inner_box_shrink_y_top: float = 0.10
    inner_box_shrink_y_bot: float = 0.05
    use_dbscan_clustering: bool = True
    dbscan_eps_m: float = 2.5
    dbscan_min_samples: int = 1
    apply_surface_offset: bool = True  # Offset nearest-surface radar hit toward box center
    use_camera_only_fallback: bool = True
    use_radar_only_dynamic: bool = False  # Enable to track moving objects missed by camera
    radar_only_min_pts: int = 3
    radar_only_min_speed: float = 1.5  # m/s
    radar_only_min_rcs: float = 2.0
    camera_bearing_std_rad: float = 0.020
    pos_noise_floor_m: float = 0.60
    doppler_noise_floor_mps: float = 0.35
    enable_doppler: bool = True


@dataclass
class RadarPointCloud:
    """Aggregated radar points transformed into global and camera frames."""

    points_global: np.ndarray        # (N, 3)
    points_cam: np.ndarray           # (N, 3)
    uv: np.ndarray                   # (N, 2) projected pixels
    depths: np.ndarray               # (N,) camera-frame Z
    in_image: np.ndarray             # (N,) bool mask
    vel_comp_global: np.ndarray      # (N, 3) ego-compensated radial vel vector in global frame
    radial_speed: np.ndarray         # (N,) signed radial speed along radar->point ray (m/s)
    rcs: np.ndarray                  # (N,)
    dyn_prop: np.ndarray             # (N,)
    ambig_state: np.ndarray          # (N,)
    invalid_state: np.ndarray        # (N,)
    pos_std: np.ndarray              # (N,) approximate isotropic XY std (m)
    vel_std: np.ndarray              # (N,) radial velocity std (m/s)
    sweep_age_s: np.ndarray          # (N,) age relative to keyframe (s)
    sensor_origin_global: np.ndarray # (3,) current radar origin in global frame


@dataclass
class FusedMeasurement:
    """Single 3D object measurement ready for the EKF tracker."""

    source: Literal["fused", "camera_only", "radar_only"]
    category: str
    score: float
    bbox_xyxy: list[float] | None
    position_global: np.ndarray       # (3,) [x, y, z]
    pos_std_xyz: np.ndarray           # (3,) per-axis std (m) in global frame
    size_wlh: np.ndarray              # (3,) [w, l, h]
    cam_bearing_rad: float | None     # Horizontal bearing in CAM_FRONT (atan2(x_c, z_c))
    cam_bearing_std_rad: float
    radar_origin_global: np.ndarray   # (3,)
    radial_speed_mps: float | None    # Signed radial speed (m/s), positive = receding
    radial_speed_std_mps: float
    num_radar_pts: int
    raw_radar_pts_idx: list[int] = field(default_factory=list)
    mean_rcs: float = 0.0
    depth_cam_m: float = 0.0
    has_ambig_doppler: bool = False


def _decode_rms(indices: np.ndarray, floor: float) -> np.ndarray:
    idx = np.clip(np.rint(indices).astype(int), 0, len(ARS408_RMS_STD) - 1)
    return np.maximum(ARS408_RMS_STD[idx], floor)


def aggregate_radar_sweeps(
    sample: KeyframeSample,
    cfg: FusionConfig,
) -> RadarPointCloud:
    """Load, filter, motion-compensate, and project radar sweeps for a keyframe."""
    t_ref_us = sample.radar.timestamp_us
    origin_global = sample.radar.T_sensor_to_global[:3, 3]
    T_global_to_cam = sample.camera.T_global_to_sensor

    all_pts_g = []
    all_vel_g = []
    all_v_rad = []
    all_rcs = []
    all_dyn = []
    all_ambig = []
    all_inv = []
    all_pos_std = []
    all_vel_std = []
    all_age = []

    sweeps_to_use = sample.radar_sweeps[: max(1, cfg.num_radar_sweeps)]
    for sw in sweeps_to_use:
        data = load_radar_pcd(sw.filepath)
        n = len(data["x"])
        if n == 0:
            continue

        pts_rad = np.column_stack([data["x"], data["y"], data["z"]])
        ranges = np.linalg.norm(pts_rad[:, :2], axis=1)
        mask = (ranges >= cfg.min_range_m) & (ranges <= cfg.max_range_m)

        invalid_state = data["invalid_state"]
        ambig_state = data["ambig_state"]
        rcs = data["rcs"]
        dyn_prop = data["dyn_prop"]

        if cfg.filter_radar_quality:
            # nuScenes ARS408: invalid_state == 0 is valid; allow valid & unambiguous RCS points
            mask &= invalid_state == 0
            mask &= rcs >= cfg.min_rcs
            # Drop clusters with completely invalid Doppler ambiguity state (0=invalid)
            mask &= ambig_state != 0

        if not np.any(mask):
            continue

        pts_rad = pts_rad[mask]
        vx_comp = data["vx_comp"][mask]
        vy_comp = data["vy_comp"][mask]
        rcs = rcs[mask]
        dyn_prop = dyn_prop[mask]
        ambig_state = ambig_state[mask]
        invalid_state = invalid_state[mask]
        x_rms = _decode_rms(data["x_rms"][mask], cfg.pos_noise_floor_m)
        y_rms = _decode_rms(data["y_rms"][mask], cfg.pos_noise_floor_m)
        vx_rms = _decode_rms(data["vx_rms"][mask], cfg.doppler_noise_floor_mps)
        vy_rms = _decode_rms(data["vy_rms"][mask], cfg.doppler_noise_floor_mps)

        vel_rad = np.column_stack([vx_comp, vy_comp, np.zeros_like(vx_comp)])
        pts_g = transform_points(pts_rad, sw.T_sensor_to_global)
        vel_g = rotate_vectors(vel_rad, sw.T_sensor_to_global)

        # Signed radial velocity along sensor->point unit vector in radar frame
        xy_norm = np.maximum(np.linalg.norm(pts_rad[:, :2], axis=1), 1e-6)
        r_hat = pts_rad[:, :2] / xy_norm[:, None]
        v_rad = r_hat[:, 0] * vx_comp + r_hat[:, 1] * vy_comp

        age_s = (t_ref_us - sw.timestamp_us) * 1e-6
        # Forward-propagate moving radar points to current keyframe time
        if cfg.compensate_sweep_motion and abs(age_s) > 1e-4:
            is_moving = np.isin(dyn_prop.astype(int), [0, 2, 6])
            pts_g[is_moving] += vel_g[is_moving] * age_s

        # Inflate uncertainty slightly for older sweeps
        age_inflate = np.sqrt(1.0 + (abs(age_s) / 0.15) ** 2)
        pos_std = np.hypot(x_rms, y_rms) * age_inflate
        vel_std = np.hypot(vx_rms, vy_rms) * np.where(ambig_state == 3, 1.0, 3.0)

        all_pts_g.append(pts_g)
        all_vel_g.append(vel_g)
        all_v_rad.append(v_rad)
        all_rcs.append(rcs)
        all_dyn.append(dyn_prop)
        all_ambig.append(ambig_state)
        all_inv.append(invalid_state)
        all_pos_std.append(pos_std)
        all_vel_std.append(vel_std)
        all_age.append(np.full(len(pts_g), age_s, dtype=np.float64))

    if not all_pts_g:
        empty3 = np.empty((0, 3), dtype=np.float64)
        empty2 = np.empty((0, 2), dtype=np.float64)
        empty1 = np.empty((0,), dtype=np.float64)
        return RadarPointCloud(
            points_global=empty3,
            points_cam=empty3,
            uv=empty2,
            depths=empty1,
            in_image=np.zeros((0,), dtype=bool),
            vel_comp_global=empty3,
            radial_speed=empty1,
            rcs=empty1,
            dyn_prop=empty1,
            ambig_state=empty1,
            invalid_state=empty1,
            pos_std=empty1,
            vel_std=empty1,
            sweep_age_s=empty1,
            sensor_origin_global=origin_global,
        )

    pts_g = np.vstack(all_pts_g)
    vel_g = np.vstack(all_vel_g)
    v_rad = np.concatenate(all_v_rad)
    rcs = np.concatenate(all_rcs)
    dyn_prop = np.concatenate(all_dyn)
    ambig_state = np.concatenate(all_ambig)
    invalid_state = np.concatenate(all_inv)
    pos_std = np.concatenate(all_pos_std)
    vel_std = np.concatenate(all_vel_std)
    age_s = np.concatenate(all_age)

    pts_cam = transform_points(pts_g, T_global_to_cam)
    uv, depths, in_image = project_points_to_image(
        pts_cam, sample.camera.K, sample.camera.width, sample.camera.height, min_depth=cfg.min_range_m
    )

    return RadarPointCloud(
        points_global=pts_g,
        points_cam=pts_cam,
        uv=uv,
        depths=depths,
        in_image=in_image,
        vel_comp_global=vel_g,
        radial_speed=v_rad,
        rcs=rcs,
        dyn_prop=dyn_prop,
        ambig_state=ambig_state,
        invalid_state=invalid_state,
        pos_std=pos_std,
        vel_std=vel_std,
        sweep_age_s=age_s,
        sensor_origin_global=origin_global,
    )


def _select_object_cluster(
    candidate_idx: np.ndarray,
    rpc: RadarPointCloud,
    bbox_xyxy: list[float],
    cfg: FusionConfig,
) -> np.ndarray:
    """Reject background/multipath depth outliers inside a 2D box."""
    if len(candidate_idx) <= 1 or not cfg.use_dbscan_clustering:
        return candidate_idx

    xy = rpc.points_global[candidate_idx, :2]
    labels = DBSCAN(eps=cfg.dbscan_eps_m, min_samples=cfg.dbscan_min_samples).fit_predict(xy)

    cx = 0.5 * (bbox_xyxy[0] + bbox_xyxy[2])
    bw = max(bbox_xyxy[2] - bbox_xyxy[0], 1.0)

    best_score = -1e9
    best_mask = None
    unique_labels = [lbl for lbl in np.unique(labels) if lbl >= 0]
    if not unique_labels:
        # Fallback: pick closest point to median depth
        med_d = np.median(rpc.depths[candidate_idx])
        keep = np.abs(rpc.depths[candidate_idx] - med_d) <= cfg.dbscan_eps_m
        return candidate_idx[keep] if np.any(keep) else candidate_idx

    for lbl in unique_labels:
        m = labels == lbl
        idx_c = candidate_idx[m]
        count = len(idx_c)
        med_depth = float(np.median(rpc.depths[idx_c]))
        mean_rcs = float(np.mean(rpc.rcs[idx_c]))
        # Normalized horizontal distance from box center
        u_dist = float(np.mean(np.abs(rpc.uv[idx_c, 0] - cx))) / (0.5 * bw)
        # Prefer dense, closer, centered, stronger-RCS clusters (suppresses far walls)
        score = (
            1.6 * np.log1p(count)
            - 0.06 * med_depth
            + 0.08 * np.clip(mean_rcs, -10.0, 25.0)
            - 0.7 * u_dist
        )
        if score > best_score:
            best_score = score
            best_mask = m

    return candidate_idx[best_mask] if best_mask is not None else candidate_idx


def _estimate_camera_only_measurement(
    det: Detection2D,
    sample: KeyframeSample,
    rpc: RadarPointCloud,
    cfg: FusionConfig,
) -> FusedMeasurement:
    """Fallback 3D position estimate using monocular pinhole height prior."""
    x1, y1, x2, y2 = det.bbox_xyxy
    u_c = 0.5 * (x1 + x2)
    v_c = 0.5 * (y1 + y2)
    bbox_h = max(y2 - y1, 1.0)
    w, l, h = CLASS_PRIORS_WLH.get(det.category, (1.9, 4.5, 1.7))

    K = sample.camera.K
    depth = pinhole_depth_from_bbox_height(bbox_h, h, K[1, 1], min_depth=2.0, max_depth=70.0)
    # Filter out extreme-range pinhole guesses beyond evaluation horizon (reduces FP floods)
    if depth > cfg.max_range_m:
        return None
    x_cam = (u_c - K[0, 2]) * depth / K[0, 0]
    y_cam = (v_c - K[1, 2]) * depth / K[1, 1]
    pt_cam = np.array([[x_cam, y_cam, depth]], dtype=np.float64)
    pos_g = transform_points(pt_cam, sample.camera.T_sensor_to_global)[0]

    # Monocular depth error scales strongly with range (~30% relative std)
    depth_std = max(3.0, 0.35 * depth)
    lat_std = max(0.8, 0.04 * depth)
    return FusedMeasurement(
        source="camera_only",
        category=det.category,
        score=det.score,
        bbox_xyxy=det.bbox_xyxy,
        position_global=pos_g,
        pos_std_xyz=np.array([depth_std, depth_std, max(1.0, 0.5 * lat_std)], dtype=np.float64),
        size_wlh=np.array([w, l, h], dtype=np.float64),
        cam_bearing_rad=camera_bearing_ray(u_c, K),
        cam_bearing_std_rad=cfg.camera_bearing_std_rad,
        radar_origin_global=rpc.sensor_origin_global,
        radial_speed_mps=None,
        radial_speed_std_mps=99.0,
        num_radar_pts=0,
        depth_cam_m=depth,
    )


def fuse_detections(
    sample: KeyframeSample,
    detections_2d: list[Detection2D],
    rpc: RadarPointCloud,
    cfg: FusionConfig,
) -> list[FusedMeasurement]:
    """Associate 2D camera boxes with radar clusters and produce 3D measurements."""
    measurements: list[FusedMeasurement] = []
    used_radar_idx: set[int] = set()
    K = sample.camera.K

    # 1. Camera-only mode (ablation)
    if cfg.mode == "camera_only":
        for det in detections_2d:
            m = _estimate_camera_only_measurement(det, sample, rpc, cfg)
            if m is not None:
                measurements.append(m)
        return measurements

    # 2. Radar-camera fusion mode
    if cfg.mode == "fusion":
        # Process closer/larger (higher area) boxes first so foreground claims its radar points
        ordered_dets = sorted(
            detections_2d,
            key=lambda d: (d.bbox_xyxy[2] - d.bbox_xyxy[0]) * (d.bbox_xyxy[3] - d.bbox_xyxy[1]),
            reverse=True,
        )
        valid_radar_indices = np.where(rpc.in_image)[0]

        for det in ordered_dets:
            x1, y1, x2, y2 = det.bbox_xyxy
            bw = max(x2 - x1, 1.0)
            bh = max(y2 - y1, 1.0)
            u_c = 0.5 * (x1 + x2)
            w, l, h = CLASS_PRIORS_WLH.get(det.category, (1.9, 4.5, 1.7))

            # Optional inner-box shrink to reduce background/pole/neighbor bleed
            sx1 = x1 + cfg.inner_box_shrink_x * bw
            sx2 = x2 - cfg.inner_box_shrink_x * bw
            sy1 = y1 + cfg.inner_box_shrink_y_top * bh
            sy2 = y2 - cfg.inner_box_shrink_y_bot * bh
            if sx2 <= sx1:
                sx1, sx2 = x1, x2
            if sy2 <= sy1:
                sy1, sy2 = y1, y2

            if len(valid_radar_indices) > 0:
                uv_v = rpc.uv[valid_radar_indices]
                inside = (
                    (uv_v[:, 0] >= sx1)
                    & (uv_v[:, 0] <= sx2)
                    & (uv_v[:, 1] >= sy1)
                    & (uv_v[:, 1] <= sy2)
                )
                cand_idx = valid_radar_indices[inside]
                # Exclude radar points already claimed by a larger foreground box
                cand_idx = np.array([i for i in cand_idx if int(i) not in used_radar_idx], dtype=int)
            else:
                cand_idx = np.empty((0,), dtype=int)

            # Fallback to full (unshrunk) 2D box if inner box caught nothing
            if len(cand_idx) == 0 and len(valid_radar_indices) > 0 and (
                cfg.inner_box_shrink_x > 0 or cfg.inner_box_shrink_y_top > 0
            ):
                uv_v = rpc.uv[valid_radar_indices]
                inside_full = (
                    (uv_v[:, 0] >= x1)
                    & (uv_v[:, 0] <= x2)
                    & (uv_v[:, 1] >= y1)
                    & (uv_v[:, 1] <= y2)
                )
                cand_idx = valid_radar_indices[inside_full]
                cand_idx = np.array([i for i in cand_idx if int(i) not in used_radar_idx], dtype=int)

            if len(cand_idx) > 0:
                inliers = _select_object_cluster(cand_idx, rpc, det.bbox_xyxy, cfg)
                used_radar_idx.update(int(i) for i in inliers)

                pts_g = rpc.points_global[inliers]
                # RCS-weighted geometric median proxy: median reduces outlier sensitivity
                center_xy = np.median(pts_g[:, :2], axis=0)

                # Correct classic radar bumper bias: offset along sensor->cluster ray by ~0.4*length
                depth_cam = float(np.median(rpc.depths[inliers]))
                if cfg.apply_surface_offset and det.category in {"car", "truck", "bus"}:
                    ray = center_xy - rpc.sensor_origin_global[:2]
                    ray_n = float(np.linalg.norm(ray))
                    if ray_n > 1.0:
                        center_xy = center_xy + (ray / ray_n) * (0.38 * l)

                # ARS408 has no elevation: estimate Z from ground plane (ego z + half object height)
                ego_z = sample.T_ego_to_global[2, 3]
                center_g = np.array([center_xy[0], center_xy[1], ego_z + 0.5 * h], dtype=np.float64)

                # Fuse sensor RMS + empirical cluster spread (floor prevents overconfidence)
                base_pos_std = float(np.median(rpc.pos_std[inliers]))
                spread = float(np.std(pts_g[:, :2])) if len(inliers) > 1 else 0.6
                xy_std = float(np.clip(np.hypot(base_pos_std, 0.35 * spread), cfg.pos_noise_floor_m, 4.5))
                # Shrink slightly with sqrt(N) up to a realistic floor
                xy_std = max(cfg.pos_noise_floor_m, xy_std / np.sqrt(min(len(inliers), 4)))

                # Doppler radial velocity summary (only trust unambiguous clusters when available)
                v_rad_val: float | None = None
                v_rad_std = 99.0
                has_ambig = bool(np.any(rpc.ambig_state[inliers] != 3))
                if cfg.enable_doppler:
                    unamb = rpc.ambig_state[inliers] == 3
                    v_idx = inliers[unamb] if np.any(unamb) else inliers
                    v_rad_val = float(np.median(rpc.radial_speed[v_idx]))
                    v_rad_std = float(np.median(rpc.vel_std[v_idx]))
                    if not np.any(unamb):
                        v_rad_std = max(v_rad_std, 2.5)

                measurements.append(
                    FusedMeasurement(
                        source="fused",
                        category=det.category,
                        score=det.score,
                        bbox_xyxy=det.bbox_xyxy,
                        position_global=center_g,
                        pos_std_xyz=np.array([xy_std, xy_std, 0.9], dtype=np.float64),
                        size_wlh=np.array([w, l, h], dtype=np.float64),
                        cam_bearing_rad=camera_bearing_ray(u_c, K),
                        cam_bearing_std_rad=cfg.camera_bearing_std_rad,
                        radar_origin_global=rpc.sensor_origin_global,
                        radial_speed_mps=v_rad_val,
                        radial_speed_std_mps=v_rad_std,
                        num_radar_pts=len(inliers),
                        raw_radar_pts_idx=[int(i) for i in inliers],
                        mean_rcs=float(np.mean(rpc.rcs[inliers])),
                        depth_cam_m=depth_cam,
                        has_ambig_doppler=has_ambig,
                    )
                )
            elif cfg.use_camera_only_fallback:
                m = _estimate_camera_only_measurement(det, sample, rpc, cfg)
                if m is not None:
                    measurements.append(m)

    # 3. Radar-only dynamic clusters (full radar-only ablation OR optional low-light complement)
    if cfg.mode == "radar_only" or cfg.use_radar_only_dynamic:
        avail_idx = np.array(
            [i for i in np.where(rpc.in_image)[0] if int(i) not in used_radar_idx],
            dtype=int,
        )
        if len(avail_idx) > 0:
            dyn_mask = np.isin(rpc.dyn_prop[avail_idx].astype(int), [0, 2, 6])
            rcs_mask = rpc.rcs[avail_idx] >= cfg.radar_only_min_rcs
            spd_mask = np.abs(rpc.radial_speed[avail_idx]) >= cfg.radar_only_min_speed
            cand = avail_idx[dyn_mask & rcs_mask & spd_mask]
            if cfg.mode == "radar_only":
                # In pure radar-only mode also allow high-RCS stationary/moving clusters
                cand = avail_idx[rpc.rcs[avail_idx] >= cfg.radar_only_min_rcs]

            if len(cand) >= 1:
                xy = rpc.points_global[cand, :2]
                labels = DBSCAN(eps=2.8, min_samples=cfg.radar_only_min_pts).fit_predict(xy)
                ego_z = sample.T_ego_to_global[2, 3]
                w, l, h = CLASS_PRIORS_WLH["car"]
                for lbl in np.unique(labels):
                    if lbl < 0:
                        continue
                    idx_c = cand[labels == lbl]
                    center_xy = np.median(rpc.points_global[idx_c, :2], axis=0)
                    if cfg.apply_surface_offset:
                        ray = center_xy - rpc.sensor_origin_global[:2]
                        ray_n = float(np.linalg.norm(ray))
                        if ray_n > 1.0:
                            center_xy = center_xy + (ray / ray_n) * (0.35 * l)
                    center_g = np.array([center_xy[0], center_xy[1], ego_z + 0.5 * h], dtype=np.float64)
                    xy_std = float(np.clip(np.median(rpc.pos_std[idx_c]), 1.0, 4.5))
                    v_rad_val = float(np.median(rpc.radial_speed[idx_c])) if cfg.enable_doppler else None
                    v_rad_std = float(np.median(rpc.vel_std[idx_c])) if cfg.enable_doppler else 99.0
                    measurements.append(
                        FusedMeasurement(
                            source="radar_only",
                            category="car",
                            score=0.5,
                            bbox_xyxy=None,
                            position_global=center_g,
                            pos_std_xyz=np.array([xy_std, xy_std, 1.2], dtype=np.float64),
                            size_wlh=np.array([w, l, h], dtype=np.float64),
                            cam_bearing_rad=None,
                            cam_bearing_std_rad=99.0,
                            radar_origin_global=rpc.sensor_origin_global,
                            radial_speed_mps=v_rad_val,
                            radial_speed_std_mps=v_rad_std,
                            num_radar_pts=len(idx_c),
                            raw_radar_pts_idx=[int(i) for i in idx_c],
                            mean_rcs=float(np.mean(rpc.rcs[idx_c])),
                            depth_cam_m=float(np.median(rpc.depths[idx_c])),
                            has_ambig_doppler=bool(np.any(rpc.ambig_state[idx_c] != 3)),
                        )
                    )

    return measurements
