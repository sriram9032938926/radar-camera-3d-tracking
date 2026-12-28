"""3D Extended Kalman Filter (EKF) Multi-Object Tracker in Global Frame.

State vector (6D Cartesian Constant Velocity in world frame):
    x = [p_x, p_y, p_z, v_x, v_y, v_z]^T

Key methodological design:
    Sequential Bayesian measurement updates per matched detection:
      1. Linear 3D position update (radar cluster or camera pinhole fallback, weighted by R_pos).
      2. Nonlinear camera horizontal bearing update h_cam(x) = atan2(x_cam, z_cam) with exact Jacobian.
      3. Nonlinear scalar radar Doppler update h_dop(x) = r_hat(x)^T * v with exact Jacobian
         (correctly models that 3D automotive radar observes ONLY radial velocity, avoiding
         tangential-velocity bias on crossing targets).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

from src.fusion import FusedMeasurement
from src.geometry import invert_transform, wrap_angle
from src.nuscenes_loader import SensorFrame

# Process acceleration noise (m/s^2) per coarse class
CLASS_ACCEL_STD: dict[str, float] = {
    "car": 2.5,
    "truck": 2.0,
    "bus": 1.8,
    "motorcycle": 3.0,
    "bicycle": 2.2,
    "pedestrian": 1.4,
}


@dataclass
class TrackStateSnapshot:
    """Snapshot of a confirmed active track for evaluation and rendering."""

    track_id: int
    category: str
    center_global: np.ndarray   # (3,)
    velocity_global: np.ndarray # (3,)
    size_wlh: np.ndarray        # (3,)
    yaw_global: float
    hits: int
    age: int
    time_since_update: int
    source: str                 # Last matched source ("fused", "camera_only", "radar_only", "coast")
    num_radar_pts: int
    cov_xy_trace: float
    bbox_xyxy: list[float] | None
    history_xy: list[tuple[float, float]] = field(default_factory=list)


class Track3D:
    """Single 3D object track managed by a 6D Constant-Velocity EKF."""

    def __init__(self, track_id: int, meas: FusedMeasurement, yaw_init: float) -> None:
        self.track_id = track_id
        self.category = meas.category
        self.size_wlh = meas.size_wlh.copy()
        self.yaw_global = yaw_init

        # Initialize radial velocity from Doppler when available (avoids v=0 bias on fast targets)
        vx0, vy0 = 0.0, 0.0
        v_var = 25.0
        if meas.radial_speed_mps is not None and meas.radial_speed_std_mps < 3.0:
            d = meas.position_global[:2] - meas.radar_origin_global[:2]
            r = float(np.linalg.norm(d))
            if r > 1.0:
                r_hat = d / r
                vx0 = float(r_hat[0] * meas.radial_speed_mps)
                vy0 = float(r_hat[1] * meas.radial_speed_mps)
                # Keep covariance generous in tangential direction (unobserved by single Doppler ping)
                v_var = 16.0

        self.x = np.array(
            [
                meas.position_global[0],
                meas.position_global[1],
                meas.position_global[2],
                vx0,
                vy0,
                0.0,
            ],
            dtype=np.float64,
        )
        px_var = float(meas.pos_std_xyz[0] ** 2)
        py_var = float(meas.pos_std_xyz[1] ** 2)
        pz_var = float(meas.pos_std_xyz[2] ** 2)
        self.P = np.diag([px_var, py_var, pz_var, v_var, v_var, 1.0])

        self.hits = 1
        self.age = 1
        self.time_since_update = 0
        self.last_source = meas.source
        self.last_num_radar_pts = meas.num_radar_pts
        self.last_bbox = meas.bbox_xyxy
        self.history_xy: list[tuple[float, float]] = [(float(self.x[0]), float(self.x[1]))]
        self.category_votes: dict[str, int] = {meas.category: 1}

    def predict(self, dt: float) -> None:
        """Constant-velocity state prediction with white-noise acceleration process covariance."""
        if dt <= 0.0:
            return
        F = np.eye(6, dtype=np.float64)
        F[0, 3] = dt
        F[1, 4] = dt
        F[2, 5] = dt

        sigma_a = CLASS_ACCEL_STD.get(self.category, 2.5)
        sigma_az = 0.25
        dt2 = dt * dt
        dt3 = dt2 * dt / 2.0
        dt4 = dt2 * dt2 / 4.0

        Q = np.zeros((6, 6), dtype=np.float64)
        for i, sa in ((0, sigma_a), (1, sigma_a), (2, sigma_az)):
            q = sa * sa
            Q[i, i] = dt4 * q
            Q[i, i + 3] = dt3 * q
            Q[i + 3, i] = dt3 * q
            Q[i + 3, i + 3] = dt2 * q

        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q
        self.age += 1
        self.time_since_update += 1

    def _joseph_update(self, innovation: np.ndarray, H: np.ndarray, R: np.ndarray) -> None:
        """Numerically stable Joseph-form EKF covariance update."""
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ innovation
        I_KH = np.eye(6, dtype=np.float64) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ R @ K.T
        self.P = 0.5 * (self.P + self.P.T)  # enforce symmetry

    def update(self, meas: FusedMeasurement, cam_frame: SensorFrame) -> None:
        """Sequential Bayesian update: (1) 3D position, (2) camera bearing, (3) scalar Doppler."""
        # 1. Linear 3D position update
        H_pos = np.zeros((3, 6), dtype=np.float64)
        H_pos[:3, :3] = np.eye(3, dtype=np.float64)
        R_pos = np.diag(meas.pos_std_xyz ** 2)
        inn_pos = meas.position_global - self.x[:3]
        self._joseph_update(inn_pos, H_pos, R_pos)

        # 2. Nonlinear camera horizontal bearing update: h_cam(x) = atan2(x_cam, z_cam)
        if meas.cam_bearing_rad is not None and meas.cam_bearing_std_rad < 1.0:
            T_g2c = invert_transform(cam_frame.T_sensor_to_global)
            R_g2c = T_g2c[:3, :3]
            p_cam = R_g2c @ self.x[:3] + T_g2c[:3, 3]
            xc, zc = p_cam[0], p_cam[2]
            denom = xc * xc + zc * zc
            if zc > 0.5 and denom > 0.25:
                theta_pred = float(np.arctan2(xc, zc))
                inn_theta = np.array([wrap_angle(meas.cam_bearing_rad - theta_pred)], dtype=np.float64)
                # Reject wild angular outliers (> 0.25 rad ~ 14 deg)
                if abs(inn_theta[0]) < 0.25:
                    # d(atan2(xc, zc))/d(p_cam) = [zc/denom, 0, -xc/denom]
                    d_theta_dp = np.array([zc / denom, 0.0, -xc / denom], dtype=np.float64)
                    H_cam = np.zeros((1, 6), dtype=np.float64)
                    H_cam[0, :3] = d_theta_dp @ R_g2c
                    R_cam = np.array([[meas.cam_bearing_std_rad ** 2]], dtype=np.float64)
                    self._joseph_update(inn_theta, H_cam, R_cam)

        # 3. Nonlinear scalar radar Doppler update: h_dop(x) = r_hat^T * v_xy
        if meas.radial_speed_mps is not None and meas.radial_speed_std_mps < 5.0:
            d = self.x[:2] - meas.radar_origin_global[:2]
            r = float(np.linalg.norm(d))
            if r > 1.0:
                r_hat = d / r
                v_xy = self.x[3:5]
                v_pred = float(r_hat @ v_xy)
                inn_dop = np.array([meas.radial_speed_mps - v_pred], dtype=np.float64)
                # Gate large Doppler spikes (e.g., multipath / wrap-around ambiguity)
                gate_v = max(6.0, 4.0 * meas.radial_speed_std_mps)
                if abs(inn_dop[0]) <= gate_v:
                    # Jacobian wrt [px, py, pz, vx, vy, vz]
                    # d(r_hat)/d(p_xy) = (I - r_hat r_hat^T) / r
                    proj = (np.eye(2) - np.outer(r_hat, r_hat)) / r
                    H_dop = np.zeros((1, 6), dtype=np.float64)
                    H_dop[0, 0:2] = v_xy @ proj
                    H_dop[0, 3:5] = r_hat
                    R_dop = np.array([[meas.radial_speed_std_mps ** 2]], dtype=np.float64)
                    self._joseph_update(inn_dop, H_dop, R_dop)

        # Smooth heading from velocity when moving reliably
        speed_xy = float(np.hypot(self.x[3], self.x[4]))
        if speed_xy > 1.2:
            vel_yaw = float(np.arctan2(self.x[4], self.x[3]))
            dyaw = wrap_angle(vel_yaw - self.yaw_global)
            self.yaw_global = wrap_angle(self.yaw_global + 0.35 * dyaw)

        # Majority-vote class stabilization
        self.category_votes[meas.category] = self.category_votes.get(meas.category, 0) + 1
        self.category = max(self.category_votes, key=self.category_votes.get)
        self.size_wlh = 0.85 * self.size_wlh + 0.15 * meas.size_wlh

        self.hits += 1
        self.time_since_update = 0
        self.last_source = meas.source
        self.last_num_radar_pts = meas.num_radar_pts
        self.last_bbox = meas.bbox_xyxy
        self.history_xy.append((float(self.x[0]), float(self.x[1])))
        if len(self.history_xy) > 25:
            self.history_xy = self.history_xy[-25:]

    def mahalanobis_distance_xy(self, meas: FusedMeasurement) -> float:
        """Compute 2D Mahalanobis gating distance between predicted track and measurement."""
        diff = meas.position_global[:2] - self.x[:2]
        S = self.P[:2, :2] + np.diag(meas.pos_std_xyz[:2] ** 2)
        return float(np.sqrt(diff @ np.linalg.inv(S) @ diff))

    def snapshot(self) -> TrackStateSnapshot:
        return TrackStateSnapshot(
            track_id=self.track_id,
            category=self.category,
            center_global=self.x[:3].copy(),
            velocity_global=self.x[3:6].copy(),
            size_wlh=self.size_wlh.copy(),
            yaw_global=self.yaw_global,
            hits=self.hits,
            age=self.age,
            time_since_update=self.time_since_update,
            source=self.last_source if self.time_since_update == 0 else "coast",
            num_radar_pts=self.last_num_radar_pts if self.time_since_update == 0 else 0,
            cov_xy_trace=float(self.P[0, 0] + self.P[1, 1]),
            bbox_xyxy=self.last_bbox if self.time_since_update == 0 else None,
            history_xy=list(self.history_xy),
        )


class EKFTracker3D:
    """Multi-object 3D EKF tracker with Mahalanobis gating and Hungarian assignment."""

    def __init__(
        self,
        max_age: int = 3,
        min_hits: int = 2,
        maha_gate: float = 4.0,
        max_euclid_dist_m: float = 5.5,
    ) -> None:
        self.max_age = max_age
        self.min_hits = min_hits
        self.maha_gate = maha_gate
        self.max_euclid_dist_m = max_euclid_dist_m
        self._next_id = 1
        self.tracks: list[Track3D] = []
        self._last_timestamp_us: int | None = None

    def reset(self) -> None:
        self._next_id = 1
        self.tracks = []
        self._last_timestamp_us = None

    def step(
        self,
        timestamp_us: int,
        measurements: list[FusedMeasurement],
        cam_frame: SensorFrame,
    ) -> list[TrackStateSnapshot]:
        """Advance tracker one frame and return confirmed active tracks."""
        if self._last_timestamp_us is None:
            dt = 0.0
        else:
            dt = max(0.0, (timestamp_us - self._last_timestamp_us) * 1e-6)
            dt = min(dt, 1.5)
        self._last_timestamp_us = timestamp_us

        for trk in self.tracks:
            trk.predict(dt)

        # Build association cost matrix (tracks x measurements)
        n_t = len(self.tracks)
        n_m = len(measurements)
        matched_pairs: list[tuple[int, int]] = []
        unmatched_tracks = set(range(n_t))
        unmatched_meas = set(range(n_m))

        if n_t > 0 and n_m > 0:
            BIG = 1e6
            cost = np.full((n_t, n_m), BIG, dtype=np.float64)
            for i, trk in enumerate(self.tracks):
                # Allow larger gate when frame spacing dt is big (2 Hz keyframes -> fast cars move ~9m/frame)
                eff_max_dist = max(self.max_euclid_dist_m, 16.0 * dt) if dt > 0.0 else self.max_euclid_dist_m
                for j, meas in enumerate(measurements):
                    euclid = float(np.linalg.norm(meas.position_global[:2] - trk.x[:2]))
                    if euclid > eff_max_dist:
                        continue
                    # Soft check: don't merge pedestrian directly onto a bus/truck
                    if (
                        (trk.category == "pedestrian" and meas.category in {"car", "truck", "bus"})
                        or (meas.category == "pedestrian" and trk.category in {"car", "truck", "bus"})
                    ):
                        continue
                    maha = trk.mahalanobis_distance_xy(meas)
                    if maha <= self.maha_gate or euclid <= 2.4:
                        # Combined cost favors spatial proximity + statistical consistency
                        cost[i, j] = 0.65 * euclid + 0.35 * maha

            row_idx, col_idx = linear_sum_assignment(cost)
            for r, c in zip(row_idx, col_idx):
                if cost[r, c] < BIG * 0.5:
                    matched_pairs.append((int(r), int(c)))
                    unmatched_tracks.discard(int(r))
                    unmatched_meas.discard(int(c))

        # Update matched tracks
        for r, c in matched_pairs:
            self.tracks[r].update(measurements[c], cam_frame)

        # Spawn new tracks from unmatched detections
        ego_heading = float(np.arctan2(cam_frame.T_ego_to_global[1, 0], cam_frame.T_ego_to_global[0, 0]))
        for c in sorted(unmatched_meas):
            meas = measurements[c]
            trk = Track3D(self._next_id, meas, yaw_init=ego_heading)
            self._next_id += 1
            self.tracks.append(trk)

        # Prune stale tracks
        self.tracks = [t for t in self.tracks if t.time_since_update <= self.max_age]

        # Return confirmed tracks (or brand-new on first frame so frame 0 isn't empty)
        confirmed = [
            t.snapshot()
            for t in self.tracks
            if (t.hits >= self.min_hits or t.age <= 1) and t.time_since_update <= 1
        ]
        return confirmed
