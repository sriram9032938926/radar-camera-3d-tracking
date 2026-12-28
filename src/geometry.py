"""SE(3) geometry, quaternion math, camera projection, and 3D box utilities."""

from __future__ import annotations

import numpy as np


def quaternion_to_rotation_matrix(q: list[float] | np.ndarray) -> np.ndarray:
    """Convert a nuScenes unit quaternion [w, x, y, z] to a 3x3 rotation matrix."""
    w, x, y, z = np.asarray(q, dtype=np.float64)
    n = np.sqrt(w * w + x * x + y * y + z * z)
    if n < 1e-12:
        return np.eye(3, dtype=np.float64)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def quaternion_to_yaw(q: list[float] | np.ndarray) -> float:
    """Extract yaw angle (rotation around +Z, radians) from quaternion [w, x, y, z]."""
    w, x, y, z = np.asarray(q, dtype=np.float64)
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return float(np.arctan2(siny_cosp, cosy_cosp))


def make_transform_matrix(
    translation: list[float] | np.ndarray,
    rotation_quat: list[float] | np.ndarray,
) -> np.ndarray:
    """Build a 4x4 homogeneous transform matrix from translation and [w, x, y, z] quaternion."""
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = quaternion_to_rotation_matrix(rotation_quat)
    T[:3, 3] = np.asarray(translation, dtype=np.float64)
    return T


def invert_transform(T: np.ndarray) -> np.ndarray:
    """Invert a rigid SE(3) 4x4 matrix accurately and cheaply."""
    R = T[:3, :3]
    t = T[:3, 3]
    T_inv = np.eye(4, dtype=np.float64)
    T_inv[:3, :3] = R.T
    T_inv[:3, 3] = -R.T @ t
    return T_inv


def transform_points(points: np.ndarray, T: np.ndarray) -> np.ndarray:
    """Transform Nx3 points by a 4x4 homogeneous matrix T."""
    if len(points) == 0:
        return np.empty((0, 3), dtype=np.float64)
    return (T[:3, :3] @ points.T).T + T[:3, 3]


def rotate_vectors(vectors: np.ndarray, T: np.ndarray) -> np.ndarray:
    """Rotate Nx3 free vectors (e.g., velocities) by the 3x3 rotation part of T."""
    if len(vectors) == 0:
        return np.empty((0, 3), dtype=np.float64)
    return (T[:3, :3] @ vectors.T).T


def project_points_to_image(
    points_cam: np.ndarray,
    K: np.ndarray,
    img_w: int | None = None,
    img_h: int | None = None,
    min_depth: float = 0.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project Nx3 points in camera frame (X right, Y down, Z forward) to pixel coords.

    Returns:
        uv: (N, 2) projected pixel coordinates.
        depths: (N,) camera-frame Z depths.
        valid_mask: (N,) boolean mask for points in front of camera (and inside image if bounds given).
    """
    n = len(points_cam)
    if n == 0:
        return (
            np.empty((0, 2), dtype=np.float64),
            np.empty((0,), dtype=np.float64),
            np.zeros((0,), dtype=bool),
        )
    depths = points_cam[:, 2]
    safe_z = np.where(np.abs(depths) < 1e-6, 1e-6, depths)
    proj = (K @ points_cam.T).T
    uv = proj[:, :2] / safe_z[:, None]

    valid = depths > min_depth
    if img_w is not None and img_h is not None:
        valid &= (uv[:, 0] >= 0) & (uv[:, 0] < img_w) & (uv[:, 1] >= 0) & (uv[:, 1] < img_h)
    return uv, depths, valid


def wrap_angle(angle: float) -> float:
    """Wrap angle in radians to [-pi, pi]."""
    return float((angle + np.pi) % (2.0 * np.pi) - np.pi)


def box_corners_3d(
    center: np.ndarray,
    size_wlh: np.ndarray,
    yaw: float,
) -> np.ndarray:
    """Compute the 8 corners of a 3D oriented bounding box.

    Convention matches nuScenes:
        size_wlh = [width (y), length (x), height (z)]
        yaw rotates around +Z axis.

    Corner order:
        0..3: top face    (FL, FR, RR, RL)
        4..7: bottom face (FL, FR, RR, RL)
    """
    w, l, h = size_wlh
    dx, dy, dz = l / 2.0, w / 2.0, h / 2.0

    # Local corners (front=+x, left=+y, up=+z)
    local = np.array(
        [
            [dx, dy, dz],
            [dx, -dy, dz],
            [-dx, -dy, dz],
            [-dx, dy, dz],
            [dx, dy, -dz],
            [dx, -dy, -dz],
            [-dx, -dy, -dz],
            [-dx, dy, -dz],
        ],
        dtype=np.float64,
    )
    c, s = np.cos(yaw), np.sin(yaw)
    R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return (R @ local.T).T + np.asarray(center, dtype=np.float64)


def bev_box_corners(center_xy: np.ndarray, width: float, length: float, yaw: float) -> np.ndarray:
    """Compute 4 corners (FL, FR, RR, RL) in BEV (x, y)."""
    dx, dy = length / 2.0, width / 2.0
    local = np.array([[dx, dy], [dx, -dy], [-dx, -dy], [-dx, dy]], dtype=np.float64)
    c, s = np.cos(yaw), np.sin(yaw)
    R = np.array([[c, -s], [s, c]], dtype=np.float64)
    return (R @ local.T).T + np.asarray(center_xy, dtype=np.float64)


def point_in_camera_fov(
    points_cam: np.ndarray,
    K: np.ndarray,
    img_w: int,
    img_h: int,
    min_depth: float = 1.0,
    max_depth: float = 70.0,
) -> np.ndarray:
    """Return boolean mask for points in camera frame that project inside the image."""
    _, depths, valid = project_points_to_image(points_cam, K, img_w, img_h, min_depth=min_depth)
    return valid & (depths <= max_depth)


def camera_bearing_ray(u: float, K: np.ndarray) -> float:
    """Return horizontal bearing angle (radians, atan2(x_cam, z_cam)) for pixel column u."""
    fx = K[0, 0]
    cx = K[0, 2]
    return float(np.arctan2(u - cx, fx))


def pinhole_depth_from_bbox_height(
    bbox_h_px: float,
    prior_height_m: float,
    fy: float,
    min_depth: float = 2.0,
    max_depth: float = 80.0,
) -> float:
    """Monocular pinhole depth fallback: Z = f_y * H / h_px."""
    if bbox_h_px < 1.0:
        return max_depth
    z = fy * prior_height_m / bbox_h_px
    return float(np.clip(z, min_depth, max_depth))
