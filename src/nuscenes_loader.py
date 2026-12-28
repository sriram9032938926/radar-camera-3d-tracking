"""Lightweight nuScenes loader (JSON metadata + binary ARS408 radar PCD parser).

Avoids heavy devkit dependencies and works cleanly on Python 3.14+.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src.geometry import (
    invert_transform,
    make_transform_matrix,
    quaternion_to_yaw,
    transform_points,
)

# Map nuScenes category names to coarse evaluation / detection classes
NUSCENES_CLASS_MAP: dict[str, str] = {
    "vehicle.car": "car",
    "vehicle.truck": "truck",
    "vehicle.bus.bendy": "bus",
    "vehicle.bus.rigid": "bus",
    "vehicle.construction": "truck",
    "vehicle.emergency.ambulance": "car",
    "vehicle.emergency.police": "car",
    "vehicle.trailer": "truck",
    "vehicle.motorcycle": "motorcycle",
    "vehicle.bicycle": "bicycle",
    "human.pedestrian.adult": "pedestrian",
    "human.pedestrian.child": "pedestrian",
    "human.pedestrian.construction_worker": "pedestrian",
    "human.pedestrian.police_officer": "pedestrian",
    "human.pedestrian.personal_mobility": "pedestrian",
    "human.pedestrian.stroller": "pedestrian",
    "human.pedestrian.wheelchair": "pedestrian",
}

# Typical class dimensions [width, length, height] in meters (nuScenes priors)
CLASS_PRIORS_WLH: dict[str, tuple[float, float, float]] = {
    "car": (1.95, 4.63, 1.73),
    "truck": (2.51, 6.93, 2.84),
    "bus": (2.94, 10.50, 3.47),
    "motorcycle": (0.77, 2.11, 1.47),
    "bicycle": (0.60, 1.70, 1.28),
    "pedestrian": (0.67, 0.73, 1.77),
}

# Continental ARS408 RMS standard deviation lookup table (indices 0..31)
ARS408_RMS_STD: np.ndarray = np.array(
    [
        0.005, 0.006, 0.008, 0.011, 0.014, 0.018, 0.023, 0.029,
        0.038, 0.049, 0.063, 0.081, 0.105, 0.135, 0.174, 0.224,
        0.288, 0.371, 0.478, 0.616, 0.794, 1.023, 1.317, 1.697,
        2.187, 2.817, 3.630, 4.676, 6.025, 7.762, 10.000, 16.000,
    ],
    dtype=np.float64,
)

# Map PCD (type, size) to numpy dtype char
_PCD_DTYPE_MAP = {
    ("F", 4): "f4",
    ("F", 8): "f8",
    ("I", 1): "i1",
    ("I", 2): "i2",
    ("I", 4): "i4",
    ("I", 8): "i8",
    ("U", 1): "u1",
    ("U", 2): "u2",
    ("U", 4): "u4",
    ("U", 8): "u8",
}


def load_radar_pcd(pcd_path: Path | str) -> dict[str, np.ndarray]:
    """Parse a binary nuScenes Continental ARS408 PCD file dynamically from its header."""
    path = Path(pcd_path)
    raw = path.read_bytes()

    # Parse ASCII header until DATA line
    header_end = raw.find(b"DATA binary\n")
    if header_end == -1:
        header_end = raw.find(b"DATA binary\r\n")
        if header_end == -1:
            raise ValueError(f"Unsupported or corrupt PCD header in {path}")
        data_offset = header_end + len(b"DATA binary\r\n")
    else:
        data_offset = header_end + len(b"DATA binary\n")

    header_lines = raw[:header_end].decode("ascii", errors="ignore").splitlines()
    meta: dict[str, list[str]] = {}
    for line in header_lines:
        parts = line.strip().split()
        if parts and not parts[0].startswith("#"):
            meta[parts[0].upper()] = parts[1:]

    fields = meta["FIELDS"]
    sizes = [int(s) for s in meta["SIZE"]]
    types = meta["TYPE"]
    counts = [int(c) for c in meta.get("COUNT", ["1"] * len(fields))]
    num_points = int(meta["POINTS"][0])

    if num_points == 0:
        return {name: np.empty((0,), dtype=np.float64) for name in fields}

    dtype_list = []
    for name, sz, tp, cnt in zip(fields, sizes, types, counts):
        dt = _PCD_DTYPE_MAP[(tp.upper(), sz)]
        if cnt == 1:
            dtype_list.append((name, dt))
        else:
            dtype_list.append((name, dt, (cnt,)))

    struct_dtype = np.dtype(dtype_list)
    payload = raw[data_offset : data_offset + num_points * struct_dtype.itemsize]
    arr = np.frombuffer(payload, dtype=struct_dtype, count=num_points)

    return {name: np.asarray(arr[name], dtype=np.float64) for name in fields}


@dataclass
class GTAnnotation:
    """Ground-truth 3D object annotation in global frame."""

    instance_token: str
    category: str
    center_global: np.ndarray  # (3,) [x, y, z]
    size_wlh: np.ndarray       # (3,) [w, l, h]
    yaw_global: float
    velocity_global: np.ndarray  # (3,) [vx, vy, vz] (NaN if unavailable)
    visibility_token: str
    num_lidar_pts: int
    num_radar_pts: int


@dataclass
class SensorFrame:
    """Single sensor sample or sweep record with poses and intrinsics."""

    token: str
    channel: str
    timestamp_us: int
    filepath: Path
    T_sensor_to_ego: np.ndarray
    T_ego_to_global: np.ndarray
    K: np.ndarray | None = None  # 3x3 intrinsics for cameras
    width: int = 0
    height: int = 0
    prev_token: str = ""
    next_token: str = ""

    @property
    def T_sensor_to_global(self) -> np.ndarray:
        return self.T_ego_to_global @ self.T_sensor_to_ego

    @property
    def T_global_to_sensor(self) -> np.ndarray:
        return invert_transform(self.T_sensor_to_global)


@dataclass
class KeyframeSample:
    """Synchronized keyframe containing camera, radar, and GT annotations."""

    token: str
    scene_name: str
    timestamp_us: int
    camera: SensorFrame
    radar: SensorFrame
    radar_sweeps: list[SensorFrame]  # Current radar frame first, followed by previous sweeps
    T_ego_to_global: np.ndarray
    annotations: list[GTAnnotation]


class NuScenesMiniLoader:
    """Fast, self-contained loader for nuScenes v1.0-mini."""

    def __init__(self, dataroot: str | Path, version: str = "v1.0-mini") -> None:
        self.dataroot = Path(dataroot)
        self.meta_dir = self.dataroot / version
        if not self.meta_dir.exists():
            raise FileNotFoundError(
                f"nuScenes metadata not found at {self.meta_dir}. "
                f"Run `python scripts/download_data.py` first."
            )

        self.scenes: list[dict[str, Any]] = self._load_table("scene")
        self.samples: dict[str, dict[str, Any]] = self._index_by_token("sample")
        self.sample_data: dict[str, dict[str, Any]] = self._index_by_token("sample_data")
        self.ego_pose: dict[str, dict[str, Any]] = self._index_by_token("ego_pose")
        self.calibrated_sensor: dict[str, dict[str, Any]] = self._index_by_token("calibrated_sensor")
        self.sensors: dict[str, dict[str, Any]] = self._index_by_token("sensor")
        self.annotations_raw: dict[str, dict[str, Any]] = self._index_by_token("sample_annotation")
        self.instances: dict[str, dict[str, Any]] = self._index_by_token("instance")
        self.categories: dict[str, dict[str, Any]] = self._index_by_token("category")

        # Index sample_data (keyframes) by (sample_token, channel)
        self._sample_channel_sd: dict[tuple[str, str], dict[str, Any]] = {}
        for sd in self.sample_data.values():
            if not sd.get("is_key_frame", False):
                continue
            calib = self.calibrated_sensor[sd["calibrated_sensor_token"]]
            channel = self.sensors[calib["sensor_token"]]["channel"]
            self._sample_channel_sd[(sd["sample_token"], channel)] = sd

        # Index annotations by sample_token
        self._sample_anns: dict[str, list[dict[str, Any]]] = {}
        for ann in self.annotations_raw.values():
            self._sample_anns.setdefault(ann["sample_token"], []).append(ann)

    def _load_table(self, name: str) -> list[dict[str, Any]]:
        with open(self.meta_dir / f"{name}.json", "r", encoding="utf-8") as f:
            return json.load(f)

    def _index_by_token(self, name: str) -> dict[str, dict[str, Any]]:
        return {row["token"]: row for row in self._load_table(name)}

    def list_scenes(self) -> list[dict[str, str]]:
        """Return scene names and descriptions."""
        return [
            {
                "name": s["name"],
                "description": s["description"],
                "nbr_samples": s["nbr_samples"],
            }
            for s in self.scenes
        ]

    def _build_sensor_frame(self, sd: dict[str, Any], channel: str) -> SensorFrame:
        calib = self.calibrated_sensor[sd["calibrated_sensor_token"]]
        ego = self.ego_pose[sd["ego_pose_token"]]
        K = None
        if calib.get("camera_intrinsic"):
            K = np.asarray(calib["camera_intrinsic"], dtype=np.float64)
        return SensorFrame(
            token=sd["token"],
            channel=channel,
            timestamp_us=int(sd["timestamp"]),
            filepath=self.dataroot / sd["filename"],
            T_sensor_to_ego=make_transform_matrix(calib["translation"], calib["rotation"]),
            T_ego_to_global=make_transform_matrix(ego["translation"], ego["rotation"]),
            K=K,
            width=int(sd.get("width", 0)),
            height=int(sd.get("height", 0)),
            prev_token=sd.get("prev", ""),
            next_token=sd.get("next", ""),
        )

    def _compute_gt_velocity(self, ann: dict[str, Any]) -> np.ndarray:
        """Estimate GT velocity in global frame using finite differences on linked annotations."""
        pos = np.asarray(ann["translation"], dtype=np.float64)
        ts = self.samples[ann["sample_token"]]["timestamp"]

        has_prev = bool(ann.get("prev"))
        has_next = bool(ann.get("next"))

        if not has_prev and not has_next:
            return np.array([0.0, 0.0, 0.0], dtype=np.float64)

        if has_prev and has_next:
            a_prev = self.annotations_raw[ann["prev"]]
            a_next = self.annotations_raw[ann["next"]]
            dt = (
                self.samples[a_next["sample_token"]]["timestamp"]
                - self.samples[a_prev["sample_token"]]["timestamp"]
            ) * 1e-6
            if dt > 1e-3:
                return (
                    np.asarray(a_next["translation"], dtype=np.float64)
                    - np.asarray(a_prev["translation"], dtype=np.float64)
                ) / dt

        if has_next:
            a_next = self.annotations_raw[ann["next"]]
            dt = (self.samples[a_next["sample_token"]]["timestamp"] - ts) * 1e-6
            if dt > 1e-3:
                return (np.asarray(a_next["translation"], dtype=np.float64) - pos) / dt

        if has_prev:
            a_prev = self.annotations_raw[ann["prev"]]
            dt = (ts - self.samples[a_prev["sample_token"]]["timestamp"]) * 1e-6
            if dt > 1e-3:
                return (pos - np.asarray(a_prev["translation"], dtype=np.float64)) / dt

        return np.array([0.0, 0.0, 0.0], dtype=np.float64)

    def get_scene_samples(
        self,
        scene_name: str,
        camera_channel: str = "CAM_FRONT",
        radar_channel: str = "RADAR_FRONT",
        num_radar_sweeps: int = 5,
        filter_fov_gt: bool = True,
        max_gt_range: float = 65.0,
    ) -> list[KeyframeSample]:
        """Load ordered keyframe samples for a scene with optional past radar sweeps."""
        scene = next((s for s in self.scenes if s["name"] == scene_name), None)
        if scene is None:
            raise ValueError(f"Scene '{scene_name}' not found.")

        samples_out: list[KeyframeSample] = []
        tok = scene["first_sample_token"]
        while tok:
            sample = self.samples[tok]
            cam_sd = self._sample_channel_sd[(tok, camera_channel)]
            rad_sd = self._sample_channel_sd[(tok, radar_channel)]

            cam_frame = self._build_sensor_frame(cam_sd, camera_channel)
            rad_frame = self._build_sensor_frame(rad_sd, radar_channel)

            # Collect current + previous radar sweeps (up to num_radar_sweeps)
            sweeps = [rad_frame]
            prev_sd_tok = rad_sd.get("prev", "")
            while prev_sd_tok and len(sweeps) < num_radar_sweeps:
                prev_sd = self.sample_data[prev_sd_tok]
                sweeps.append(self._build_sensor_frame(prev_sd, radar_channel))
                prev_sd_tok = prev_sd.get("prev", "")

            # Build GT annotations filtered to mapped trackable classes
            T_ego_to_global = cam_frame.T_ego_to_global
            T_global_to_cam = cam_frame.T_global_to_sensor
            anns: list[GTAnnotation] = []
            for ann in self._sample_anns.get(tok, []):
                inst = self.instances[ann["instance_token"]]
                cat_name = self.categories[inst["category_token"]]["name"]
                mapped = NUSCENES_CLASS_MAP.get(cat_name)
                if mapped is None:
                    continue

                center_g = np.asarray(ann["translation"], dtype=np.float64)
                if filter_fov_gt:
                    pt_cam = transform_points(center_g[None, :], T_global_to_cam)[0]
                    if pt_cam[2] < 1.5 or pt_cam[2] > max_gt_range:
                        continue
                    # Check approximate horizontal FOV with small margin
                    fx = cam_frame.K[0, 0]
                    cx = cam_frame.K[0, 2]
                    u = fx * pt_cam[0] / pt_cam[2] + cx
                    if u < -40 or u > cam_frame.width + 40:
                        continue

                anns.append(
                    GTAnnotation(
                        instance_token=ann["instance_token"],
                        category=mapped,
                        center_global=center_g,
                        size_wlh=np.asarray(ann["size"], dtype=np.float64),
                        yaw_global=quaternion_to_yaw(ann["rotation"]),
                        velocity_global=self._compute_gt_velocity(ann),
                        visibility_token=ann.get("visibility_token", ""),
                        num_lidar_pts=int(ann.get("num_lidar_pts", 0)),
                        num_radar_pts=int(ann.get("num_radar_pts", 0)),
                    )
                )

            samples_out.append(
                KeyframeSample(
                    token=tok,
                    scene_name=scene_name,
                    timestamp_us=int(sample["timestamp"]),
                    camera=cam_frame,
                    radar=rad_frame,
                    radar_sweeps=sweeps,
                    T_ego_to_global=T_ego_to_global,
                    annotations=anns,
                )
            )
            tok = sample.get("next", "")

        return samples_out
