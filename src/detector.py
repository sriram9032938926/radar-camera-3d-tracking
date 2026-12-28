"""2D object detector wrapper (Ultralytics YOLO) with JSON caching for fast ablations."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from src.nuscenes_loader import KeyframeSample

# COCO class ID -> nuScenes coarse class name
COCO_TO_NUSCENES: dict[int, str] = {
    0: "pedestrian",  # person
    1: "bicycle",     # bicycle
    2: "car",         # car
    3: "motorcycle",  # motorcycle
    5: "bus",         # bus
    7: "truck",       # truck
}


@dataclass
class Detection2D:
    """Single 2D camera bounding box detection."""

    bbox_xyxy: list[float]  # [x1, y1, x2, y2] in pixels
    score: float
    category: str


class CameraDetector2D:
    """Runs YOLO 2D detection on CAM_FRONT images with optional disk cache."""

    def __init__(
        self,
        model_name: str = "yolo11n.pt",
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.50,
        cache_dir: str | Path = "cache/detections",
    ) -> None:
        self.model_name = model_name
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.cache_dir = Path(cache_dir)
        self._model = None

    def _ensure_model(self) -> None:
        if self._model is None:
            from ultralytics import YOLO

            self._model = YOLO(self.model_name)

    def detect_scene(
        self,
        samples: list[KeyframeSample],
        scene_name: str,
        use_cache: bool = True,
    ) -> dict[str, list[Detection2D]]:
        """Return dict mapping sample token -> list of Detection2D for a scene."""
        cache_file = self.cache_dir / f"{scene_name}_{Path(self.model_name).stem}_c{self.conf_threshold:.2f}.json"
        if use_cache and cache_file.exists():
            with open(cache_file, "r", encoding="utf-8") as f:
                raw = json.load(f)
            return {
                tok: [Detection2D(**d) for d in dets]
                for tok, dets in raw.items()
            }

        self._ensure_model()
        results_by_token: dict[str, list[Detection2D]] = {}
        target_classes = sorted(COCO_TO_NUSCENES.keys())

        for sample in samples:
            preds = self._model.predict(
                source=str(sample.camera.filepath),
                conf=self.conf_threshold,
                iou=self.iou_threshold,
                classes=target_classes,
                verbose=False,
                device="cpu",
            )
            dets: list[Detection2D] = []
            if preds and preds[0].boxes is not None:
                boxes = preds[0].boxes
                xyxy = boxes.xyxy.cpu().numpy()
                scores = boxes.conf.cpu().numpy()
                cls_ids = boxes.cls.cpu().numpy().astype(int)
                for b, s, c in zip(xyxy, scores, cls_ids):
                    cat = COCO_TO_NUSCENES.get(int(c))
                    if cat is None:
                        continue
                    dets.append(
                        Detection2D(
                            bbox_xyxy=[float(b[0]), float(b[1]), float(b[2]), float(b[3])],
                            score=float(s),
                            category=cat,
                        )
                    )
            results_by_token[sample.token] = dets

        if use_cache:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            with open(cache_file, "w", encoding="utf-8") as f:
                json.dump(
                    {tok: [asdict(d) for d in dets] for tok, dets in results_by_token.items()},
                    f,
                )

        return results_by_token
