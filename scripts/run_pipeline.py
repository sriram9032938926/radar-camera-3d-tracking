"""End-to-end Radar-Camera 3D object tracking pipeline, ablations, video, and failure analysis."""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.detector import CameraDetector2D
from src.evaluate import FailureEvent, FrameEvalRecord, aggregate_metrics, evaluate_sequence
from src.fusion import FusionConfig, aggregate_radar_sweeps, fuse_detections
from src.nuscenes_loader import NuScenesMiniLoader
from src.tracker import EKFTracker3D
from src.visualize import encode_frames_to_mp4, plot_ablation_and_ranges, render_frame

# Representative diverse scenes from nuScenes v1.0-mini (day urban, turns, night!)
DEFAULT_EVAL_SCENES = [
    "scene-0061",  # Daytime urban intersection, pedestrians + cars + construction
    "scene-0103",  # Daytime busy street, overtaking & parked vehicles
    "scene-0655",  # Daytime dense traffic, turning maneuvers
    "scene-1077",  # Nighttime urban driving (camera degrades, radar shines!)
]
VIDEO_SCENES = ["scene-0061", "scene-0103", "scene-1077"]


def run_config_on_scenes(
    loader: NuScenesMiniLoader,
    detector: CameraDetector2D,
    scene_names: list[str],
    cfg: FusionConfig,
    scene_samples_cache: dict[str, list],
    dets_cache: dict[str, dict],
    dist_thresh_m: float = 4.0,
    enable_doppler_ekf: bool = True,
) -> tuple[
    dict[str, Any],
    dict[str, dict[str, Any]],
    dict[str, list],
    dict[str, list],
    dict[str, list[FrameEvalRecord]],
    list[FailureEvent],
]:
    """Run one FusionConfig across scenes and return aggregate + per-scene outputs."""
    per_scene_metrics: dict[str, dict[str, Any]] = {}
    agg_inputs = []
    rpc_store: dict[str, list] = {}
    trk_store: dict[str, list] = {}
    eval_store: dict[str, list[FrameEvalRecord]] = {}
    all_failures: list[FailureEvent] = []

    tracker = EKFTracker3D(max_age=3, min_hits=2, maha_gate=4.0, max_euclid_dist_m=5.5)

    for sname in scene_names:
        samples = scene_samples_cache[sname]
        dets_by_tok = dets_cache[sname]
        tracker.reset()

        rpcs = []
        trks = []
        for sample in samples:
            rpc = aggregate_radar_sweeps(sample, cfg)
            # Optionally turn off Doppler inside fusion/EKF without mutating cfg
            meas = fuse_detections(sample, dets_by_tok[sample.token], rpc, cfg)
            if not enable_doppler_ekf:
                for m in meas:
                    m.radial_speed_mps = None
            active_tracks = tracker.step(sample.timestamp_us, meas, sample.camera)
            rpcs.append(rpc)
            trks.append(active_tracks)

        m, recs, fails = evaluate_sequence(samples, trks, dist_threshold_m=dist_thresh_m)
        per_scene_metrics[sname] = m
        agg_inputs.append((m, recs))
        rpc_store[sname] = rpcs
        trk_store[sname] = trks
        eval_store[sname] = recs
        all_failures.extend(fails)

    agg = aggregate_metrics(agg_inputs)
    # Merge range and class breakdown across scenes
    range_agg: dict[str, dict[str, Any]] = {}
    class_agg: dict[str, dict[str, Any]] = {}
    for _, recs in agg_inputs:
        for r in recs:
            for rk, pe in zip(r.tp_ranges_m, r.tp_errors_m):
                b = "0-15m" if rk < 15 else ("15-30m" if rk < 30 else ("30-45m" if rk < 45 else "45-65m"))
                range_agg.setdefault(b, {"gt": 0, "tp": 0, "errs": []})
                range_agg[b]["tp"] += 1
                range_agg[b]["errs"].append(pe)
            for cls, pe in zip(r.tp_classes, r.tp_errors_m):
                class_agg.setdefault(cls, {"gt": 0, "tp": 0, "errs": []})
                class_agg[cls]["tp"] += 1
                class_agg[cls]["errs"].append(pe)
    for m in per_scene_metrics.values():
        for b, v in m["by_range"].items():
            range_agg.setdefault(b, {"gt": 0, "tp": 0, "errs": []})
            range_agg[b]["gt"] = range_agg[b].get("gt", 0) + v["gt"]
        for c, v in m["by_class"].items():
            class_agg.setdefault(c, {"gt": 0, "tp": 0, "errs": []})
            class_agg[c]["gt"] += v["gt"]

    agg["by_range"] = {
        b: {
            "gt": range_agg[b].get("gt", 0),
            "tp": range_agg[b]["tp"],
            "recall": round(range_agg[b]["tp"] / max(1, range_agg[b].get("gt", 0)), 3),
            "motp_m": round(float(np.mean(range_agg[b]["errs"])), 3) if range_agg[b]["errs"] else None,
        }
        for b in ["0-15m", "15-30m", "30-45m", "45-65m"]
        if b in range_agg
    }
    agg["by_class"] = {
        c: {
            "gt": v["gt"],
            "tp": v["tp"],
            "recall": round(v["tp"] / max(1, v["gt"]), 3),
            "motp_m": round(float(np.mean(v["errs"])), 3) if v["errs"] else None,
        }
        for c, v in sorted(class_agg.items())
    }
    return agg, per_scene_metrics, rpc_store, trk_store, eval_store, all_failures


def save_failure_snapshots(
    failures: list[FailureEvent],
    scene_samples_cache: dict[str, list],
    dets_cache: dict[str, dict],
    rpc_store: dict[str, list],
    trk_store: dict[str, list],
    eval_store: dict[str, list[FrameEvalRecord]],
    out_dir: Path,
) -> list[dict[str, Any]]:
    """Save top representative failure-case snapshots (1 per failure kind) with banner text."""
    out_dir.mkdir(parents=True, exist_ok=True)
    by_kind: dict[str, FailureEvent] = {}
    for ev in sorted(failures, key=lambda e: e.severity, reverse=True):
        if ev.kind not in by_kind:
            by_kind[ev.kind] = ev

    saved: list[dict[str, Any]] = []
    for kind, ev in by_kind.items():
        samples = scene_samples_cache[ev.scene_name]
        f_idx = ev.frame_idx
        sample = samples[f_idx]
        frame = render_frame(
            sample=sample,
            rpc=rpc_store[ev.scene_name][f_idx],
            dets_2d=dets_cache[ev.scene_name][sample.token],
            tracks=trk_store[ev.scene_name][f_idx],
            frame_eval=eval_store[ev.scene_name][f_idx],
            frame_idx=f_idx,
            total_frames=len(samples),
            scene_title=f"FAILURE CASE: {kind}",
            show_gt_in_cam=True,
        )
        # Append a 32px red alert footer strip explaining the failure without covering HUD text
        frame = cv2.copyMakeBorder(frame, 0, 32, 0, 0, cv2.BORDER_CONSTANT, value=(30, 26, 95))
        cv2.putText(
            frame,
            f"FAILURE [{kind}]: {ev.description}",
            (14, frame.shape[0] - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (245, 245, 250),
            1,
            cv2.LINE_AA,
        )
        fname = f"failure_{kind}.png"
        cv2.imwrite(str(out_dir / fname), frame)
        saved.append(
            {
                "kind": kind,
                "file": fname,
                "scene": ev.scene_name,
                "frame_idx": ev.frame_idx,
                "description": ev.description,
            }
        )
    return saved


def main() -> None:
    dataroot = ROOT / "data"
    out_dir = ROOT / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    loader = NuScenesMiniLoader(dataroot)
    detector = CameraDetector2D(model_name="yolo11n.pt", conf_threshold=0.35)

    # Preload scenes & cache 2D detections once
    scene_desc = {s["name"]: s["description"].split(";")[0][:42] for s in loader.list_scenes()}
    print("Loading nuScenes v1.0-mini scenes & running YOLO11n 2D detections...")
    scene_samples_cache = {}
    dets_cache = {}
    for sname in DEFAULT_EVAL_SCENES:
        samples = loader.get_scene_samples(sname, num_radar_sweeps=5)
        scene_samples_cache[sname] = samples
        dets_cache[sname] = detector.detect_scene(samples, sname, use_cache=True)
        print(f"  {sname}: {len(samples)} keyframes | {scene_desc[sname]}")

    # Define crisp ablation study
    proposed = FusionConfig(
        mode="fusion",
        num_radar_sweeps=5,
        compensate_sweep_motion=True,
        filter_radar_quality=True,
        inner_box_shrink_x=0.12,
        use_dbscan_clustering=True,
        apply_surface_offset=True,
        use_camera_only_fallback=True,
        enable_doppler=True,
    )
    configs: dict[str, tuple[FusionConfig, bool]] = {
        "Camera-Only\n(Pinhole)": (replace(proposed, mode="camera_only"), False),
        "Radar-Only\n(DBSCAN)": (replace(proposed, mode="radar_only", radar_only_min_pts=2, radar_only_min_rcs=0.0), True),
        "1-Sweep Raw\nFusion": (
            replace(
                proposed,
                num_radar_sweeps=1,
                compensate_sweep_motion=False,
                filter_radar_quality=False,
                inner_box_shrink_x=0.0,
                inner_box_shrink_y_top=0.0,
                inner_box_shrink_y_bot=0.0,
                use_dbscan_clustering=False,
                apply_surface_offset=False,
            ),
            False,
        ),
        "Multi-Sweep\n(No Offset)": (replace(proposed, apply_surface_offset=False), True),
        "Proposed\nFusion+EKF": (proposed, True),
    }

    ablation_summary: dict[str, dict[str, Any]] = {}
    ablation_rows = []
    main_artifacts = None

    print("\nRunning ablations (@4.0m BEV center-distance threshold)...")
    for label, (cfg, dop_ekf) in configs.items():
        clean_label = label.replace("\n", " ")
        agg, per_scene, rpc_s, trk_s, eval_s, fails = run_config_on_scenes(
            loader, detector, DEFAULT_EVAL_SCENES, cfg, scene_samples_cache, dets_cache,
            dist_thresh_m=4.0, enable_doppler_ekf=dop_ekf,
        )
        ablation_summary[label] = agg
        ablation_rows.append(
            {
                "Configuration": clean_label,
                "Frames": agg["frames"],
                "GT": agg["total_gt"],
                "TP": agg["tp"],
                "FP": agg["fp"],
                "FN": agg["fn"],
                "IDSW": agg["idsw"],
                "Precision": agg["precision"],
                "Recall": agg["recall"],
                "F1": agg["f1"],
                "MOTA": agg["mota"],
                "MOTP_m": agg["motp_m"],
                "MedErr_m": agg["median_pos_err_m"],
                "VelErr_mps": agg["mean_vel_err_mps"],
            }
        )
        print(
            f"  {clean_label:<24} MOTA={agg['mota']*100:6.1f}%  F1={agg['f1']*100:5.1f}%  "
            f"MOTP={agg['motp_m']:.2f}m  VelErr={agg['mean_vel_err_mps']:.2f}m/s  IDSW={agg['idsw']}"
        )
        if clean_label == "Proposed Fusion+EKF":
            main_artifacts = (agg, per_scene, rpc_s, trk_s, eval_s, fails)

    # Also compute strict @2.0m evaluation for Proposed Fusion+EKF
    agg_2m, per_scene_2m, _, _, _, _ = run_config_on_scenes(
        loader, detector, DEFAULT_EVAL_SCENES, proposed, scene_samples_cache, dets_cache,
        dist_thresh_m=2.0, enable_doppler_ekf=True,
    )
    print(
        f"\nStrict @2.0m (Proposed Fusion+EKF): MOTA={agg_2m['mota']*100:.1f}%  "
        f"F1={agg_2m['f1']*100:.1f}%  MOTP={agg_2m['motp_m']:.2f}m  IDSW={agg_2m['idsw']}"
    )

    main_agg, main_per_scene, rpc_store, trk_store, eval_store, failures = main_artifacts

    # Save metrics & ablation table
    pd.DataFrame(ablation_rows).to_csv(out_dir / "ablation_results.csv", index=False)

    # Save failure-case snapshots
    print("\nSaving representative failure-case snapshots...")
    saved_failures = save_failure_snapshots(
        failures, scene_samples_cache, dets_cache, rpc_store, trk_store, eval_store,
        out_dir / "failures",
    )
    for sf in saved_failures:
        print(f"  [{sf['kind']}] -> outputs/failures/{sf['file']} ({sf['scene']} f{sf['frame_idx']})")

    # Count failure types overall
    failure_counts: dict[str, int] = {}
    for ev in failures:
        failure_counts[ev.kind] = failure_counts.get(ev.kind, 0) + 1

    metrics_payload = {
        "eval_scenes": {s: scene_desc[s] for s in DEFAULT_EVAL_SCENES},
        "proposed_4m": main_agg,
        "proposed_2m": agg_2m,
        "per_scene_4m": main_per_scene,
        "per_scene_2m": per_scene_2m,
        "ablation_table": ablation_rows,
        "failure_event_counts": failure_counts,
        "failure_snapshots": saved_failures,
    }
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    # Generate summary plots
    plot_ablation_and_ranges(ablation_summary, main_agg["by_range"], out_dir)
    print("\nSaved charts -> outputs/ablation_comparison.png, outputs/error_by_range.png")

    # Render showcase MP4 video (2 Hz keyframes played at 3 fps for smooth inspection)
    print(f"\nRendering 3D tracking demo video across {VIDEO_SCENES}...")
    video_frames = []
    for sname in VIDEO_SCENES:
        samples = scene_samples_cache[sname]
        for f_idx, sample in enumerate(samples):
            fr = render_frame(
                sample=sample,
                rpc=rpc_store[sname][f_idx],
                dets_2d=dets_cache[sname][sample.token],
                tracks=trk_store[sname][f_idx],
                frame_eval=eval_store[sname][f_idx],
                frame_idx=f_idx,
                total_frames=len(samples),
                scene_title=scene_desc[sname],
                show_gt_in_cam=False,
            )
            video_frames.append(fr)

    video_path = out_dir / "tracking_demo.mp4"
    encode_frames_to_mp4(video_frames, video_path, fps=3.0)
    size_mb = video_path.stat().st_size / (1024 * 1024)
    print(f"Saved video -> {video_path} ({len(video_frames)} frames, {size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
