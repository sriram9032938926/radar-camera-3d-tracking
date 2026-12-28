"""Quantitative 3D multi-object tracking evaluation and failure-mode mining."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

from src.geometry import transform_points
from src.nuscenes_loader import GTAnnotation, KeyframeSample
from src.tracker import TrackStateSnapshot


@dataclass
class FrameEvalRecord:
    """Per-frame matching details used for aggregate metrics and failure snapshots."""

    sample_token: str
    scene_name: str
    frame_idx: int
    timestamp_us: int
    tp_errors_m: list[float]
    tp_vel_errors_mps: list[float]
    tp_sources: list[str]
    tp_classes: list[str]
    tp_ranges_m: list[float]
    fp_count: int
    fn_count: int
    idsw_count: int
    matched_pairs: list[tuple[int, str, float, float, str]]  # (track_id, gt_inst, pos_err, vel_err, source)
    unmatched_gt: list[GTAnnotation] = field(default_factory=list)
    unmatched_tracks: list[TrackStateSnapshot] = field(default_factory=list)


@dataclass
class FailureEvent:
    """Captured failure case for qualitative report figures and root-cause analysis."""

    kind: str
    severity: float
    scene_name: str
    frame_idx: int
    sample_token: str
    description: str
    track_id: int | None = None
    gt_instance: str | None = None


def evaluate_sequence(
    samples: list[KeyframeSample],
    tracks_per_frame: list[list[TrackStateSnapshot]],
    dist_threshold_m: float = 4.0,
) -> tuple[dict[str, Any], list[FrameEvalRecord], list[FailureEvent]]:
    """Evaluate tracked 3D objects against nuScenes ground-truth annotations."""
    prev_gt_to_trk: dict[str, int] = {}
    ever_seen_gt: set[str] = set()
    active_last_frame: set[str] = set()

    total_gt = 0
    total_tp = 0
    total_fp = 0
    total_fn = 0
    total_idsw = 0
    total_frag = 0

    all_pos_err: list[float] = []
    all_vel_err: list[float] = []
    err_by_source: dict[str, list[float]] = {}
    vel_err_by_source: dict[str, list[float]] = {}

    range_bins = [(0, 15), (15, 30), (30, 45), (45, 65)]
    range_stats: dict[str, dict[str, Any]] = {
        f"{lo}-{hi}m": {"gt": 0, "tp": 0, "errs": []} for lo, hi in range_bins
    }
    class_stats: dict[str, dict[str, Any]] = {}

    frame_records: list[FrameEvalRecord] = []
    failures: list[FailureEvent] = []

    def _range_key(r: float) -> str:
        for lo, hi in range_bins:
            if lo <= r < hi:
                return f"{lo}-{hi}m"
        return f"{range_bins[-1][0]}-{range_bins[-1][1]}m"

    for f_idx, (sample, tracks) in enumerate(zip(samples, tracks_per_frame)):
        gts = sample.annotations
        T_g2c = sample.camera.T_global_to_sensor

        # Precompute GT forward range in camera frame
        gt_ranges = []
        for g in gts:
            pc = transform_points(g.center_global[None, :], T_g2c)[0]
            gt_ranges.append(float(np.hypot(pc[0], pc[2])))
            rk = _range_key(gt_ranges[-1])
            range_stats[rk]["gt"] += 1
            cs = class_stats.setdefault(g.category, {"gt": 0, "tp": 0, "errs": []})
            cs["gt"] += 1

        n_g = len(gts)
        n_t = len(tracks)
        total_gt += n_g

        matched_g: set[int] = set()
        matched_t: set[int] = set()
        tp_errs: list[float] = []
        tp_verrs: list[float] = []
        tp_srcs: list[str] = []
        tp_cls: list[str] = []
        tp_rngs: list[float] = []
        matched_pairs: list[tuple[int, str, float, float, str]] = []
        idsw_this = 0
        matched_gt_tokens_this: set[str] = set()

        if n_g > 0 and n_t > 0:
            BIG = 1e6
            cost = np.full((n_g, n_t), BIG, dtype=np.float64)
            for i, g in enumerate(gts):
                for j, tr in enumerate(tracks):
                    d = float(np.linalg.norm(g.center_global[:2] - tr.center_global[:2]))
                    if d <= dist_threshold_m:
                        cost[i, j] = d
            ri, ci = linear_sum_assignment(cost)
            for i, j in zip(ri, ci):
                d = float(cost[i, j])
                if d >= BIG * 0.5:
                    continue
                g = gts[i]
                tr = tracks[j]
                matched_g.add(int(i))
                matched_t.add(int(j))
                matched_gt_tokens_this.add(g.instance_token)

                v_err = float(np.linalg.norm(g.velocity_global[:2] - tr.velocity_global[:2]))
                r_m = gt_ranges[i]
                rk = _range_key(r_m)
                range_stats[rk]["tp"] += 1
                range_stats[rk]["errs"].append(d)
                class_stats[g.category]["tp"] += 1
                class_stats[g.category]["errs"].append(d)

                tp_errs.append(d)
                tp_verrs.append(v_err)
                tp_srcs.append(tr.source)
                tp_cls.append(g.category)
                tp_rngs.append(r_m)
                all_pos_err.append(d)
                all_vel_err.append(v_err)
                err_by_source.setdefault(tr.source, []).append(d)
                vel_err_by_source.setdefault(tr.source, []).append(v_err)
                matched_pairs.append((tr.track_id, g.instance_token, d, v_err, tr.source))

                # ID Switch & Fragmentation tracking
                inst = g.instance_token
                if inst in prev_gt_to_trk and prev_gt_to_trk[inst] != tr.track_id:
                    idsw_this += 1
                    failures.append(
                        FailureEvent(
                            kind="id_switch",
                            severity=3.0 + d,
                            scene_name=sample.scene_name,
                            frame_idx=f_idx,
                            sample_token=sample.token,
                            description=(
                                f"GT {g.category} ({r_m:.1f}m) switched from "
                                f"Track {prev_gt_to_trk[inst]} -> Track {tr.track_id}"
                            ),
                            track_id=tr.track_id,
                            gt_instance=inst,
                        )
                    )
                if inst in ever_seen_gt and inst not in active_last_frame:
                    total_frag += 1
                prev_gt_to_trk[inst] = tr.track_id
                ever_seen_gt.add(inst)

                # Failure mining: high-error camera-only fallback
                if tr.source == "camera_only" and d > 2.2:
                    failures.append(
                        FailureEvent(
                            kind="sparse_radar_depth_error",
                            severity=d,
                            scene_name=sample.scene_name,
                            frame_idx=f_idx,
                            sample_token=sample.token,
                            description=(
                                f"0 radar hits on {g.category} at {r_m:.1f}m; "
                                f"monocular pinhole fallback erred by {d:.2f}m"
                            ),
                            track_id=tr.track_id,
                            gt_instance=inst,
                        )
                    )
                # Failure mining: high-error fused match (background bleed / bumper bias)
                elif tr.source == "fused" and d > 2.4:
                    failures.append(
                        FailureEvent(
                            kind="fused_bleed_or_bias",
                            severity=d,
                            scene_name=sample.scene_name,
                            frame_idx=f_idx,
                            sample_token=sample.token,
                            description=(
                                f"Fused {g.category} (Track {tr.track_id}, {tr.num_radar_pts} pts) "
                                f"at {r_m:.1f}m has {d:.2f}m BEV error (bleed/multipath/bias)"
                            ),
                            track_id=tr.track_id,
                            gt_instance=inst,
                        )
                    )
                # Failure mining: large velocity error on moving target
                gt_spd = float(np.linalg.norm(g.velocity_global[:2]))
                if gt_spd > 3.0 and v_err > 4.0:
                    failures.append(
                        FailureEvent(
                            kind="doppler_velocity_error",
                            severity=v_err,
                            scene_name=sample.scene_name,
                            frame_idx=f_idx,
                            sample_token=sample.token,
                            description=(
                                f"Moving {g.category} (GT {gt_spd:.1f} m/s vs "
                                f"est {np.linalg.norm(tr.velocity_global[:2]):.1f} m/s, err {v_err:.1f} m/s)"
                            ),
                            track_id=tr.track_id,
                            gt_instance=inst,
                        )
                    )

        unmatched_gt = [gts[i] for i in range(n_g) if i not in matched_g]
        unmatched_trk = [tracks[j] for j in range(n_t) if j not in matched_t]

        # Mine missed detections that still had radar points (e.g., low-light / occlusion)
        for g in unmatched_gt:
            if g.num_radar_pts >= 2 and g.visibility_token in {"3", "4"}:
                failures.append(
                    FailureEvent(
                        kind="missed_visible_object",
                        severity=1.5 + 0.3 * g.num_radar_pts,
                        scene_name=sample.scene_name,
                        frame_idx=f_idx,
                        sample_token=sample.token,
                        description=(
                            f"Missed visible {g.category} despite {g.num_radar_pts} GT radar returns "
                            f"(visibility={g.visibility_token})"
                        ),
                        gt_instance=g.instance_token,
                    )
                )

        tp = len(matched_g)
        fp = len(unmatched_trk)
        fn = len(unmatched_gt)
        total_tp += tp
        total_fp += fp
        total_fn += fn
        total_idsw += idsw_this
        active_last_frame = matched_gt_tokens_this

        frame_records.append(
            FrameEvalRecord(
                sample_token=sample.token,
                scene_name=sample.scene_name,
                frame_idx=f_idx,
                timestamp_us=sample.timestamp_us,
                tp_errors_m=tp_errs,
                tp_vel_errors_mps=tp_verrs,
                tp_sources=tp_srcs,
                tp_classes=tp_cls,
                tp_ranges_m=tp_rngs,
                fp_count=fp,
                fn_count=fn,
                idsw_count=idsw_this,
                matched_pairs=matched_pairs,
                unmatched_gt=unmatched_gt,
                unmatched_tracks=unmatched_trk,
            )
        )

    precision = total_tp / max(1, total_tp + total_fp)
    recall = total_tp / max(1, total_gt)
    f1 = 2.0 * precision * recall / max(1e-9, precision + recall)
    mota = 1.0 - (total_fn + total_fp + total_idsw) / max(1, total_gt)
    motp = float(np.mean(all_pos_err)) if all_pos_err else float("nan")
    med_pos_err = float(np.median(all_pos_err)) if all_pos_err else float("nan")
    mean_vel_err = float(np.mean(all_vel_err)) if all_vel_err else float("nan")

    source_summary = {
        src: {
            "count": len(errs),
            "mean_pos_err_m": round(float(np.mean(errs)), 3),
            "median_pos_err_m": round(float(np.median(errs)), 3),
            "mean_vel_err_mps": round(float(np.mean(vel_err_by_source[src])), 3),
        }
        for src, errs in err_by_source.items()
    }
    range_summary = {
        rk: {
            "gt": v["gt"],
            "tp": v["tp"],
            "recall": round(v["tp"] / max(1, v["gt"]), 3),
            "motp_m": round(float(np.mean(v["errs"])), 3) if v["errs"] else None,
        }
        for rk, v in range_stats.items()
    }
    class_summary = {
        cls: {
            "gt": v["gt"],
            "tp": v["tp"],
            "recall": round(v["tp"] / max(1, v["gt"]), 3),
            "motp_m": round(float(np.mean(v["errs"])), 3) if v["errs"] else None,
        }
        for cls, v in sorted(class_stats.items())
    }

    metrics: dict[str, Any] = {
        "dist_threshold_m": dist_threshold_m,
        "frames": len(samples),
        "total_gt": total_gt,
        "tp": total_tp,
        "fp": total_fp,
        "fn": total_fn,
        "idsw": total_idsw,
        "frag": total_frag,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "mota": round(mota, 4),
        "motp_m": round(motp, 3) if not np.isnan(motp) else None,
        "median_pos_err_m": round(med_pos_err, 3) if not np.isnan(med_pos_err) else None,
        "mean_vel_err_mps": round(mean_vel_err, 3) if not np.isnan(mean_vel_err) else None,
        "by_source": source_summary,
        "by_range": range_summary,
        "by_class": class_summary,
    }
    return metrics, frame_records, failures


def aggregate_metrics(
    scene_metrics: list[tuple[dict[str, Any], list[FrameEvalRecord]]],
) -> dict[str, Any]:
    """Compute micro-averaged metrics across multiple scenes."""
    total_gt = sum(m["total_gt"] for m, _ in scene_metrics)
    total_tp = sum(m["tp"] for m, _ in scene_metrics)
    total_fp = sum(m["fp"] for m, _ in scene_metrics)
    total_fn = sum(m["fn"] for m, _ in scene_metrics)
    total_idsw = sum(m["idsw"] for m, _ in scene_metrics)
    total_frag = sum(m["frag"] for m, _ in scene_metrics)
    frames = sum(m["frames"] for m, _ in scene_metrics)

    all_pos = [e for _, recs in scene_metrics for r in recs for e in r.tp_errors_m]
    all_vel = [e for _, recs in scene_metrics for r in recs for e in r.tp_vel_errors_mps]
    by_source: dict[str, list[float]] = {}
    vel_by_source: dict[str, list[float]] = {}
    for _, recs in scene_metrics:
        for r in recs:
            for src, pe, ve in zip(r.tp_sources, r.tp_errors_m, r.tp_vel_errors_mps):
                by_source.setdefault(src, []).append(pe)
                vel_by_source.setdefault(src, []).append(ve)

    precision = total_tp / max(1, total_tp + total_fp)
    recall = total_tp / max(1, total_gt)
    f1 = 2.0 * precision * recall / max(1e-9, precision + recall)
    mota = 1.0 - (total_fn + total_fp + total_idsw) / max(1, total_gt)

    return {
        "frames": frames,
        "total_gt": total_gt,
        "tp": total_tp,
        "fp": total_fp,
        "fn": total_fn,
        "idsw": total_idsw,
        "frag": total_frag,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "mota": round(mota, 4),
        "motp_m": round(float(np.mean(all_pos)), 3) if all_pos else None,
        "median_pos_err_m": round(float(np.median(all_pos)), 3) if all_pos else None,
        "mean_vel_err_mps": round(float(np.mean(all_vel)), 3) if all_vel else None,
        "by_source": {
            src: {
                "count": len(errs),
                "mean_pos_err_m": round(float(np.mean(errs)), 3),
                "median_pos_err_m": round(float(np.median(errs)), 3),
                "mean_vel_err_mps": round(float(np.mean(vel_by_source[src])), 3),
            }
            for src, errs in by_source.items()
        },
    }
