# Radar-Camera Data Fusion for 3D Object Tracking

Custom, geometry-first **Radar + Camera 3D Multi-Object Tracking** pipeline built from scratch on the open-source **nuScenes `v1.0-mini`** dataset (`CAM_FRONT` + `RADAR_FRONT` Continental ARS408).

> **Note on Scope:** Everything in this repository is strictly scoped to the assignment: open-source dataset ingestion, custom fusion & 3D EKF tracking methodology, quantitative ablations, honest root-cause failure analysis, documentation, and a 3D tracking demo video.

---

## Key Outputs

| Deliverable | Location |
|---|---|
| **3D Tracking Video (H.264 MP4)** | [`outputs/tracking_demo.mp4`](outputs/tracking_demo.mp4) (120 frames, 6.60 MB — `scene-0061`, `scene-0103`, `scene-1077`) |
| **Technical Report & Failure Analysis** | [`docs/REPORT.md`](docs/REPORT.md) |
| **Ablation Table (CSV)** | [`outputs/ablation_results.csv`](outputs/ablation_results.csv) |
| **Full Metrics JSON** | [`outputs/metrics.json`](outputs/metrics.json) |
| **Summary Plots** | [`outputs/ablation_comparison.png`](outputs/ablation_comparison.png), [`outputs/error_by_range.png`](outputs/error_by_range.png) |
| **Annotated Failure Snapshots** | [`outputs/failures/`](outputs/failures/) (5 distinct failure modes) |

---

## Headline Results (`nuScenes v1.0-mini`, 4 Scenes / 161 Keyframes / 1,783 GT Objects)

Evaluated in BEV at **4.0 m** center-distance threshold (plus strict **2.0 m** check below):

| Configuration | Precision | Recall | F1 | MOTA (%) | MOTP (m) ↓ | Median Err (m) ↓ | Vel Err (m/s) ↓ | IDSW ↓ |
|---|---|---|---|---|---|---|---|---|
| Camera-Only (Pinhole) | 0.561 | 0.318 | 0.406 | +0.9% | 1.81 | 1.67 | 2.82 | 107 |
| Radar-Only (DBSCAN) | 0.301 | **0.626** | 0.407 | -89.6% | 1.65 | 1.46 | 1.59 | 123 |
| 1-Sweep Raw Fusion | 0.461 | 0.278 | 0.347 | -10.2% | 1.89 | 1.74 | 2.92 | 98 |
| Multi-Sweep* (No Offset) | 0.559 | 0.326 | 0.412 | +4.2% | 1.96 | 2.00 | **1.31** | **49** |
| **Proposed Fusion+EKF** | **0.566** | 0.329 | **0.416** | **+4.7%** | **1.28** | **0.93** | 1.46 | 53 |

*At strict **2.0 m** threshold, Proposed Fusion+EKF achieves **MOTP = 0.81 m** (median **0.70 m**), **Vel Err = 1.15 m/s**, and **IDSW = 30**.*

> *\*See [`docs/REPORT.md`](docs/REPORT.md) §2.1 & §5 for the honest note on `nuScenes v1.0-mini` only containing 1 radar sweep per keyframe in the extracted metadata.*

---

## Architecture Overview

```text
CAM_FRONT (1600x900) ──► YOLO11n 2D Detector ──┐
                                               ├─► Inner-Box Frustum ──► DBSCAN Outlier ──► Bumper-to-Center
RADAR_FRONT (ARS408) ──► Quality & Ambiguity ──┘    Projection            Rejection          Offset + RMS Noise
                         Filter + SE(3)                                                            │
                                                                                                   ▼
  3D Tracked Objects ◄── Hungarian Assignment ◄── 6D Constant-Velocity EKF (Sequential Bayesian Updates):
  + BEV Video + Eval     + Mahalanobis Gating      1) 3D Position  2) Camera Bearing  3) Scalar Radial Doppler
```

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Download & extract open-source nuScenes v1.0-mini (~4.17 GB, resumable)
python scripts/download_data.py

# 3. Run full pipeline: 2D detection (cached), 5 ablations, failure mining, charts & H.264 video
python scripts/run_pipeline.py
```

### Repository Structure

```text
├── docs/
│   └── REPORT.md                  # Full methodology, iteration log, ablations & failure reasoning
├── outputs/
│   ├── tracking_demo.mp4          # Dual-panel Camera 3D + BEV tracking video (H.264)
│   ├── ablation_comparison.png    # MOTA / F1 / MOTP across 5 configurations
│   ├── error_by_range.png         # Recall & BEV error vs. range (0–65 m)
│   ├── ablation_results.csv       # Tabular ablation results
│   ├── metrics.json               # Full per-scene, per-range, per-class metrics
│   └── failures/                  # Annotated snapshots of 5 real failure modes
├── scripts/
│   ├── download_data.py           # Resumable nuScenes v1.0-mini downloader
│   └── run_pipeline.py            # End-to-end experiment & video runner
├── src/
│   ├── geometry.py                # SE(3) transforms, quaternion math, camera projection, 3D boxes
│   ├── nuscenes_loader.py         # Lightweight JSON + binary ARS408 PCD parser (no devkit needed)
│   ├── detector.py                # YOLO11n 2D detector with JSON disk caching
│   ├── fusion.py                  # Radar filtering, frustum association, DBSCAN, surface offset
│   ├── tracker.py                 # 6D CV EKF with sequential position/bearing/Doppler updates
│   ├── evaluate.py                # MOTA/MOTP/F1/IDSW metrics & automated failure-mode mining
│   └── visualize.py               # Dual-panel renderer, FFmpeg H.264 encoder & Matplotlib charts
├── requirements.txt
└── README.md
```
