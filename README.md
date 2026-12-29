# Radar-Camera Data Fusion for 3D Object Tracking

Custom, geometry-first **Radar + Camera 3D Multi-Object Tracking** pipeline built from scratch on the open-source **nuScenes `v1.0-mini`** dataset (`CAM_FRONT` + `RADAR_FRONT` ).

---

## Key Outputs

| Deliverable | Location |
|---|---|
| 3D Tracking Video  | [`outputs/tracking_demo.mp4`](outputs/tracking_demo.mp4) (120 frames, 6.60 MB — `scene-0061`, `scene-0103`, `scene-1077`) |
| **Ablation Table (CSV)** | [`outputs/ablation_results.csv`](outputs/ablation_results.csv) |
| **Full Metrics JSON** | [`outputs/metrics.json`](outputs/metrics.json) |
| **Summary Plots** | [`outputs/ablation_comparison.png`](outputs/ablation_comparison.png), [`outputs/error_by_range.png`](outputs/error_by_range.png) |


---

## Headline Results (`nuScenes v1.0-mini`)

Evaluated in BEV at **4.0 m** center-distance threshold (plus strict **2.0 m** check below):

| Configuration | Precision | Recall | F1 | MOTA (%) | MOTP (m) ↓ | Median Err (m) ↓ | Vel Err (m/s) ↓ | IDSW ↓ |
|---|---|---|---|---|---|---|---|---|
| Camera-Only (Pinhole) | 0.561 | 0.318 | 0.406 | +0.9% | 1.81 | 1.67 | 2.82 | 107 |
| Radar-Only (DBSCAN) | 0.301 | **0.626** | 0.407 | -89.6% | 1.65 | 1.46 | 1.59 | 123 |
| 1-Sweep Raw Fusion | 0.461 | 0.278 | 0.347 | -10.2% | 1.89 | 1.74 | 2.92 | 98 |
| Multi-Sweep* (No Offset) | 0.559 | 0.326 | 0.412 | +4.2% | 1.96 | 2.00 | **1.31** | **49** |
| **Proposed Fusion+EKF** | **0.566** | 0.329 | **0.416** | **+4.7%** | **1.28** | **0.93** | 1.46 | 53 |


---

## Architecture Overview

```mermaid
flowchart LR
    subgraph Inputs["1. Sensor Inputs"]
        CAM["Front Camera<br/>(CAM_FRONT)"]
        RAD["Front Radar<br/>(RADAR_FRONT)"]
    end

    subgraph PerSensor["2. Detection & Cleaning"]
        YOLO["YOLO11n<br/>(Finds 2D boxes + class)"]
        FILT["Filter & Transform<br/>(Drop noise, move to map)"]
    end

    subgraph Fusion["3. Radar-Camera Fusion"]
        ASSOC["Match Points to Boxes<br/>(Project radar into 2D box)"]
        DBSCAN["DBSCAN Clustering<br/>(Remove wall/background noise)"]
        OFFSET["Center Correction<br/>(Shift bumper hit to center)"]
    end

    subgraph Track["4. 3D Tracking"]
        MATCH["Hungarian Matching<br/>(Keep same Track ID)"]
        EKF["3D EKF Filter<br/>(Smooth position & speed)"]
    end

    OUT["5. Outputs<br/>3D Boxes + BEV Video<br/>+ Metrics & Charts"]

    CAM --> YOLO --> ASSOC
    RAD --> FILT --> ASSOC
    ASSOC --> DBSCAN --> OFFSET --> MATCH --> EKF --> OUT
```

### How It Works in 4 Simple Steps
1. **Camera sees *WHAT* is there:** `YOLO11n` draws 2D boxes around cars, trucks, buses, bikes, and pedestrians.
2. **Radar measures *HOW FAR & HOW FAST*:** Noisy points are removed, and clean points are placed on one shared world map.
3. **Fusion combines both:** Radar points are projected onto each 2D box, `DBSCAN` drops background clutter, and bumper hits are shifted to the car's center. *(If a box gets 0 radar points, a camera height formula is used as backup.)*
4. **3D EKF tracks over time:** Keeps consistent Track IDs using Hungarian matching and smoothly estimates 3D position and speed using position, camera angle, and radar Doppler.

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
├── outputs/
│   ├── tracking_demo.mp4          # Dual-panel Camera 3D + BEV tracking video (H.264)
│   ├── ablation_comparison.png    # MOTA / F1 / MOTP across 5 configurations
│   ├── error_by_range.png         # Recall & BEV error vs. range (0–65 m)
│   ├── ablation_results.csv       # Tabular ablation results
│   ├── metrics.json               # Full per-scene, per-range, per-class metrics
│ 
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
