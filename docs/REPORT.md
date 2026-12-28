# Radar-Camera Data Fusion for 3D Object Tracking — Technical Report

**Author:** Sriram  
**Dataset:** nuScenes `v1.0-mini` (open source; `CAM_FRONT` + `RADAR_FRONT` Continental ARS408)  
**Evaluation Scope:** 4 diverse scenes (`scene-0061`, `scene-0103`, `scene-0655`, `scene-1077`), 161 keyframes, 1,783 ground-truth 3D objects

---

## 1. Problem Formulation & Motivation

Single-sensor perception struggles in complementary ways:
- **Monocular Camera** provides rich semantic class labels and precise angular bearing ($\theta = \operatorname{atan2}(x_c, z_c)$), but suffers from severe **depth ambiguity** (30–35% relative error at long range) and **degraded visibility** at night.
- **3D Automotive Radar (ARS408)** provides direct **metric range**, **Doppler radial velocity**, and illumination invariance, but is **extremely sparse** (~75–160 valid points per frame), has **no elevation angle**, produces **multipath/background clutter**, and hits the **nearest reflective surface (bumper)** rather than the object center.

This project designs and implements a **custom, geometry-first mid-level fusion + sequential Bayesian 3D EKF tracker** that combines each sensor strictly along the physical subspace it observes best—and rigorously documents **where and why it fails**.

---

## 2. Custom Methodology

All core geometry, binary radar parsing, sensor fusion, EKF math, evaluation, and visualization modules were written directly in Python/NumPy/SciPy without relying on heavy black-box 3D tracking frameworks or `nuscenes-devkit`.

### 2.1 Sensor Data Loading & Coordinate Transforms (`src/nuscenes_loader.py`, `src/geometry.py`)
- Built a header-driven binary **PCD parser** for the Continental ARS408 fields (`x, y, z, vx_comp, vy_comp, rcs, dyn_prop, ambig_state, invalid_state, x_rms, y_rms, vx_rms, vy_rms`).
- All tracking operates in the **global world frame** using exact rigid $SE(3)$ transforms:
  $$T_{\text{sensor}\to\text{global}} = T_{\text{ego}\to\text{global}} \cdot T_{\text{sensor}\to\text{ego}}$$
  so ego motion is naturally decoupled from object motion.
- *Dataset note:* Although the loader supports multi-sweep radar accumulation (`num_radar_sweeps=5`), checking the extracted `nuScenes v1.0-mini` metadata confirmed **1 sweep per keyframe** (`prev` pointers are empty in the mini split's radar keyframe chain). The codebase handles multi-sweep motion compensation cleanly when present, and all reported gains below come strictly from filtering, association, geometry correction, and EKF fusion.

### 2.2 Radar Quality Filtering & Uncertainty Decoding (`src/fusion.py`)
Raw ARS408 returns contain ghost detections, multipath artifacts, and ambiguous Doppler velocities.
- We filter using hardware flags: `invalid_state == 0`, `rcs >= -10 dBsm`, `ambig_state != 0`, and range in `[1.5, 65.0] m`.
- We decode the sensor's discrete **RMS lookup indices (`0..31`)** into physical standard deviations (with safety floors of `0.60 m` position and `0.35 m/s` velocity) and inflate velocity uncertainty `3×` when `ambig_state != 3` (not unambiguously resolved).

### 2.3 Frustum Association, Outlier Rejection & Bumper-Offset Correction (`src/fusion.py`)
1. **2D Detection:** `YOLO11n` (CPU, `conf=0.35`, `iou=0.50`) detects `car`, `truck`, `bus`, `motorcycle`, `bicycle`, and `pedestrian`.
2. **Depth-Ordered Processing:** Larger (closer) 2D boxes claim radar points first so foreground vehicles do not lose their returns to occluded background boxes.
3. **Inner-Box Shrink:** Radar points are projected into `CAM_FRONT` and matched inside a slightly shrunk inner box (`12%` left/right, `10%` top, `5%` bottom) to suppress background wall, guardrail, and adjacent-lane bleed (falling back to the full box if empty).
4. **DBSCAN Cluster Selection:** When multiple depth clusters fall inside a 2D box (e.g., a car plus a distant building wall behind it), DBSCAN (`eps=2.5 m`) selects the cluster maximizing density, proximity, RCS, and horizontal centering.
5. **Bumper-to-Center Offset:** Because 77 GHz radar reflects off the nearest bumper rather than the 3D centroid, large vehicles (`car`, `truck`, `bus`) are shifted along the sensor→cluster ray by `0.38 × class_length_prior`.
6. **Camera-Only Fallback:** If a 2D box gets zero radar returns, a monocular pinhole depth prior ($Z = f_y H / h_{\text{px}}$) is used with inflated range-dependent uncertainty ($\sigma_z = \max(3.0, 0.35 Z)$) and gated at `max_range_m = 65 m`.

### 2.4 Sequential Bayesian 3D EKF Tracker (`src/tracker.py`)
State vector in global frame (6D Constant Velocity):
$$\mathbf{x} = [p_x, p_y, p_z, v_x, v_y, v_z]^\top$$

Rather than forcing radar Doppler into a biased 2D vector, each matched measurement applies **three sequential Joseph-form EKF updates**:
1. **Linear 3D Position Update** weighted by the fused cluster/pinhole covariance $R_{\text{pos}}$.
2. **Nonlinear Camera Horizontal Bearing Update:**
   $$h_{\text{cam}}(\mathbf{x}) = \operatorname{atan2}(x_c, z_c), \qquad \frac{\partial h_{\text{cam}}}{\partial \mathbf{p}_c} = \begin{bmatrix} \frac{z_c}{x_c^2 + z_c^2} & 0 & \frac{-x_c}{x_c^2 + z_c^2} \end{bmatrix}$$
3. **Nonlinear Scalar Radar Doppler Update:**
   $$h_{\text{dop}}(\mathbf{x}) = \hat{\mathbf{r}}^\top \mathbf{v}_{xy}, \qquad \hat{\mathbf{r}} = \frac{\mathbf{p}_{xy} - \mathbf{o}_{\text{radar}}}{\|\mathbf{p}_{xy} - \mathbf{o}_{\text{radar}}\|}$$
   with exact analytical Jacobian wrt both position and velocity:
   $$H_{\text{dop}} = \begin{bmatrix} \mathbf{v}_{xy}^\top \frac{I - \hat{\mathbf{r}}\hat{\mathbf{r}}^\top}{r} & 0 & \hat{\mathbf{r}}^\top & 0 \end{bmatrix}$$
   New tracks are **initialized with their radial Doppler velocity** (with generous velocity variance `16.0 m²/s²`) so fast highway targets do not start from `v = 0`.
4. **Data Association:** Hungarian algorithm (`scipy.optimize.linear_sum_assignment`) with combined Euclidean + Mahalanobis cost, class compatibility checks (never merge `pedestrian` with `car/truck/bus`), and `dt`-scaled gating (`max(5.5 m, 16.0 × dt)`) for 2 Hz keyframes.

---

## 3. Experimental Results & Ablations

Evaluated across 4 diverse scenes (`scene-0061` urban intersection, `scene-0103` busy street, `scene-0655` parking/turning, `scene-1077` night highway):

### 3.1 Ablation Study (`@4.0 m` BEV Center Distance)

| Configuration | TP | FP | FN | IDSW ↓ | Precision | Recall | F1 | MOTA (%) ↑ | MOTP (m) ↓ | Median Err (m) ↓ | Vel Err (m/s) ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Camera-Only (Pinhole) | 567 | 443 | 1216 | 107 | 0.561 | 0.318 | 0.406 | +0.9% | 1.81 | 1.67 | 2.82 |
| Radar-Only (DBSCAN) | 1116 | 2591 | 667 | 123 | 0.301 | **0.626** | 0.407 | -89.6% | 1.65 | 1.46 | 1.59 |
| 1-Sweep Raw Fusion | 496 | 579 | 1287 | 98 | 0.461 | 0.278 | 0.347 | -10.2% | 1.89 | 1.74 | 2.92 |
| Multi-Sweep* (No Offset) | 581 | 458 | 1202 | **49** | 0.559 | 0.326 | 0.412 | +4.2% | 1.96 | 2.00 | **1.31** |
| **Proposed Fusion+EKF** | **586** | 449 | 1197 | 53 | **0.566** | 0.329 | **0.416** | **+4.7%** | **1.28** | **0.93** | 1.46 |

![Ablation Comparison](../outputs/ablation_comparison.png)

**Key Takeaways:**
- **Bumper-offset correction alone cuts localization error by 0.68 m** (`1.96 m → 1.28 m` mean, `2.00 m → 0.93 m` median!).
- **Fusion cuts ID switches in half** compared to Camera-Only (`107 → 53`) and **nearly halves velocity error** (`2.82 → 1.46 m/s`).
- **Radar-Only achieves the highest raw recall (62.6%)**, proving radar detects objects the camera misses—especially at night—but suffers catastrophic false positives (`2,591 FP`, `MOTA = -89.6%`) from static clutter, poles, and guardrails with no semantic filter.
- **At strict `2.0 m` evaluation**, Proposed Fusion+EKF achieves **MOTP = 0.81 m** (median **0.70 m**) and **Vel Err = 1.15 m/s** (`IDSW = 30`, `MOTA = -8.9%`).

### 3.2 Performance by Measurement Source (`@4.0 m`)

| Track Source | Matched TP | Mean Pos Err (m) | Median Pos Err (m) | Mean Vel Err (m/s) |
|---|---:|---:|---:|---:|
| **`fused`** (Radar + Camera) | 478 | **1.16** | **0.83** | **1.36** |
| `coast` (EKF Prediction Only) | 68 | 1.83 | 1.58 | 1.68 |
| `camera_only` (Pinhole Fallback) | 40 | 1.86 | 1.77 | 2.30 |

### 3.3 Performance by Range & Class (`@4.0 m`)

![Error by Range](../outputs/error_by_range.png)

| Range Bin | GT | TP | Recall | MOTP (m) |
|---|---:|---:|---:|---:|
| `0–15 m` | 91 | 60 | **65.9%** | **1.07** |
| `15–30 m` | 548 | 248 | 45.3% | 1.11 |
| `30–45 m` | 578 | 171 | 29.6% | 1.50 |
| `45–65 m` | 566 | 107 | 18.9% | 1.46 |

| Class | GT | TP | Recall | MOTP (m) |
|---|---:|---:|---:|---:|
| `bus` | 33 | 15 | **45.5%** | **0.56** |
| `car` | 1024 | 438 | 42.8% | 1.21 |
| `truck` | 171 | 61 | 35.7% | 1.83 |
| `motorcycle` | 25 | 7 | 28.0% | 0.98 |
| `pedestrian` | 478 | 60 | 12.6% | 1.53 |
| `bicycle` | 52 | 5 | 9.6% | 1.19 |

### 3.4 Per-Scene Breakdown (`@4.0 m`)

| Scene | Condition | GT | TP | FP | FN | IDSW | MOTA | MOTP (m) | Vel Err (m/s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `scene-0061` | Parked truck, construction, intersection | 509 | 101 | 84 | 408 | 6 | +2.2% | 1.17 | **1.03** |
| `scene-0103` | Many pedestrians, turning car, busy street | 639 | 239 | 227 | 400 | 23 | -1.7% | 1.33 | 1.19 |
| `scene-0655` | Parking lot, jaywalker, bendy bus | 437 | 180 | 112 | 257 | 20 | +11.0% | 1.48 | 1.78 |
| `scene-1077` | Night, big street, high speed | 198 | 66 | 26 | 132 | **4** | **+18.2%** | **0.75** | 2.21 |

`scene-1077` (nighttime high-speed driving) achieves our **best localization (`0.75 m` MOTP) and MOTA (`+18.2%`)** with only **4 ID switches** across 41 frames—demonstrating the value of radar range and Doppler in low-light conditions.

---

## 4. Engineering Iteration Log (What Failed First & What Fixed It)

Comparing **Run 1** (initial baseline) vs. **Run 2** (final proposed system):

| Metric (`@4.0 m`) | Run 1 (`conf=0.25`, `v₀=0`, fixed gate) | Run 2 (Tuned) | Change |
|---|---:|---:|---:|
| **MOTA** | -11.9% | **+4.7%** | **+16.6 pts** |
| **Precision** | 0.460 | **0.566** | **+0.106** |
| **ID Switches** | 84 | **53** | **-37%** |
| **Mean Vel Err** | 1.66 m/s | **1.46 m/s** | **-12%** |
| **FP Count** | 875 | **449** | **-49%** |

**Root causes identified in Run 1 & targeted fixes applied:**
1. **Far-field FP flood (`875 FP`):** `YOLO11n` at `conf=0.25` + uncapped pinhole fallback produced noisy boxes at 60–90 m. Raising confidence to `0.35` and dropping pinhole fallbacks beyond `65 m` cut FPs by **49%** while improving MOTA by `+16.6 pts`.
2. **Velocity lag on fast night highway targets:** Initializing tracks at `v = (0, 0)` caused a **18.4 m/s** velocity error in `scene-1077` and broke constant-velocity association at 2 Hz. Initializing tracks with **Doppler radial velocity** and scaling the association gate by `dt` (`max(5.5 m, 16.0 × dt)`) cut ID switches by **37%** and reduced velocity error.
3. **Unclipped BEV visuals & overlapping badges:** Expanded `z_min` to `-5 m` and shortened badges so dense intersections stay legible.

---

## 5. Deep Failure-Mode Analysis (Why Things Still Fail)

Automated failure mining across all 161 keyframes logged:
- **`missed_visible_object`: 117 events**
- **`fused_bleed_or_bias`: 57 events**
- **`id_switch`: 53 events**
- **`doppler_velocity_error`: 20 events**
- **`sparse_radar_depth_error`: 17 events**

Below are the 5 real failure modes with visual evidence and root-cause reasoning.

### 5.1 Missed Visible Objects (`117 events`)
![Missed Visible Object](../outputs/failures/failure_missed_visible_object.png)
- **What happened:** In `scene-0061` frame 1, a large visible truck (`visibility=4`) with **17 GT radar returns** was missed as a matched TP (12.6% recall on pedestrians, 9.6% on bicycles overall).
- **Why it failed:** Three compounding causes:
  1. **No elevation / wide-angle truncation:** Close vehicles partially exit `CAM_FRONT`, or `YOLO11n` (trained on COCO, not nuScenes) misses construction trucks/barriers or tightly packed pedestrians.
  2. **Strict `min_hits=2` track confirmation** delays new tracks by 1 frame (0.5 s at 2 Hz).
  3. **Bumper vs. long-truck length mismatch:** On very long trucks, a fixed `0.38 × 6.93 m` offset can still leave the predicted centroid > 4 m from the annotated center if radar returns hit a rear corner or side trailer panel.

### 5.2 Sparse Radar & Monocular Pinhole Depth Failure (`17 events`)
![Sparse Radar Depth Error](../outputs/failures/failure_sparse_radar_depth_error.png)
- **What happened:** In `scene-0103` frame 8, a car at **34.1 m** received **0 radar returns**, forcing the monocular pinhole fallback, which erred by **3.94 m**.
- **Why it failed:** ARS408 emits only ~75 valid points per sweep across the full FOV. Partially occluded or oblique vehicles present a low Radar Cross Section (RCS), falling below CFAR detection threshold. The pinhole fallback ($Z = f_y H / h_{\text{px}}$) amplifies even a **4-pixel box height error** into **>3–4 m depth error** at 35 m+.

### 5.3 Background Bleed, Multipath & Center Bias (`57 events`)
![Fused Bleed or Bias](../outputs/failures/failure_fused_bleed_or_bias.png)
- **What happened:** In `scene-0103` frame 30, Track #65 (car at **55.0 m**, 3 radar pts) exhibited **3.97 m BEV error** despite being fused.
- **Why it failed:** ARS408 has **no elevation measurement** (`z = 0` in radar frame). When projecting radar points into a 2D image box, returns from **guardrails, building facades behind the car, or neighboring vehicles** can share the same azimuth pixel column. Even with inner-box shrinking and DBSCAN, sparse clusters of 2–3 points at >45 m can lock onto the wrong depth cluster.

### 5.4 ID Switches in Dense Crowds (`53 events`)
![ID Switch](../outputs/failures/failure_id_switch.png)
- **What happened:** In `scene-0103` frame 30, a car at **55.0 m** switched from Track #58 → Track #65.
- **Why it failed:** Two fundamental limits:
  1. **2 Hz keyframe rate (Δt = 0.5 s):** Large inter-frame motion makes kinematic gating less discriminative in dense queues.
  2. **No visual appearance Re-ID embedding:** When a 2D detection flickers for 1–2 frames or radar depth jumps due to cluster switching, the tracker relies purely on spatial position and Mahalanobis distance.

### 5.5 High-Speed Doppler Velocity Error (`20 events`)
![Doppler Velocity Error](../outputs/failures/failure_doppler_velocity_error.png)
- **What happened:** In `scene-1077` frame 5 (night highway), a moving car (`GT 14.5 m/s`) was estimated at **`0.2 m/s`** (error **14.6 m/s**).
- **Why it failed:**
  1. **Single-ping observability:** Radar Doppler only measures the **radial** component ($\hat{\mathbf{r}}^\top \mathbf{v}$). A vehicle crossing laterally or entering near the edge of the FOV has near-zero radial velocity even when moving fast.
  2. **Ambiguity / static-clutter bleed:** When `ambig_state != 3` or when a static guardrail/curb return is clustered with a vehicle, the median radial speed collapses toward `0 m/s`, pulling the EKF velocity down.
  3. **2 Hz temporal sparsity:** Constant-velocity prediction between 0.5 s keyframes amplifies initial velocity error during rapid acceleration or braking.

---

## 6. Key Limitations & Concrete Next Steps

1. **Use Full 13 Hz Radar Sweeps (not just 2 Hz keyframes):** Running the EKF prediction/update at full radar rate (or downloading the full nuScenes trainval split with linked sweeps) would dramatically reduce `dt`, eliminate fast-target gating failures, and densify pedestrian/bicycle returns.
2. **Add Lightweight Appearance Re-ID / IoU-3D Hybrid Association:** Prevents ID switches in dense queues when radar depth flickers.
3. **Replace Fixed `0.38 × L` Bumper Offset with Orientation-Aware Box Fitting:** Estimating vehicle yaw from road/motion direction before applying the half-length shift will fix side-on truck/car bias (`1.83 m` truck MOTP vs `1.21 m` car).
4. **Adaptive Low-Light Radar-Only Promotion:** Promoting high-RCS dynamic radar clusters (currently disabled in the main config to preserve daytime precision) when camera luminance drops would boost recall in night scenes (`scene-1077`) without flooding daytime intersections with FPs.
