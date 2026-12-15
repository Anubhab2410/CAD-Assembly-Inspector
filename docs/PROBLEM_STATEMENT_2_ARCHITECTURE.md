# Problem Statement 2: 6-DoF Positional & Dimensional Metrology Architecture

## 1. Why a Single Uncalibrated RGB Photo Cannot Measure True 3D Dimensions

Problem Statement 1 verifies **presence or absence** in 2D image coordinates after aligning a rendered 2D CAD view to a real photograph via a planar homography ($H$). However, a **single uncalibrated monocular RGB photograph** is fundamentally incapable of guaranteeing millimeter-accurate 3D positional and dimensional tolerances:

1. **Projective Depth Ambiguity (Scale-Depth Coupling)**: Under perspective projection $\mathbf{u} \sim K [R \mid t] \mathbf{X}$, any 3D point $\lambda \mathbf{X}$ along the same optical ray projects to the exact same pixel $\mathbf{u}$. A bolt that is 5% smaller or 5% further from the camera produces an identical 2D pixel footprint.
2. **Unknown Camera Intrinsics & Lens Distortion**: Without calibrated focal lengths $(f_x, f_y)$, principal point $(c_x, c_y)$, and radial/tangential distortion coefficients $(k_1, k_2, p_1, p_2, k_3)$, straight metallic edges curve near the image periphery and pixel-to-millimeter ratios vary spatially.
3. **Out-of-Plane Pose Degeneracy**: A 2D homography strictly models planar surfaces or pure camera rotation. Real sheet-metal boxes, stepped cover plates, and protruding hex bolt heads occupy multiple depth planes (non-zero height $\Delta Z$), creating parallax shifts that cannot be separated from physical part misplacement in a single 2D view.
4. **Occluded & Unobservable Axes**: Depth displacement along the optical axis ($Z$), fastener thread engagement length, and tilt/pitch angles ($\Delta \theta$) require explicit 3D geometry or multi-view triangulation.

---

## 2. Six-Stage Industrial 6-DoF Metrology Pipeline

To upgrade from **2D presence/absence verification (PS1)** to **true 3D positional and dimensional QC (PS2)**, the inspection cell requires calibrated 3D sensing, CAD B-Rep ground truth, 3D registration, and GD&T tolerance evaluation.

```mermaid
flowchart LR
    S1["1. Industrial Image Acquisition<br/>Calibrated RGB-D / Stereo + Diffuse Ring Light"] --> S2["2. Camera Calibration<br/>Intrinsics K, Distortion D, Extrinsics [R|t]"]
    S2 --> S3["3. 3D CAD Reference Model<br/>STEP / B-Rep Tree, Nominal Centroids & GD&T"]
    S3 --> S4["4. 2D-3D & Point Cloud Registration<br/>PnP Keypoints + RANSAC Global + ICP Fine Alignment"]
    S4 --> S5["5. 6-DoF Pose & Dimension Extraction<br/>(X, Y, Z, Roll, Pitch, Yaw) + Primitive Fitting"]
    S5 --> S6["6. Tolerance Verification & QC Verdict<br/>PASS / POSITION / ORIENTATION / DIMENSION / MISSING / UNCERTAIN"]
```

---

### Stage 1: Industrial Image Acquisition
- **Sensor Hardware**: Factory-calibrated structured-light / active stereo RGB-D camera (e.g., Photoneo PhoXi, Intel RealSense industrial, or dual-camera Basler stereo rig) mounted on a rigid overhead gantry or cobot wrist.
- **Illumination Control**: High-frequency diffuse dome or coaxial ring LED illumination with linear polarizers (`cross-polarized imaging`) to suppress specular glare on machined steel, zinc-plated fasteners, and brushed aluminum.
- **Multi-View / Turntable Capture (Optional)**: For multi-face enclosures, synchronized views from known robot/turntable poses fuse into a single watertight point cloud.

### Stage 2: Camera Calibration
- **Intrinsic Matrix ($K$) & Distortion ($D$)**: Calibrated offline using a high-precision ceramic ChArUco or dot-grid target across 20+ tilts/distances:
  $$K = \begin{bmatrix} f_x & 0 & c_x \\ 0 & f_y & c_y \\ 0 & 0 & 1 \end{bmatrix}, \quad D = [k_1, k_2, p_1, p_2, k_3]$$
- **Extrinsic Hand-Eye / Fixture Calibration ($[R \mid t]$)**: Maps camera coordinates into the physical inspection fixture frame $T_{\text{fixture} \leftarrow \text{cam}}$ so measurements are reported in assembly datum coordinates (e.g., Datum A/B/C).
- **Thermal & Baseline Verification**: Periodic check-target verification ensures calibration drift stays within $< 0.05\text{ mm}$ over production shifts.

### Stage 3: 3D CAD Reference Model (STEP / B-Rep)
- **Nominal Geometry Ingestion**: Parse native `STEP` (`ISO 10303-21`) / `IGES` / `glTF` assembly trees rather than raster 2D screenshots alone.
- **Per-Component Metrology Metadata**:
  - Nominal 6-DoF transform $T_i^{\text{nom}} \in SE(3)$ relative to the assembly root frame.
  - Component class & geometric primitives (e.g., `M8 Hex Bolt`: nominal head flat-to-flat width $s = 13.0\text{ mm}$, height $k = 5.3\text{ mm}$, axis normal $\mathbf{n}_i$).
  - Surface mesh & sampled reference point cloud $\mathcal{P}_i^{\text{CAD}}$ with outward surface normals.
  - **GD&T Tolerance Envelope**: True position diameter $\varnothing_{\text{pos}}$ (e.g., $\pm 0.5\text{ mm}$), angularity/perpendicularity limit $\theta_{\max}$ (e.g., $\le 2.0^\circ$), and dimensional tolerances ($\Delta L, \Delta \varnothing$).

### Stage 4: 2D-3D & Point Cloud Registration
1. **Coarse 2D-3D Pose Initialization (PnP + RANSAC)**:
   - Detect semantic/geometric keypoints (plate corners, hole centers, edge intersections) in the undistorted RGB frame.
   - Solve Perspective-n-Point (`cv2.solvePnPRansac` + Levenberg-Marquardt refinement) against known 3D CAD landmarks to obtain initial assembly pose $T_0 \in SE(3)$.
2. **Global Point Cloud Alignment (FPFH + RANSAC)**:
   - Back-project the calibrated depth map into a metric 3D point cloud $\mathcal{P}_{\text{real}}$ using $K^{-1}$.
   - Extract Fast Point Feature Histograms (FPFH) and run RANSAC global registration if 2D texture is weak.
3. **Fine Surface Alignment (Point-to-Plane ICP)**:
   - Refine the global assembly pose $T_{\text{asm}}$ using trimmed **Point-to-Plane ICP** (with robust Huber/Tukey loss to ignore missing parts or background table points).
   - **Registration Gate**: Require root-mean-square surface residual $\text{RMSE}_{\text{ICP}} < \tau_{\text{reg}}$ (e.g., $0.3\text{ mm}$) and sufficient inlier surface coverage before proceeding to per-part metrology; otherwise flag as `UNCERTAIN`.

### Stage 5: 6-DoF Pose & Dimension Extraction
For each expected sub-component $i$ transformed into the real frame via $T_{\text{asm}} T_i^{\text{nom}}$:
1. **ROI Point Cloud Cropping**: Extract observed points $\mathcal{P}_{i,\text{obs}} \subset \mathcal{P}_{\text{real}}$ within the expected 3D bounding volume plus search margin.
2. **Local 6-DoF Refinement**: Run local ICP between the component's CAD sub-mesh $\mathcal{P}_i^{\text{CAD}}$ and $\mathcal{P}_{i,\text{obs}}$ to solve the actual observed pose $T_i^{\text{obs}}$, yielding:
   - Translation deviation: $(\Delta X, \Delta Y, \Delta Z)$ in millimeters.
   - Orientation deviation: $(\Delta \text{Roll}, \Delta \text{Pitch}, \Delta \text{Yaw})$ or axis angle error $\Delta \theta = \arccos(\mathbf{n}_i^{\text{obs}} \cdot \mathbf{n}_i^{\text{nom}})$.
3. **Primitive & Feature Fitting**:
   - **Fasteners / Bolts / Washers**: Fit cylinder/plane/hexagon primitives to measure head protrusion height $h$ (detecting unseated or cross-threaded bolts), outer diameter, and seating gap against the parent plate plane.
   - **Plates / Brackets / Covers**: Fit bounding planes and RANSAC circles/lines to measure hole diameters, edge-to-edge plate width/height, and flushness/step height.

### Stage 6: Tolerance Verification & QC Verdict
Each component is evaluated against its GD&T specification and assigned an actionable industrial QC state:

| Verdict | Quantitative Trigger Condition | Physical Meaning / Action |
| :--- | :--- | :--- |
| `PASS` | $\|\Delta \mathbf{p}\| \le \tau_{\text{pos}}$, $\Delta \theta \le \tau_{\theta}$, $\|\Delta d\| \le \tau_{\text{dim}}$ | Part present, properly seated, and within GD&T limits. |
| `POSITION_ERROR` | $\|\Delta \mathbf{p}\| > \tau_{\text{pos}}$ (e.g., $> 0.5\text{ mm}$) | Part shifted off datum / wrong mounting hole / unseated standoff ($\Delta Z$ high). |
| `ORIENTATION_ERROR` | $\Delta \theta > \tau_{\theta}$ (e.g., $> 2.0^\circ$) | Cross-threaded fastener, tilted bracket, or rotated keyway. |
| `DIMENSION_ERROR` | $\|\Delta d\| > \tau_{\text{dim}}$ | Wrong fastener size (e.g., M8 installed instead of M10) or out-of-spec plate/hole. |
| `MISSING` | Point occupancy / surface support $< \tau_{\text{occ}}$ inside nominal volume | Component physically absent (empty hole or flat base surface observed). |
| `UNCERTAIN` | $\text{RMSE}_{\text{ICP}} > \tau_{\text{reg}}$ or point cloud occlusion / specular dropout | Sensor visibility or registration quality insufficient for reliable metrology. |
