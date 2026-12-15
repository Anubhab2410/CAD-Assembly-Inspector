# CAD-to-Real Industrial Assembly Inspection & Verification System

An end-to-end computer vision and geometric verification application that checks whether mechanical sub-components defined in a digital 3D CAD render are physically **present** or **absent** in real-world assembly photographs, highlights findings with calibrated visual evidence, exports structured JSON/CSV reports, and defines the 6-DoF industrial metrology architecture for positional and dimensional QC.

---

## Project Structure

```text
CAD-Assembly-Inspector/
├── app.py                                      # Dark-mode Streamlit inspection dashboard
├── requirements.txt                            # Python 3.10+ dependencies
├── .streamlit/config.toml                      # Dark industrial theme configuration
├── data/                                       # Input assembly test cases (nested subdirs supported)
├── outputs/                                    # Generated overlays, evidence cards, JSON/CSV reports
├── docs/
│   └── PROBLEM_STATEMENT_2_ARCHITECTURE.md     # 6-DoF metrology & GD&T architecture specification
├── src/
│   └── pipeline/
│       ├── models.py                           # Typed dataclasses & ComponentStatus enum
│       ├── validator.py                        # Stage 1: Auto-discovery & schema/mask validation
│       ├── mask_extractor.py                   # Stage 2: Morphological cleanup & NOT_VISIBLE filter
│       ├── registration.py                     # Stage 3: Multi-strategy CAD-to-Real alignment + safety gate
│       ├── inspector.py                        # Stage 4: Multi-metric ROI verification & heatmaps
│       ├── visualizer.py                       # Stage 5: High-res overlays & 4-panel defect cards
│       └── runner.py                           # CLI & programmatic single/batch pipeline runner
└── tests/
    ├── generate_mock_sample.py                 # Synthetic CAD/Mask/Real test case generator
    └── test_pipeline.py                        # Pytest unit & integration test suite
```

---

## Supported Input Formats

Place test cases in `./data/` (directly in `./data/` or nested subdirectories such as `./data/TestCase2/`). The validator auto-discovers both formats:

1. **Standard Naming Convention**:
   - `*_Real.jpeg` (or `.png`) — Real-world photograph
   - `*_CAD.png` — Digital CAD render
   - `*_Mask.png` — Segmentation mask (grayscale or RGB)
   - `*_PartNamesToPixelMap.json` — Dictionary mapping component names to pixel values
   - *(Optional)* `*_Ref.png` / `*_CleanReal.png` — Clean defect-free real reference image
2. **Stencil BG/FG Convention** (e.g. `BG_00.png`, `FG_00.png`, `Mask_00_00.bmp`, `0000.json`):
   - `BG_*.png` — Real-world photograph
   - `FG_*.png` — Digital CAD render
   - `Mask_*.bmp` — Multi-channel stencil mask (automatically selects the label-bearing channel)
   - `*.json` — List of `{ "NodeId", "Name", "StencilValue" }` entries

---

## Setup & Installation

```powershell
# 1. Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt
```

---

## Usage

### 1. Launch the Interactive Dashboard
```powershell
.\.venv\Scripts\streamlit.exe run app.py
```
Features:
- **Single-Case & Batch Inspection** across all folders in `./data/`.
- **KPI Cards**: Expected Parts, Visible Parts, Present, Absent, Not Visible, Uncertain, Registration Method & Reprojection Error, and Verified Completeness %.
- **Visual Overlay Modes**: `Combined`, `Present Only`, `Absent Only`, `Registration Diagnostics`, and `CAD vs Real`.
- **Searchable Component Analysis Table** + **4-Panel Defect Evidence Cards** (`CAD Crop` | `Binary Mask` | `Real Crop` | `Difference Heatmap`).
- **JSON & CSV Exports** + **PS2 6-DoF Metrology Architecture Tab** with interactive Mermaid pipeline diagram.

### 2. Run CLI Batch Inspection
```powershell
# Run across all discovered cases in ./data/
.\.venv\Scripts\python.exe -m src.pipeline.runner --data-dir data --outputs-dir outputs

# Run a specific case
.\.venv\Scripts\python.exe -m src.pipeline.runner --case root
```

### 3. Generate Synthetic Mock Samples & Run Tests
```powershell
# Generate a synthetic test case (optional)
.\.venv\Scripts\python.exe tests\generate_mock_sample.py --out data\TestCase_Mock

# Run full pytest suite
.\.venv\Scripts\python.exe -m pytest -v
```

---

## Pipeline Engineering Highlights

1. **Morphological Artifact Filtering (`mask_extractor.py`)**: Anti-aliased CAD stencil masks often contain 1-pixel transition halos along outer edges that falsely match occluded fastener IDs. Resolution-adaptive morphological opening + connected-component filtering eliminates these artifacts cleanly and marks occluded/back-facing parts `NOT_VISIBLE` prior to matching.
2. **Domain-Invariant Multi-Strategy Registration (`registration.py`)**:
   - Attempts CLAHE-normalized and edge-enhanced SIFT/ORB + RANSAC Homography first.
   - Automatically falls back to **multi-scale structural edge-template alignment + ECC Homography (`cv2.findTransformECC`)** when synthetic flat-shaded CAD renders yield too few feature descriptors against metallic real surfaces.
   - Enforces a **strict safety gate** (minimum inliers, geometric plausibility, bounded reprojection error, structural correlation); if alignment fails or the viewpoint is incompatible, visible parts are classified `UNCERTAIN` rather than falsely flagged `ABSENT`.
3. **Multi-Metric Component Verification (`inspector.py`)**: Evaluates Sobel gradient magnitude, Canny edge density, boundary/contour edge recall & IoU, Local Binary Pattern (LBP) similarity, Structural Similarity (SSIM), Normalized Cross-Correlation (NCC), and adaptive plate-surface contrast baselines.
4. **6-DoF Metrology Blueprint (`docs/PROBLEM_STATEMENT_2_ARCHITECTURE.md`)**: Details why single uncalibrated RGB photos cannot guarantee millimeter accuracy and specifies the 6-stage RGB-D / Stereo + ChArUco + STEP B-Rep + PnP/ICP + GD&T tolerance pipeline.
