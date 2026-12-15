"""Interactive Dark-Mode Industrial Inspection Dashboard (Streamlit)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from src.pipeline.models import CaseInspectionReport, ComponentStatus
from src.pipeline.runner import run_batch, run_single_case
from src.pipeline.validator import discover_test_cases, validate_test_case
from src.pipeline.visualizer import render_defect_evidence_card, render_overlay

st.set_page_config(
    page_title="CAD-to-Real Assembly Inspector",
    page_icon="🔧",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .block-container { padding-top: 1.4rem; padding-bottom: 2rem; }
    .kpi-card {
        background: linear-gradient(145deg, #151c28, #10151f);
        border: 1px solid #263144;
        border-radius: 10px;
        padding: 0.85rem 1rem;
        text-align: left;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.25);
    }
    .kpi-label {
        font-size: 0.72rem;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        color: #8fa3bd;
        margin-bottom: 0.25rem;
    }
    .kpi-value {
        font-size: 1.55rem;
        font-weight: 700;
        color: #f1f5f9;
        line-height: 1.15;
    }
    .kpi-sub {
        font-size: 0.74rem;
        color: #7c8ea6;
        margin-top: 0.22rem;
    }
    .status-pill {
        display: inline-block;
        padding: 2px 9px;
        border-radius: 999px;
        font-size: 0.74rem;
        font-weight: 600;
        letter-spacing: 0.03em;
    }
    .pill-present { background: rgba(34, 197, 94, 0.16); color: #4ade80; border: 1px solid rgba(34, 197, 94, 0.4); }
    .pill-absent { background: rgba(239, 68, 68, 0.16); color: #f87171; border: 1px solid rgba(239, 68, 68, 0.45); }
    .pill-uncertain { background: rgba(245, 158, 11, 0.16); color: #fbbf24; border: 1px solid rgba(245, 158, 11, 0.45); }
    .pill-not_visible { background: rgba(148, 163, 184, 0.14); color: #94a3b8; border: 1px solid rgba(148, 163, 184, 0.35); }
    .stage-box {
        background: #131924;
        border: 1px solid #263144;
        border-left: 4px solid #38bdf8;
        border-radius: 8px;
        padding: 0.85rem 1rem;
        margin-bottom: 0.7rem;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def _bgr_to_rgb(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def _kpi_card(label: str, value: str, sub: str = "", accent: str = "#f1f5f9") -> str:
    return (
        f'<div class="kpi-card">'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="kpi-value" style="color:{accent};">{value}</div>'
        f'<div class="kpi-sub">{sub}</div>'
        f"</div>"
    )


def _report_to_dataframe(report: CaseInspectionReport) -> pd.DataFrame:
    rows = []
    for c in report.components:
        ev = c.evidence
        rows.append(
            {
                "Component Name": c.name,
                "Category": c.category,
                "Status": c.status.value,
                "Confidence": round(c.confidence, 3),
                "Real BBox": str(c.real_bbox) if c.real_bbox else "—",
                "CAD Area (px)": c.cad_area_px,
                "Edge Density": round(ev.edge_density_real, 4) if ev else None,
                "Grad Mag": round(ev.gradient_mag_real, 2) if ev else None,
                "SSIM": round(ev.ssim_score, 3) if ev else None,
                "LBP Sim": round(ev.lbp_similarity, 3) if ev else None,
                "NCC": round(ev.ncc_score, 3) if ev else None,
                "Edge Match": round(ev.edge_iou_score, 3) if ev else None,
                "Evidence Summary": c.reasoning,
            }
        )
    return pd.DataFrame(rows)


def _render_ps2_workflow_diagram() -> None:
    """Render a self-contained dark-mode inline SVG horizontal 6-stage metrology diagram."""
    stages = [
        ("STAGE 1", "RGB-D Acquisition", "Calibrated Sensor + Ring LED", "#38bdf8"),
        ("STAGE 2", "Camera Calibration", "Intrinsics K, D &amp; [R|t]", "#38bdf8"),
        ("STAGE 3", "3D CAD Reference", "STEP / B-Rep + GD&amp;T", "#818cf8"),
        ("STAGE 4", "2D-3D &amp; ICP Reg.", "PnP + RANSAC + ICP", "#a78bfa"),
        ("STAGE 5", "6-DoF Metrology", "(X,Y,Z,R,P,Y) + Primitives", "#34d399"),
        ("STAGE 6", "GD&amp;T Verdict", "PASS / ERR / MISSING", "#22c55e"),
    ]

    box_w = 168
    box_h = 104
    gap = 30
    margin_x = 18
    y0 = 22
    total_w = margin_x * 2 + len(stages) * box_w + (len(stages) - 1) * gap
    total_h = 152

    svg_parts = [
        f'<svg viewBox="0 0 {total_w} {total_h}" width="100%" '
        f'xmlns="http://www.w3.org/2000/svg" role="img" '
        f'aria-label="6-Stage Industrial 6-DoF Metrology Workflow">',
        "<defs>",
        '  <linearGradient id="ps2CardGrad" x1="0" y1="0" x2="0" y2="1">',
        '    <stop offset="0%" stop-color="#172030"/>',
        '    <stop offset="100%" stop-color="#101622"/>',
        "  </linearGradient>",
        '  <marker id="ps2ArrowHead" viewBox="0 0 10 10" refX="8" refY="5" '
        'markerWidth="7" markerHeight="7" orient="auto-start-reverse">',
        '    <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#38bdf8"/>',
        "  </marker>",
        "</defs>",
    ]

    for idx, (badge, title, subtitle, accent) in enumerate(stages):
        x = margin_x + idx * (box_w + gap)
        cx = x + box_w / 2
        svg_parts.append(
            f'<g>'
            f'  <rect x="{x}" y="{y0}" width="{box_w}" height="{box_h}" rx="10" ry="10" '
            f'fill="url(#ps2CardGrad)" stroke="#293548" stroke-width="1.5"/>'
            f'  <rect x="{x}" y="{y0}" width="{box_w}" height="4" rx="2" fill="{accent}"/>'
            f'  <rect x="{x + 12}" y="{y0 + 14}" width="64" height="18" rx="9" '
            f'fill="rgba(56,189,248,0.12)" stroke="{accent}" stroke-opacity="0.45" stroke-width="1"/>'
            f'  <text x="{x + 44}" y="{y0 + 26}" text-anchor="middle" '
            f'font-family="sans-serif" font-size="9.5" font-weight="700" '
            f'letter-spacing="0.7" fill="{accent}">{badge}</text>'
            f'  <text x="{cx}" y="{y0 + 56}" text-anchor="middle" '
            f'font-family="sans-serif" font-size="13" font-weight="700" '
            f'fill="#f1f5f9">{title}</text>'
            f'  <text x="{cx}" y="{y0 + 80}" text-anchor="middle" '
            f'font-family="sans-serif" font-size="10.5" '
            f'fill="#94a3b8">{subtitle}</text>'
            f"</g>"
        )
        if idx < len(stages) - 1:
            ax1 = x + box_w + 3
            ax2 = x + box_w + gap - 5
            ay = y0 + box_h / 2
            svg_parts.append(
                f'<line x1="{ax1}" y1="{ay}" x2="{ax2}" y2="{ay}" '
                f'stroke="#38bdf8" stroke-width="2.2" marker-end="url(#ps2ArrowHead)"/>'
            )

    svg_parts.append("</svg>")
    svg_markup = "\n".join(svg_parts)

    st.html(
        f"""
        <div style="background:#0f141e;border:1px solid #263144;border-radius:10px;
                    padding:14px 12px 10px 12px;margin-bottom:0.85rem;overflow-x:auto;">
          {svg_markup}
        </div>
        """
    )


def _render_ps2_tab() -> None:
    st.subheader("Positional & Dimensional Verification Architecture (Problem Statement 2)")
    st.markdown(
        """
        While **Problem Statement 1** verifies 2D component **presence/absence** after aligning a CAD view
        to a real photograph via planar homography, industrial **6-DoF positional and dimensional metrology**
        requires calibrated 3D sensing and native B-Rep CAD geometry.
        """
    )

    st.warning(
        "**Monocular RGB Limitation (Why a Single Uncalibrated Photo Cannot Measure True Millimeters):**\n"
        "- **Projective Depth Ambiguity:** Under perspective projection $u \\sim K [R \\mid t] X$, any 3D point $\\lambda X$ along the same ray projects to the exact same pixel—scaling and depth cannot be separated.\n"
        "- **Unknown Intrinsics & Lens Distortion:** Without calibrated focal length $(f_x, f_y)$, principal point $(c_x, c_y)$, and distortion $(k_1, k_2, p_1, p_2)$, pixel-to-mm ratios vary radially across the frame.\n"
        "- **Out-of-Plane Parallax:** A 2D homography assumes a single plane; protruding bolt heads, stepped covers, and deep sheet-metal enclosures introduce parallax that mimics positional shifts.\n"
        "- **Unobservable Axes:** Depth offset ($\\Delta Z$), seating gap, and angular tilt ($\\Delta \\text{Pitch}, \\Delta \\text{Roll}$) require explicit 3D depth or multi-view triangulation."
    )

    st.markdown("### 6-Stage Industrial 6-DoF Metrology Workflow")
    _render_ps2_workflow_diagram()

    col1, col2 = st.columns(2)
    stages = [
        (
            "Stage 1 — Industrial Image Acquisition",
            "Factory-calibrated structured-light / active stereo RGB-D sensor on a rigid overhead gantry or cobot, paired with cross-polarized diffuse ring LEDs to suppress specular glare on machined metal.",
        ),
        (
            "Stage 2 — Camera Calibration",
            "Offline ChArUco intrinsic calibration (<i>K</i>, distortion <i>D</i>) plus hand-eye / fixture extrinsic transform <i>T</i><sub>fixture&larr;cam</sub> mapping measurements into assembly datum coordinates.",
        ),
        (
            "Stage 3 — 3D CAD Reference Model",
            "Native STEP / B-Rep assembly tree storing nominal 6-DoF transforms <i>T</i><sub>i</sub><sup>nom</sup>, surface point clouds with normals, primitive parameters (diameter, height), and GD&amp;T envelopes.",
        ),
        (
            "Stage 4 — 2D-3D & Point Cloud Registration",
            "Coarse 2D-3D <code>solvePnPRansac</code> + FPFH RANSAC global alignment refined by trimmed Point-to-Plane ICP, gated by RMSE<sub>ICP</sub> &lt; &tau;<sub>reg</sub> (marking <code>UNCERTAIN</code> if exceeded).",
        ),
        (
            "Stage 5 — 6-DoF Pose & Dimension Extraction",
            "Local per-component ICP solving observed pose <i>T</i><sub>i</sub><sup>obs</sup> for (&Delta;<i>X</i>, &Delta;<i>Y</i>, &Delta;<i>Z</i>) and (&Delta;Roll, &Delta;Pitch, &Delta;Yaw), plus RANSAC cylinder/plane fitting for hole diameters &amp; bolt seating height.",
        ),
        (
            "Stage 6 — Tolerance Verification & QC Verdict",
            "Compares measured deviations against engineering GD&amp;T limits (&tau;<sub>pos</sub>, &tau;<sub>&theta;</sub>, &tau;<sub>dim</sub>) to output structured machine-actionable QC verdicts.",
        ),
    ]
    for i, (title, body) in enumerate(stages):
        target_col = col1 if i % 2 == 0 else col2
        with target_col:
            st.markdown(
                f'<div class="stage-box"><strong>{title}</strong><br/>'
                f'<span style="color:#b8c7d9;font-size:0.88rem;">{body}</span></div>',
                unsafe_allow_html=True,
            )

    st.markdown("### Stage 6 — GD&T Quality Control Verdict Matrix")
    verdict_df = pd.DataFrame(
        [
            {"Verdict": "PASS", "Trigger Condition": "|Δp| ≤ τ_pos, Δθ ≤ τ_θ, |Δd| ≤ τ_dim", "Physical Meaning": "Part present, flush/seated, and within GD&T tolerance."},
            {"Verdict": "POSITION_ERROR", "Trigger Condition": "|Δp| > τ_pos (e.g., > 0.5 mm)", "Physical Meaning": "Misaligned bracket, wrong mounting hole, or unseated bolt (ΔZ high)."},
            {"Verdict": "ORIENTATION_ERROR", "Trigger Condition": "Δθ > τ_θ (e.g., > 2.0°)", "Physical Meaning": "Cross-threaded fastener, tilted cover, or rotated keyway."},
            {"Verdict": "DIMENSION_ERROR", "Trigger Condition": "|Δd| > τ_dim", "Physical Meaning": "Wrong fastener gauge (e.g., M8 vs M10) or out-of-spec plate/hole."},
            {"Verdict": "MISSING", "Trigger Condition": "3D point occupancy < τ_occ", "Physical Meaning": "Component physically absent (empty bore or bare plate detected)."},
            {"Verdict": "UNCERTAIN", "Trigger Condition": "RMSE_ICP > τ_reg or occlusion", "Physical Meaning": "Insufficient registration or sensor coverage; escalate to operator."},
        ]
    )
    st.dataframe(verdict_df, width="stretch", hide_index=True)

    arch_doc = Path("docs/PROBLEM_STATEMENT_2_ARCHITECTURE.md")
    if arch_doc.exists():
        with st.expander("View Full Architecture Specification (docs/PROBLEM_STATEMENT_2_ARCHITECTURE.md)"):
            st.markdown(arch_doc.read_text(encoding="utf-8"))


def main() -> None:
    st.title("🔧 CAD-to-Real Industrial Assembly Inspection System")
    st.caption(
        "Automated visual verification of physical metal assemblies against 3D CAD renders & segmentation masks"
    )

    if "reports_cache" not in st.session_state:
        st.session_state["reports_cache"] = {}
    if "batch_reports" not in st.session_state:
        st.session_state["batch_reports"] = []

    with st.sidebar:
        st.header("Inspection Controls")
        data_dir = st.text_input("Dataset Directory", value="data")
        outputs_dir = st.text_input("Outputs Directory", value="outputs")

        discovered = discover_test_cases(data_dir)
        case_ids = [c.case_id for c in discovered]

        if not case_ids:
            st.warning(f"No valid test cases found in `{data_dir}`.")
            selected_case = None
        else:
            selected_case = st.selectbox("Select Assembly Test Case", case_ids, index=0)

        col_btn1, col_btn2 = st.columns(2)
        run_single_btn = col_btn1.button("▶ Run Case", type="primary", width="stretch", disabled=selected_case is None)
        run_batch_btn = col_btn2.button("⚡ Batch All", width="stretch", disabled=not case_ids)

        st.divider()
        st.markdown("**Legend**")
        st.markdown("🟢 `PRESENT` — Verified physical part")
        st.markdown("🔴 `ABSENT` — Missing part / empty hole")
        st.markdown("🟡 `UNCERTAIN` — Low registration/boundary conf")
        st.markdown("⚪ `NOT_VISIBLE` — Occluded in CAD view")

    if run_batch_btn and case_ids:
        with st.spinner(f"Running batch inspection across {len(case_ids)} test case(s)..."):
            batch_reps = run_batch(data_dir=data_dir, outputs_dir=outputs_dir)
            st.session_state["batch_reports"] = batch_reps
            for r in batch_reps:
                st.session_state["reports_cache"][r.case_id] = r
        st.success(f"Batch inspection completed for {len(batch_reps)} case(s).")

    if run_single_btn and selected_case is not None:
        with st.spinner(f"Inspecting '{selected_case}'..."):
            rep = run_single_case(selected_case, data_dir=data_dir, outputs_dir=outputs_dir)
            st.session_state["reports_cache"][selected_case] = rep

    # Auto-run selected case on initial load so dashboard is immediately populated
    if selected_case is not None and selected_case not in st.session_state["reports_cache"]:
        with st.spinner(f"Running initial inspection for '{selected_case}'..."):
            rep = run_single_case(selected_case, data_dir=data_dir, outputs_dir=outputs_dir)
            st.session_state["reports_cache"][selected_case] = rep

    tab_inspect, tab_cards, tab_batch, tab_ps2 = st.tabs(
        [
            "🔍 Inspection & Overlays",
            "🧪 Defect Evidence Cards",
            "📦 Batch Summary",
            "📐 Positional & Dimensional Verification (PS2)",
        ]
    )

    active_report: CaseInspectionReport | None = (
        st.session_state["reports_cache"].get(selected_case) if selected_case else None
    )

    with tab_inspect:
        if active_report is None:
            st.info("Place paired dataset files in `./data/` and click **Run Case**.")
        else:
            rep = active_report
            # Validation alerts
            if rep.validation.errors:
                st.error("Validation errors: " + " | ".join(rep.validation.errors))
            if rep.validation.warnings:
                with st.expander(f"Dataset Validation Notices ({len(rep.validation.warnings)})"):
                    for w in rep.validation.warnings:
                        st.write(f"• {w}")

            # KPI Row
            k1, k2, k3, k4, k5, k6, k7, k8 = st.columns(8)
            k1.markdown(_kpi_card("Expected Parts", str(rep.expected_parts), "Total in JSON"), unsafe_allow_html=True)
            k2.markdown(_kpi_card("Visible Parts", str(rep.visible_parts), "In CAD view"), unsafe_allow_html=True)
            k3.markdown(_kpi_card("Present", str(rep.present_count), "Verified", "#4ade80"), unsafe_allow_html=True)
            k4.markdown(_kpi_card("Absent", str(rep.absent_count), "Missing", "#f87171"), unsafe_allow_html=True)
            k5.markdown(_kpi_card("Not Visible", str(rep.not_visible_count), "Occluded", "#94a3b8"), unsafe_allow_html=True)
            k6.markdown(_kpi_card("Uncertain", str(rep.uncertain_count), "Safety gated", "#fbbf24"), unsafe_allow_html=True)
            reg_sub = f"{rep.registration.method} ({rep.registration.inlier_count}/{rep.registration.total_matches})"
            reg_val = f"{rep.registration.reprojection_error:.1f} px" if rep.registration.success else "FAILED"
            reg_col = "#38bdf8" if rep.registration.success else "#fbbf24"
            k7.markdown(_kpi_card("Reg Reproj Err", reg_val, reg_sub[:26], reg_col), unsafe_allow_html=True)
            comp_pct = f"{rep.verified_completeness_pct:.1f}%"
            comp_col = "#4ade80" if rep.absent_count == 0 else ("#fbbf24" if rep.verified_completeness_pct >= 70 else "#f87171")
            k8.markdown(_kpi_card("Completeness", comp_pct, "Present / (P+A)", comp_col), unsafe_allow_html=True)

            st.markdown("---")

            # Overlay mode selector + viewer
            overlay_mode = st.radio(
                "Visual Overlay Mode",
                ["Combined", "Present Only", "Absent Only", "Registration Diagnostics", "CAD vs Real"],
                horizontal=True,
            )

            real_bgr = (
                cv2.imread(str(rep.validation.files.real_path))
                if rep.validation.files.real_path
                else None
            )
            cad_bgr = (
                cv2.imread(str(rep.validation.files.cad_path))
                if rep.validation.files.cad_path
                else None
            )

            if overlay_mode == "Combined" and real_bgr is not None:
                vis = render_overlay(real_bgr, rep.components, mode="combined")
                st.image(_bgr_to_rgb(vis), caption="Combined Inspection Overlay (Green=Present, Red=Absent, Yellow=Uncertain)", width="stretch")
            elif overlay_mode == "Present Only" and real_bgr is not None:
                vis = render_overlay(real_bgr, rep.components, mode="present_only")
                st.image(_bgr_to_rgb(vis), caption="Present Components Only", width="stretch")
            elif overlay_mode == "Absent Only" and real_bgr is not None:
                vis = render_overlay(real_bgr, rep.components, mode="absent_only")
                st.image(_bgr_to_rgb(vis), caption="Absent & Uncertain Components Only", width="stretch")
            elif overlay_mode == "Registration Diagnostics":
                if rep.registration.diagnostic_image is not None:
                    st.image(
                        _bgr_to_rgb(rep.registration.diagnostic_image),
                        caption=f"Registration Diagnostics — {rep.registration.method} (Green=Inliers, Red=Outliers)",
                        width="stretch",
                    )
                else:
                    st.warning(rep.registration.failure_reason or "No registration diagnostic image available.")
            elif overlay_mode == "CAD vs Real" and cad_bgr is not None and real_bgr is not None:
                c_left, c_right = st.columns(2)
                c_left.image(_bgr_to_rgb(cad_bgr), caption="Digital CAD Reference", width="stretch")
                c_right.image(_bgr_to_rgb(real_bgr), caption="Real-World Assembly Photo", width="stretch")

            st.markdown("### Component Analysis Table")
            df = _report_to_dataframe(rep)

            f_col1, f_col2, f_col3 = st.columns([2, 2, 1])
            search_txt = f_col1.text_input("Search Component", placeholder="e.g. Bolts_M8, washer, cover...")
            status_filter = f_col2.multiselect(
                "Filter by Status",
                [s.value for s in ComponentStatus],
                default=[ComponentStatus.ABSENT.value, ComponentStatus.UNCERTAIN.value, ComponentStatus.PRESENT.value],
            )
            show_all = f_col3.checkbox("Include NOT_VISIBLE", value=False)
            if show_all and ComponentStatus.NOT_VISIBLE.value not in status_filter:
                status_filter = status_filter + [ComponentStatus.NOT_VISIBLE.value]

            filtered = df[df["Status"].isin(status_filter)] if status_filter else df
            if search_txt.strip():
                filtered = filtered[
                    filtered["Component Name"].str.contains(search_txt.strip(), case=False, na=False)
                ]

            st.dataframe(filtered, width="stretch", hide_index=True)

            # Export JSON & CSV
            ex1, ex2, _ = st.columns([1, 1, 3])
            json_bytes = json.dumps(rep.to_dict(), indent=2).encode("utf-8")
            csv_bytes = df.to_csv(index=False).encode("utf-8")
            ex1.download_button(
                "⬇ Export JSON Report",
                data=json_bytes,
                file_name=f"{rep.case_id.replace('/', '_')}_report.json",
                mime="application/json",
                width="stretch",
            )
            ex2.download_button(
                "⬇ Export CSV Report",
                data=csv_bytes,
                file_name=f"{rep.case_id.replace('/', '_')}_report.csv",
                mime="text/csv",
                width="stretch",
            )

    with tab_cards:
        if active_report is None:
            st.info("Run an inspection case first to inspect defect evidence cards.")
        else:
            defects = [
                c
                for c in active_report.components
                if c.status in (ComponentStatus.ABSENT, ComponentStatus.UNCERTAIN)
            ]
            show_present_cards = st.checkbox("Also display evidence cards for PRESENT parts", value=False)
            cards_to_show = (
                [c for c in active_report.components if c.status != ComponentStatus.NOT_VISIBLE]
                if show_present_cards
                else defects
            )

            if not cards_to_show:
                st.success("Zero ABSENT or UNCERTAIN components detected in this assembly!")
            else:
                for comp in cards_to_show:
                    card_img = render_defect_evidence_card(comp)
                    pill_cls = f"pill-{comp.status.value.lower()}"
                    st.markdown(
                        f'<h4>{comp.name} <span class="status-pill {pill_cls}">{comp.status.value}</span></h4>',
                        unsafe_allow_html=True,
                    )
                    st.caption(comp.reasoning)
                    if card_img is not None:
                        st.image(_bgr_to_rgb(card_img), width="stretch")
                    else:
                        st.info("No crop evidence available (registration failed or out-of-frame).")

    with tab_batch:
        batch_list: List[CaseInspectionReport] = st.session_state.get("batch_reports", [])
        if not batch_list and st.session_state["reports_cache"]:
            batch_list = list(st.session_state["reports_cache"].values())

        if not batch_list:
            st.info("Click **⚡ Batch All** in the sidebar to inspect all folders under `./data/`.")
        else:
            summary_rows = []
            for r in batch_list:
                summary_rows.append(
                    {
                        "Case ID": r.case_id,
                        "Schema": r.validation.files.schema_format,
                        "Expected": r.expected_parts,
                        "Visible": r.visible_parts,
                        "Present": r.present_count,
                        "Absent": r.absent_count,
                        "Not Visible": r.not_visible_count,
                        "Uncertain": r.uncertain_count,
                        "Completeness %": r.verified_completeness_pct,
                        "Registration": r.registration.method,
                        "Reproj Err (px)": round(r.registration.reprojection_error, 2),
                    }
                )
            batch_df = pd.DataFrame(summary_rows)
            st.dataframe(batch_df, width="stretch", hide_index=True)

            batch_json = json.dumps([r.to_dict() for r in batch_list], indent=2).encode("utf-8")
            st.download_button(
                "⬇ Export Full Batch JSON",
                data=batch_json,
                file_name="batch_inspection_summary.json",
                mime="application/json",
            )

    with tab_ps2:
        _render_ps2_tab()


if __name__ == "__main__":
    main()
