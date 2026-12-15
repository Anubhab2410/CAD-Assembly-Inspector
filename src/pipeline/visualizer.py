"""Stage 5: Visual overlay & defect evidence card generator."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np

from src.pipeline.models import (
    CaseInspectionReport,
    ComponentInspectionResult,
    ComponentStatus,
)

# BGR colors for OpenCV overlays
COLOR_PRESENT = (65, 215, 90)    # Green
COLOR_ABSENT = (55, 55, 240)     # Red
COLOR_UNCERTAIN = (40, 205, 245) # Yellow/Amber


def _draw_dashed_rect(
    img: np.ndarray,
    pt1: tuple[int, int],
    pt2: tuple[int, int],
    color: tuple[int, int, int],
    thickness: int = 2,
    dash_len: int = 14,
) -> None:
    x1, y1 = pt1
    x2, y2 = pt2
    edges = [((x1, y1), (x2, y1)), ((x2, y1), (x2, y2)), ((x2, y2), (x1, y2)), ((x1, y2), (x1, y1))]
    for (sx, sy), (ex, ey) in edges:
        dist = float(np.hypot(ex - sx, ey - sy))
        if dist < 1:
            continue
        steps = max(1, int(dist / dash_len))
        for i in range(0, steps, 2):
            t0 = i / steps
            t1 = min(1.0, (i + 1) / steps)
            p0 = (int(sx + t0 * (ex - sx)), int(sy + t0 * (ey - sy)))
            p1 = (int(sx + t1 * (ex - sx)), int(sy + t1 * (ey - sy)))
            cv2.line(img, p0, p1, color, thickness, cv2.LINE_AA)


def _draw_label_pill(
    img: np.ndarray,
    text: str,
    anchor: tuple[int, int],
    bg_color: tuple[int, int, int],
    font_scale: float = 0.62,
) -> None:
    x, y = anchor
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, 2)
    y_top = max(4, y - th - 10)
    x_left = max(4, min(x, img.shape[1] - tw - 14))
    cv2.rectangle(img, (x_left, y_top), (x_left + tw + 10, y_top + th + baseline + 6), bg_color, -1)
    # Dark text on yellow, white text on red/green dark-backed pill
    txt_color = (15, 18, 22) if bg_color == COLOR_UNCERTAIN else (255, 255, 255)
    cv2.putText(
        img,
        text,
        (x_left + 5, y_top + th + 3),
        font,
        font_scale,
        txt_color,
        2,
        cv2.LINE_AA,
    )


def render_overlay(
    real_bgr: np.ndarray,
    components: List[ComponentInspectionResult],
    mode: str = "combined",
) -> np.ndarray:
    """
    Render inspection overlay on top of the Real photograph.

    mode:
      - 'combined': PRESENT (green), ABSENT (red + labels), UNCERTAIN (yellow dashed + labels)
      - 'present_only': only PRESENT parts
      - 'absent_only': only ABSENT (and UNCERTAIN) parts
    """
    canvas = real_bgr.copy()
    h, w = canvas.shape[:2]
    scale_factor = max(1.0, max(h, w) / 1400.0)
    line_w = max(2, int(round(2.5 * scale_factor)))
    font_scale = 0.55 * scale_factor

    # Draw large housing/cover plates first so small fasteners sit cleanly on top
    ordered = sorted(
        components,
        key=lambda c: -c.cad_area_px,
    )

    for comp in ordered:
        if comp.status == ComponentStatus.NOT_VISIBLE or comp.real_bbox is None:
            continue
        if mode == "present_only" and comp.status != ComponentStatus.PRESENT:
            continue
        if mode == "absent_only" and comp.status not in (
            ComponentStatus.ABSENT,
            ComponentStatus.UNCERTAIN,
        ):
            continue

        x1, y1, x2, y2 = comp.real_bbox

        if comp.status == ComponentStatus.PRESENT:
            if comp.projected_contour is not None:
                cv2.drawContours(canvas, [comp.projected_contour], -1, COLOR_PRESENT, line_w, cv2.LINE_AA)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), COLOR_PRESENT, max(1, line_w - 1), cv2.LINE_AA)
            if mode == "present_only" or comp.category not in ("housing_body",):
                _draw_label_pill(
                    canvas,
                    f"{comp.name} ({comp.confidence:.0%})",
                    (x1, y1),
                    (30, 130, 50),
                    font_scale=font_scale * 0.85,
                )
        elif comp.status == ComponentStatus.ABSENT:
            # Translucent red highlight fill inside missing component box
            overlay = canvas.copy()
            cv2.rectangle(overlay, (x1, y1), (x2, y2), COLOR_ABSENT, -1)
            cv2.addWeighted(overlay, 0.22, canvas, 0.78, 0, canvas)
            if comp.projected_contour is not None:
                cv2.drawContours(canvas, [comp.projected_contour], -1, COLOR_ABSENT, line_w + 1, cv2.LINE_AA)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), COLOR_ABSENT, line_w + 1, cv2.LINE_AA)
            _draw_label_pill(
                canvas,
                f"ABSENT: {comp.name} ({comp.confidence:.0%})",
                (x1, y1),
                (30, 30, 195),
                font_scale=font_scale,
            )
        elif comp.status == ComponentStatus.UNCERTAIN:
            _draw_dashed_rect(
                canvas,
                (x1, y1),
                (x2, y2),
                COLOR_UNCERTAIN,
                thickness=line_w,
                dash_len=max(10, int(14 * scale_factor)),
            )
            _draw_label_pill(
                canvas,
                f"UNCERTAIN: {comp.name}",
                (x1, y1),
                COLOR_UNCERTAIN,
                font_scale=font_scale * 0.9,
            )

    return canvas


def render_defect_evidence_card(comp: ComponentInspectionResult) -> np.ndarray | None:
    """
    Create a 4-panel Defect Evidence Card:
    [CAD Crop | Binary Mask | Real Crop | Difference Heatmap]
    for ABSENT or UNCERTAIN components.
    """
    if comp.evidence is None:
        return None
    ev = comp.evidence
    if ev.cad_crop is None or ev.mask_crop is None or ev.real_crop is None or ev.diff_heatmap is None:
        return None

    panel_size = 240
    header_h = 46
    footer_h = 34

    def _fit(img: np.ndarray, is_mask: bool = False) -> np.ndarray:
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        interp = cv2.INTER_NEAREST if is_mask else cv2.INTER_AREA
        return cv2.resize(img, (panel_size, panel_size), interpolation=interp)

    p_cad = _fit(ev.cad_crop)
    p_msk = _fit(ev.mask_crop, is_mask=True)
    p_real = _fit(ev.real_crop)
    p_heat = _fit(ev.diff_heatmap)

    panels = [
        ("CAD Crop", p_cad),
        ("Binary Mask", p_msk),
        ("Real Crop", p_real),
        ("Difference Heatmap", p_heat),
    ]

    gap = 8
    total_w = 4 * panel_size + 5 * gap
    total_h = header_h + panel_size + footer_h + 2 * gap
    card = np.full((total_h, total_w, 3), (22, 26, 33), dtype=np.uint8)

    status_color = COLOR_ABSENT if comp.status == ComponentStatus.ABSENT else COLOR_UNCERTAIN
    cv2.rectangle(card, (0, 0), (total_w, header_h), (15, 18, 24), -1)
    cv2.putText(
        card,
        f"{comp.status.value}: {comp.name}  |  Conf: {comp.confidence:.0%}  |  "
        f"Grad: {ev.gradient_mag_real:.1f}  EdgeDens: {ev.edge_density_real:.3f}",
        (14, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        status_color,
        2,
        cv2.LINE_AA,
    )

    y0 = header_h + gap
    for i, (title, panel) in enumerate(panels):
        x0 = gap + i * (panel_size + gap)
        card[y0 : y0 + panel_size, x0 : x0 + panel_size] = panel
        cv2.rectangle(card, (x0, y0), (x0 + panel_size, y0 + panel_size), (70, 78, 92), 1)
        cv2.putText(
            card,
            title,
            (x0 + 8, y0 + panel_size + 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (210, 218, 228),
            1,
            cv2.LINE_AA,
        )

    return card


def save_inspection_outputs(
    report: CaseInspectionReport,
    real_bgr: np.ndarray,
    outputs_root: str | Path = "outputs",
) -> Dict[str, str]:
    """Generate and save all high-resolution inspection overlays and defect evidence cards."""
    safe_case_id = report.case_id.replace("/", "_").replace("\\", "_")
    out_dir = Path(outputs_root) / safe_case_id
    cards_dir = out_dir / "evidence_cards"
    out_dir.mkdir(parents=True, exist_ok=True)
    cards_dir.mkdir(parents=True, exist_ok=True)

    output_files: Dict[str, str] = {}

    combined_img = render_overlay(real_bgr, report.components, mode="combined")
    combined_path = out_dir / "overlay_combined.png"
    cv2.imwrite(str(combined_path), combined_img)
    output_files["overlay_combined"] = str(combined_path)

    present_img = render_overlay(real_bgr, report.components, mode="present_only")
    present_path = out_dir / "overlay_present_only.png"
    cv2.imwrite(str(present_path), present_img)
    output_files["overlay_present_only"] = str(present_path)

    absent_img = render_overlay(real_bgr, report.components, mode="absent_only")
    absent_path = out_dir / "overlay_absent_only.png"
    cv2.imwrite(str(absent_path), absent_img)
    output_files["overlay_absent_only"] = str(absent_path)

    if report.registration.diagnostic_image is not None:
        diag_path = out_dir / "registration_diagnostic.png"
        cv2.imwrite(str(diag_path), report.registration.diagnostic_image)
        output_files["registration_diagnostic"] = str(diag_path)

    card_paths: List[str] = []
    for comp in report.components:
        if comp.status in (ComponentStatus.ABSENT, ComponentStatus.UNCERTAIN):
            card = render_defect_evidence_card(comp)
            if card is not None:
                safe_name = "".join(c if c.isalnum() or c in "-_" else "_" for c in comp.name)
                c_path = cards_dir / f"{safe_name}_{comp.status.value}.png"
                cv2.imwrite(str(c_path), card)
                card_paths.append(str(c_path))

    if card_paths:
        output_files["evidence_cards"] = ";".join(card_paths)

    report.output_dir = out_dir
    report.output_files = output_files
    return output_files
