"""Stage 2: Component mask extraction, morphological cleanup, and visibility filtering."""

from __future__ import annotations

from typing import Dict, List, Tuple

import cv2
import numpy as np

from src.pipeline.models import ComponentMaskInfo, ValidationResult
from src.pipeline.validator import extract_mask_label_plane


def infer_component_category(name: str) -> str:
    """Categorize a component name for inspection heuristics and UI grouping."""
    low = name.lower()
    if any(k in low for k in ("bolt", "screw", "stud")):
        return "fastener_bolt"
    if "nut" in low:
        return "fastener_nut"
    if "washer" in low:
        return "fastener_washer"
    if any(k in low for k in ("cover", "plate", "panel", "bracket")):
        return "cover_plate"
    if any(k in low for k in ("box", "housing", "enclosure", "frame", "body")):
        return "housing_body"
    return "component"


def extract_component_masks(
    validation: ValidationResult,
    min_visible_area_px: int | None = None,
) -> Tuple[List[ComponentMaskInfo], np.ndarray]:
    """
    Extract cleaned binary masks, bounding boxes, contours, and centroids for every JSON component.

    Applies morphological opening (to remove 1-pixel anti-aliased boundary rendering artifacts)
    followed by morphological closing (to seal tiny rendering pinholes), and classifies components
    with zero or negligible visible area as `visible=False` (`NOT_VISIBLE`).

    Returns:
        (list of ComponentMaskInfo, combined foreground CAD binary mask uint8 0/255)
    """
    if not validation.is_valid or validation.files.mask_path is None:
        raise ValueError(f"Cannot extract masks for invalid test case '{validation.case_id}'.")

    mask_raw = cv2.imread(str(validation.files.mask_path), cv2.IMREAD_UNCHANGED)
    if mask_raw is None:
        raise IOError(f"Failed to read mask image: {validation.files.mask_path}")

    expected_vals = set(validation.part_map.values())
    label_plane, _ = extract_mask_label_plane(mask_raw, expected_vals)
    h, w = label_plane.shape[:2]

    # Adaptive morphological kernel: 5x5 for high-res (>=1200px) renders eliminates
    # anti-aliased boundary halo artifacts; 3x3 for lower-res renders preserves small fasteners.
    open_ksize = 5 if max(h, w) >= 1200 else 3
    close_ksize = 3
    open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_ksize, open_ksize))
    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_ksize, close_ksize))

    if min_visible_area_px is None:
        # Threshold scales gently with resolution (~125 px on 2902x2176, ~25 px on 640x480)
        min_visible_area_px = max(25, int(0.00002 * h * w))

    components: List[ComponentMaskInfo] = []
    combined_fg = np.zeros((h, w), dtype=np.uint8)

    for name, pixel_value in validation.part_map.items():
        category = infer_component_category(name)
        raw_binary = (label_plane == pixel_value).astype(np.uint8) * 255
        raw_area = int(np.count_nonzero(raw_binary))

        if raw_area == 0:
            components.append(
                ComponentMaskInfo(
                    name=name,
                    pixel_value=pixel_value,
                    raw_area_px=0,
                    cleaned_area_px=0,
                    visible=False,
                    category=category,
                )
            )
            continue

        # Remove single-pixel rendering halos via morphological opening, then seal small gaps
        opened = cv2.morphologyEx(raw_binary, cv2.MORPH_OPEN, open_kernel)
        cleaned = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, close_kernel)

        # Keep only meaningful connected components (drop isolated sub-threshold specks)
        num_labels, cc_labels, stats, _ = cv2.connectedComponentsWithStats(cleaned, connectivity=8)
        min_cc_area = max(12, min_visible_area_px // 3)
        filtered = np.zeros_like(cleaned)
        for lbl in range(1, num_labels):
            if int(stats[lbl, cv2.CC_STAT_AREA]) >= min_cc_area:
                filtered[cc_labels == lbl] = 255

        cleaned_area = int(np.count_nonzero(filtered))
        is_visible = cleaned_area >= min_visible_area_px

        if not is_visible:
            components.append(
                ComponentMaskInfo(
                    name=name,
                    pixel_value=pixel_value,
                    raw_area_px=raw_area,
                    cleaned_area_px=cleaned_area,
                    visible=False,
                    category=category,
                )
            )
            continue

        ys, xs = np.where(filtered > 0)
        x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
        cx, cy = float(xs.mean()), float(ys.mean())
        contours, _ = cv2.findContours(filtered, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours = sorted(contours, key=cv2.contourArea, reverse=True)

        combined_fg = cv2.bitwise_or(combined_fg, filtered)

        components.append(
            ComponentMaskInfo(
                name=name,
                pixel_value=pixel_value,
                raw_area_px=raw_area,
                cleaned_area_px=cleaned_area,
                visible=True,
                bbox=(x1, y1, x2, y2),
                centroid=(cx, cy),
                contours=list(contours),
                binary_mask=filtered,
                category=category,
            )
        )

    return components, combined_fg
