"""Stage 4: Component presence/absence verification with multi-metric visual evidence."""

from __future__ import annotations

from typing import List, Optional, Tuple

import cv2
import numpy as np

from src.pipeline.models import (
    ComponentInspectionResult,
    ComponentMaskInfo,
    ComponentStatus,
    InspectionEvidence,
    RegistrationResult,
)

try:
    from skimage.feature import local_binary_pattern as _sk_lbp
    from skimage.metrics import structural_similarity as _sk_ssim

    _HAS_SKIMAGE = True
except ImportError:
    _HAS_SKIMAGE = False


def _clahe_gray(bgr: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr.copy()
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    return clahe.apply(gray)


def _sobel_mag(gray: np.ndarray) -> np.ndarray:
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    return cv2.magnitude(gx, gy)


def _compute_lbp_hist(gray: np.ndarray, mask: Optional[np.ndarray] = None) -> np.ndarray:
    """Compute normalized 8-neighbor LBP histogram (using skimage when available, else NumPy)."""
    if _HAS_SKIMAGE:
        lbp = _sk_lbp(gray, P=8, R=1, method="uniform").astype(np.int32)
        bins = 10
        rng = (0, 10)
    else:
        g = gray.astype(np.int16)
        p = np.pad(g, 1, mode="edge")
        c = p[1:-1, 1:-1]
        codes = (
            ((p[:-2, :-2] >= c) << 7)
            | ((p[:-2, 1:-1] >= c) << 6)
            | ((p[:-2, 2:] >= c) << 5)
            | ((p[1:-1, 2:] >= c) << 4)
            | ((p[2:, 2:] >= c) << 3)
            | ((p[2:, 1:-1] >= c) << 2)
            | ((p[2:, :-2] >= c) << 1)
            | (p[1:-1, :-2] >= c)
        )
        # Quantize into 16 bins for stable histogram comparison
        lbp = (codes >> 4).astype(np.int32)
        bins = 16
        rng = (0, 16)

    vals = lbp[mask > 0] if (mask is not None and np.any(mask > 0)) else lbp.ravel()
    hist, _ = np.histogram(vals, bins=bins, range=rng)
    hist = hist.astype(np.float32)
    s = float(hist.sum())
    return hist / s if s > 0 else hist


def _lbp_similarity(gray_a: np.ndarray, gray_b: np.ndarray, mask: Optional[np.ndarray] = None) -> float:
    ha = _compute_lbp_hist(gray_a, mask)
    hb = _compute_lbp_hist(gray_b, mask)
    # Histogram intersection in [0, 1]
    return float(np.minimum(ha, hb).sum())


def _compute_ssim_and_map(a: np.ndarray, b: np.ndarray) -> Tuple[float, np.ndarray]:
    """Compute scalar SSIM and spatial discrepancy map (1 - SSIM_map) in [0, 1]."""
    a_f = a.astype(np.float32)
    b_f = b.astype(np.float32)
    if min(a_f.shape[:2]) < 7:
        diff = np.abs(a_f - b_f) / 255.0
        return float(max(0.0, 1.0 - diff.mean())), diff

    if _HAS_SKIMAGE:
        win = min(7, min(a_f.shape[:2]))
        if win % 2 == 0:
            win -= 1
        win = max(3, win)
        score, ssim_map = _sk_ssim(a_f, b_f, data_range=255.0, win_size=win, full=True)
        disc = np.clip(1.0 - ssim_map, 0.0, 1.0).astype(np.float32)
        return float(np.clip(score, 0.0, 1.0)), disc

    # Pure OpenCV SSIM fallback
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    mu1 = cv2.GaussianBlur(a_f, (7, 7), 1.5)
    mu2 = cv2.GaussianBlur(b_f, (7, 7), 1.5)
    mu1_sq, mu2_sq, mu1_mu2 = mu1 * mu1, mu2 * mu2, mu1 * mu2
    sig1_sq = cv2.GaussianBlur(a_f * a_f, (7, 7), 1.5) - mu1_sq
    sig2_sq = cv2.GaussianBlur(b_f * b_f, (7, 7), 1.5) - mu2_sq
    sig12 = cv2.GaussianBlur(a_f * b_f, (7, 7), 1.5) - mu1_mu2
    num = (2.0 * mu1_mu2 + c1) * (2.0 * sig12 + c2)
    den = (mu1_sq + mu2_sq + c1) * (sig1_sq + sig2_sq + c2)
    ssim_map = num / (den + 1e-6)
    disc = np.clip(1.0 - ssim_map, 0.0, 1.0).astype(np.float32)
    return float(np.clip(ssim_map.mean(), 0.0, 1.0)), disc


def _ncc(a: np.ndarray, b: np.ndarray, mask: Optional[np.ndarray] = None) -> float:
    if mask is not None and np.any(mask > 0):
        va = a[mask > 0].astype(np.float32)
        vb = b[mask > 0].astype(np.float32)
    else:
        va = a.ravel().astype(np.float32)
        vb = b.ravel().astype(np.float32)
    if len(va) < 4:
        return 0.0
    va = va - va.mean()
    vb = vb - vb.mean()
    denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
    if denom < 1e-6:
        return 0.0
    return float(np.clip((np.dot(va, vb) / denom + 1.0) / 2.0, 0.0, 1.0))


def _estimate_surface_baseline(
    real_gray: np.ndarray,
    real_gmag: np.ndarray,
    components: List[ComponentMaskInfo],
    H: np.ndarray,
) -> Tuple[float, float]:
    """
    Estimate baseline smoothness (gradient magnitude & std) of the assembly's flat plate/housing
    surface (excluding fastener regions) for adaptive metallic-surface contrast calibration.
    """
    h_r, w_r = real_gray.shape[:2]
    body_mask = np.zeros((h_r, w_r), dtype=np.uint8)
    fastener_mask = np.zeros((h_r, w_r), dtype=np.uint8)

    for comp in components:
        if not comp.visible or comp.binary_mask is None:
            continue
        warped = cv2.warpPerspective(
            comp.binary_mask, H, (w_r, h_r), flags=cv2.INTER_NEAREST
        )
        if comp.category in ("cover_plate", "housing_body"):
            body_mask = cv2.bitwise_or(body_mask, warped)
        else:
            fastener_mask = cv2.bitwise_or(fastener_mask, warped)

    fastener_dil = cv2.dilate(fastener_mask, np.ones((25, 25), np.uint8))
    # Erode outer edges of body_mask so assembly silhouette edges don't skew surface smoothness
    body_eroded = cv2.erode(body_mask, np.ones((31, 31), np.uint8))
    clean_surface = (body_eroded > 0) & (fastener_dil == 0)

    if np.count_nonzero(clean_surface) < 200:
        return float(np.median(real_gmag)) + 1e-3, float(np.std(real_gray)) * 0.35 + 1e-3

    base_gmag = float(np.median(real_gmag[clean_surface]))
    base_std = float(np.std(real_gray[clean_surface]))
    return max(base_gmag, 3.0), max(base_std, 4.0)


def _refine_fastener_roi(
    warped_cad_gmag: np.ndarray,
    real_gmag: np.ndarray,
    bbox: Tuple[int, int, int, int],
    search_px: int = 12,
) -> Tuple[int, int]:
    """Perform bounded local edge-correlation patch refinement for small components."""
    x1, y1, x2, y2 = bbox
    h, w = real_gmag.shape[:2]
    sx1, sy1 = max(0, x1 - search_px), max(0, y1 - search_px)
    sx2, sy2 = min(w, x2 + search_px), min(h, y2 + search_px)

    tmpl = warped_cad_gmag[y1:y2, x1:x2]
    region = real_gmag[sy1:sy2, sx1:sx2]
    if (
        tmpl.shape[0] < 12
        or tmpl.shape[1] < 12
        or region.shape[0] <= tmpl.shape[0]
        or region.shape[1] <= tmpl.shape[1]
        or tmpl.std() < 1e-3
    ):
        return 0, 0

    res = cv2.matchTemplate(region, tmpl, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, max_loc = cv2.minMaxLoc(res)
    if max_val < 0.28:
        return 0, 0
    dx = (sx1 + max_loc[0]) - x1
    dy = (sy1 + max_loc[1]) - y1
    return int(dx), int(dy)


def _build_evidence_crop(
    cad_bgr: np.ndarray,
    real_bgr: np.ndarray,
    warped_cad_bgr: np.ndarray,
    warped_mask: np.ndarray,
    warped_cad_gmag: np.ndarray,
    real_gmag: np.ndarray,
    bbox: Tuple[int, int, int, int],
    ref_aligned_bgr: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate aligned 4-panel crops (CAD, Binary Mask, Real, Difference Heatmap)."""
    h, w = real_bgr.shape[:2]
    x1, y1, x2, y2 = bbox
    pad = max(16, int(0.25 * max(x2 - x1, y2 - y1)))
    cx1, cy1 = max(0, x1 - pad), max(0, y1 - pad)
    cx2, cy2 = min(w, x2 + pad), min(h, y2 + pad)

    cad_crop = warped_cad_bgr[cy1:cy2, cx1:cx2].copy()
    mask_crop = warped_mask[cy1:cy2, cx1:cx2].copy()
    real_crop = real_bgr[cy1:cy2, cx1:cx2].copy()

    if ref_aligned_bgr is not None:
        ref_crop = ref_aligned_bgr[cy1:cy2, cx1:cx2]
        g_ref = cv2.cvtColor(ref_crop, cv2.COLOR_BGR2GRAY)
        g_real = cv2.cvtColor(real_crop, cv2.COLOR_BGR2GRAY)
        _, disc = _compute_ssim_and_map(g_ref, g_real)
        raw_diff = cv2.absdiff(g_ref, g_real).astype(np.float32) / 255.0
        heat_norm = np.clip(0.55 * disc + 0.45 * raw_diff, 0.0, 1.0)
    else:
        g_cad = warped_cad_gmag[cy1:cy2, cx1:cx2]
        g_real = real_gmag[cy1:cy2, cx1:cx2]
        c_n = np.clip(g_cad / (float(np.percentile(g_cad, 98)) + 1e-6), 0.0, 1.0)
        r_n = np.clip(g_real / (float(np.percentile(g_real, 98)) + 1e-6), 0.0, 1.0)
        # Highlight where expected CAD structure is missing or discrepant in Real
        struct_diff = np.abs(c_n - r_n)
        _, disc = _compute_ssim_and_map(
            (c_n * 255).astype(np.uint8), (r_n * 255).astype(np.uint8)
        )
        m_weight = cv2.GaussianBlur((mask_crop > 0).astype(np.float32), (11, 11), 0)
        heat_norm = np.clip((0.6 * struct_diff + 0.4 * disc) * (0.35 + 0.65 * m_weight), 0.0, 1.0)

    heat_u8 = (heat_norm * 255.0).astype(np.uint8)
    diff_heatmap = cv2.applyColorMap(heat_u8, cv2.COLORMAP_INFERNO)
    return cad_crop, mask_crop, real_crop, diff_heatmap


def inspect_components(
    components: List[ComponentMaskInfo],
    cad_bgr: np.ndarray,
    real_bgr: np.ndarray,
    registration: RegistrationResult,
    ref_real_bgr: Optional[np.ndarray] = None,
) -> List[ComponentInspectionResult]:
    """
    Project visible CAD components into the aligned Real image frame, compute multi-metric
    visual evidence, and classify each component as PRESENT, ABSENT, NOT_VISIBLE, or UNCERTAIN.
    """
    results: List[ComponentInspectionResult] = []
    h_r, w_r = real_bgr.shape[:2]

    # Precompute Real feature maps
    real_clahe = _clahe_gray(real_bgr)
    real_gray = cv2.cvtColor(real_bgr, cv2.COLOR_BGR2GRAY)
    real_gmag = _sobel_mag(real_clahe)
    real_edges = cv2.Canny(real_clahe, 40, 120)
    dil_k = max(7, int(round(max(h_r, w_r) / 160)) | 1)
    real_edges_dil = cv2.dilate(real_edges, np.ones((dil_k, dil_k), np.uint8))

    # Strict Safety Rule: if registration failed or was unsafe, mark all visible parts UNCERTAIN
    if not registration.success or registration.homography is None:
        reason = registration.failure_reason or "Registration failed safety threshold."
        for comp in components:
            if not comp.visible:
                results.append(
                    ComponentInspectionResult(
                        name=comp.name,
                        pixel_value=comp.pixel_value,
                        category=comp.category,
                        status=ComponentStatus.NOT_VISIBLE,
                        confidence=0.99,
                        reasoning="Zero or negligible visible pixels in CAD view (occluded/back-facing).",
                        cad_bbox=comp.bbox,
                        real_bbox=None,
                        cad_area_px=comp.cleaned_area_px,
                    )
                )
            else:
                results.append(
                    ComponentInspectionResult(
                        name=comp.name,
                        pixel_value=comp.pixel_value,
                        category=comp.category,
                        status=ComponentStatus.UNCERTAIN,
                        confidence=float(np.clip(registration.confidence, 0.0, 0.49)),
                        reasoning=f"Marked UNCERTAIN per safety rule: {reason}",
                        cad_bbox=comp.bbox,
                        real_bbox=comp.bbox,
                        cad_area_px=comp.cleaned_area_px,
                    )
                )
        return results

    H = registration.homography
    warped_cad_bgr = cv2.warpPerspective(cad_bgr, H, (w_r, h_r))
    warped_cad_gray = _clahe_gray(warped_cad_bgr)
    warped_cad_gmag = _sobel_mag(warped_cad_gray)
    warped_cad_edges = cv2.Canny(warped_cad_gray, 35, 110)

    ref_aligned_bgr: Optional[np.ndarray] = None
    ref_clahe: Optional[np.ndarray] = None
    if ref_real_bgr is not None:
        if ref_real_bgr.shape[:2] == real_bgr.shape[:2]:
            ref_aligned_bgr = ref_real_bgr
        else:
            ref_aligned_bgr = cv2.resize(ref_real_bgr, (w_r, h_r))
        ref_clahe = _clahe_gray(ref_aligned_bgr)

    base_gmag, base_std = _estimate_surface_baseline(real_gray, real_gmag, components, H)

    for comp in components:
        if not comp.visible or comp.binary_mask is None:
            results.append(
                ComponentInspectionResult(
                    name=comp.name,
                    pixel_value=comp.pixel_value,
                    category=comp.category,
                    status=ComponentStatus.NOT_VISIBLE,
                    confidence=0.99,
                    reasoning="Zero or negligible visible pixels in CAD view (occluded/back-facing).",
                    cad_bbox=comp.bbox,
                    real_bbox=None,
                    cad_area_px=comp.cleaned_area_px,
                )
            )
            continue

        warped_mask_full = cv2.warpPerspective(
            comp.binary_mask, H, (w_r, h_r), flags=cv2.INTER_NEAREST
        )
        # Measure boundary coverage directly on sampled CAD foreground pixels
        pts_contours: List[np.ndarray] = []
        in_bounds_area = int(np.count_nonzero(warped_mask_full))
        if comp.contours:
            for cnt in comp.contours:
                pts = cnt.astype(np.float32)
                proj = cv2.perspectiveTransform(pts, H)
                pts_contours.append(proj.astype(np.int32))

        ys_c, xs_c = np.where(comp.binary_mask > 0)
        if len(xs_c) > 0:
            step = max(1, len(xs_c) // 1500)
            pts_sample = np.column_stack([xs_c[::step], ys_c[::step]]).astype(np.float32).reshape(-1, 1, 2)
            proj_sample = cv2.perspectiveTransform(pts_sample, H).reshape(-1, 2)
            inside = (
                (proj_sample[:, 0] >= 0)
                & (proj_sample[:, 0] < w_r)
                & (proj_sample[:, 1] >= 0)
                & (proj_sample[:, 1] < h_r)
            )
            boundary_coverage = float(inside.mean())
        else:
            boundary_coverage = 0.0

        ys, xs = np.where(warped_mask_full > 0)
        if len(xs) < 16:
            results.append(
                ComponentInspectionResult(
                    name=comp.name,
                    pixel_value=comp.pixel_value,
                    category=comp.category,
                    status=ComponentStatus.UNCERTAIN,
                    confidence=0.25,
                    reasoning="Projected ROI lies outside Real image frame.",
                    cad_bbox=comp.bbox,
                    real_bbox=None,
                    cad_area_px=comp.cleaned_area_px,
                )
            )
            continue

        x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
        dx, dy = 0, 0
        is_small_part = comp.category in (
            "fastener_bolt",
            "fastener_nut",
            "fastener_washer",
            "component",
        ) and ((x2 - x1) * (y2 - y1) < 0.08 * h_r * w_r)

        if is_small_part:
            dx, dy = _refine_fastener_roi(warped_cad_gmag, real_gmag, (x1, y1, x2, y2), search_px=10)
            if dx != 0 or dy != 0:
                M_shift = np.float32([[1, 0, dx], [0, 1, dy]])
                warped_mask_full = cv2.warpAffine(
                    warped_mask_full, M_shift, (w_r, h_r), flags=cv2.INTER_NEAREST
                )
                x1 = int(np.clip(x1 + dx, 0, w_r - 1))
                y1 = int(np.clip(y1 + dy, 0, h_r - 1))
                x2 = int(np.clip(x2 + dx, x1 + 1, w_r))
                y2 = int(np.clip(y2 + dy, y1 + 1, h_r))
                pts_contours = [c + np.array([[[dx, dy]]], dtype=np.int32) for c in pts_contours]

        roi_mask = warped_mask_full[y1:y2, x1:x2]
        roi_real_gray = real_gray[y1:y2, x1:x2]
        roi_real_clahe = real_clahe[y1:y2, x1:x2]
        roi_cad_clahe = warped_cad_gray[y1:y2, x1:x2]
        roi_real_gmag = real_gmag[y1:y2, x1:x2]
        roi_cad_gmag = warped_cad_gmag[y1:y2, x1:x2]
        roi_real_edges = real_edges[y1:y2, x1:x2]
        roi_cad_edges = warped_cad_edges[y1:y2, x1:x2]

        mask_bool = roi_mask > 0
        if not np.any(mask_bool):
            continue

        # 1. Edge density & Sobel gradient magnitude
        edge_density_real = float(np.count_nonzero(roi_real_edges & mask_bool)) / float(
            np.count_nonzero(mask_bool)
        )
        edge_density_cad = float(np.count_nonzero(roi_cad_edges & mask_bool)) / float(
            np.count_nonzero(mask_bool)
        )
        gmag_real_mean = float(roi_real_gmag[mask_bool].mean())
        gmag_cad_mean = float(roi_cad_gmag[mask_bool].mean())

        # 2. Boundary & internal edge match against CAD component edges
        cad_mask_edge = cv2.Canny(roi_mask, 50, 150)
        cad_struct_edge = cv2.bitwise_or(roi_cad_edges, cad_mask_edge)
        comp_dil_k = (
            dil_k
            if comp.category in ("cover_plate", "housing_body")
            else max(5, int(round(min(x2 - x1, y2 - y1) * 0.06)) | 1)
        )
        cad_struct_dil = cv2.dilate(cad_struct_edge, np.ones((comp_dil_k, comp_dil_k), np.uint8)) > 0
        real_ed_raw = roi_real_edges > 0
        real_ed_dil = (
            real_edges_dil[y1:y2, x1:x2] > 0
            if comp.category in ("cover_plate", "housing_body")
            else cv2.dilate(roi_real_edges, np.ones((comp_dil_k, comp_dil_k), np.uint8)) > 0
        )

        if np.any(cad_struct_edge > 0):
            # Recall of CAD contour/structure edges within tolerance band of Real edges
            cad_edge_recall = float(np.count_nonzero((cad_struct_edge > 0) & real_ed_dil)) / float(
                np.count_nonzero(cad_struct_edge > 0)
            )
            # Restrict edge IoU evaluation to the dilated CAD edge band for large plates
            if comp.category in ("cover_plate", "housing_body"):
                band_real = real_ed_raw & cad_struct_dil
                inter_e = float(np.count_nonzero(cad_struct_dil & band_real))
                union_e = float(np.count_nonzero(cad_struct_dil))
                edge_iou = max(cad_edge_recall, inter_e / union_e if union_e > 0 else 0.0)
            else:
                inter_e = float(np.count_nonzero(cad_struct_dil & real_ed_raw))
                union_e = float(np.count_nonzero(cad_struct_dil | real_ed_raw))
                edge_iou = max(cad_edge_recall * 0.75, inter_e / union_e if union_e > 0 else 0.0)
        else:
            edge_iou = 0.0

        # 3. LBP similarity, structural SSIM, and normalized cross-correlation
        if ref_clahe is not None:
            roi_ref = ref_clahe[y1:y2, x1:x2]
            lbp_sim = _lbp_similarity(roi_ref, roi_real_clahe, roi_mask)
            ssim_val, _ = _compute_ssim_and_map(roi_ref, roi_real_clahe)
            ncc_val = _ncc(roi_ref, roi_real_clahe, roi_mask)
        else:
            # Compare gradient/edge maps across CAD-Real domain gap
            cad_gn = np.clip(roi_cad_gmag / (float(np.percentile(roi_cad_gmag, 98)) + 1e-6) * 255, 0, 255).astype(np.uint8)
            real_gn = np.clip(roi_real_gmag / (float(np.percentile(roi_real_gmag, 98)) + 1e-6) * 255, 0, 255).astype(np.uint8)
            lbp_sim = _lbp_similarity(roi_cad_clahe, roi_real_clahe, roi_mask)
            ssim_val, _ = _compute_ssim_and_map(cad_gn, real_gn)
            ncc_val = _ncc(cad_gn, real_gn, roi_mask)

        # 4. Contrast against local surrounding surface annulus
        pad_ann = max(18, int(0.35 * max(x2 - x1, y2 - y1)))
        ax1, ay1 = max(0, x1 - pad_ann), max(0, y1 - pad_ann)
        ax2, ay2 = min(w_r, x2 + pad_ann), min(h_r, y2 + pad_ann)
        outer_mask = warped_mask_full[ay1:ay2, ax1:ax2]
        outer_dil = cv2.dilate(outer_mask, np.ones((pad_ann, pad_ann), np.uint8))
        annulus = (outer_dil > 0) & (outer_mask == 0)
        inner_pixels = roi_real_gray[mask_bool].astype(np.float32)
        inner_std = float(inner_pixels.std())
        inner_iqr = float(np.percentile(inner_pixels, 95) - np.percentile(inner_pixels, 5))

        if np.any(annulus):
            ann_pixels = real_gray[ay1:ay2, ax1:ax2][annulus].astype(np.float32)
            ann_gmag = float(real_gmag[ay1:ay2, ax1:ax2][annulus].mean())
            contrast_surr = float(abs(inner_pixels.mean() - ann_pixels.mean()) + inner_std) / max(
                10.0, float(ann_pixels.std()) + 10.0
            )
        else:
            ann_gmag = base_gmag
            contrast_surr = inner_std / max(1.0, base_std)

        # Build 4-panel evidence crops (especially used for ABSENT / UNCERTAIN defect cards)
        cad_crop, mask_crop, real_crop, diff_heatmap = _build_evidence_crop(
            cad_bgr,
            real_bgr,
            warped_cad_bgr,
            warped_mask_full,
            warped_cad_gmag,
            real_gmag,
            (x1, y1, x2, y2),
            ref_aligned_bgr=ref_aligned_bgr,
        )

        evidence = InspectionEvidence(
            edge_density_real=edge_density_real,
            edge_density_cad=edge_density_cad,
            gradient_mag_real=gmag_real_mean,
            gradient_mag_cad=gmag_cad_mean,
            lbp_similarity=lbp_sim,
            ssim_score=ssim_val,
            ncc_score=ncc_val,
            edge_iou_score=edge_iou,
            contrast_against_surrounding=contrast_surr,
            local_shift_px=(float(dx), float(dy)),
            boundary_coverage=boundary_coverage,
            diff_heatmap=diff_heatmap,
            cad_crop=cad_crop,
            mask_crop=mask_crop,
            real_crop=real_crop,
        )

        # 5. Calibrated Verdict & Confidence
        if boundary_coverage < 0.70:
            status = ComponentStatus.UNCERTAIN
            conf = float(np.clip(0.35 + 0.3 * boundary_coverage, 0.2, 0.55))
            reasoning = (
                f"Projected ROI partially clipped at image boundary (coverage={boundary_coverage:.0%}); "
                "classified UNCERTAIN."
            )
        elif comp.category in ("cover_plate", "housing_body"):
            # Large structural plates/housings: verified primarily by silhouette/edge contour alignment
            struct_score = float(np.clip(0.60 * edge_iou + 0.40 * ncc_val, 0.0, 1.0))
            if struct_score >= 0.42:
                status = ComponentStatus.PRESENT
                conf = float(np.clip(0.55 + 0.42 * struct_score, 0.55, 0.98))
                reasoning = (
                    f"Structural plate/body boundary verified (edge_match={edge_iou:.2f}, "
                    f"struct_ncc={ncc_val:.2f})."
                )
            elif struct_score >= 0.25:
                status = ComponentStatus.UNCERTAIN
                conf = float(np.clip(0.45 + 0.2 * struct_score, 0.35, 0.60))
                reasoning = (
                    f"Ambiguous structural boundary match (edge_match={edge_iou:.2f}, "
                    f"struct_ncc={ncc_val:.2f})."
                )
            else:
                status = ComponentStatus.ABSENT
                conf = float(np.clip(0.85 - struct_score, 0.60, 0.95))
                reasoning = (
                    f"Expected structural contours missing in Real ROI (edge_match={edge_iou:.2f})."
                )
        elif ref_clahe is not None:
            # Clean Real Reference available: direct SSIM + NCC + LBP + edge verification
            ref_match = float(
                np.clip(0.35 * ssim_val + 0.25 * ncc_val + 0.20 * lbp_sim + 0.20 * edge_iou, 0.0, 1.0)
            )
            if ref_match >= 0.58:
                status = ComponentStatus.PRESENT
                conf = float(np.clip(0.5 + 0.5 * ref_match, 0.55, 0.99))
                reasoning = (
                    f"Strong match to clean real reference (SSIM={ssim_val:.2f}, "
                    f"LBP={lbp_sim:.2f}, edge_match={edge_iou:.2f})."
                )
            elif ref_match >= 0.42:
                status = ComponentStatus.UNCERTAIN
                conf = float(np.clip(0.40 + 0.3 * ref_match, 0.35, 0.60))
                reasoning = (
                    f"Moderate match to reference (SSIM={ssim_val:.2f}, NCC={ncc_val:.2f}); "
                    "marked UNCERTAIN."
                )
            else:
                status = ComponentStatus.ABSENT
                conf = float(np.clip(0.95 - ref_match, 0.60, 0.97))
                reasoning = (
                    f"Significant deviation from real reference (SSIM={ssim_val:.2f}, "
                    f"edge_match={edge_iou:.2f}); part missing."
                )
        else:
            # Single-photo CAD-vs-Real fastener verification:
            # Physical 3D metal fasteners exhibit strong internal gradients, wide intensity dynamic range
            # (specular highlights + shadow), and dense internal edges compared to smooth metal or empty holes.
            gmag_floor = max(base_gmag * 1.6, 16.0)
            gmag_score = float(np.clip((gmag_real_mean - gmag_floor) / 34.0, 0.0, 1.0))
            iqr_norm = float(np.clip((inner_iqr - 20.0) / 72.0, 0.0, 1.0))
            std_floor = max(base_std * 1.4, 10.0)
            std_score = float(np.clip((inner_std - std_floor) / 20.0, 0.0, 1.0))
            edge_dens_score = float(np.clip((edge_density_real - 0.035) / 0.10, 0.0, 1.0))
            edge_match_score = float(np.clip((edge_iou - 0.16) / 0.30, 0.0, 1.0))

            fastener_score = float(
                np.clip(
                    0.30 * gmag_score
                    + 0.25 * iqr_norm
                    + 0.15 * std_score
                    + 0.15 * edge_dens_score
                    + 0.15 * edge_match_score,
                    0.0,
                    1.0,
                )
            )

            if fastener_score >= 0.52:
                status = ComponentStatus.PRESENT
                conf = float(np.clip(0.55 + 0.44 * fastener_score, 0.60, 0.99))
                reasoning = (
                    f"3D metallic fastener signature detected (gmag={gmag_real_mean:.1f} vs "
                    f"plate {base_gmag:.1f}, IQR={inner_iqr:.0f}, edge_dens={edge_density_real:.3f})."
                )
            elif fastener_score >= 0.35:
                status = ComponentStatus.UNCERTAIN
                conf = float(np.clip(0.45 + 0.25 * (1.0 - abs(fastener_score - 0.43)), 0.40, 0.62))
                reasoning = (
                    f"Borderline fastener texture/gradient evidence (score={fastener_score:.2f}, "
                    f"gmag={gmag_real_mean:.1f}, IQR={inner_iqr:.0f})."
                )
            else:
                status = ComponentStatus.ABSENT
                conf = float(np.clip(0.95 - 0.85 * fastener_score, 0.68, 0.97))
                reasoning = (
                    f"Smooth surface / empty mounting hole detected (gmag={gmag_real_mean:.1f}, "
                    f"std={inner_std:.1f}, IQR={inner_iqr:.0f}); expected fastener absent."
                )

        main_contour = max(pts_contours, key=lambda c: abs(cv2.contourArea(c))) if pts_contours else None
        results.append(
            ComponentInspectionResult(
                name=comp.name,
                pixel_value=comp.pixel_value,
                category=comp.category,
                status=status,
                confidence=conf,
                reasoning=reasoning,
                cad_bbox=comp.bbox,
                real_bbox=(x1, y1, x2, y2),
                cad_area_px=comp.cleaned_area_px,
                projected_contour=main_contour,
                evidence=evidence,
            )
        )

    return results
