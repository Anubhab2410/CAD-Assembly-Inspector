"""Stage 3: Multi-strategy CAD-to-Real image registration with safety fallback."""

from __future__ import annotations

from typing import List, Optional, Tuple

import cv2
import numpy as np

from src.pipeline.models import RegistrationResult


def _clahe_gray(bgr: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr.copy()
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    return clahe.apply(gray)


def _cad_structure_map(cad_bgr: np.ndarray, fg_mask: np.ndarray) -> np.ndarray:
    """Build a normalized structural edge map combining CAD shading gradients and mask boundaries."""
    gray = cv2.cvtColor(cad_bgr, cv2.COLOR_BGR2GRAY) if cad_bgr.ndim == 3 else cad_bgr
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    mag = mag / (float(mag.max()) + 1e-6)

    mask_edges = cv2.Canny(fg_mask, 50, 150).astype(np.float32) / 255.0
    combined = np.clip(mag + 0.5 * mask_edges, 0.0, 1.0)
    return cv2.GaussianBlur(combined, (7, 7), 1.5).astype(np.float32)


def _real_structure_map(real_bgr: np.ndarray) -> np.ndarray:
    """Build a lighting-normalized gradient magnitude map for real metallic photographs."""
    gray = _clahe_gray(real_bgr)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    denom = float(np.percentile(mag, 99.5)) + 1e-6
    norm_mag = np.clip(mag / denom, 0.0, 1.0)
    return cv2.GaussianBlur(norm_mag, (7, 7), 1.5).astype(np.float32)


def _is_homography_plausible(
    H: Optional[np.ndarray],
    cad_shape: Tuple[int, int],
    real_shape: Tuple[int, int],
) -> Tuple[bool, str]:
    """Verify homography is non-degenerate, preserves orientation, and projects inside frame."""
    if H is None or H.shape != (3, 3) or not np.all(np.isfinite(H)):
        return False, "Homography matrix is null or non-finite."

    det = float(np.linalg.det(H[:2, :2]))
    if det <= 0.08 or det >= 8.0:
        return False, f"Implausible homography determinant/scale ({det:.3f})."

    sx = float(np.linalg.norm(H[:, 0]))
    sy = float(np.linalg.norm(H[:, 1]))
    if min(sx, sy) < 0.35 or max(sx, sy) > 2.8:
        return False, f"Implausible scale factors (sx={sx:.2f}, sy={sy:.2f})."

    h_c, w_c = cad_shape
    h_r, w_r = real_shape
    corners = np.float32([[0, 0], [w_c, 0], [w_c, h_c], [0, h_c]]).reshape(-1, 1, 2)
    proj = cv2.perspectiveTransform(corners, H).reshape(-1, 2)

    # Check convexity of projected quad
    if not cv2.isContourConvex(proj.astype(np.float32)):
        return False, "Projected CAD quad is non-convex (perspective fold)."

    # Check reasonable overlap with real image bounds
    cx_min, cy_min = proj[:, 0].min(), proj[:, 1].min()
    cx_max, cy_max = proj[:, 0].max(), proj[:, 1].max()
    inter_w = max(0.0, min(float(w_r), cx_max) - max(0.0, cx_min))
    inter_h = max(0.0, min(float(h_r), cy_max) - max(0.0, cy_min))
    area_proj = max(1.0, (cx_max - cx_min) * (cy_max - cy_min))
    if (inter_w * inter_h) / area_proj < 0.40:
        return False, "Projected CAD assembly falls mostly outside Real image frame."

    return True, ""


def _compute_alignment_metrics(
    H_work: np.ndarray,
    cad_struct: np.ndarray,
    real_struct: np.ndarray,
    fg_mask_work: np.ndarray,
) -> Tuple[float, float]:
    """Compute structural edge alignment (NCC over warped mask) and foreground edge coverage."""
    h_r, w_r = real_struct.shape[:2]
    warped_cad = cv2.warpPerspective(cad_struct, H_work, (w_r, h_r))
    warped_mask = cv2.warpPerspective(
        fg_mask_work, H_work, (w_r, h_r), flags=cv2.INTER_NEAREST
    )
    dil = cv2.dilate(warped_mask, np.ones((15, 15), np.uint8)) > 0
    if not np.any(dil):
        return 0.0, 0.0

    a = warped_cad[dil]
    b = real_struct[dil]
    a_c = a - a.mean()
    b_c = b - b.mean()
    denom = float(np.linalg.norm(a_c) * np.linalg.norm(b_c))
    edge_corr = float(np.dot(a_c, b_c) / denom) if denom > 1e-6 else 0.0

    # Binary edge overlap (IoU-like recall of CAD strong edges onto Real edges)
    cad_bin = warped_cad > np.percentile(warped_cad[dil], 75)
    real_bin = real_struct > np.percentile(real_struct[dil], 75)
    inter = float(np.count_nonzero(cad_bin & real_bin & dil))
    union = float(np.count_nonzero((cad_bin | real_bin) & dil))
    edge_iou = inter / union if union > 0 else 0.0
    return max(0.0, edge_corr), edge_iou


def _draw_match_diagnostic(
    cad_bgr: np.ndarray,
    real_bgr: np.ndarray,
    pts_cad: np.ndarray,
    pts_real: np.ndarray,
    inlier_mask: np.ndarray,
    method_label: str,
    reproj_err: float,
    confidence: float,
) -> np.ndarray:
    """Create side-by-side CAD vs Real diagnostic image with green inliers & red outliers."""
    h1, w1 = cad_bgr.shape[:2]
    h2, w2 = real_bgr.shape[:2]
    target_h = 720
    s1 = target_h / float(h1)
    s2 = target_h / float(h2)
    c_vis = cv2.resize(cad_bgr, (int(w1 * s1), target_h))
    r_vis = cv2.resize(real_bgr, (int(w2 * s2), target_h))

    canvas = np.hstack([c_vis, r_vis])
    x_offset = c_vis.shape[1]

    # Draw outliers first, then inliers on top
    for idx in range(len(pts_cad)):
        if inlier_mask[idx]:
            continue
        p1 = (int(pts_cad[idx, 0] * s1), int(pts_cad[idx, 1] * s1))
        p2 = (int(pts_real[idx, 0] * s2) + x_offset, int(pts_real[idx, 1] * s2))
        cv2.circle(canvas, p1, 4, (60, 60, 235), -1)
        cv2.circle(canvas, p2, 4, (60, 60, 235), -1)
        cv2.line(canvas, p1, p2, (60, 60, 220), 1, cv2.LINE_AA)

    for idx in range(len(pts_cad)):
        if not inlier_mask[idx]:
            continue
        p1 = (int(pts_cad[idx, 0] * s1), int(pts_cad[idx, 1] * s1))
        p2 = (int(pts_real[idx, 0] * s2) + x_offset, int(pts_real[idx, 1] * s2))
        cv2.circle(canvas, p1, 5, (60, 225, 80), -1)
        cv2.circle(canvas, p2, 5, (60, 225, 80), -1)
        cv2.line(canvas, p1, p2, (60, 225, 80), 1, cv2.LINE_AA)

    inlier_cnt = int(inlier_mask.sum())
    banner = (
        f"Method: {method_label} | Inliers: {inlier_cnt}/{len(pts_cad)} | "
        f"Reproj Err: {reproj_err:.2f}px | Conf: {confidence:.2f}"
    )
    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 38), (20, 24, 30), -1)
    cv2.putText(
        canvas,
        banner,
        (14, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (235, 242, 248),
        2,
        cv2.LINE_AA,
    )
    return canvas


def _try_feature_registration(
    cad_work: np.ndarray,
    real_work: np.ndarray,
    mask_work: np.ndarray,
    cad_struct: np.ndarray,
    real_struct: np.ndarray,
    use_edges: bool = False,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, str]]:
    """Run SIFT/ORB feature matching with RANSAC Homography on CLAHE or edge-enhanced maps."""
    if use_edges:
        img_c = np.clip(cad_struct * 255.0, 0, 255).astype(np.uint8)
        img_r = np.clip(real_struct * 255.0, 0, 255).astype(np.uint8)
        label = "SIFT_EDGE_RANSAC"
    else:
        img_c = _clahe_gray(cad_work)
        img_r = _clahe_gray(real_work)
        label = "SIFT_CLAHE_RANSAC"

    mask_dil = cv2.dilate(mask_work, np.ones((21, 21), np.uint8))

    for detector_name in ("SIFT", "ORB"):
        if detector_name == "SIFT":
            det = cv2.SIFT_create(nfeatures=4000, contrastThreshold=0.015)
            norm = cv2.NORM_L2
            ratio = 0.76
            cur_label = label
        else:
            det = cv2.ORB_create(nfeatures=4000)
            norm = cv2.NORM_HAMMING
            ratio = 0.78
            cur_label = label.replace("SIFT", "ORB")

        kp1, des1 = det.detectAndCompute(img_c, mask_dil)
        kp2, des2 = det.detectAndCompute(img_r, None)
        if des1 is None or des2 is None or len(kp1) < 8 or len(kp2) < 8:
            continue

        bf = cv2.BFMatcher(norm)
        raw_matches = bf.knnMatch(des1, des2, k=2)
        good = [pair[0] for pair in raw_matches if len(pair) == 2 and pair[0].distance < ratio * pair[1].distance]
        if len(good) < 8:
            continue

        pts_c = np.float32([kp1[m.queryIdx].pt for m in good])
        pts_r = np.float32([kp2[m.trainIdx].pt for m in good])
        H, inl = cv2.findHomography(
            pts_c.reshape(-1, 1, 2), pts_r.reshape(-1, 1, 2), cv2.RANSAC, 4.5
        )
        if H is None or inl is None:
            continue

        inlier_mask = inl.ravel().astype(bool)
        if int(inlier_mask.sum()) < 10:
            continue

        ok, _ = _is_homography_plausible(H, cad_work.shape[:2], real_work.shape[:2])
        if not ok:
            continue

        proj = cv2.perspectiveTransform(pts_c[inlier_mask].reshape(-1, 1, 2), H).reshape(-1, 2)
        reproj_err = float(np.linalg.norm(proj - pts_r[inlier_mask], axis=1).mean())
        edge_corr, _ = _compute_alignment_metrics(H, cad_struct, real_struct, mask_work)

        if reproj_err <= 6.0 and edge_corr >= 0.35:
            return H, pts_c, pts_r, inlier_mask, reproj_err, cur_label

    return None


def _try_structural_ecc_registration(
    cad_struct: np.ndarray,
    real_struct: np.ndarray,
    mask_work: np.ndarray,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float, str]]:
    """
    Fallback/Structural Strategy: Multi-scale edge-template alignment + ECC Homography +
    local anchor-patch verification to measure geometric reprojection error.
    """
    ys, xs = np.where(mask_work > 0)
    if len(xs) == 0:
        return None

    pad = 12
    x1 = max(0, int(xs.min()) - pad)
    y1 = max(0, int(ys.min()) - pad)
    x2 = min(cad_struct.shape[1], int(xs.max()) + pad)
    y2 = min(cad_struct.shape[0], int(ys.max()) + pad)
    tmpl = cad_struct[y1:y2, x1:x2]
    if tmpl.shape[0] < 16 or tmpl.shape[1] < 16:
        return None

    best_score = -1.0
    best_scale = 1.0
    best_angle = 0.0
    best_loc = (x1, y1)

    # First search scale on upright template
    for s in (0.75, 0.85, 0.92, 1.0, 1.08, 1.15, 1.25):
        tw = int(round(tmpl.shape[1] * s))
        th = int(round(tmpl.shape[0] * s))
        if tw < 16 or th < 16 or tw >= real_struct.shape[1] or th >= real_struct.shape[0]:
            continue
        t_res = cv2.resize(tmpl, (tw, th), interpolation=cv2.INTER_AREA)
        res = cv2.matchTemplate(real_struct, t_res, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        if max_val > best_score:
            best_score = float(max_val)
            best_scale = s
            best_loc = max_loc

    # If coarse match is weak, check small rotations (-10..+10 deg)
    if best_score < 0.38:
        h_t, w_t = tmpl.shape[:2]
        for ang in (-10.0, -5.0, 5.0, 10.0):
            M_rot = cv2.getRotationMatrix2D((w_t / 2.0, h_t / 2.0), ang, 1.0)
            rot_tmpl = cv2.warpAffine(tmpl, M_rot, (w_t, h_t))
            for s in (0.85, 1.0, 1.15):
                tw, th = int(round(w_t * s)), int(round(h_t * s))
                if tw < 16 or th < 16 or tw >= real_struct.shape[1] or th >= real_struct.shape[0]:
                    continue
                t_res = cv2.resize(rot_tmpl, (tw, th), interpolation=cv2.INTER_AREA)
                res = cv2.matchTemplate(real_struct, t_res, cv2.TM_CCOEFF_NORMED)
                _, max_val, _, max_loc = cv2.minMaxLoc(res)
                if max_val > best_score:
                    best_score = float(max_val)
                    best_scale = s
                    best_angle = ang
                    best_loc = max_loc

    if best_score < 0.18:
        return None

    # Build initial coarse warp W_init mapping CAD_work -> Real_work
    mx, my = best_loc
    cx_t, cy_t = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    rad = np.deg2rad(-best_angle)
    c_a, s_a = np.cos(rad) * best_scale, np.sin(rad) * best_scale
    tx = mx + (x2 - x1) * best_scale / 2.0 - (c_a * cx_t - s_a * cy_t)
    ty = my + (y2 - y1) * best_scale / 2.0 - (s_a * cx_t + c_a * cy_t)
    W_init = np.array([[c_a, -s_a, tx], [s_a, c_a, ty], [0.0, 0.0, 1.0]], dtype=np.float32)

    mask_dil = cv2.dilate(mask_work, np.ones((21, 21), np.uint8))
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 120, 1e-4)

    H_work = W_init.copy()
    ecc_cc = best_score
    method_name = "STRUCTURAL_TEMPLATE_COARSE"
    # Note: cv2.findTransformECC(template, input, M) directly optimizes M mapping template -> input.
    try:
        cc_aff, M_aff = cv2.findTransformECC(
            cad_struct, real_struct, W_init[:2, :].copy(), cv2.MOTION_AFFINE, crit, mask_dil
        )
        H_aff = np.vstack([M_aff, [0.0, 0.0, 1.0]]).astype(np.float32)
        if cc_aff >= ecc_cc * 0.90:
            H_work = H_aff
            ecc_cc = float(cc_aff)
            method_name = "STRUCTURAL_EDGE_ECC_AFFINE"

        try:
            cc_hom, M_hom = cv2.findTransformECC(
                cad_struct, real_struct, H_work.copy(), cv2.MOTION_HOMOGRAPHY, crit, mask_dil
            )
            if cc_hom >= ecc_cc * 0.95:
                H_work = M_hom.astype(np.float32)
                ecc_cc = float(cc_hom)
                method_name = "STRUCTURAL_EDGE_ECC_HOMOGRAPHY"
        except cv2.error:
            pass
    except cv2.error:
        try:
            cc_hom, M_hom = cv2.findTransformECC(
                cad_struct, real_struct, W_init.copy(), cv2.MOTION_HOMOGRAPHY, crit, mask_dil
            )
            if cc_hom >= ecc_cc * 0.90:
                H_work = M_hom.astype(np.float32)
                ecc_cc = float(cc_hom)
                method_name = "STRUCTURAL_EDGE_ECC_HOMOGRAPHY"
        except cv2.error:
            pass

    H_work = H_work / (H_work[2, 2] if abs(H_work[2, 2]) > 1e-8 else 1.0)
    ok, _ = _is_homography_plausible(H_work, cad_struct.shape[:2], real_struct.shape[:2])
    if not ok:
        return None

    # Verify alignment via structural corner anchor matching across the CAD silhouette
    corners = cv2.goodFeaturesToTrack(
        (cad_struct * 255).astype(np.uint8),
        maxCorners=120,
        qualityLevel=0.04,
        minDistance=12,
        mask=mask_dil,
    )
    if corners is None or len(corners) < 6:
        return None

    pts_cad = corners.reshape(-1, 2)
    pts_pred = cv2.perspectiveTransform(pts_cad.reshape(-1, 1, 2), H_work).reshape(-1, 2)

    patch_r = 12
    search_r = 18
    matched_cad: List[List[float]] = []
    matched_real: List[List[float]] = []
    inlier_flags: List[bool] = []
    h_c, w_c = cad_struct.shape[:2]
    h_r, w_r = real_struct.shape[:2]

    for pc, pr in zip(pts_cad, pts_pred):
        cx_i, cy_i = int(round(pc[0])), int(round(pc[1]))
        rx_i, ry_i = int(round(pr[0])), int(round(pr[1]))
        if (
            cx_i - patch_r < 0
            or cy_i - patch_r < 0
            or cx_i + patch_r >= w_c
            or cy_i + patch_r >= h_c
            or rx_i - search_r < 0
            or ry_i - search_r < 0
            or rx_i + search_r >= w_r
            or ry_i + search_r >= h_r
        ):
            continue

        patch = cad_struct[cy_i - patch_r : cy_i + patch_r + 1, cx_i - patch_r : cx_i + patch_r + 1]
        region = real_struct[
            ry_i - search_r : ry_i + search_r + 1, rx_i - search_r : rx_i + search_r + 1
        ]
        if patch.std() < 1e-4 or region.std() < 1e-4:
            continue
        res = cv2.matchTemplate(region, patch, cv2.TM_CCOEFF_NORMED)
        _, max_v, _, max_p = cv2.minMaxLoc(res)
        # Observed match center in real_work coordinates
        obs_x = (rx_i - search_r) + max_p[0] + patch_r
        obs_y = (ry_i - search_r) + max_p[1] + patch_r
        err = float(np.hypot(obs_x - pr[0], obs_y - pr[1]))

        matched_cad.append([float(pc[0]), float(pc[1])])
        matched_real.append([float(obs_x), float(obs_y)])
        inlier_flags.append(max_v >= 0.42 and err <= 10.0)

    if len(matched_cad) < 6:
        return None

    pts_c_arr = np.float32(matched_cad)
    pts_r_arr = np.float32(matched_real)
    inl_arr = np.array(inlier_flags, dtype=bool)
    if int(inl_arr.sum()) >= 4:
        proj = cv2.perspectiveTransform(pts_c_arr[inl_arr].reshape(-1, 1, 2), H_work).reshape(-1, 2)
        reproj_err = float(np.linalg.norm(proj - pts_r_arr[inl_arr], axis=1).mean())
    else:
        reproj_err = 999.0

    return H_work, pts_c_arr, pts_r_arr, inl_arr, reproj_err, float(ecc_cc), method_name


def register_cad_to_real(
    cad_bgr: np.ndarray,
    real_bgr: np.ndarray,
    fg_mask: np.ndarray,
    working_max_dim: int = 800,
) -> RegistrationResult:
    """
    Register the CAD coordinate frame to the Real photograph coordinate frame.

    Multi-strategy approach:
      1. Primary: Feature matching (SIFT/ORB + CLAHE & Edge-map enhancement) + RANSAC Homography.
      2. Fallback: Multi-scale structural edge-template alignment + ECC Homography refinement.
      3. Strict Safety Rule: Fails cleanly (success=False) if alignment quality or geometry
         is unreliable, so downstream inspection marks parts UNCERTAIN instead of ABSENT.
    """
    h_c, w_c = cad_bgr.shape[:2]
    h_r, w_r = real_bgr.shape[:2]

    scale_c = min(1.0, float(working_max_dim) / float(max(h_c, w_c)))
    scale_r = min(1.0, float(working_max_dim) / float(max(h_r, w_r)))

    cad_work = cv2.resize(cad_bgr, (0, 0), fx=scale_c, fy=scale_c, interpolation=cv2.INTER_AREA)
    real_work = cv2.resize(real_bgr, (0, 0), fx=scale_r, fy=scale_r, interpolation=cv2.INTER_AREA)
    mask_work = cv2.resize(
        fg_mask, (cad_work.shape[1], cad_work.shape[0]), interpolation=cv2.INTER_NEAREST
    )

    if np.count_nonzero(mask_work) < 50:
        return RegistrationResult(
            success=False,
            method="NONE",
            homography=None,
            reprojection_error=999.0,
            inlier_count=0,
            total_matches=0,
            inlier_ratio=0.0,
            silhouette_iou=0.0,
            edge_alignment_score=0.0,
            confidence=0.0,
            failure_reason="CAD foreground mask is empty; cannot register.",
        )

    cad_struct = _cad_structure_map(cad_work, mask_work)
    real_struct = _real_structure_map(real_work)

    warnings: List[str] = []
    chosen = None

    # Strategy 1A: SIFT/ORB on CLAHE grayscale
    feat_clahe = _try_feature_registration(
        cad_work, real_work, mask_work, cad_struct, real_struct, use_edges=False
    )
    if feat_clahe is not None:
        H_w, pts_c, pts_r, inl_mask, reproj_w, method = feat_clahe
        edge_corr, edge_iou = _compute_alignment_metrics(H_w, cad_struct, real_struct, mask_work)
        chosen = (H_w, pts_c, pts_r, inl_mask, reproj_w, edge_corr, edge_iou, method)

    # Strategy 1B: SIFT/ORB on edge-magnitude maps
    if chosen is None:
        feat_edge = _try_feature_registration(
            cad_work, real_work, mask_work, cad_struct, real_struct, use_edges=True
        )
        if feat_edge is not None:
            H_w, pts_c, pts_r, inl_mask, reproj_w, method = feat_edge
            edge_corr, edge_iou = _compute_alignment_metrics(H_w, cad_struct, real_struct, mask_work)
            chosen = (H_w, pts_c, pts_r, inl_mask, reproj_w, edge_corr, edge_iou, method)

    # Strategy 2: Structural multi-scale edge template + ECC Homography fallback
    if chosen is None:
        warnings.append(
            "Sparse keypoint matches between synthetic CAD and metallic Real surface; "
            "switched to structural edge-ECC registration."
        )
        ecc_res = _try_structural_ecc_registration(cad_struct, real_struct, mask_work)
        if ecc_res is not None:
            H_w, pts_c, pts_r, inl_mask, reproj_w, ecc_cc, method = ecc_res
            edge_corr, edge_iou = _compute_alignment_metrics(H_w, cad_struct, real_struct, mask_work)
            edge_corr = max(edge_corr, ecc_cc)
            chosen = (H_w, pts_c, pts_r, inl_mask, reproj_w, edge_corr, edge_iou, method)

    if chosen is None:
        return RegistrationResult(
            success=False,
            method="FAILED",
            homography=None,
            reprojection_error=999.0,
            inlier_count=0,
            total_matches=0,
            inlier_ratio=0.0,
            silhouette_iou=0.0,
            edge_alignment_score=0.0,
            confidence=0.0,
            failure_reason=(
                "Both feature-RANSAC and structural edge-ECC registration failed "
                "or produced a geometrically degenerate transform."
            ),
            warnings=warnings,
        )

    H_w, pts_c_w, pts_r_w, inl_mask, reproj_w, edge_corr, edge_iou, method = chosen
    inlier_cnt = int(inl_mask.sum())
    total_matches = int(len(pts_c_w))
    inlier_ratio = float(inlier_cnt) / float(max(1, total_matches))

    # Scale Homography and coordinates back to full CAD -> full Real resolution
    S_c = np.diag([scale_c, scale_c, 1.0]).astype(np.float64)
    S_r_inv = np.diag([1.0 / scale_r, 1.0 / scale_r, 1.0]).astype(np.float64)
    H_full = S_r_inv @ H_w.astype(np.float64) @ S_c
    H_full = H_full / (H_full[2, 2] if abs(H_full[2, 2]) > 1e-8 else 1.0)

    pts_c_full = pts_c_w / scale_c
    pts_r_full = pts_r_w / scale_r
    reproj_full = reproj_w / scale_r

    # Confidence & Safety Gate
    reproj_score = float(np.clip(1.0 - reproj_w / 12.0, 0.0, 1.0))
    inlier_score = float(np.clip(inlier_cnt / 20.0, 0.0, 1.0))
    confidence = float(
        np.clip(0.45 * edge_corr + 0.30 * reproj_score + 0.25 * inlier_score, 0.0, 1.0)
    )

    is_safe = (
        inlier_cnt >= 6
        and reproj_w <= 9.0
        and edge_corr >= 0.35
        and confidence >= 0.40
    )

    diag_img = _draw_match_diagnostic(
        cad_bgr,
        real_bgr,
        pts_c_full,
        pts_r_full,
        inl_mask,
        method,
        reproj_full,
        confidence,
    )

    failure_reason: Optional[str] = None
    if not is_safe:
        failure_reason = (
            f"Safety gate triggered (inliers={inlier_cnt}, reproj_work={reproj_w:.2f}px, "
            f"edge_corr={edge_corr:.2f}, conf={confidence:.2f})."
        )

    return RegistrationResult(
        success=is_safe,
        method=method,
        homography=H_full if is_safe else None,
        reprojection_error=reproj_full,
        inlier_count=inlier_cnt,
        total_matches=total_matches,
        inlier_ratio=inlier_ratio,
        silhouette_iou=edge_iou,
        edge_alignment_score=edge_corr,
        confidence=confidence,
        diagnostic_image=diag_img,
        failure_reason=failure_reason,
        warnings=warnings,
    )
