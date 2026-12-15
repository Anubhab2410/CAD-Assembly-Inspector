"""Synthetic test case generator for unit-testing the CAD-to-Real inspection pipeline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np


def _draw_hex_bolt(
    img: np.ndarray,
    center: Tuple[int, int],
    radius: int,
    color: Tuple[int, int, int],
    realistic: bool = False,
) -> None:
    cx, cy = center
    angles = np.linspace(0, 2 * np.pi, 7)[:-1] + np.pi / 6.0
    pts = np.array(
        [[int(round(cx + radius * np.cos(a))), int(round(cy + radius * np.sin(a)))] for a in angles],
        dtype=np.int32,
    )
    if realistic:
        # Drop shadow + metallic hex head + specular highlight + stamped inner ring
        shadow_pts = pts + np.array([[4, 5]], dtype=np.int32)
        cv2.fillConvexPoly(img, shadow_pts, (65, 68, 72))
        cv2.fillConvexPoly(img, pts, color)
        cv2.polylines(img, [pts], True, (220, 225, 232), 2, cv2.LINE_AA)
        cv2.circle(img, (cx - radius // 4, cy - radius // 4), max(4, radius // 3), (235, 238, 242), -1)
        cv2.circle(img, (cx, cy), int(radius * 0.58), (110, 114, 120), 2, cv2.LINE_AA)
        cv2.line(img, (cx - radius // 3, cy), (cx + radius // 3, cy), (85, 88, 94), 2)
    else:
        cv2.fillConvexPoly(img, pts, color)
        cv2.polylines(img, [pts], True, (30, 30, 30), 1, cv2.LINE_AA)


def generate_synthetic_case(
    out_dir: str | Path,
    case_prefix: str = "Assembly01",
    absent_parts: Tuple[str, ...] = ("hex_bolt_2",),
    with_clean_reference: bool = False,
    incompatible_real: bool = False,
) -> Dict[str, object]:
    """
    Generate a paired synthetic test case (`*_CAD.png`, `*_Mask.png`, `*_Real.png`,
    `*_PartNamesToPixelMap.json`) with known ground-truth component verdicts.
    """
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    h, w = 720, 960
    cad = np.zeros((h, w, 3), dtype=np.uint8)
    mask = np.zeros((h, w), dtype=np.uint8)

    # Part IDs (including 1 occluded/back-facing part with 0 mask pixels)
    part_map: Dict[str, int] = {
        "housing_box": 10,
        "access_cover": 20,
        "hex_bolt_1": 30,
        "hex_bolt_2": 40,
        "hex_bolt_3": 50,
        "hex_bolt_4": 60,
        "rear_nut_occluded": 70,
    }

    # Draw CAD + exact Mask
    box_tl, box_br = (180, 130), (780, 590)
    cov_tl, cov_br = (310, 220), (650, 500)
    bolts = [
        ("hex_bolt_1", (355, 265), 24),
        ("hex_bolt_2", (605, 265), 24),
        ("hex_bolt_3", (355, 455), 24),
        ("hex_bolt_4", (605, 455), 24),
    ]

    cv2.rectangle(cad, box_tl, box_br, (130, 105, 70), -1)
    cv2.rectangle(cad, box_tl, box_br, (180, 155, 115), 3)
    cv2.rectangle(mask, box_tl, box_br, part_map["housing_box"], -1)

    cv2.rectangle(cad, cov_tl, cov_br, (90, 55, 145), -1)
    cv2.rectangle(cad, cov_tl, cov_br, (140, 95, 190), 2)
    cv2.rectangle(mask, cov_tl, cov_br, part_map["access_cover"], -1)

    for b_name, center, r in bolts:
        _draw_hex_bolt(cad, center, r, (30, 175, 220), realistic=False)
        angles = np.linspace(0, 2 * np.pi, 7)[:-1] + np.pi / 6.0
        pts = np.array(
            [[int(round(center[0] + r * np.cos(a))), int(round(center[1] + r * np.sin(a)))] for a in angles],
            dtype=np.int32,
        )
        cv2.fillConvexPoly(mask, pts, part_map[b_name])

    # Render Real-world synthetic photograph in CAD frame first, then apply perspective shift
    if incompatible_real:
        # Unrelated cluttered scene -> must trigger UNCERTAIN safety fallback
        rng = np.random.default_rng(123)
        real_img = rng.integers(30, 220, size=(h, w, 3), dtype=np.uint8)
        cv2.circle(real_img, (200, 200), 90, (40, 180, 230), -1)
    else:
        rng = np.random.default_rng(42)
        bg = np.full((h, w, 3), (205, 212, 218), dtype=np.uint8)
        # Subtle cluttered workshop table & wall pattern
        cv2.rectangle(bg, (0, 520), (w, h), (110, 125, 145), -1)
        cv2.rectangle(bg, (60, 40), (140, 120), (235, 238, 240), -1)

        # Painted steel box & cover
        cv2.rectangle(bg, box_tl, box_br, (124, 128, 126), -1)
        cv2.rectangle(bg, box_tl, box_br, (88, 92, 90), 4)
        cv2.rectangle(bg, (cov_tl[0] + 5, cov_tl[1] + 5), (cov_br[0] + 5, cov_br[1] + 5), (75, 78, 76), -1)
        cv2.rectangle(bg, cov_tl, cov_br, (132, 136, 134), -1)
        cv2.rectangle(bg, cov_tl, cov_br, (165, 168, 166), 2)

        def _render_assembly_bolts(canvas: np.ndarray, omit: Tuple[str, ...]) -> np.ndarray:
            out = canvas.copy()
            for b_name, center, r in bolts:
                if b_name in omit:
                    # Empty recessed mounting hole on painted plate
                    cv2.circle(out, center, int(r * 0.62), (98, 102, 100), -1, cv2.LINE_AA)
                    cv2.circle(out, center, int(r * 0.62), (148, 152, 150), 1, cv2.LINE_AA)
                else:
                    _draw_hex_bolt(out, center, r, (175, 178, 182), realistic=True)
            return out

        real_clean = _render_assembly_bolts(bg, omit=())
        real_obs = _render_assembly_bolts(bg, omit=absent_parts)

        # Apply slight perspective / scale / rotation shift to observed real photo
        src_pts = np.float32([[150, 100], [810, 110], [800, 610], [160, 620]])
        dst_pts = np.float32([[168, 115], [820, 102], [815, 622], [148, 608]])
        H_shift = cv2.getPerspectiveTransform(src_pts, dst_pts)

        real_img = cv2.warpPerspective(real_obs, H_shift, (w, h), borderMode=cv2.BORDER_REFLECT_101)
        noise = rng.normal(0, 3.0, real_img.shape).astype(np.int16)
        real_img = np.clip(real_img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

        if with_clean_reference:
            ref_img = cv2.warpPerspective(real_clean, H_shift, (w, h), borderMode=cv2.BORDER_REFLECT_101)
            cv2.imwrite(str(out_path / f"{case_prefix}_Ref.png"), ref_img)

    cad_file = out_path / f"{case_prefix}_CAD.png"
    mask_file = out_path / f"{case_prefix}_Mask.png"
    real_file = out_path / f"{case_prefix}_Real.png"
    map_file = out_path / f"{case_prefix}_PartNamesToPixelMap.json"

    cv2.imwrite(str(cad_file), cad)
    cv2.imwrite(str(mask_file), mask)
    cv2.imwrite(str(real_file), real_img)
    with map_file.open("w", encoding="utf-8") as f:
        json.dump(part_map, f, indent=2)

    ground_truth: Dict[str, str] = {}
    for name in part_map:
        if name == "rear_nut_occluded":
            ground_truth[name] = "NOT_VISIBLE"
        elif incompatible_real:
            ground_truth[name] = "UNCERTAIN"
        elif name in absent_parts:
            ground_truth[name] = "ABSENT"
        else:
            ground_truth[name] = "PRESENT"

    return {
        "out_dir": str(out_path),
        "files": {
            "cad": str(cad_file),
            "mask": str(mask_file),
            "real": str(real_file),
            "mapping": str(map_file),
        },
        "ground_truth": ground_truth,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate synthetic CAD-to-Real test cases")
    parser.add_argument("--out", default="tests/mock_data/TestCase_Mock", help="Output directory")
    parser.add_argument("--prefix", default="Assembly01", help="Filename prefix")
    args = parser.parse_args()
    info = generate_synthetic_case(args.out, case_prefix=args.prefix)
    print(json.dumps(info, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
