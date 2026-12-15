"""Stage 1: Dataset discovery and schema validation."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from src.pipeline.models import TestCaseFiles, ValidationResult

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
DUPLICATE_SUFFIX_RE = re.compile(r"\s+\(\d+\)$")


def _is_duplicate_copy(path: Path, all_names: set[str]) -> bool:
    """Detect Windows Explorer duplicate files like 'BG_00 (2).png' when 'BG_00.png' exists."""
    match = DUPLICATE_SUFFIX_RE.search(path.stem)
    if not match:
        return False
    base_stem = DUPLICATE_SUFFIX_RE.sub("", path.stem)
    candidate = f"{base_stem}{path.suffix}"
    return candidate in all_names


def _find_first_match(files: List[Path], patterns: List[str]) -> Optional[Path]:
    """Return the first file whose lowercase name matches any regex pattern."""
    for pat in patterns:
        rx = re.compile(pat, re.IGNORECASE)
        matches = sorted(f for f in files if rx.match(f.name))
        if matches:
            return matches[0]
    return None


def _discover_case_in_dir(case_dir: Path, case_id: str) -> Optional[TestCaseFiles]:
    """Attempt to pair the 4 aligned files inside a single directory."""
    if not case_dir.is_dir():
        return None

    raw_files = sorted(p for p in case_dir.iterdir() if p.is_file())
    if not raw_files:
        return None

    all_names = {p.name for p in raw_files}
    ignored_duplicates: List[Path] = []
    files: List[Path] = []
    for p in raw_files:
        if _is_duplicate_copy(p, all_names):
            ignored_duplicates.append(p)
        else:
            files.append(p)

    # Check Standard specification schema (*_Real.*, *_CAD.*, *_Mask.*, *_PartNamesToPixelMap.json)
    std_real = _find_first_match(files, [r".*_real\.(jpe?g|png|bmp|tiff?)$"])
    std_cad = _find_first_match(files, [r".*_cad\.(png|jpe?g|bmp|tiff?)$"])
    std_mask = _find_first_match(files, [r".*_mask\.(png|bmp|tiff?)$"])
    std_map = _find_first_match(files, [r".*_partnamestopixelmap\.json$"])
    std_ref = _find_first_match(files, [r".*_(ref|reference|cleanreal)\.(jpe?g|png|bmp)$"])

    if any([std_real, std_cad, std_mask, std_map]):
        # Also allow generic .json fallback if *_PartNamesToPixelMap.json was slightly renamed
        if std_map is None:
            std_map = _find_first_match(files, [r".*\.json$"])
        return TestCaseFiles(
            case_id=case_id,
            root_dir=case_dir,
            real_path=std_real,
            cad_path=std_cad,
            mask_path=std_mask,
            mapping_path=std_map,
            ref_real_path=std_ref,
            schema_format="standard",
            ignored_duplicates=ignored_duplicates,
        )

    # Check BG/FG/Mask/Stencil schema (e.g., BG_00.png, FG_00.png, Mask_00_00.bmp, 0000.json)
    bg_real = _find_first_match(files, [r"^bg[_-].*\.(png|jpe?g|bmp|tiff?)$"])
    fg_cad = _find_first_match(files, [r"^fg[_-].*\.(png|jpe?g|bmp|tiff?)$"])
    stencil_mask = _find_first_match(files, [r"^mask[_-].*\.(bmp|png|tiff?)$"])
    stencil_json = _find_first_match(files, [r".*\.json$"])
    ref_real = _find_first_match(files, [r"^ref[_-].*\.(png|jpe?g|bmp)$"])

    if any([bg_real, fg_cad, stencil_mask, stencil_json]):
        return TestCaseFiles(
            case_id=case_id,
            root_dir=case_dir,
            real_path=bg_real,
            cad_path=fg_cad,
            mask_path=stencil_mask,
            mapping_path=stencil_json,
            ref_real_path=ref_real,
            schema_format="bg_fg_stencil",
            ignored_duplicates=ignored_duplicates,
        )

    return None


def discover_test_cases(data_dir: str | Path) -> List[TestCaseFiles]:
    """Auto-discover assembly test cases across `./data/` and nested subdirectories."""
    root = Path(data_dir)
    if not root.exists():
        return []

    discovered: List[TestCaseFiles] = []

    root_case = _discover_case_in_dir(root, case_id="root")
    if root_case is not None:
        discovered.append(root_case)

    for sub in sorted(root.rglob("*")):
        if not sub.is_dir():
            continue
        rel = sub.relative_to(root).as_posix()
        case = _discover_case_in_dir(sub, case_id=rel)
        if case is not None:
            discovered.append(case)

    return discovered


def parse_part_mapping(mapping_path: Path) -> Tuple[Dict[str, int], List[str]]:
    """Parse either standard PartNamesToPixelMap.json or StencilValue JSON schema."""
    warnings: List[str] = []
    with mapping_path.open("r", encoding="utf-8") as f:
        raw = json.load(f)

    part_map: Dict[str, int] = {}

    if isinstance(raw, dict):
        # Check for {"0000_00.bmp": [{"NodeId": ..., "Name": ..., "StencilValue": ...}, ...]}
        first_val = next(iter(raw.values()), None)
        if isinstance(first_val, list):
            for entry in first_val:
                if isinstance(entry, dict) and "Name" in entry and "StencilValue" in entry:
                    name = str(entry["Name"]).strip()
                    val = int(entry["StencilValue"])
                    if name in part_map:
                        warnings.append(f"Duplicate component name in JSON: '{name}'")
                    part_map[name] = val
            return part_map, warnings

        # Standard schema: {"box": 32, "large_washer_1": 7, ...} or nested {"parts": {...}}
        mapping_dict = raw.get("parts", raw) if isinstance(raw.get("parts"), dict) else raw
        for k, v in mapping_dict.items():
            name = str(k).strip()
            if isinstance(v, (int, float)):
                part_map[name] = int(v)
            elif isinstance(v, list) and len(v) == 3:
                # Pack RGB [r, g, b] into 24-bit int key if RGB-encoded mask is used
                r, g, b = [int(x) for x in v]
                part_map[name] = (r << 16) | (g << 8) | b
            elif isinstance(v, dict) and "StencilValue" in v:
                part_map[name] = int(v["StencilValue"])
            elif isinstance(v, dict) and "pixel_value" in v:
                part_map[name] = int(v["pixel_value"])
            else:
                warnings.append(f"Unrecognized mapping value for '{name}': {v!r}")
        return part_map, warnings

    if isinstance(raw, list):
        for entry in raw:
            if isinstance(entry, dict) and "Name" in entry and "StencilValue" in entry:
                part_map[str(entry["Name"]).strip()] = int(entry["StencilValue"])
        return part_map, warnings

    raise ValueError(f"Unsupported JSON mapping structure in {mapping_path}")


def extract_mask_label_plane(
    mask_img: np.ndarray, expected_values: Optional[set[int]] = None
) -> Tuple[np.ndarray, Optional[int]]:
    """
    Convert a loaded mask image (2D gray or 3D BGR/BGRA) into a 2D integer label image.

    Handles:
      - Single-channel grayscale masks
      - 3-channel masks where R == G == B
      - Stencil-encoded 3-channel masks where only one channel (e.g., Red channel index 2) carries labels
      - 24-bit RGB-encoded masks when expected_values contain values > 255
    """
    if mask_img.ndim == 2:
        return mask_img.astype(np.int32), 0

    if mask_img.ndim == 3 and mask_img.shape[2] >= 3:
        bgr = mask_img[:, :, :3]
        if expected_values and any(v > 255 for v in expected_values):
            b = bgr[:, :, 0].astype(np.int32)
            g = bgr[:, :, 1].astype(np.int32)
            r = bgr[:, :, 2].astype(np.int32)
            packed = (r << 16) | (g << 8) | b
            return packed, None

        # Equal channels -> standard grayscale stored as 3-channel PNG/BMP
        if np.array_equal(bgr[:, :, 0], bgr[:, :, 1]) and np.array_equal(
            bgr[:, :, 1], bgr[:, :, 2]
        ):
            return bgr[:, :, 0].astype(np.int32), 0

        # Pick the channel with maximum overlap against expected JSON label IDs (or most non-zero unique values)
        best_ch = 2  # default Red channel in BGR
        best_score = -1
        for ch in range(3):
            vals = set(int(x) for x in np.unique(bgr[:, :, ch]) if x != 0)
            if not vals:
                continue
            if expected_values:
                score = len(vals & expected_values) * 100 + len(vals)
            else:
                score = len(vals)
            if score > best_score:
                best_score = score
                best_ch = ch

        return bgr[:, :, best_ch].astype(np.int32), best_ch

    raise ValueError(f"Unsupported mask image shape: {mask_img.shape}")


def validate_test_case(case_files: TestCaseFiles) -> ValidationResult:
    """Validate file existence, image dimensions, and JSON-to-mask schema integrity."""
    errors: List[str] = []
    warnings: List[str] = []

    if case_files.ignored_duplicates:
        dup_names = ", ".join(p.name for p in case_files.ignored_duplicates)
        warnings.append(f"Ignored duplicate files: {dup_names}")

    if case_files.real_path is None or not case_files.real_path.exists():
        errors.append("Missing real photograph (*_Real.* or BG_*.*).")
    if case_files.cad_path is None or not case_files.cad_path.exists():
        errors.append("Missing CAD render (*_CAD.* or FG_*.*).")
    if case_files.mask_path is None or not case_files.mask_path.exists():
        errors.append("Missing segmentation mask (*_Mask.* or Mask_*.*).")
    if case_files.mapping_path is None or not case_files.mapping_path.exists():
        errors.append("Missing part mapping JSON (*_PartNamesToPixelMap.json or *.json).")

    if errors:
        return ValidationResult(
            case_id=case_files.case_id,
            is_valid=False,
            files=case_files,
            errors=errors,
            warnings=warnings,
        )

    assert case_files.mapping_path is not None
    assert case_files.cad_path is not None
    assert case_files.mask_path is not None
    assert case_files.real_path is not None

    part_map: Dict[str, int] = {}
    try:
        part_map, map_warnings = parse_part_mapping(case_files.mapping_path)
        warnings.extend(map_warnings)
    except Exception as exc:
        errors.append(f"Failed to parse mapping JSON '{case_files.mapping_path.name}': {exc}")

    if not part_map and not errors:
        errors.append(f"Mapping JSON '{case_files.mapping_path.name}' contains zero components.")

    cad_img = cv2.imread(str(case_files.cad_path), cv2.IMREAD_UNCHANGED)
    mask_img = cv2.imread(str(case_files.mask_path), cv2.IMREAD_UNCHANGED)
    real_img = cv2.imread(str(case_files.real_path), cv2.IMREAD_COLOR)

    if cad_img is None:
        errors.append(f"Unable to read CAD image: {case_files.cad_path.name}")
    if mask_img is None:
        errors.append(f"Unable to read Mask image: {case_files.mask_path.name}")
    if real_img is None:
        errors.append(f"Unable to read Real image: {case_files.real_path.name}")

    if errors:
        return ValidationResult(
            case_id=case_files.case_id,
            is_valid=False,
            files=case_files,
            part_map=part_map,
            errors=errors,
            warnings=warnings,
        )

    assert cad_img is not None and mask_img is not None and real_img is not None
    cad_shape = (int(cad_img.shape[0]), int(cad_img.shape[1]))
    mask_shape = (int(mask_img.shape[0]), int(mask_img.shape[1]))
    real_shape = (int(real_img.shape[0]), int(real_img.shape[1]))

    if cad_shape != mask_shape:
        errors.append(
            f"Dimension mismatch between CAD {cad_shape} and Mask {mask_shape}."
        )

    expected_vals = set(part_map.values())
    label_plane, mask_ch = extract_mask_label_plane(mask_img, expected_vals)
    unique_vals = sorted(int(v) for v in np.unique(label_plane) if int(v) != 0)

    unmapped_mask_values = sorted(v for v in unique_vals if v not in expected_vals)
    if unmapped_mask_values:
        warnings.append(
            f"Unmapped non-zero pixel values present in mask: {unmapped_mask_values}"
        )

    present_set = set(unique_vals)
    missing_from_mask = sorted(
        name for name, val in part_map.items() if val not in present_set
    )
    if missing_from_mask:
        warnings.append(
            f"{len(missing_from_mask)} JSON components have 0 pixels in mask (expected if occluded/back-facing)."
        )

    is_valid = len(errors) == 0
    return ValidationResult(
        case_id=case_files.case_id,
        is_valid=is_valid,
        files=case_files,
        part_map=part_map,
        mask_channel_index=mask_ch,
        cad_shape=cad_shape,
        mask_shape=mask_shape,
        real_shape=real_shape,
        unique_mask_values=unique_vals,
        unmapped_mask_values=unmapped_mask_values,
        missing_from_mask=missing_from_mask,
        errors=errors,
        warnings=warnings,
    )
