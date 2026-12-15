"""Shared data models for the CAD-to-Real inspection pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


class ComponentStatus(str, Enum):
    """Inspection verdict for an assembly component."""

    PRESENT = "PRESENT"
    ABSENT = "ABSENT"
    NOT_VISIBLE = "NOT_VISIBLE"
    UNCERTAIN = "UNCERTAIN"


@dataclass
class TestCaseFiles:
    """Discovered file paths and metadata for a single assembly test case."""

    case_id: str
    root_dir: Path
    real_path: Optional[Path]
    cad_path: Optional[Path]
    mask_path: Optional[Path]
    mapping_path: Optional[Path]
    ref_real_path: Optional[Path] = None
    schema_format: str = "unknown"
    ignored_duplicates: List[Path] = field(default_factory=list)


@dataclass
class ValidationResult:
    """Result of validating dataset files, dimensions, and label mappings."""

    case_id: str
    is_valid: bool
    files: TestCaseFiles
    part_map: Dict[str, int] = field(default_factory=dict)
    mask_channel_index: Optional[int] = None
    cad_shape: Optional[Tuple[int, int]] = None
    mask_shape: Optional[Tuple[int, int]] = None
    real_shape: Optional[Tuple[int, int]] = None
    unique_mask_values: List[int] = field(default_factory=list)
    unmapped_mask_values: List[int] = field(default_factory=list)
    missing_from_mask: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


@dataclass
class ComponentMaskInfo:
    """Extracted geometric properties for a single CAD component mask."""

    name: str
    pixel_value: int
    raw_area_px: int
    cleaned_area_px: int
    visible: bool
    bbox: Optional[Tuple[int, int, int, int]] = None  # (x1, y1, x2, y2)
    centroid: Optional[Tuple[float, float]] = None  # (cx, cy)
    contours: List[np.ndarray] = field(default_factory=list)
    binary_mask: Optional[np.ndarray] = None  # uint8 0/255 mask in CAD coords
    category: str = "component"


@dataclass
class RegistrationResult:
    """CAD-to-Real geometric alignment output and diagnostics."""

    success: bool
    method: str
    homography: Optional[np.ndarray]
    reprojection_error: float
    inlier_count: int
    total_matches: int
    inlier_ratio: float
    silhouette_iou: float
    edge_alignment_score: float
    confidence: float
    diagnostic_image: Optional[np.ndarray] = None
    failure_reason: Optional[str] = None
    warnings: List[str] = field(default_factory=list)


@dataclass
class InspectionEvidence:
    """Quantitative visual evidence computed within a projected component ROI."""

    edge_density_real: float
    edge_density_cad: float
    gradient_mag_real: float
    gradient_mag_cad: float
    lbp_similarity: float
    ssim_score: float
    ncc_score: float
    edge_iou_score: float
    contrast_against_surrounding: float
    local_shift_px: Tuple[float, float] = (0.0, 0.0)
    boundary_coverage: float = 1.0
    diff_heatmap: Optional[np.ndarray] = None
    cad_crop: Optional[np.ndarray] = None
    mask_crop: Optional[np.ndarray] = None
    real_crop: Optional[np.ndarray] = None


@dataclass
class ComponentInspectionResult:
    """Final inspection verdict and evidence for a single component."""

    name: str
    pixel_value: int
    category: str
    status: ComponentStatus
    confidence: float
    reasoning: str
    cad_bbox: Optional[Tuple[int, int, int, int]]
    real_bbox: Optional[Tuple[int, int, int, int]]
    cad_area_px: int
    projected_contour: Optional[np.ndarray] = None
    evidence: Optional[InspectionEvidence] = None

    def to_dict(self) -> Dict[str, Any]:
        """Serialize component result to a JSON-friendly dictionary."""
        ev = self.evidence
        return {
            "name": self.name,
            "pixel_value": int(self.pixel_value),
            "category": self.category,
            "status": self.status.value,
            "confidence": round(float(self.confidence), 4),
            "reasoning": self.reasoning,
            "cad_bbox": list(self.cad_bbox) if self.cad_bbox else None,
            "real_bbox": list(self.real_bbox) if self.real_bbox else None,
            "cad_area_px": int(self.cad_area_px),
            "metrics": {
                "edge_density_real": round(float(ev.edge_density_real), 4) if ev else None,
                "edge_density_cad": round(float(ev.edge_density_cad), 4) if ev else None,
                "gradient_mag_real": round(float(ev.gradient_mag_real), 4) if ev else None,
                "lbp_similarity": round(float(ev.lbp_similarity), 4) if ev else None,
                "ssim_score": round(float(ev.ssim_score), 4) if ev else None,
                "ncc_score": round(float(ev.ncc_score), 4) if ev else None,
                "edge_iou_score": round(float(ev.edge_iou_score), 4) if ev else None,
                "contrast_against_surrounding": (
                    round(float(ev.contrast_against_surrounding), 4) if ev else None
                ),
                "boundary_coverage": round(float(ev.boundary_coverage), 4) if ev else None,
            },
        }


@dataclass
class CaseInspectionReport:
    """Complete inspection report for one assembly test case."""

    case_id: str
    validation: ValidationResult
    registration: RegistrationResult
    components: List[ComponentInspectionResult]
    output_dir: Optional[Path] = None
    output_files: Dict[str, str] = field(default_factory=dict)

    @property
    def expected_parts(self) -> int:
        return len(self.components)

    @property
    def visible_parts(self) -> int:
        return sum(1 for c in self.components if c.status != ComponentStatus.NOT_VISIBLE)

    @property
    def present_count(self) -> int:
        return sum(1 for c in self.components if c.status == ComponentStatus.PRESENT)

    @property
    def absent_count(self) -> int:
        return sum(1 for c in self.components if c.status == ComponentStatus.ABSENT)

    @property
    def not_visible_count(self) -> int:
        return sum(1 for c in self.components if c.status == ComponentStatus.NOT_VISIBLE)

    @property
    def uncertain_count(self) -> int:
        return sum(1 for c in self.components if c.status == ComponentStatus.UNCERTAIN)

    @property
    def verified_completeness_pct(self) -> float:
        denom = self.present_count + self.absent_count
        if denom == 0:
            return 0.0
        return round(100.0 * self.present_count / denom, 2)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize full case report for JSON export."""
        return {
            "case_id": self.case_id,
            "summary": {
                "expected_parts": self.expected_parts,
                "visible_parts": self.visible_parts,
                "present": self.present_count,
                "absent": self.absent_count,
                "not_visible": self.not_visible_count,
                "uncertain": self.uncertain_count,
                "verified_completeness_pct": self.verified_completeness_pct,
            },
            "validation": {
                "is_valid": self.validation.is_valid,
                "schema_format": self.validation.files.schema_format,
                "errors": self.validation.errors,
                "warnings": self.validation.warnings,
                "unmapped_mask_values": self.validation.unmapped_mask_values,
            },
            "registration": {
                "success": self.registration.success,
                "method": self.registration.method,
                "reprojection_error_px": round(float(self.registration.reprojection_error), 4),
                "inlier_count": int(self.registration.inlier_count),
                "total_matches": int(self.registration.total_matches),
                "inlier_ratio": round(float(self.registration.inlier_ratio), 4),
                "silhouette_iou": round(float(self.registration.silhouette_iou), 4),
                "edge_alignment_score": round(float(self.registration.edge_alignment_score), 4),
                "confidence": round(float(self.registration.confidence), 4),
                "failure_reason": self.registration.failure_reason,
                "warnings": self.registration.warnings,
            },
            "output_files": self.output_files,
            "components": [c.to_dict() for c in self.components],
        }
