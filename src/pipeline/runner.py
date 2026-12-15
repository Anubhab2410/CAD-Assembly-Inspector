"""End-to-end pipeline runner & CLI batch exporter for CAD-to-Real assembly inspection."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import List, Optional

import cv2

from src.pipeline.inspector import inspect_components
from src.pipeline.mask_extractor import extract_component_masks
from src.pipeline.models import CaseInspectionReport, ComponentInspectionResult, RegistrationResult
from src.pipeline.registration import register_cad_to_real
from src.pipeline.validator import discover_test_cases, validate_test_case
from src.pipeline.visualizer import save_inspection_outputs


def run_single_case(
    case_dir_or_id: str | Path,
    data_dir: str | Path = "data",
    outputs_dir: str | Path = "outputs",
    save_outputs: bool = True,
) -> CaseInspectionReport:
    """Execute the full 5-stage pipeline for one discovered test case."""
    cases = discover_test_cases(data_dir)
    target = None
    key = str(case_dir_or_id)
    for c in cases:
        if c.case_id == key or str(c.root_dir) == key:
            target = c
            break

    if target is None:
        raise FileNotFoundError(
            f"Test case '{case_dir_or_id}' not found inside '{data_dir}'."
        )

    validation = validate_test_case(target)
    if not validation.is_valid:
        empty_reg = RegistrationResult(
            success=False,
            method="SKIPPED",
            homography=None,
            reprojection_error=0.0,
            inlier_count=0,
            total_matches=0,
            inlier_ratio=0.0,
            silhouette_iou=0.0,
            edge_alignment_score=0.0,
            confidence=0.0,
            failure_reason="Validation failed: " + "; ".join(validation.errors),
        )
        return CaseInspectionReport(
            case_id=validation.case_id,
            validation=validation,
            registration=empty_reg,
            components=[],
        )

    assert target.cad_path is not None and target.real_path is not None
    cad_bgr = cv2.imread(str(target.cad_path), cv2.IMREAD_COLOR)
    real_bgr = cv2.imread(str(target.real_path), cv2.IMREAD_COLOR)
    ref_bgr = (
        cv2.imread(str(target.ref_real_path), cv2.IMREAD_COLOR)
        if target.ref_real_path and target.ref_real_path.exists()
        else None
    )
    assert cad_bgr is not None and real_bgr is not None

    components_meta, fg_mask = extract_component_masks(validation)
    reg_result = register_cad_to_real(cad_bgr, real_bgr, fg_mask)
    comp_results: List[ComponentInspectionResult] = inspect_components(
        components_meta, cad_bgr, real_bgr, reg_result, ref_real_bgr=ref_bgr
    )

    report = CaseInspectionReport(
        case_id=validation.case_id,
        validation=validation,
        registration=reg_result,
        components=comp_results,
    )

    if save_outputs:
        save_inspection_outputs(report, real_bgr, outputs_root=outputs_dir)
        export_case_reports(report, report.output_dir or Path(outputs_dir) / report.case_id)

    return report


def export_case_reports(report: CaseInspectionReport, out_dir: Path) -> None:
    """Write structured JSON and CSV inspection reports for a single case."""
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "inspection_report.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(report.to_dict(), f, indent=2)

    csv_path = out_dir / "inspection_report.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "case_id",
                "component_name",
                "pixel_value",
                "category",
                "status",
                "confidence",
                "cad_bbox",
                "real_bbox",
                "edge_density_real",
                "gradient_mag_real",
                "ssim_score",
                "lbp_similarity",
                "ncc_score",
                "edge_iou_score",
                "reasoning",
            ]
        )
        for comp in report.components:
            ev = comp.evidence
            writer.writerow(
                [
                    report.case_id,
                    comp.name,
                    comp.pixel_value,
                    comp.category,
                    comp.status.value,
                    round(comp.confidence, 4),
                    str(comp.cad_bbox) if comp.cad_bbox else "",
                    str(comp.real_bbox) if comp.real_bbox else "",
                    round(ev.edge_density_real, 4) if ev else "",
                    round(ev.gradient_mag_real, 4) if ev else "",
                    round(ev.ssim_score, 4) if ev else "",
                    round(ev.lbp_similarity, 4) if ev else "",
                    round(ev.ncc_score, 4) if ev else "",
                    round(ev.edge_iou_score, 4) if ev else "",
                    comp.reasoning,
                ]
            )

    report.output_files["report_json"] = str(json_path)
    report.output_files["report_csv"] = str(csv_path)


def run_batch(
    data_dir: str | Path = "data",
    outputs_dir: str | Path = "outputs",
) -> List[CaseInspectionReport]:
    """Discover and inspect all test cases in `data_dir` and save batch summary."""
    cases = discover_test_cases(data_dir)
    reports: List[CaseInspectionReport] = []
    for c in cases:
        reports.append(
            run_single_case(
                c.case_id, data_dir=data_dir, outputs_dir=outputs_dir, save_outputs=True
            )
        )

    out_root = Path(outputs_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    batch_summary = {
        "total_cases": len(reports),
        "cases": [r.to_dict()["summary"] | {"case_id": r.case_id} for r in reports],
    }
    with (out_root / "batch_summary.json").open("w", encoding="utf-8") as f:
        json.dump(batch_summary, f, indent=2)

    return reports


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="CAD-to-Real Assembly Inspection CLI")
    parser.add_argument("--data-dir", default="data", help="Dataset root directory")
    parser.add_argument("--outputs-dir", default="outputs", help="Output artifacts directory")
    parser.add_argument("--case", default=None, help="Optional single case_id to run")
    args = parser.parse_args(argv)

    if args.case:
        reports = [run_single_case(args.case, data_dir=args.data_dir, outputs_dir=args.outputs_dir)]
    else:
        reports = run_batch(data_dir=args.data_dir, outputs_dir=args.outputs_dir)

    for rep in reports:
        print(
            f"[{rep.case_id}] Expected={rep.expected_parts} Visible={rep.visible_parts} "
            f"Present={rep.present_count} Absent={rep.absent_count} "
            f"NotVisible={rep.not_visible_count} Uncertain={rep.uncertain_count} "
            f"Completeness={rep.verified_completeness_pct:.1f}% "
            f"Reg={rep.registration.method} ({rep.registration.reprojection_error:.2f}px)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
