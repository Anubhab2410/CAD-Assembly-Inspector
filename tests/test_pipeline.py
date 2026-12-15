"""Unit & integration tests for the CAD-to-Real assembly inspection pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.pipeline.inspector import inspect_components
from src.pipeline.mask_extractor import extract_component_masks
from src.pipeline.models import ComponentStatus
from src.pipeline.registration import register_cad_to_real
from src.pipeline.runner import run_single_case
from src.pipeline.validator import discover_test_cases, validate_test_case
from tests.generate_mock_sample import generate_synthetic_case


def test_validator_catches_missing_and_mismatched_files(tmp_path: Path) -> None:
    case_dir = tmp_path / "BrokenCase"
    case_dir.mkdir()
    (case_dir / "Item_CAD.png").write_bytes(b"")
    cases = discover_test_cases(tmp_path)
    assert len(cases) == 1
    res = validate_test_case(cases[0])
    assert not res.is_valid
    assert any("Missing" in e for e in res.errors)

    # Create valid files except mismatched mask dimensions
    generate_synthetic_case(tmp_path / "MismatchCase", case_prefix="Mism")
    mask_path = tmp_path / "MismatchCase" / "Mism_Mask.png"
    small_mask = np.zeros((100, 100), dtype=np.uint8)
    cv2.imwrite(str(mask_path), small_mask)

    m_cases = discover_test_cases(tmp_path / "MismatchCase")
    m_res = validate_test_case(m_cases[0])
    assert not m_res.is_valid
    assert any("Dimension mismatch" in e for e in m_res.errors)


def test_mask_extractor_removes_single_pixel_artifacts_and_marks_not_visible(tmp_path: Path) -> None:
    info = generate_synthetic_case(tmp_path / "ArtifactCase", case_prefix="Art")
    mask_path = Path(info["files"]["mask"])
    map_path = Path(info["files"]["mapping"])

    # Inject a 1-pixel artifact label (value 99) into mask & mapping
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    mask[10:12, 10:12] = 99
    cv2.imwrite(str(mask_path), mask)
    with map_path.open("r", encoding="utf-8") as f:
        pm = json.load(f)
    pm["tiny_rendering_artifact"] = 99
    with map_path.open("w", encoding="utf-8") as f:
        json.dump(pm, f)

    cases = discover_test_cases(tmp_path / "ArtifactCase")
    val = validate_test_case(cases[0])
    assert val.is_valid
    comps, fg = extract_component_masks(val)
    by_name = {c.name: c for c in comps}

    assert not by_name["rear_nut_occluded"].visible
    assert not by_name["tiny_rendering_artifact"].visible
    assert by_name["housing_box"].visible
    assert by_name["hex_bolt_1"].visible
    assert np.count_nonzero(fg) > 0


def test_end_to_end_synthetic_inspection_and_outputs(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    out_root = tmp_path / "outputs"
    info = generate_synthetic_case(
        data_root / "TestCaseSynth",
        case_prefix="Synth01",
        absent_parts=("hex_bolt_2", "hex_bolt_4"),
        with_clean_reference=False,
    )

    report = run_single_case("TestCaseSynth", data_dir=data_root, outputs_dir=out_root)
    assert report.validation.is_valid
    assert report.registration.success
    assert report.expected_parts == 7
    assert report.not_visible_count == 1

    by_name = {c.name: c for c in report.components}
    gt = info["ground_truth"]
    for name, expected_status in gt.items():
        assert by_name[name].status.value == expected_status, (
            f"{name}: expected {expected_status}, got {by_name[name].status.value} "
            f"({by_name[name].reasoning})"
        )
        assert 0.0 <= by_name[name].confidence <= 1.0

    # Verify generated output images & reports
    assert Path(report.output_files["overlay_combined"]).exists()
    assert Path(report.output_files["overlay_present_only"]).exists()
    assert Path(report.output_files["overlay_absent_only"]).exists()
    assert Path(report.output_files["registration_diagnostic"]).exists()
    assert Path(report.output_files["report_json"]).exists()
    assert Path(report.output_files["report_csv"]).exists()
    cards = report.output_files.get("evidence_cards", "").split(";")
    assert len(cards) == 2
    for cp in cards:
        assert Path(cp).exists()


def test_synthetic_inspection_with_clean_reference(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    out_root = tmp_path / "outputs"
    info = generate_synthetic_case(
        data_root / "TestCaseRef",
        case_prefix="Ref01",
        absent_parts=("hex_bolt_3",),
        with_clean_reference=True,
    )

    report = run_single_case("TestCaseRef", data_dir=data_root, outputs_dir=out_root)
    assert report.registration.success
    by_name = {c.name: c for c in report.components}
    for name, expected_status in info["ground_truth"].items():
        assert by_name[name].status.value == expected_status


def test_registration_failure_triggers_uncertain_safety_rule(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    generate_synthetic_case(
        data_root / "IncompatibleView",
        case_prefix="BadView",
        incompatible_real=True,
    )
    cases = discover_test_cases(data_root)
    val = validate_test_case(cases[0])
    comps, fg = extract_component_masks(val)
    cad_bgr = cv2.imread(str(val.files.cad_path))
    real_bgr = cv2.imread(str(val.files.real_path))

    reg = register_cad_to_real(cad_bgr, real_bgr, fg)
    assert not reg.success
    inspected = inspect_components(comps, cad_bgr, real_bgr, reg)
    for item in inspected:
        if item.name == "rear_nut_occluded":
            assert item.status == ComponentStatus.NOT_VISIBLE
        else:
            assert item.status == ComponentStatus.UNCERTAIN


def test_real_dataset_in_data_dir_if_present() -> None:
    data_dir = Path("data")
    cases = discover_test_cases(data_dir)
    if not cases:
        pytest.skip("No real dataset placed in ./data/")

    val = validate_test_case(cases[0])
    assert val.is_valid
    report = run_single_case(cases[0].case_id, data_dir="data", outputs_dir="outputs")
    assert report.registration.success
    by_name = {c.name: c for c in report.components}
    # Verified ground truth on BG_00.png / FG_00.png: top two M8 bolts absent, bottom two + edge M10 present
    if "Bolts_M8_1" in by_name and "Bolts_M8_2" in by_name:
        assert by_name["Bolts_M8_1"].status == ComponentStatus.ABSENT
        assert by_name["Bolts_M8_2"].status == ComponentStatus.ABSENT
        assert by_name["Bolts_M8_3"].status == ComponentStatus.PRESENT
        assert by_name["Bolts_M8_4"].status == ComponentStatus.PRESENT
