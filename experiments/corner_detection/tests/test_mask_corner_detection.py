from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest


SCRIPT_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import mask_corner_detection as corners


def test_rectangular_binary_mask_returns_four_corners() -> None:
    mask = np.zeros((100, 100), dtype=np.uint8)
    mask[20:70, 10:80] = 255

    result = corners.extract_corner_candidates(mask, min_contour_area=100)

    assert len(result) == 1
    assert len(result[0]["corners"]) == 4
    assert all(corner["angle_degrees"] == pytest.approx(90.0) for corner in result[0]["corners"])
    assert all(corner["convexity"] == "convex" for corner in result[0]["corners"])


def test_circular_binary_mask_returns_polygon_candidates() -> None:
    mask = np.zeros((120, 120), dtype=np.uint8)
    cv2.circle(mask, (60, 60), 30, 255, -1)

    result = corners.extract_corner_candidates(
        mask,
        epsilon_ratio=0.04,
        min_contour_area=100,
    )

    assert len(result) == 1
    assert len(result[0]["corners"]) >= 4


def test_empty_mask_returns_no_contours() -> None:
    mask = np.zeros((80, 80), dtype=np.uint8)

    result = corners.extract_corner_candidates(mask, min_contour_area=100)

    assert result == []


def test_object_label_normalization_exact_labels() -> None:
    assert corners.normalize_object_category("coffee table") == "coffee_table"
    assert corners.normalize_object_category("desk") == "desk"


def test_object_label_normalization_ambiguous_combined_label() -> None:
    assert corners.normalize_object_category("cabinet dresser shelf") == "unknown_furniture"


def test_object_label_normalization_unknown_category() -> None:
    assert corners.normalize_object_category("ottoman") == "unknown_furniture"


def test_square_geometry_candidates_are_retained() -> None:
    polygon = np.array(
        [[[10, 10]], [[50, 10]], [[50, 50]], [[10, 50]]],
        dtype=np.int32,
    )

    result = corners.analyze_polygon_corners(
        polygon,
        polygon,
        corners.GeometryAnalysisConfig(min_adjacent_edge_length=10),
    )

    assert len(result) == 4
    assert all(corner["angle_degrees"] == pytest.approx(90.0) for corner in result)
    assert all(corner["convexity"] == "convex" for corner in result)
    assert all(corner["geometry_candidate_status"] == "retained" for corner in result)


def test_triangle_angles_are_calculated() -> None:
    polygon = np.array(
        [[[0, 0]], [[40, 0]], [[20, 30]]],
        dtype=np.int32,
    )

    result = corners.analyze_polygon_corners(
        polygon,
        polygon,
        corners.GeometryAnalysisConfig(min_adjacent_edge_length=1),
    )

    assert len(result) == 3
    assert sum(corner["angle_degrees"] for corner in result) == pytest.approx(180.0)
    assert all(corner["convexity"] == "convex" for corner in result)


def test_concave_polygon_reports_reflex_corner() -> None:
    polygon = np.array(
        [[[0, 0]], [[40, 0]], [[40, 40]], [[20, 20]], [[0, 40]]],
        dtype=np.int32,
    )

    result = corners.analyze_polygon_corners(
        polygon,
        polygon,
        corners.GeometryAnalysisConfig(min_adjacent_edge_length=1),
    )
    concave_corners = [corner for corner in result if corner["convexity"] == "concave"]

    assert len(concave_corners) == 1
    assert concave_corners[0]["angle_degrees"] == pytest.approx(270.0)
    assert concave_corners[0]["geometry_candidate_status"] == "filtered"
    assert "angle_above_maximum" in concave_corners[0]["filtering_reasons"]


def test_reversed_polygon_winding_preserves_convexity() -> None:
    polygon = np.array(
        [[[10, 10]], [[50, 10]], [[50, 50]], [[10, 50]]],
        dtype=np.int32,
    )

    forward = corners.analyze_polygon_corners(
        polygon,
        polygon,
        corners.GeometryAnalysisConfig(min_adjacent_edge_length=1),
    )
    reversed_result = corners.analyze_polygon_corners(
        polygon[::-1],
        polygon[::-1],
        corners.GeometryAnalysisConfig(min_adjacent_edge_length=1),
    )

    assert [corner["convexity"] for corner in forward] == ["convex"] * 4
    assert [corner["convexity"] for corner in reversed_result] == ["convex"] * 4


def test_duplicate_and_degenerate_vertices_are_handled() -> None:
    polygon = np.array(
        [[[0, 0]], [[40, 0]], [[40, 0]], [[40, 40]], [[0, 40]], [[0, 0]]],
        dtype=np.int32,
    )

    result = corners.analyze_polygon_corners(
        polygon,
        polygon,
        corners.GeometryAnalysisConfig(min_adjacent_edge_length=1),
    )

    assert len(result) == 4
    assert all(corner["angle_degrees"] == pytest.approx(90.0) for corner in result)


def test_degenerate_polygon_returns_indeterminate_geometry() -> None:
    polygon = np.array([[[5, 5]], [[5, 5]]], dtype=np.int32)

    result = corners.analyze_polygon_corners(
        polygon,
        polygon,
        corners.GeometryAnalysisConfig(),
    )

    assert len(result) == 1
    assert result[0]["angle_degrees"] is None
    assert result[0]["convexity"] == "indeterminate"
    assert "invalid_polygon" in result[0]["filtering_reasons"]


def test_roundness_estimate_uses_local_contour_points() -> None:
    previous = np.array([0.0, 0.0])
    current = np.array([50.0, 0.0])
    following = np.array([50.0, 50.0])
    arc = np.array(
        [
            [30, 0],
            [38, 1],
            [44, 4],
            [48, 9],
            [50, 16],
            [50, 25],
        ],
        dtype=np.float64,
    )

    estimate = corners.estimate_corner_roundness(
        arc,
        previous,
        current,
        following,
        corners.GeometryAnalysisConfig(
            roundness_window_points=5,
            roundness_min_support_points=5,
            roundness_noise_floor_pixels=0.5,
        ),
    )

    assert estimate is not None
    assert estimate > 0.03


def test_noisy_contour_does_not_force_roundness_estimate() -> None:
    previous = np.array([0.0, 0.0])
    current = np.array([50.0, 0.0])
    following = np.array([50.0, 50.0])
    noisy_corner = np.array(
        [[35, 0], [42, 0.2], [49, 0.3], [50, 0], [50.2, 7], [50, 14]],
        dtype=np.float64,
    )

    estimate = corners.estimate_corner_roundness(
        noisy_corner,
        previous,
        current,
        following,
        corners.GeometryAnalysisConfig(
            roundness_window_points=5,
            roundness_min_support_points=5,
            roundness_noise_floor_pixels=1.5,
        ),
    )

    assert estimate is None


def test_geometry_filtering_records_reasons_without_dropping_candidates() -> None:
    polygon = np.array(
        [[[0, 0]], [[4, 0]], [[4, 40]], [[0, 40]]],
        dtype=np.int32,
    )

    result = corners.analyze_polygon_corners(
        polygon,
        polygon,
        corners.GeometryAnalysisConfig(min_adjacent_edge_length=10),
    )

    assert len(result) == 4
    assert any(corner["geometry_candidate_status"] == "filtered" for corner in result)
    assert any("previous_edge_too_short" in corner["filtering_reasons"] for corner in result)
    assert any("next_edge_too_short" in corner["filtering_reasons"] for corner in result)


def test_clean_rectangular_mask_quality_is_acceptable() -> None:
    mask = np.zeros((100, 100), dtype=np.uint8)
    mask[20:70, 10:80] = 255
    contours = corners.extract_corner_candidates(mask, min_contour_area=100)

    quality = corners.assess_mask_quality(
        mask,
        bounding_box=[10, 20, 80, 70],
        contours=contours,
        validation_config=corners.ValidationConfig(),
    )

    assert quality["status"] == "acceptable"
    assert quality["metrics"]["significant_component_count"] == 1


def test_noisy_fragmented_mask_quality_needs_review_or_unreliable() -> None:
    mask = np.zeros((120, 120), dtype=np.uint8)
    mask[20:70, 20:70] = 255
    mask[5:15, 5:15] = 255
    mask[85:100, 85:100] = 255
    contours = corners.extract_corner_candidates(mask, min_contour_area=20)

    quality = corners.assess_mask_quality(
        mask,
        bounding_box=[0, 0, 110, 110],
        contours=contours,
        validation_config=corners.ValidationConfig(max_significant_components=1),
    )

    assert quality["status"] in {"review", "unreliable"}
    assert "multiple_mask_components" in quality["reasons"]


def test_mask_touching_image_boundary_is_reported() -> None:
    mask = np.zeros((80, 80), dtype=np.uint8)
    mask[30:80, 20:60] = 255
    contours = corners.extract_corner_candidates(mask, min_contour_area=100)

    quality = corners.assess_mask_quality(
        mask,
        bounding_box=[20, 30, 60, 79],
        contours=contours,
        validation_config=corners.ValidationConfig(boundary_margin_pixels=2),
    )

    assert quality["metrics"]["touches_image_boundary"] is True
    assert "mask_touches_image_boundary" in quality["reasons"]


def test_corner_boundary_proximity_is_preserved() -> None:
    proximity = corners.boundary_proximity(10, 79, (80, 100), margin_pixels=2)

    assert proximity["is_near_boundary"] is True
    assert proximity["boundary_edges"] == ["bottom"]


def test_candidate_validation_valid_and_rejected_candidates() -> None:
    valid_corner = {
        "x": 30,
        "y": 30,
        "geometry_candidate_status": "retained",
        "convexity": "convex",
    }
    rejected_corner = {
        "x": 30,
        "y": 30,
        "geometry_candidate_status": "retained",
        "convexity": "indeterminate",
    }
    acceptable_quality = {"status": "acceptable"}

    valid = corners.validate_corner_candidate(
        valid_corner,
        mask_quality=acceptable_quality,
        image_shape=(100, 100),
        validation_config=corners.ValidationConfig(),
    )
    rejected = corners.validate_corner_candidate(
        rejected_corner,
        mask_quality=acceptable_quality,
        image_shape=(100, 100),
        validation_config=corners.ValidationConfig(),
    )

    assert valid["candidate_validation_status"] == "valid_candidate"
    assert rejected["candidate_validation_status"] == "rejected_candidate"
    assert "indeterminate_corner_geometry" in rejected["candidate_validation_reasons"]


def test_candidate_validation_needs_review_near_boundary() -> None:
    corner = {
        "x": 1,
        "y": 30,
        "geometry_candidate_status": "retained",
        "convexity": "convex",
    }

    result = corners.validate_corner_candidate(
        corner,
        mask_quality={"status": "acceptable"},
        image_shape=(100, 100),
        validation_config=corners.ValidationConfig(boundary_margin_pixels=2),
    )

    assert result["candidate_validation_status"] == "needs_review"
    assert "near_image_boundary" in result["candidate_validation_reasons"]


def test_very_small_contours_are_filtered() -> None:
    mask = np.zeros((80, 80), dtype=np.uint8)
    mask[5:8, 5:8] = 255

    result = corners.extract_corner_candidates(mask, min_contour_area=100)

    assert result == []


def test_multiple_disconnected_contours_are_preserved() -> None:
    mask = np.zeros((100, 100), dtype=np.uint8)
    mask[10:35, 10:35] = 255
    mask[55:90, 55:90] = 255

    result = corners.extract_corner_candidates(mask, min_contour_area=100)

    assert len(result) == 2
    assert all(len(contour["corners"]) == 4 for contour in result)


def test_invalid_mask_file_raises(tmp_path: Path) -> None:
    invalid_path = tmp_path / "invalid_mask.png"
    invalid_path.write_text("not an image", encoding="utf-8")

    with pytest.raises(ValueError, match="could not read mask"):
        corners.load_binary_mask(invalid_path)


def test_mismatched_mask_and_rgb_image_dimensions_raise() -> None:
    image = np.zeros((80, 80, 3), dtype=np.uint8)
    mask = np.zeros((60, 80), dtype=np.uint8)

    with pytest.raises(ValueError, match="dimensions must match"):
        corners.validate_image_mask_dimensions(image, mask)


def test_different_epsilon_ratios_change_polygon_detail() -> None:
    mask = np.zeros((120, 120), dtype=np.uint8)
    points = np.array(
        [[20, 20], [80, 20], [80, 45], [100, 45], [100, 95], [20, 95]],
        dtype=np.int32,
    )
    cv2.fillPoly(mask, [points], 255)

    detailed = corners.extract_corner_candidates(
        mask,
        epsilon_ratio=0.005,
        min_contour_area=100,
    )
    simplified = corners.extract_corner_candidates(
        mask,
        epsilon_ratio=0.20,
        min_contour_area=100,
    )

    assert len(detailed[0]["corners"]) > len(simplified[0]["corners"])


def test_json_serialization() -> None:
    mask = np.zeros((100, 100), dtype=np.uint8)
    mask[20:70, 10:80] = 255
    object_result = corners.build_object_result(
        corners.ObjectMetadata(
            object_id="furniture_001",
            object_label="coffee table",
            normalized_category="coffee_table",
            bounding_box=[10.0, 20.0, 80.0, 70.0],
            detection_confidence=0.91,
            mask_reference="table_mask.png",
        ),
        corners.extract_corner_candidates(mask, min_contour_area=100),
        mask_quality={"status": "acceptable", "metrics": {}, "reasons": []},
    )

    serialized = json.dumps({"objects": [object_result]})

    assert "coffee table" in serialized
    assert "angle_degrees" in serialized
    assert "geometry_candidate_status" in serialized
    assert "normalized_category" in serialized
    assert "mask_quality" in serialized


def test_object_metadata_is_preserved() -> None:
    object_result = corners.build_object_result(
        corners.ObjectMetadata(
            object_id="furniture_123",
            object_label="desk",
            normalized_category="desk",
            bounding_box=[1.0, 2.0, 3.0, 4.0],
            detection_confidence=0.75,
            mask_reference="/tmp/desk_mask.png",
        ),
        [],
    )

    assert object_result["object_id"] == "furniture_123"
    assert object_result["object_label"] == "desk"
    assert object_result["original_label"] == "desk"
    assert object_result["normalized_category"] == "desk"
    assert object_result["bounding_box"] == [1.0, 2.0, 3.0, 4.0]
    assert object_result["detection_confidence"] == 0.75
    assert object_result["segmentation_mask"]["reference"] == "/tmp/desk_mask.png"


def test_furniture_prompt_uses_existing_period_separated_format() -> None:
    assert corners.build_furniture_prompt() == (
        "table. coffee table. desk. cabinet. nightstand. dresser. shelf."
    )


def test_visualization_output_generation(tmp_path: Path) -> None:
    canvas = np.zeros((100, 100, 3), dtype=np.uint8)
    object_result = {
        "object_id": "furniture_001",
        "object_label": "desk",
        "normalized_category": "desk",
        "bounding_box": [10, 10, 70, 70],
        "mask_quality": {"status": "acceptable"},
        "geometry": {
            "contours": [
                {
                    "contour": [
                        {"x": 10, "y": 10},
                        {"x": 70, "y": 10},
                        {"x": 70, "y": 70},
                        {"x": 10, "y": 70},
                    ],
                    "corners": [
                        {
                            "x": 10,
                            "y": 10,
                            "angle_degrees": 90.0,
                            "convexity": "convex",
                            "roundness_estimate": None,
                            "candidate_validation_status": "valid_candidate",
                        },
                    ],
                }
            ]
        },
    }
    output_path = tmp_path / "visualization.png"

    corners.draw_object_geometry(canvas, object_result, show_angle_labels=False)
    assert cv2.imwrite(str(output_path), canvas)

    assert output_path.exists()
    assert output_path.stat().st_size > 0
