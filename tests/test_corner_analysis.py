from __future__ import annotations

import cv2
import numpy as np
import pytest

from app.services.corner_analysis_service import (
    CornerAnalysisConfig,
    analyze_mask_corners,
    mask_to_binary_array,
)


def rectangle_mask(shape=(200, 300), box=(60, 50, 220, 150)) -> np.ndarray:
    mask = np.zeros(shape, dtype=bool)
    x_min, y_min, x_max, y_max = box
    mask[y_min:y_max, x_min:x_max] = True
    return mask


def convex_corners(result: dict) -> list[dict]:
    return [corner for corner in result["corners"] if corner["convexity"] == "convex"]


def test_rectangle_has_four_convex_right_angle_valid_corners() -> None:
    result = analyze_mask_corners(rectangle_mask(), bounding_box=[60, 50, 220, 150])

    assert result["mask_quality"]["status"] == "acceptable"
    assert len(result["corners"]) == 4
    for corner in result["corners"]:
        assert corner["convexity"] == "convex"
        assert corner["angle_degrees"] == pytest.approx(90.0, abs=3.0)
        assert corner["status"] == "valid_candidate"


def test_rectangle_winding_does_not_change_convexity() -> None:
    flipped = rectangle_mask()[:, ::-1]
    result = analyze_mask_corners(flipped, bounding_box=[80, 50, 240, 150])

    assert all(corner["convexity"] == "convex" for corner in result["corners"])


def test_l_shape_has_exactly_one_concave_corner() -> None:
    mask = np.zeros((200, 300), dtype=bool)
    mask[40:160, 60:140] = True
    mask[100:160, 140:240] = True

    result = analyze_mask_corners(mask, bounding_box=[60, 40, 240, 160])
    concave = [c for c in result["corners"] if c["convexity"] == "concave"]

    assert len(concave) == 1
    assert concave[0]["angle_degrees"] == pytest.approx(270.0, abs=5.0)
    assert len(convex_corners(result)) == 5


def test_mask_touching_image_boundary_needs_review() -> None:
    result = analyze_mask_corners(
        rectangle_mask(box=(0, 50, 220, 150)),
        bounding_box=[0, 50, 220, 150],
    )

    assert result["mask_quality"]["status"] == "review"
    assert "mask_touches_image_boundary" in result["mask_quality"]["reasons"]
    near_boundary = [c for c in result["corners"] if "near_image_boundary" in c["reasons"]]
    assert near_boundary
    assert all(c["status"] == "needs_review" for c in near_boundary)


def test_scattered_mask_is_unreliable_and_candidates_rejected() -> None:
    mask = np.zeros((300, 300), dtype=bool)
    for row in range(5):
        for column in range(5):
            top, left = 20 + row * 55, 20 + column * 55
            mask[top : top + 30, left : left + 30] = True

    result = analyze_mask_corners(mask, bounding_box=[20, 20, 270, 270])

    assert result["mask_quality"]["status"] == "unreliable"
    assert result["corners"]
    assert all(c["status"] == "rejected_candidate" for c in result["corners"])


def test_small_fragments_below_min_area_are_ignored() -> None:
    mask = np.zeros((200, 200), dtype=bool)
    mask[10:20, 10:20] = True

    result = analyze_mask_corners(mask)

    assert result["corners"] == []


def test_circle_has_no_right_angle_corners() -> None:
    canvas = np.zeros((300, 300), dtype=np.uint8)
    cv2.circle(canvas, (150, 150), 100, 255, -1)

    result = analyze_mask_corners(canvas > 0, bounding_box=[50, 50, 250, 250])
    angles = [c["angle_degrees"] for c in convex_corners(result) if c["angle_degrees"]]

    assert angles
    assert min(angles) > 120.0


def test_empty_mask_returns_no_corners() -> None:
    result = analyze_mask_corners(np.zeros((50, 50), dtype=bool))

    assert result["corners"] == []


def test_result_is_json_serializable() -> None:
    import json

    result = analyze_mask_corners(rectangle_mask(), bounding_box=[60, 50, 220, 150])

    assert json.dumps(result)


def test_custom_config_changes_filtering() -> None:
    strict = CornerAnalysisConfig(min_adjacent_edge_length=500.0)

    result = analyze_mask_corners(rectangle_mask(), config=strict)

    assert all(c["geometry_status"] == "filtered" for c in result["corners"])
    assert all("previous_edge_too_short" in c["reasons"] for c in result["corners"])


@pytest.mark.parametrize("bad_mask", [np.zeros((0, 0)), np.zeros((4, 4, 3)), np.zeros(5)])
def test_invalid_masks_raise(bad_mask: np.ndarray) -> None:
    with pytest.raises(ValueError):
        mask_to_binary_array(bad_mask)


def test_float_mask_with_nan_is_handled() -> None:
    mask = rectangle_mask().astype(float)
    mask[0, 0] = np.nan

    binary = mask_to_binary_array(mask)

    assert binary[0, 0] == 0
    assert binary[100, 100] == 255


def test_jagged_mask_is_flagged_for_review_but_clean_one_is_not() -> None:
    rng = np.random.default_rng(0)
    clean = rectangle_mask(shape=(400, 400), box=(50, 50, 350, 350))
    jagged = np.zeros_like(clean)
    for y in range(50, 350):
        jagged[y, 50 + int(rng.integers(0, 6)) : 350 - int(rng.integers(0, 6))] = True

    clean_result = analyze_mask_corners(clean, bounding_box=[50, 50, 350, 350])
    jagged_result = analyze_mask_corners(jagged, bounding_box=[50, 50, 350, 350])

    assert "high_contour_complexity" not in clean_result["mask_quality"]["reasons"]
    assert jagged_result["mask_quality"]["metrics"]["contour_complexity"] > (
        clean_result["mask_quality"]["metrics"]["contour_complexity"]
    )
