from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np


EXPERIMENT_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = EXPERIMENT_ROOT.parents[1]
RESULTS_DIR = EXPERIMENT_ROOT / "results"
FURNITURE_LABELS = (
    "table",
    "coffee table",
    "desk",
    "cabinet",
    "nightstand",
    "dresser",
    "shelf",
)
DEFAULT_EPSILON_RATIO = 0.02
DEFAULT_MIN_CONTOUR_AREA = 500.0
DEFAULT_MIN_ADJACENT_EDGE_LENGTH = 8.0
DEFAULT_MIN_CORNER_ANGLE = 20.0
DEFAULT_MAX_CORNER_ANGLE = 160.0
DEFAULT_ROUNDNESS_WINDOW_POINTS = 9
DEFAULT_ROUNDNESS_MIN_SUPPORT_POINTS = 6
DEFAULT_ROUNDNESS_NOISE_FLOOR = 1.5
DEFAULT_MIN_MASK_FILL_RATIO = 0.15
DEFAULT_MAX_MASK_FILL_RATIO = 1.10
DEFAULT_MAX_SIGNIFICANT_COMPONENTS = 2
DEFAULT_UNRELIABLE_COMPONENTS = 4
DEFAULT_MAX_CONTOUR_COMPLEXITY = 0.25
DEFAULT_MAX_POLYGON_VERTICES_REVIEW = 12
DEFAULT_MAX_POLYGON_VERTICES_UNRELIABLE = 24
DEFAULT_BOUNDARY_MARGIN_PIXELS = 3

NORMALIZED_CATEGORY_BY_LABEL = {
    "table": "table",
    "coffee table": "coffee_table",
    "desk": "desk",
    "cabinet": "cabinet",
    "dresser": "dresser",
    "shelf": "shelf",
    "nightstand": "nightstand",
}


@dataclass(frozen=True)
class GeometryAnalysisConfig:
    min_adjacent_edge_length: float = DEFAULT_MIN_ADJACENT_EDGE_LENGTH
    min_corner_angle_degrees: float = DEFAULT_MIN_CORNER_ANGLE
    max_corner_angle_degrees: float = DEFAULT_MAX_CORNER_ANGLE
    roundness_window_points: int = DEFAULT_ROUNDNESS_WINDOW_POINTS
    roundness_min_support_points: int = DEFAULT_ROUNDNESS_MIN_SUPPORT_POINTS
    roundness_noise_floor_pixels: float = DEFAULT_ROUNDNESS_NOISE_FLOOR


@dataclass(frozen=True)
class ValidationConfig:
    min_mask_fill_ratio: float = DEFAULT_MIN_MASK_FILL_RATIO
    max_mask_fill_ratio: float = DEFAULT_MAX_MASK_FILL_RATIO
    max_significant_components: int = DEFAULT_MAX_SIGNIFICANT_COMPONENTS
    unreliable_components: int = DEFAULT_UNRELIABLE_COMPONENTS
    max_contour_complexity: float = DEFAULT_MAX_CONTOUR_COMPLEXITY
    max_polygon_vertices_review: int = DEFAULT_MAX_POLYGON_VERTICES_REVIEW
    max_polygon_vertices_unreliable: int = DEFAULT_MAX_POLYGON_VERTICES_UNRELIABLE
    boundary_margin_pixels: int = DEFAULT_BOUNDARY_MARGIN_PIXELS


@dataclass(frozen=True)
class ObjectMetadata:
    object_id: str
    object_label: str
    normalized_category: str | None = None
    bounding_box: list[float] | None = None
    detection_confidence: float | None = None
    mask_reference: str | None = None


def build_furniture_prompt(labels: tuple[str, ...] = FURNITURE_LABELS) -> str:
    return ". ".join(labels) + "."


def normalize_object_category(label: str | None) -> str:
    if label is None:
        return "unknown_furniture"

    cleaned = " ".join(label.lower().replace("_", " ").split())
    if cleaned in NORMALIZED_CATEGORY_BY_LABEL:
        return NORMALIZED_CATEGORY_BY_LABEL[cleaned]

    matched_categories = [
        normalized
        for phrase, normalized in NORMALIZED_CATEGORY_BY_LABEL.items()
        if phrase in cleaned.split(".")
    ]
    if len(set(matched_categories)) == 1:
        return matched_categories[0]

    token_matches = [
        normalized
        for phrase, normalized in NORMALIZED_CATEGORY_BY_LABEL.items()
        if phrase in cleaned
    ]
    if len(set(token_matches)) == 1:
        return token_matches[0]

    return "unknown_furniture"


def validation_config_payload(config: ValidationConfig) -> dict[str, Any]:
    return {
        "min_mask_fill_ratio": config.min_mask_fill_ratio,
        "max_mask_fill_ratio": config.max_mask_fill_ratio,
        "max_significant_components": config.max_significant_components,
        "unreliable_components": config.unreliable_components,
        "max_contour_complexity": config.max_contour_complexity,
        "max_polygon_vertices_review": config.max_polygon_vertices_review,
        "max_polygon_vertices_unreliable": config.max_polygon_vertices_unreliable,
        "boundary_margin_pixels": config.boundary_margin_pixels,
    }


def resolve_path(path: Path) -> Path:
    return path.expanduser().resolve()


def load_binary_mask(mask_path: Path) -> np.ndarray:
    resolved_path = resolve_path(mask_path)

    if not resolved_path.exists():
        raise FileNotFoundError(f"Mask file does not exist: {resolved_path}")

    if not resolved_path.is_file():
        raise ValueError(f"Mask path is not a file: {resolved_path}")

    mask = cv2.imread(str(resolved_path), cv2.IMREAD_UNCHANGED)

    if mask is None:
        raise ValueError(f"OpenCV could not read mask file: {resolved_path}")

    return mask


def validate_mask(mask: np.ndarray) -> None:
    if not isinstance(mask, np.ndarray):
        raise TypeError("Mask must be a NumPy array.")

    if mask.ndim not in (2, 3):
        raise ValueError("Mask must be a 2D array or a 3-channel image.")

    if mask.ndim == 3 and mask.shape[2] not in (1, 3, 4):
        raise ValueError("Mask image must have 1, 3, or 4 channels.")

    if mask.size == 0:
        raise ValueError("Mask must not be empty.")

    if not (
        np.issubdtype(mask.dtype, np.integer)
        or np.issubdtype(mask.dtype, np.bool_)
        or np.issubdtype(mask.dtype, np.floating)
    ):
        raise TypeError(f"Unsupported mask dtype: {mask.dtype}")


def mask_to_binary_array(mask: np.ndarray) -> np.ndarray:
    validate_mask(mask)

    if mask.ndim == 3:
        if mask.shape[2] == 4:
            mask = mask[:, :, 3]
        else:
            mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)

    binary_mask = np.asarray(mask)

    if np.issubdtype(binary_mask.dtype, np.floating):
        finite_mask = np.nan_to_num(binary_mask, nan=0.0, posinf=1.0, neginf=0.0)
        binary_mask = finite_mask > 0.0
    else:
        binary_mask = binary_mask > 0

    return binary_mask.astype(np.uint8) * 255


def load_rgb_image(image_path: Path) -> np.ndarray:
    resolved_path = resolve_path(image_path)

    if not resolved_path.exists():
        raise FileNotFoundError(f"Image file does not exist: {resolved_path}")

    image = cv2.imread(str(resolved_path), cv2.IMREAD_COLOR)

    if image is None:
        raise ValueError(f"OpenCV could not read image file: {resolved_path}")

    return image


def validate_image_mask_dimensions(image: np.ndarray, mask: np.ndarray) -> None:
    if image.shape[:2] != mask.shape[:2]:
        raise ValueError(
            "Image and mask dimensions must match: "
            f"image={image.shape[:2]}, mask={mask.shape[:2]}"
        )


def extract_external_contours(binary_mask: np.ndarray) -> list[np.ndarray]:
    validate_mask(binary_mask)

    if binary_mask.ndim != 2:
        raise ValueError("Contour extraction requires a 2D binary mask.")

    contours, _ = cv2.findContours(
        binary_mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    return list(contours)


def filter_contours_by_area(
    contours: list[np.ndarray],
    min_contour_area: float,
) -> list[tuple[np.ndarray, float]]:
    return [
        (contour, float(cv2.contourArea(contour)))
        for contour in contours
        if cv2.contourArea(contour) >= min_contour_area
    ]


def count_significant_components(
    binary_mask: np.ndarray,
    *,
    min_component_area: float,
) -> int:
    component_count, _, stats, _ = cv2.connectedComponentsWithStats(binary_mask, 8)
    return sum(
        1
        for component_index in range(1, component_count)
        if float(stats[component_index, cv2.CC_STAT_AREA]) >= min_component_area
    )


def mask_touches_image_boundary(
    binary_mask: np.ndarray,
    margin_pixels: int,
) -> bool:
    if binary_mask.size == 0:
        return False

    margin = max(0, int(margin_pixels))
    height, width = binary_mask.shape[:2]
    top = binary_mask[: margin + 1, :]
    bottom = binary_mask[max(0, height - margin - 1) :, :]
    left = binary_mask[:, : margin + 1]
    right = binary_mask[:, max(0, width - margin - 1) :]
    return any(np.any(edge > 0) for edge in (top, bottom, left, right))


def assess_mask_quality(
    binary_mask: np.ndarray,
    *,
    bounding_box: list[float] | None,
    contours: list[dict[str, Any]],
    validation_config: ValidationConfig,
) -> dict[str, Any]:
    validate_mask(binary_mask)
    if binary_mask.ndim != 2:
        raise ValueError("Mask quality assessment requires a 2D binary mask.")

    mask_area = float(np.count_nonzero(binary_mask))
    image_height, image_width = binary_mask.shape[:2]
    if bounding_box is not None:
        x1, y1, x2, y2 = bounding_box
        box_area = max(0.0, float(x2 - x1)) * max(0.0, float(y2 - y1))
    else:
        box_area = float(image_width * image_height)

    fill_ratio = mask_area / box_area if box_area > 0 else None
    significant_component_area = max(16.0, mask_area * 0.01)
    significant_components = count_significant_components(
        binary_mask,
        min_component_area=significant_component_area,
    )

    contour_point_count = sum(len(contour["contour"]) for contour in contours)
    polygon_vertex_count = sum(len(contour["corners"]) for contour in contours)
    contour_complexity = (
        contour_point_count / max(1.0, np.sqrt(mask_area))
        if contour_point_count > 0 and mask_area > 0
        else None
    )
    touches_boundary = mask_touches_image_boundary(
        binary_mask,
        validation_config.boundary_margin_pixels,
    )

    reasons: list[str] = []
    unreliable_reasons: list[str] = []

    if fill_ratio is None:
        unreliable_reasons.append("invalid_bounding_box_area")
    else:
        if fill_ratio < validation_config.min_mask_fill_ratio:
            reasons.append("low_mask_fill_ratio")
        if fill_ratio > validation_config.max_mask_fill_ratio:
            reasons.append("high_mask_fill_ratio")

    if significant_components > validation_config.unreliable_components:
        unreliable_reasons.append("too_many_mask_components")
    elif significant_components > validation_config.max_significant_components:
        reasons.append("multiple_mask_components")

    if (
        contour_complexity is not None
        and contour_complexity > validation_config.max_contour_complexity
    ):
        reasons.append("high_contour_complexity")

    if polygon_vertex_count > validation_config.max_polygon_vertices_unreliable:
        unreliable_reasons.append("excessive_polygon_complexity")
    elif polygon_vertex_count > validation_config.max_polygon_vertices_review:
        reasons.append("high_polygon_complexity")

    if touches_boundary:
        reasons.append("mask_touches_image_boundary")

    status = "acceptable"
    if reasons:
        status = "review"
    if unreliable_reasons:
        status = "unreliable"

    return {
        "status": status,
        "metrics": {
            "mask_area_pixels": mask_area,
            "bounding_box_area_pixels": box_area,
            "mask_fill_ratio": fill_ratio,
            "significant_component_count": significant_components,
            "contour_point_count": contour_point_count,
            "polygon_vertex_count": polygon_vertex_count,
            "contour_complexity": contour_complexity,
            "touches_image_boundary": touches_boundary,
        },
        "reasons": reasons + unreliable_reasons,
    }


def approximate_contour_polygon(
    contour: np.ndarray,
    epsilon_ratio: float,
) -> np.ndarray:
    if epsilon_ratio < 0:
        raise ValueError("epsilon_ratio must be greater than or equal to 0.")

    perimeter = cv2.arcLength(contour, closed=True)
    epsilon = epsilon_ratio * perimeter
    return cv2.approxPolyDP(contour, epsilon, closed=True)


def polygon_vertices(polygon: np.ndarray) -> list[dict[str, int]]:
    return [
        {"x": int(point[0][0]), "y": int(point[0][1])}
        for point in polygon
    ]


def _point_array(points: np.ndarray) -> np.ndarray:
    return np.asarray(points, dtype=np.float64).reshape((-1, 2))


def _deduplicate_cyclic_vertices(vertices: np.ndarray) -> np.ndarray:
    points = _point_array(vertices)
    if len(points) == 0:
        return points

    deduplicated = [points[0]]
    for point in points[1:]:
        if not np.allclose(point, deduplicated[-1]):
            deduplicated.append(point)

    if len(deduplicated) > 1 and np.allclose(deduplicated[0], deduplicated[-1]):
        deduplicated.pop()

    return np.asarray(deduplicated, dtype=np.float64)


def polygon_signed_area(vertices: np.ndarray) -> float:
    points = _deduplicate_cyclic_vertices(vertices)
    if len(points) < 3:
        return 0.0

    x_values = points[:, 0]
    y_values = points[:, 1]
    return float(
        0.5
        * np.sum(
            x_values * np.roll(y_values, -1)
            - np.roll(x_values, -1) * y_values
        )
    )


def _edge_length(point_a: np.ndarray, point_b: np.ndarray) -> float:
    return float(np.linalg.norm(point_b - point_a))


def _angle_degrees(previous: np.ndarray, current: np.ndarray, following: np.ndarray) -> float | None:
    incoming = previous - current
    outgoing = following - current
    incoming_length = np.linalg.norm(incoming)
    outgoing_length = np.linalg.norm(outgoing)

    if incoming_length == 0 or outgoing_length == 0:
        return None

    cosine = float(
        np.clip(
            np.dot(incoming, outgoing) / (incoming_length * outgoing_length),
            -1.0,
            1.0,
        )
    )
    return float(np.degrees(np.arccos(cosine)))


def _corner_convexity(
    previous: np.ndarray,
    current: np.ndarray,
    following: np.ndarray,
    polygon_area: float,
) -> str | None:
    if polygon_area == 0:
        return None

    edge_in = current - previous
    edge_out = following - current
    if np.linalg.norm(edge_in) == 0 or np.linalg.norm(edge_out) == 0:
        return None

    cross_z = float(edge_in[0] * edge_out[1] - edge_in[1] * edge_out[0])
    if cross_z == 0:
        return "indeterminate"

    # In image coordinates, positive signed area is clockwise because y grows down.
    is_convex = cross_z * polygon_area > 0
    return "convex" if is_convex else "concave"


def _nearest_contour_index(contour_points: np.ndarray, vertex: np.ndarray) -> int | None:
    if len(contour_points) == 0:
        return None

    distances = np.linalg.norm(contour_points - vertex, axis=1)
    return int(np.argmin(distances))


def _local_cyclic_points(points: np.ndarray, center_index: int, window_points: int) -> np.ndarray:
    if len(points) == 0:
        return points

    radius = max(1, int(window_points))
    indices = [(center_index + offset) % len(points) for offset in range(-radius, radius + 1)]
    return points[indices]


def _distance_to_segment(point: np.ndarray, segment_start: np.ndarray, segment_end: np.ndarray) -> float:
    segment = segment_end - segment_start
    segment_length_squared = float(np.dot(segment, segment))
    if segment_length_squared == 0:
        return float(np.linalg.norm(point - segment_start))

    t = float(np.clip(np.dot(point - segment_start, segment) / segment_length_squared, 0.0, 1.0))
    projection = segment_start + t * segment
    return float(np.linalg.norm(point - projection))


def estimate_corner_roundness(
    contour: np.ndarray,
    previous: np.ndarray,
    current: np.ndarray,
    following: np.ndarray,
    config: GeometryAnalysisConfig,
) -> float | None:
    contour_points = _point_array(contour)
    if len(contour_points) < config.roundness_min_support_points:
        return None

    nearest_index = _nearest_contour_index(contour_points, current)
    if nearest_index is None:
        return None

    local_points = _local_cyclic_points(
        contour_points,
        nearest_index,
        config.roundness_window_points,
    )
    if len(local_points) < config.roundness_min_support_points:
        return None

    adjacent_scale = min(
        _edge_length(previous, current),
        _edge_length(current, following),
    )
    if adjacent_scale <= 0:
        return None

    distances = np.array(
        [
            min(
                _distance_to_segment(point, current, previous),
                _distance_to_segment(point, current, following),
            )
            for point in local_points
        ],
        dtype=np.float64,
    )

    significant = distances[distances > config.roundness_noise_floor_pixels]
    if len(significant) < max(3, config.roundness_min_support_points // 2):
        return None

    # Normalize the 75th percentile deviation by adjacent edge scale. This keeps
    # isolated mask speckles from dominating while preserving a local arc signal.
    return float(np.percentile(significant, 75) / adjacent_scale)


def analyze_polygon_corners(
    polygon: np.ndarray,
    contour: np.ndarray,
    config: GeometryAnalysisConfig,
) -> list[dict[str, Any]]:
    vertices = _deduplicate_cyclic_vertices(polygon)
    polygon_area = polygon_signed_area(vertices)
    corner_results: list[dict[str, Any]] = []

    for corner_id, current in enumerate(vertices):
        result: dict[str, Any] = {
            "corner_id": corner_id,
            "x": int(round(current[0])),
            "y": int(round(current[1])),
            "angle_degrees": None,
            "convexity": None,
            "roundness_estimate": None,
            "geometry_candidate_status": "filtered",
            "filtering_reasons": [],
        }

        if len(vertices) < 3:
            result["convexity"] = "indeterminate"
            result["filtering_reasons"].append("invalid_polygon")
            corner_results.append(result)
            continue

        previous = vertices[(corner_id - 1) % len(vertices)]
        following = vertices[(corner_id + 1) % len(vertices)]
        previous_edge_length = _edge_length(previous, current)
        next_edge_length = _edge_length(current, following)
        result["previous_edge_length"] = previous_edge_length
        result["next_edge_length"] = next_edge_length

        base_angle = _angle_degrees(previous, current, following)
        convexity = _corner_convexity(previous, current, following, polygon_area)
        if base_angle is None:
            result["filtering_reasons"].append("degenerate_edge")
        else:
            angle = 360.0 - base_angle if convexity == "concave" else base_angle
            result["angle_degrees"] = angle

        result["convexity"] = convexity if convexity is not None else "indeterminate"
        result["roundness_estimate"] = estimate_corner_roundness(
            contour,
            previous,
            current,
            following,
            config,
        )

        if previous_edge_length < config.min_adjacent_edge_length:
            result["filtering_reasons"].append("previous_edge_too_short")
        if next_edge_length < config.min_adjacent_edge_length:
            result["filtering_reasons"].append("next_edge_too_short")
        angle = result["angle_degrees"]
        if angle is None:
            pass
        elif angle < config.min_corner_angle_degrees:
            result["filtering_reasons"].append("angle_below_minimum")
        elif angle > config.max_corner_angle_degrees:
            result["filtering_reasons"].append("angle_above_maximum")
        if result["convexity"] == "indeterminate":
            result["filtering_reasons"].append("indeterminate_convexity")

        if not result["filtering_reasons"]:
            result["geometry_candidate_status"] = "retained"

        corner_results.append(result)

    return corner_results


def boundary_proximity(
    x: int,
    y: int,
    image_shape: tuple[int, ...],
    margin_pixels: int,
) -> dict[str, Any]:
    height, width = image_shape[:2]
    margin = max(0, int(margin_pixels))
    distances = {
        "left": int(x),
        "right": int(width - 1 - x),
        "top": int(y),
        "bottom": int(height - 1 - y),
    }
    edges = [
        edge
        for edge, distance in distances.items()
        if distance <= margin
    ]
    return {
        "is_near_boundary": bool(edges),
        "boundary_edges": edges,
        "margin_pixels": margin,
        "distances_pixels": distances,
    }


def validate_corner_candidate(
    corner: dict[str, Any],
    *,
    mask_quality: dict[str, Any],
    image_shape: tuple[int, ...],
    validation_config: ValidationConfig,
) -> dict[str, Any]:
    reasons: list[str] = []
    rejection_reasons: list[str] = []

    if corner.get("geometry_candidate_status") != "retained":
        reasons.append("geometry_filtered")

    if mask_quality["status"] == "review":
        reasons.append("mask_quality_review")
    elif mask_quality["status"] == "unreliable":
        rejection_reasons.append("mask_quality_unreliable")

    proximity = boundary_proximity(
        int(corner["x"]),
        int(corner["y"]),
        image_shape,
        validation_config.boundary_margin_pixels,
    )
    if proximity["is_near_boundary"]:
        reasons.append("near_image_boundary")

    if corner.get("convexity") == "indeterminate":
        rejection_reasons.append("indeterminate_corner_geometry")

    if rejection_reasons:
        status = "rejected_candidate"
    elif reasons:
        status = "needs_review"
    else:
        status = "valid_candidate"

    return {
        "boundary_proximity": proximity,
        "candidate_validation_status": status,
        "candidate_validation_reasons": reasons + rejection_reasons,
    }


def apply_candidate_validation(
    contours: list[dict[str, Any]],
    *,
    mask_quality: dict[str, Any],
    image_shape: tuple[int, ...],
    validation_config: ValidationConfig,
) -> None:
    for contour in contours:
        for corner in contour["corners"]:
            corner.update(
                validate_corner_candidate(
                    corner,
                    mask_quality=mask_quality,
                    image_shape=image_shape,
                    validation_config=validation_config,
                )
            )


def extract_corner_candidates(
    mask: np.ndarray,
    *,
    epsilon_ratio: float = DEFAULT_EPSILON_RATIO,
    min_contour_area: float = DEFAULT_MIN_CONTOUR_AREA,
    geometry_config: GeometryAnalysisConfig | None = None,
) -> list[dict[str, Any]]:
    if geometry_config is None:
        geometry_config = GeometryAnalysisConfig()

    binary_mask = mask_to_binary_array(mask)
    contours = extract_external_contours(binary_mask)
    filtered_contours = filter_contours_by_area(contours, min_contour_area)

    contour_results: list[dict[str, Any]] = []

    for contour_id, (contour, area) in enumerate(filtered_contours):
        polygon = approximate_contour_polygon(contour, epsilon_ratio)
        corners = analyze_polygon_corners(polygon, contour, geometry_config)
        contour_results.append(
            {
                "contour_id": contour_id,
                "area": area,
                "contour": polygon_vertices(contour),
                "corners": corners,
            }
        )

    return contour_results


def build_object_result(
    metadata: ObjectMetadata,
    contours: list[dict[str, Any]],
    *,
    mask_quality: dict[str, Any] | None = None,
) -> dict[str, Any]:
    normalized_category = (
        metadata.normalized_category
        if metadata.normalized_category is not None
        else normalize_object_category(metadata.object_label)
    )
    result: dict[str, Any] = {
        "object_id": metadata.object_id,
        "object_label": metadata.object_label,
        "original_label": metadata.object_label,
        "normalized_category": normalized_category,
        "bounding_box": metadata.bounding_box,
        "geometry": {
            "contours": contours,
        },
    }

    if metadata.detection_confidence is not None:
        result["detection_confidence"] = metadata.detection_confidence

    if metadata.mask_reference is not None:
        result["segmentation_mask"] = {
            "reference": metadata.mask_reference,
        }

    if mask_quality is not None:
        result["mask_quality"] = mask_quality

    return result


def create_mask_visualization(binary_mask: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(binary_mask, cv2.COLOR_GRAY2BGR)


def draw_object_geometry(
    canvas: np.ndarray,
    object_result: dict[str, Any],
    *,
    contour_color: tuple[int, int, int] = (255, 180, 0),
    polygon_color: tuple[int, int, int] = (0, 180, 255),
    valid_corner_color: tuple[int, int, int] = (180, 90, 20),
    review_corner_color: tuple[int, int, int] = (0, 160, 220),
    rejected_corner_color: tuple[int, int, int] = (150, 90, 170),
    show_angle_labels: bool = True,
) -> None:
    for contour_result in object_result["geometry"]["contours"]:
        contour_points = np.array(
            [[point["x"], point["y"]] for point in contour_result["contour"]],
            dtype=np.int32,
        ).reshape((-1, 1, 2))
        corner_points = np.array(
            [[point["x"], point["y"]] for point in contour_result["corners"]],
            dtype=np.int32,
        ).reshape((-1, 1, 2))

        cv2.drawContours(canvas, [contour_points], -1, contour_color, 2)
        cv2.polylines(canvas, [corner_points], True, polygon_color, 2)

        for point in contour_result["corners"]:
            origin = (point["x"], point["y"])
            validation_status = point.get("candidate_validation_status")
            if validation_status == "valid_candidate":
                color = valid_corner_color
                thickness = -1
            elif validation_status == "rejected_candidate":
                color = rejected_corner_color
                thickness = 2
            else:
                color = review_corner_color
                thickness = 2
            cv2.circle(canvas, origin, 5, color, thickness)

            angle = point.get("angle_degrees")
            label_parts = []
            if show_angle_labels and angle is not None:
                label_parts.append(f"{angle:.0f}deg")
            convexity = point.get("convexity")
            if show_angle_labels and convexity in {"convex", "concave"}:
                label_parts.append(convexity[:3])
            roundness = point.get("roundness_estimate")
            if show_angle_labels and roundness is not None:
                label_parts.append(f"r={roundness:.2f}")

            if label_parts:
                label = " ".join(label_parts)
                label_origin = (origin[0] + 7, max(12, origin[1] - 7))
                cv2.putText(
                    canvas,
                    label,
                    label_origin,
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.38,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    canvas,
                    label,
                    label_origin,
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.38,
                    color,
                    1,
                    cv2.LINE_AA,
                )

    label = object_result.get("normalized_category", object_result["object_label"])
    object_id = object_result["object_id"]
    quality_status = object_result.get("mask_quality", {}).get("status")
    box = object_result.get("bounding_box")

    if box is not None:
        text_origin = (int(box[0]), max(16, int(box[1]) - 8))
    else:
        all_corners = [
            point
            for contour in object_result["geometry"]["contours"]
            for point in contour["corners"]
        ]
        if not all_corners:
            return
        text_origin = (
            min(point["x"] for point in all_corners),
            max(16, min(point["y"] for point in all_corners) - 8),
        )

    cv2.putText(
        canvas,
        f"{object_id} {label}" + (f" mask:{quality_status}" if quality_status else ""),
        text_origin,
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        3,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"{object_id} {label}" + (f" mask:{quality_status}" if quality_status else ""),
        text_origin,
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (20, 20, 20),
        1,
        cv2.LINE_AA,
    )


def save_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2)


def output_paths(stem: str) -> tuple[Path, Path, Path]:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    return (
        RESULTS_DIR / f"{stem}_mask_corners.png",
        RESULTS_DIR / f"{stem}_mask_corners_objects",
        RESULTS_DIR / f"{stem}_mask_corners.json",
    )


def object_output_path(stem: str, object_id: str) -> Path:
    object_dir = RESULTS_DIR / f"{stem}_mask_corners_objects"
    object_dir.mkdir(parents=True, exist_ok=True)
    return object_dir / f"{stem}_{object_id}.png"


def run_existing_mask_mode(
    *,
    mask_path: Path,
    image_path: Path | None,
    epsilon_ratio: float,
    min_contour_area: float,
    geometry_config: GeometryAnalysisConfig,
    validation_config: ValidationConfig,
    show_angle_labels: bool,
    object_id: str,
    object_label: str,
    bounding_box: list[float] | None,
    detection_confidence: float | None,
) -> dict[str, Any]:
    mask = load_binary_mask(mask_path)
    binary_mask = mask_to_binary_array(mask)

    if image_path is None:
        canvas = create_mask_visualization(binary_mask)
        output_stem = resolve_path(mask_path).stem
    else:
        canvas = load_rgb_image(image_path)
        validate_image_mask_dimensions(canvas, binary_mask)
        output_stem = resolve_path(image_path).stem

    contours = extract_corner_candidates(
        binary_mask,
        epsilon_ratio=epsilon_ratio,
        min_contour_area=min_contour_area,
        geometry_config=geometry_config,
    )
    mask_quality = assess_mask_quality(
        binary_mask,
        bounding_box=bounding_box,
        contours=contours,
        validation_config=validation_config,
    )
    apply_candidate_validation(
        contours,
        mask_quality=mask_quality,
        image_shape=binary_mask.shape,
        validation_config=validation_config,
    )
    object_result = build_object_result(
        ObjectMetadata(
            object_id=object_id,
            object_label=object_label,
            normalized_category=normalize_object_category(object_label),
            bounding_box=bounding_box,
            detection_confidence=detection_confidence,
            mask_reference=str(resolve_path(mask_path)),
        ),
        contours,
        mask_quality=mask_quality,
    )
    payload = {
        "mode": "existing_mask",
        "epsilon_ratio": epsilon_ratio,
        "min_contour_area": min_contour_area,
        "geometry_analysis": {
            "min_adjacent_edge_length": geometry_config.min_adjacent_edge_length,
            "min_corner_angle_degrees": geometry_config.min_corner_angle_degrees,
            "max_corner_angle_degrees": geometry_config.max_corner_angle_degrees,
            "roundness_window_points": geometry_config.roundness_window_points,
            "roundness_min_support_points": geometry_config.roundness_min_support_points,
            "roundness_noise_floor_pixels": geometry_config.roundness_noise_floor_pixels,
        },
        "candidate_validation": validation_config_payload(validation_config),
        "objects": [object_result],
    }

    draw_object_geometry(canvas, object_result, show_angle_labels=show_angle_labels)
    image_output_path, object_dir, json_output_path = output_paths(output_stem)
    cv2.imwrite(str(image_output_path), canvas)
    object_canvas = canvas.copy() if image_path is not None else create_mask_visualization(binary_mask)
    if image_path is not None:
        object_canvas = load_rgb_image(image_path)
    draw_object_geometry(object_canvas, object_result, show_angle_labels=show_angle_labels)
    cv2.imwrite(str(object_output_path(output_stem, object_id)), object_canvas)
    save_json(json_output_path, payload)

    return {
        "payload": payload,
        "image_output_path": image_output_path,
        "object_output_dir": object_dir,
        "json_output_path": json_output_path,
    }


def _mask_tensor_to_numpy(mask_tensor: Any) -> np.ndarray:
    if hasattr(mask_tensor, "detach"):
        mask_tensor = mask_tensor.detach().cpu().numpy()

    mask = np.asarray(mask_tensor)

    while mask.ndim > 2:
        mask = mask[0]

    return mask


def run_pipeline_mode(
    *,
    image_path: Path,
    epsilon_ratio: float,
    min_contour_area: float,
    geometry_config: GeometryAnalysisConfig,
    validation_config: ValidationConfig,
    show_angle_labels: bool,
    box_threshold: float,
    text_threshold: float,
    min_score: float,
    nms_iou_threshold: float,
) -> dict[str, Any]:
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))

    from app.services import image_analysis_service as service

    resolved_image_path = service.resolve_image_path(service.get_repo_root(), image_path)
    image = service.load_image(resolved_image_path)
    device = service.get_device()
    prompt = build_furniture_prompt()

    grounding_processor, grounding_model = service.get_grounding_dino(device)
    grounding_results = service.run_grounding_dino(
        image=image,
        text_prompt=prompt,
        box_threshold=box_threshold,
        text_threshold=text_threshold,
        processor=grounding_processor,
        model=grounding_model,
        device=device,
    )
    boxes, scores, labels = service.extract_detections(
        grounding_results=grounding_results,
        minimum_score=min_score,
        nms_iou_threshold=nms_iou_threshold,
        image_size=image.size,
    )
    if not boxes:
        raise RuntimeError("Grounding DINO minimum skor üzerinde nesne bulamadı.")

    sam_processor, sam_model = service.get_sam2(device)
    masks, _, _ = service.run_sam2(
        image=image,
        boxes=boxes,
        processor=sam_processor,
        model=sam_model,
        device=device,
    )

    image_array = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
    objects = []

    for index, (mask_tensor, box, score, label) in enumerate(
        zip(masks, boxes, scores, labels),
        start=1,
    ):
        mask = _mask_tensor_to_numpy(mask_tensor)
        contours = extract_corner_candidates(
            mask,
            epsilon_ratio=epsilon_ratio,
            min_contour_area=min_contour_area,
            geometry_config=geometry_config,
        )
        binary_mask = mask_to_binary_array(mask)
        bounding_box = [float(value) for value in box]
        mask_quality = assess_mask_quality(
            binary_mask,
            bounding_box=bounding_box,
            contours=contours,
            validation_config=validation_config,
        )
        apply_candidate_validation(
            contours,
            mask_quality=mask_quality,
            image_shape=binary_mask.shape,
            validation_config=validation_config,
        )
        object_result = build_object_result(
            ObjectMetadata(
                object_id=f"furniture_{index:03d}",
                object_label=str(label),
                normalized_category=normalize_object_category(str(label)),
                bounding_box=bounding_box,
                detection_confidence=float(score),
                mask_reference="SAM2 in-memory mask",
            ),
            contours,
            mask_quality=mask_quality,
        )
        objects.append(object_result)
        draw_object_geometry(
            image_array,
            object_result,
            show_angle_labels=show_angle_labels,
        )

    payload = {
        "mode": "room_safety_pipeline",
        "image_path": str(resolved_image_path),
        "prompt": prompt,
        "epsilon_ratio": epsilon_ratio,
        "min_contour_area": min_contour_area,
        "geometry_analysis": {
            "min_adjacent_edge_length": geometry_config.min_adjacent_edge_length,
            "min_corner_angle_degrees": geometry_config.min_corner_angle_degrees,
            "max_corner_angle_degrees": geometry_config.max_corner_angle_degrees,
            "roundness_window_points": geometry_config.roundness_window_points,
            "roundness_min_support_points": geometry_config.roundness_min_support_points,
            "roundness_noise_floor_pixels": geometry_config.roundness_noise_floor_pixels,
        },
        "candidate_validation": validation_config_payload(validation_config),
        "objects": objects,
    }
    image_output_path, object_dir, json_output_path = output_paths(resolved_image_path.stem)
    cv2.imwrite(str(image_output_path), image_array)
    for object_result in objects:
        object_canvas = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
        draw_object_geometry(
            object_canvas,
            object_result,
            show_angle_labels=show_angle_labels,
        )
        cv2.imwrite(
            str(object_output_path(resolved_image_path.stem, object_result["object_id"])),
            object_canvas,
        )
    save_json(json_output_path, payload)

    return {
        "payload": payload,
        "image_output_path": image_output_path,
        "object_output_dir": object_dir,
        "json_output_path": json_output_path,
    }


def parse_bounding_box(raw_box: str | None) -> list[float] | None:
    if raw_box is None:
        return None

    values = [float(value.strip()) for value in raw_box.split(",")]

    if len(values) != 4:
        raise argparse.ArgumentTypeError("--bounding-box must contain x1,y1,x2,y2")

    return values


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Extract geometric corner candidates from segmentation masks.",
    )
    subparsers = parser.add_subparsers(dest="mode", required=True)

    mask_parser = subparsers.add_parser("mask", help="Use an existing binary mask.")
    mask_parser.add_argument("--mask", required=True, type=Path)
    mask_parser.add_argument("--image", type=Path)
    mask_parser.add_argument("--object-id", default="furniture_001")
    mask_parser.add_argument("--object-label", default="furniture")
    mask_parser.add_argument("--bounding-box")
    mask_parser.add_argument("--detection-confidence", type=float)

    pipeline_parser = subparsers.add_parser(
        "pipeline",
        help="Reuse the existing Room Safety Grounding DINO + SAM2 pipeline.",
    )
    pipeline_parser.add_argument("--image", required=True, type=Path)
    pipeline_parser.add_argument("--box-threshold", type=float, default=0.20)
    pipeline_parser.add_argument("--text-threshold", type=float, default=0.10)
    pipeline_parser.add_argument("--min-score", type=float, default=0.30)
    pipeline_parser.add_argument("--nms-iou-threshold", type=float, default=0.50)

    for mode_parser in (mask_parser, pipeline_parser):
        mode_parser.add_argument(
            "--epsilon-ratio",
            type=float,
            default=DEFAULT_EPSILON_RATIO,
            help="Douglas-Peucker epsilon as a ratio of contour perimeter.",
        )
        mode_parser.add_argument(
            "--min-area",
            type=float,
            default=DEFAULT_MIN_CONTOUR_AREA,
            help="Minimum external contour area to keep.",
        )
        mode_parser.add_argument(
            "--min-adjacent-edge-length",
            type=float,
            default=DEFAULT_MIN_ADJACENT_EDGE_LENGTH,
            help="Minimum length in pixels for both polygon edges adjacent to a candidate corner.",
        )
        mode_parser.add_argument(
            "--min-corner-angle",
            type=float,
            default=DEFAULT_MIN_CORNER_ANGLE,
            help="Minimum interior angle in degrees for retaining a geometry candidate.",
        )
        mode_parser.add_argument(
            "--max-corner-angle",
            type=float,
            default=DEFAULT_MAX_CORNER_ANGLE,
            help="Maximum interior angle in degrees for retaining a geometry candidate.",
        )
        mode_parser.add_argument(
            "--roundness-window-points",
            type=int,
            default=DEFAULT_ROUNDNESS_WINDOW_POINTS,
            help="Contour points to inspect on each side of a polygon vertex for roundness estimation.",
        )
        mode_parser.add_argument(
            "--roundness-min-support-points",
            type=int,
            default=DEFAULT_ROUNDNESS_MIN_SUPPORT_POINTS,
            help="Minimum local contour support points required before reporting roundness.",
        )
        mode_parser.add_argument(
            "--roundness-noise-floor",
            type=float,
            default=DEFAULT_ROUNDNESS_NOISE_FLOOR,
            help="Minimum local contour deviation in pixels before roundness is considered reliable.",
        )
        mode_parser.add_argument(
            "--min-mask-fill-ratio",
            type=float,
            default=DEFAULT_MIN_MASK_FILL_RATIO,
            help="Minimum mask-to-box area ratio before mask quality needs review.",
        )
        mode_parser.add_argument(
            "--max-mask-fill-ratio",
            type=float,
            default=DEFAULT_MAX_MASK_FILL_RATIO,
            help="Maximum mask-to-box area ratio before mask quality needs review.",
        )
        mode_parser.add_argument(
            "--max-significant-components",
            type=int,
            default=DEFAULT_MAX_SIGNIFICANT_COMPONENTS,
            help="Component count above this value marks mask quality for review.",
        )
        mode_parser.add_argument(
            "--unreliable-components",
            type=int,
            default=DEFAULT_UNRELIABLE_COMPONENTS,
            help="Component count above this value marks mask quality unreliable.",
        )
        mode_parser.add_argument(
            "--max-contour-complexity",
            type=float,
            default=DEFAULT_MAX_CONTOUR_COMPLEXITY,
            help="Maximum contour-points-to-mask-scale ratio before review.",
        )
        mode_parser.add_argument(
            "--max-polygon-vertices-review",
            type=int,
            default=DEFAULT_MAX_POLYGON_VERTICES_REVIEW,
            help="Total polygon vertices above this value mark mask quality for review.",
        )
        mode_parser.add_argument(
            "--max-polygon-vertices-unreliable",
            type=int,
            default=DEFAULT_MAX_POLYGON_VERTICES_UNRELIABLE,
            help="Total polygon vertices above this value mark mask quality unreliable.",
        )
        mode_parser.add_argument(
            "--boundary-margin",
            type=int,
            default=DEFAULT_BOUNDARY_MARGIN_PIXELS,
            help="Pixel margin for marking corners and masks near image boundaries.",
        )
        mode_parser.add_argument(
            "--hide-angle-labels",
            action="store_true",
            help="Draw corner markers without angle, convexity, and roundness text labels.",
        )

    return parser


def main() -> None:
    args = build_parser().parse_args()
    geometry_config = GeometryAnalysisConfig(
        min_adjacent_edge_length=args.min_adjacent_edge_length,
        min_corner_angle_degrees=args.min_corner_angle,
        max_corner_angle_degrees=args.max_corner_angle,
        roundness_window_points=args.roundness_window_points,
        roundness_min_support_points=args.roundness_min_support_points,
        roundness_noise_floor_pixels=args.roundness_noise_floor,
    )
    validation_config = ValidationConfig(
        min_mask_fill_ratio=args.min_mask_fill_ratio,
        max_mask_fill_ratio=args.max_mask_fill_ratio,
        max_significant_components=args.max_significant_components,
        unreliable_components=args.unreliable_components,
        max_contour_complexity=args.max_contour_complexity,
        max_polygon_vertices_review=args.max_polygon_vertices_review,
        max_polygon_vertices_unreliable=args.max_polygon_vertices_unreliable,
        boundary_margin_pixels=args.boundary_margin,
    )

    if args.mode == "mask":
        result = run_existing_mask_mode(
            mask_path=args.mask,
            image_path=args.image,
            epsilon_ratio=args.epsilon_ratio,
            min_contour_area=args.min_area,
            geometry_config=geometry_config,
            validation_config=validation_config,
            show_angle_labels=not args.hide_angle_labels,
            object_id=args.object_id,
            object_label=args.object_label,
            bounding_box=parse_bounding_box(args.bounding_box),
            detection_confidence=args.detection_confidence,
        )
    else:
        result = run_pipeline_mode(
            image_path=args.image,
            epsilon_ratio=args.epsilon_ratio,
            min_contour_area=args.min_area,
            geometry_config=geometry_config,
            validation_config=validation_config,
            show_angle_labels=not args.hide_angle_labels,
            box_threshold=args.box_threshold,
            text_threshold=args.text_threshold,
            min_score=args.min_score,
            nms_iou_threshold=args.nms_iou_threshold,
        )

    print(f"Saved annotated image: {result['image_output_path']}")
    print(f"Saved per-object images under: {result['object_output_dir']}")
    print(f"Saved corner JSON: {result['json_output_path']}")


if __name__ == "__main__":
    main()
