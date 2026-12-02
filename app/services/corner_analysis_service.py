"""Segmentasyon maskelerinden 2B köşe adayları çıkarır.

Bu modül yalnızca NumPy/OpenCV kullanır ve model yüklemez; böylece birim
testlenebilir. Çıktı *görüntü uzayında* köşe adaylarıdır: fiziksel olarak sivri
olduklarını ya da tehlikeli olduklarını iddia etmez. Risk kararı, ileride kural
motorunda nesne türü ve bağlamla birleştirilerek verilir.

Algoritma `experiments/corner_detection/scripts/mask_corner_detection.py`
içindeki Stage 2–3.5 çekirdeğinin üretime uygun, CLI/çizim kodundan arındırılmış
halidir.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np


@dataclass(frozen=True)
class CornerAnalysisConfig:
    epsilon_ratio: float = 0.02
    min_contour_area: float = 500.0
    min_adjacent_edge_length: float = 8.0
    min_corner_angle_degrees: float = 20.0
    max_corner_angle_degrees: float = 160.0
    roundness_window_points: int = 9
    roundness_min_support_points: int = 6
    roundness_noise_floor_pixels: float = 1.5
    min_mask_fill_ratio: float = 0.15
    max_mask_fill_ratio: float = 1.10
    max_significant_components: int = 2
    unreliable_components: int = 4
    # contour_point_count / sqrt(mask_area). 0.25 (deney varsayılanı) gerçek SAM2
    # maskelerinde her maskeyi "review" yapıyordu: 6 örnek maskede temiz dolap
    # cepheleri 0.44–0.88, dağınık raf/masa maskeleri 3.0–3.5 çıktı. 1.5 bu iki
    # grubu ayırıyor ama örnek sayısı azdır; etiketli sette yeniden kalibre edin.
    max_contour_complexity: float = 1.5
    max_polygon_vertices_review: int = 12
    max_polygon_vertices_unreliable: int = 24
    boundary_margin_pixels: int = 3


DEFAULT_CONFIG = CornerAnalysisConfig()


def mask_to_binary_array(mask: np.ndarray) -> np.ndarray:
    """2B bool/int/float maskeyi OpenCV uyumlu 0/255 uint8 dizisine çevirir."""
    mask = np.asarray(mask)

    if mask.ndim != 2 or mask.size == 0:
        raise ValueError("Mask must be a non-empty 2D array.")

    if np.issubdtype(mask.dtype, np.floating):
        mask = np.nan_to_num(mask, nan=0.0, posinf=1.0, neginf=0.0)

    return (mask > 0).astype(np.uint8) * 255


def _points(values: np.ndarray) -> np.ndarray:
    return np.asarray(values, dtype=np.float64).reshape((-1, 2))


def _deduplicate_cyclic_vertices(vertices: np.ndarray) -> np.ndarray:
    points = _points(vertices)

    if len(points) == 0:
        return points

    kept = [points[0]]

    for point in points[1:]:
        if not np.allclose(point, kept[-1]):
            kept.append(point)

    if len(kept) > 1 and np.allclose(kept[0], kept[-1]):
        kept.pop()

    return np.asarray(kept, dtype=np.float64)


def polygon_signed_area(vertices: np.ndarray) -> float:
    points = _deduplicate_cyclic_vertices(vertices)

    if len(points) < 3:
        return 0.0

    x, y = points[:, 0], points[:, 1]
    return float(0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _edge_length(first: np.ndarray, second: np.ndarray) -> float:
    return float(np.linalg.norm(second - first))


def _angle_degrees(
    previous: np.ndarray,
    current: np.ndarray,
    following: np.ndarray,
) -> float | None:
    incoming = previous - current
    outgoing = following - current
    incoming_length = np.linalg.norm(incoming)
    outgoing_length = np.linalg.norm(outgoing)

    if incoming_length == 0 or outgoing_length == 0:
        return None

    cosine = np.clip(
        np.dot(incoming, outgoing) / (incoming_length * outgoing_length),
        -1.0,
        1.0,
    )
    return float(np.degrees(np.arccos(cosine)))


def _convexity(
    previous: np.ndarray,
    current: np.ndarray,
    following: np.ndarray,
    polygon_area: float,
) -> str:
    if polygon_area == 0:
        return "indeterminate"

    edge_in = current - previous
    edge_out = following - current

    if np.linalg.norm(edge_in) == 0 or np.linalg.norm(edge_out) == 0:
        return "indeterminate"

    cross_z = float(edge_in[0] * edge_out[1] - edge_in[1] * edge_out[0])

    if cross_z == 0:
        return "indeterminate"

    # Görüntü koordinatlarında y aşağı büyür; pozitif alan saat yönüdür.
    return "convex" if cross_z * polygon_area > 0 else "concave"


def _distance_to_segment(point: np.ndarray, start: np.ndarray, end: np.ndarray) -> float:
    segment = end - start
    length_squared = float(np.dot(segment, segment))

    if length_squared == 0:
        return float(np.linalg.norm(point - start))

    t = float(np.clip(np.dot(point - start, segment) / length_squared, 0.0, 1.0))
    return float(np.linalg.norm(point - (start + t * segment)))


def estimate_corner_roundness(
    contour: np.ndarray,
    previous: np.ndarray,
    current: np.ndarray,
    following: np.ndarray,
    config: CornerAnalysisConfig,
) -> float | None:
    """Köşe çevresindeki kontur sapmasından 0..~1 yuvarlaklık tahmini üretir.

    Güvenilir değilse `None` döner. Metrik bir yarıçap değil, yalnızca bir
    geometri tanısıdır.
    """
    contour_points = _points(contour)

    if len(contour_points) < config.roundness_min_support_points:
        return None

    nearest = int(np.argmin(np.linalg.norm(contour_points - current, axis=1)))
    radius = max(1, int(config.roundness_window_points))
    indices = [(nearest + offset) % len(contour_points) for offset in range(-radius, radius + 1)]
    local_points = contour_points[indices]

    if len(local_points) < config.roundness_min_support_points:
        return None

    scale = min(_edge_length(previous, current), _edge_length(current, following))

    if scale <= 0:
        return None

    distances = np.array(
        [
            min(
                _distance_to_segment(point, current, previous),
                _distance_to_segment(point, current, following),
            )
            for point in local_points
        ]
    )
    significant = distances[distances > config.roundness_noise_floor_pixels]

    if len(significant) < max(3, config.roundness_min_support_points // 2):
        return None

    return float(np.percentile(significant, 75) / scale)


def analyze_polygon_corners(
    polygon: np.ndarray,
    contour: np.ndarray,
    config: CornerAnalysisConfig,
) -> list[dict[str, Any]]:
    vertices = _deduplicate_cyclic_vertices(polygon)
    area = polygon_signed_area(vertices)
    corners: list[dict[str, Any]] = []

    for index, current in enumerate(vertices):
        corner: dict[str, Any] = {
            "x": int(round(current[0])),
            "y": int(round(current[1])),
            "angle_degrees": None,
            "convexity": "indeterminate",
            "roundness_estimate": None,
            "geometry_status": "filtered",
            "reasons": [],
        }

        if len(vertices) < 3:
            corner["reasons"].append("invalid_polygon")
            corners.append(corner)
            continue

        previous = vertices[(index - 1) % len(vertices)]
        following = vertices[(index + 1) % len(vertices)]
        previous_length = _edge_length(previous, current)
        next_length = _edge_length(current, following)

        convexity = _convexity(previous, current, following, area)
        base_angle = _angle_degrees(previous, current, following)
        corner["convexity"] = convexity

        if base_angle is None:
            corner["reasons"].append("degenerate_edge")
        else:
            corner["angle_degrees"] = (
                360.0 - base_angle if convexity == "concave" else base_angle
            )

        corner["roundness_estimate"] = estimate_corner_roundness(
            contour, previous, current, following, config
        )

        if previous_length < config.min_adjacent_edge_length:
            corner["reasons"].append("previous_edge_too_short")
        if next_length < config.min_adjacent_edge_length:
            corner["reasons"].append("next_edge_too_short")

        angle = corner["angle_degrees"]

        if angle is not None and angle < config.min_corner_angle_degrees:
            corner["reasons"].append("angle_below_minimum")
        elif angle is not None and angle > config.max_corner_angle_degrees:
            corner["reasons"].append("angle_above_maximum")

        if convexity == "indeterminate":
            corner["reasons"].append("indeterminate_convexity")

        if not corner["reasons"]:
            corner["geometry_status"] = "retained"

        corners.append(corner)

    return corners


def _touches_boundary(binary_mask: np.ndarray, margin: int) -> bool:
    margin = max(0, int(margin))
    height, width = binary_mask.shape[:2]
    edges = (
        binary_mask[: margin + 1, :],
        binary_mask[max(0, height - margin - 1) :, :],
        binary_mask[:, : margin + 1],
        binary_mask[:, max(0, width - margin - 1) :],
    )
    return any(bool(np.any(edge > 0)) for edge in edges)


def _count_significant_components(binary_mask: np.ndarray, min_area: float) -> int:
    count, _, stats, _ = cv2.connectedComponentsWithStats(binary_mask, 8)
    return sum(
        1 for index in range(1, count) if float(stats[index, cv2.CC_STAT_AREA]) >= min_area
    )


def assess_mask_quality(
    binary_mask: np.ndarray,
    *,
    bounding_box: list[float] | None,
    contour_point_count: int,
    polygon_vertex_count: int,
    config: CornerAnalysisConfig,
) -> dict[str, Any]:
    """Maskenin köşe analizi için güvenilirliğini sezgisel olarak değerlendirir."""
    mask_area = float(np.count_nonzero(binary_mask))
    height, width = binary_mask.shape[:2]

    if bounding_box is not None:
        x_min, y_min, x_max, y_max = bounding_box
        box_area = max(0.0, float(x_max - x_min)) * max(0.0, float(y_max - y_min))
    else:
        box_area = float(width * height)

    fill_ratio = mask_area / box_area if box_area > 0 else None
    components = _count_significant_components(binary_mask, max(16.0, mask_area * 0.01))
    complexity = (
        contour_point_count / max(1.0, float(np.sqrt(mask_area)))
        if contour_point_count > 0 and mask_area > 0
        else None
    )
    touches_boundary = _touches_boundary(binary_mask, config.boundary_margin_pixels)

    review: list[str] = []
    unreliable: list[str] = []

    if fill_ratio is None:
        unreliable.append("invalid_bounding_box_area")
    else:
        if fill_ratio < config.min_mask_fill_ratio:
            review.append("low_mask_fill_ratio")
        if fill_ratio > config.max_mask_fill_ratio:
            review.append("high_mask_fill_ratio")

    if components > config.unreliable_components:
        unreliable.append("too_many_mask_components")
    elif components > config.max_significant_components:
        review.append("multiple_mask_components")

    if complexity is not None and complexity > config.max_contour_complexity:
        review.append("high_contour_complexity")

    if polygon_vertex_count > config.max_polygon_vertices_unreliable:
        unreliable.append("excessive_polygon_complexity")
    elif polygon_vertex_count > config.max_polygon_vertices_review:
        review.append("high_polygon_complexity")

    if touches_boundary:
        review.append("mask_touches_image_boundary")

    status = "unreliable" if unreliable else "review" if review else "acceptable"

    return {
        "status": status,
        "reasons": review + unreliable,
        "metrics": {
            "mask_area_pixels": mask_area,
            "mask_fill_ratio": fill_ratio,
            "contour_complexity": complexity,
            "significant_component_count": int(components),
            "polygon_vertex_count": int(polygon_vertex_count),
            "touches_image_boundary": bool(touches_boundary),
        },
    }


def _boundary_edges(
    x: int,
    y: int,
    image_shape: tuple[int, ...],
    margin: int,
) -> list[str]:
    height, width = image_shape[:2]
    distances = {"left": x, "right": width - 1 - x, "top": y, "bottom": height - 1 - y}
    return [edge for edge, distance in distances.items() if distance <= margin]


def validate_corner(
    corner: dict[str, Any],
    *,
    mask_quality: dict[str, Any],
    image_shape: tuple[int, ...],
    config: CornerAnalysisConfig,
) -> tuple[str, list[str]]:
    """Aday durumunu döndürür: valid_candidate / needs_review / rejected_candidate."""
    review: list[str] = []
    rejected: list[str] = []

    if corner["geometry_status"] != "retained":
        review.append("geometry_filtered")

    if mask_quality["status"] == "review":
        review.append("mask_quality_review")
    elif mask_quality["status"] == "unreliable":
        rejected.append("mask_quality_unreliable")

    if _boundary_edges(corner["x"], corner["y"], image_shape, config.boundary_margin_pixels):
        review.append("near_image_boundary")

    if corner["convexity"] == "indeterminate":
        rejected.append("indeterminate_corner_geometry")

    status = "rejected_candidate" if rejected else "needs_review" if review else "valid_candidate"
    return status, review + rejected


def analyze_mask_corners(
    mask: np.ndarray,
    *,
    bounding_box: list[float] | None = None,
    config: CornerAnalysisConfig = DEFAULT_CONFIG,
) -> dict[str, Any]:
    """Tek bir nesne maskesinden köşe adaylarını ve maske kalitesini döndürür.

    Dönen `corners` listesindeki her eleman: x, y, angle_degrees, convexity,
    roundness_estimate, geometry_status, status, reasons. Sadece dış konturlar
    kullanılır; iç boşluklar yok sayılır.
    """
    binary_mask = mask_to_binary_array(mask)
    contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    corners: list[dict[str, Any]] = []
    contour_point_count = 0

    for contour in contours:
        if cv2.contourArea(contour) < config.min_contour_area:
            continue

        perimeter = cv2.arcLength(contour, closed=True)
        polygon = cv2.approxPolyDP(contour, config.epsilon_ratio * perimeter, closed=True)
        contour_point_count += len(contour)
        corners.extend(analyze_polygon_corners(polygon, contour, config))

    mask_quality = assess_mask_quality(
        binary_mask,
        bounding_box=bounding_box,
        contour_point_count=contour_point_count,
        polygon_vertex_count=len(corners),
        config=config,
    )

    for corner in corners:
        corner["status"], validation_reasons = validate_corner(
            corner,
            mask_quality=mask_quality,
            image_shape=binary_mask.shape,
            config=config,
        )
        corner["reasons"] = corner["reasons"] + [
            reason for reason in validation_reasons if reason not in corner["reasons"]
        ]

    return {"mask_quality": mask_quality, "corners": corners}
