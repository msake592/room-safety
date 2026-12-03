from __future__ import annotations

import cv2
from pathlib import Path

from common import build_parser, load_image, output_path, print_saved, resolve_image_path, save_image


def run_contours(image_path_arg: Path, min_area: float) -> None:
    image_path = resolve_image_path(image_path_arg)
    image = load_image(image_path)
    annotated = image.copy()

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, threshold1=75, threshold2=150)

    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    for contour in contours:
        area = cv2.contourArea(contour)
        if area < min_area:
            continue

        perimeter = cv2.arcLength(contour, closed=True)
        epsilon = 0.02 * perimeter
        polygon = cv2.approxPolyDP(contour, epsilon, closed=True)

        cv2.polylines(annotated, [polygon], isClosed=True, color=(255, 0, 0), thickness=2)

        for point in polygon:
            x, y = point.ravel()
            cv2.circle(annotated, (int(x), int(y)), radius=5, color=(0, 0, 255), thickness=-1)

    result_path = output_path(image_path, "contour_polygons")
    save_image(result_path, annotated)
    print_saved(result_path)


def main() -> None:
    parser = build_parser("Run contour detection and polygon approximation on an image.")
    parser.add_argument(
        "--min-area",
        type=float,
        default=500.0,
        help="Minimum contour area to keep. Increase this to reduce small noisy detections.",
    )
    args = parser.parse_args()
    run_contours(args.image, args.min_area)


if __name__ == "__main__":
    main()
