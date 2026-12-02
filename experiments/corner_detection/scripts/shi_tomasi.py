from __future__ import annotations

import cv2
from pathlib import Path

from common import build_parser, load_image, output_path, print_saved, resolve_image_path, save_image


def run_shi_tomasi(image_path_arg: Path) -> None:
    image_path = resolve_image_path(image_path_arg)
    image = load_image(image_path)
    annotated = image.copy()

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Shi-Tomasi returns strong 2D feature points, not confirmed physical hazards.
    corners = cv2.goodFeaturesToTrack(
        gray,
        maxCorners=200,
        qualityLevel=0.01,
        minDistance=10,
        blockSize=3,
    )

    if corners is not None:
        for corner in corners:
            x, y = corner.ravel()
            cv2.circle(annotated, (int(x), int(y)), radius=4, color=(0, 255, 0), thickness=-1)

    result_path = output_path(image_path, "shi_tomasi_corners")
    save_image(result_path, annotated)
    print_saved(result_path)


def main() -> None:
    parser = build_parser("Run Shi-Tomasi corner detection on an image.")
    args = parser.parse_args()
    run_shi_tomasi(args.image)


if __name__ == "__main__":
    main()
