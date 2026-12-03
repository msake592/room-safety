from __future__ import annotations

import cv2
from pathlib import Path

from common import build_parser, load_image, output_path, print_saved, resolve_image_path, save_image


def run_canny(image_path_arg: Path) -> None:
    image_path = resolve_image_path(image_path_arg)
    image = load_image(image_path)

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # Canny highlights strong intensity changes, which often correspond to object boundaries.
    edges = cv2.Canny(blurred, threshold1=75, threshold2=150)

    result_path = output_path(image_path, "canny_edges")
    save_image(result_path, edges)
    print_saved(result_path)


def main() -> None:
    parser = build_parser("Run Canny edge detection on an image.")
    args = parser.parse_args()
    run_canny(args.image)


if __name__ == "__main__":
    main()
