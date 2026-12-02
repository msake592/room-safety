from __future__ import annotations

import cv2
import numpy as np
from pathlib import Path

from common import build_parser, load_image, output_path, print_saved, resolve_image_path, save_image


def run_harris(image_path_arg: Path) -> None:
    image_path = resolve_image_path(image_path_arg)
    image = load_image(image_path)
    annotated = image.copy()

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray_float = np.float32(gray)

    # Harris responds to regions where gradients vary strongly in two directions.
    response = cv2.cornerHarris(gray_float, blockSize=2, ksize=3, k=0.04)
    response = cv2.dilate(response, None)

    threshold = 0.01 * response.max()
    annotated[response > threshold] = (0, 0, 255)

    result_path = output_path(image_path, "harris_corners")
    save_image(result_path, annotated)
    print_saved(result_path)


def main() -> None:
    parser = build_parser("Run Harris corner detection on an image.")
    args = parser.parse_args()
    run_harris(args.image)


if __name__ == "__main__":
    main()
