from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


EXPERIMENT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = EXPERIMENT_ROOT / "results"


def build_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--image",
        required=True,
        type=Path,
        help="Path to the input image. Relative paths are resolved from the current working directory.",
    )
    return parser


def resolve_image_path(image_path: Path) -> Path:
    resolved_path = image_path.expanduser().resolve()

    if not resolved_path.exists():
        raise FileNotFoundError(f"Input image does not exist: {resolved_path}")

    if not resolved_path.is_file():
        raise ValueError(f"Input path is not a file: {resolved_path}")

    return resolved_path


def load_image(image_path: Path) -> np.ndarray:
    resolved_path = resolve_image_path(image_path)
    image = cv2.imread(str(resolved_path), cv2.IMREAD_COLOR)

    if image is None:
        raise ValueError(f"OpenCV could not read the image: {resolved_path}")

    return image


def output_path(image_path: Path, suffix: str) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    return RESULTS_DIR / f"{image_path.stem}_{suffix}.png"


def save_image(path: Path, image: np.ndarray) -> None:
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Failed to write output image: {path}")


def print_saved(path: Path) -> None:
    print(f"Saved result to: {path}")
