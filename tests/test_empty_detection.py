from __future__ import annotations

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")

import torch

from app.services import image_analysis_service as service


def test_extract_detections_returns_empty_result_when_nothing_found() -> None:
    results = {
        "boxes": torch.zeros((0, 4)),
        "scores": torch.zeros((0,)),
        "text_labels": [],
    }

    boxes, scores, labels = service.extract_detections(
        grounding_results=results,
        minimum_score=0.3,
        nms_iou_threshold=0.5,
        image_size=(100, 100),
    )

    assert (boxes, scores, labels) == ([], [], [])


def test_save_unmodified_result_writes_jpeg(tmp_path) -> None:
    from PIL import Image

    output = tmp_path / "nested" / "result.jpg"
    service.save_unmodified_result(Image.new("RGB", (8, 8), "white"), output)

    assert output.is_file()
