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


class FakeTokenizer:
    """Boşlukla ayrılmış sözcükleri tek token sayan basit tokenizer."""

    def __call__(self, text: str, return_offsets_mapping: bool = False) -> dict:
        import re

        offsets = [(0, 0)]
        ids = [101]

        for match in re.finditer(r"[^\s.]+|\.", text):
            offsets.append((match.start(), match.end()))
            ids.append(1000 + len(ids))

        offsets.append((0, 0))
        ids.append(102)

        return {"input_ids": ids, "offset_mapping": offsets}


def test_split_prompt_phrases_returns_text_and_char_spans() -> None:
    prompt = "table. coffee table. desk."

    phrases = service.split_prompt_phrases(prompt)

    assert [phrase for phrase, _, _ in phrases] == ["table", "coffee table", "desk"]
    for phrase, start, end in phrases:
        assert prompt[start:end] == phrase


def test_build_phrase_token_map_maps_each_phrase_to_its_tokens() -> None:
    prompt = "table. coffee table. desk."
    tokenizer = FakeTokenizer()
    expected_ids = torch.tensor(tokenizer(prompt)["input_ids"])

    token_map = service.build_phrase_token_map(tokenizer, prompt, expected_ids)

    assert token_map == {"table": [1], "coffee table": [3, 4], "desk": [6]}


def test_build_phrase_token_map_is_empty_when_tokenization_differs() -> None:
    token_map = service.build_phrase_token_map(
        FakeTokenizer(),
        "table. desk.",
        torch.tensor([101, 5, 102]),
    )

    assert token_map == {}


def test_resolve_phrase_labels_picks_single_best_phrase_per_box() -> None:
    token_map = {"cabinet": [1], "dresser": [3], "shelf": [5]}
    # Üç kutu; her biri birden fazla ifadeyi eşik üstüne çıkarıyor.
    probabilities = torch.zeros((3, 8))
    probabilities[0, [1, 3, 5]] = torch.tensor([0.40, 0.30, 0.35])
    probabilities[1, [1, 3, 5]] = torch.tensor([0.20, 0.22, 0.45])
    probabilities[2, [1, 3, 5]] = torch.tensor([0.30, 0.30, 0.30])

    labels, scores = service.resolve_phrase_labels(probabilities, token_map)

    assert labels == ["cabinet", "shelf", "cabinet"]  # eşitlikte ilk ifade
    assert scores == pytest.approx([0.40, 0.45, 0.30])


def test_resolve_phrase_labels_averages_multi_token_phrases() -> None:
    token_map = {"table": [1], "coffee table": [3, 4]}
    probabilities = torch.zeros((1, 6))
    probabilities[0, [1, 3, 4]] = torch.tensor([0.30, 0.40, 0.40])

    labels, _ = service.resolve_phrase_labels(probabilities, token_map)

    assert labels == ["coffee table"]


def test_extract_detections_prefers_resolved_phrase_labels() -> None:
    results = {
        "boxes": torch.tensor([[10.0, 10.0, 60.0, 60.0]]),
        "scores": torch.tensor([0.5]),
        "text_labels": ["cabinet dresser shelf"],
        "phrase_labels": ["cabinet"],
    }

    _, _, labels = service.extract_detections(
        grounding_results=results,
        minimum_score=0.3,
        nms_iou_threshold=0.5,
        image_size=(100, 100),
    )

    assert labels == ["cabinet"]


def test_extract_detections_falls_back_to_merged_labels() -> None:
    results = {
        "boxes": torch.tensor([[10.0, 10.0, 60.0, 60.0]]),
        "scores": torch.tensor([0.5]),
        "text_labels": ["cabinet dresser shelf"],
    }

    _, _, labels = service.extract_detections(
        grounding_results=results,
        minimum_score=0.3,
        nms_iou_threshold=0.5,
        image_size=(100, 100),
    )

    assert labels == ["cabinet dresser shelf"]


def test_build_furniture_detections_adds_category_fields() -> None:
    furniture = service.build_furniture_detections(
        boxes=[[1.0, 2.0, 30.0, 40.0], [5.0, 5.0, 9.0, 9.0]],
        scores=[0.8, 0.4],
        labels=["coffee table", "cabinet dresser shelf"],
    )

    assert [item["canonical_label"] for item in furniture] == [
        "coffee_table",
        "unknown_furniture",
    ]
    assert furniture[0]["display_label"] == "Coffee table"
    assert furniture[0]["box"] == [1.0, 2.0, 30.0, 40.0]


def test_build_furniture_detections_rejects_mismatched_lengths() -> None:
    with pytest.raises(ValueError):
        service.build_furniture_detections(boxes=[[0, 0, 1, 1]], scores=[], labels=[])


def test_furniture_overlay_is_drawn_and_saved(tmp_path) -> None:
    from PIL import Image

    risk = {
        "label": "coffee table",
        "display_label": "Coffee table",
        "risk_score": 75,
        "box": [5.0, 5.0, 50.0, 50.0],
        "corner_evidence": {"sharp_corners": [{"x": 10, "y": 10}]},
    }
    plain = tmp_path / "plain.jpg"
    marked = tmp_path / "marked.jpg"
    image = Image.new("RGB", (64, 64), "white")

    service.save_unmodified_result(image, plain)
    service.save_unmodified_result(image, marked, [risk])

    assert plain.read_bytes() != marked.read_bytes()
    assert image.getpixel((10, 10)) == (255, 255, 255)  # orijinal görsel değişmez
