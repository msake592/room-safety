from __future__ import annotations

import json

import numpy as np
import pytest

from app.risk_engine.engine import RiskEngine
from app.services.corner_analysis_service import CornerAnalysisConfig
from evaluation import run as evaluation_run
from evaluation.labels import box_iou, labeled_entries, validate_labels
from evaluation.metrics import (
    evaluate_predictions,
    match_boxes,
    predicted_corner_type,
    rescore_predictions,
    sweep_parameters,
)

BOX = [0.0, 0.0, 100.0, 100.0]


def gt_furniture(item_id="f1", category="coffee_table", box=None, corner_type="sharp", flag=True):
    return {
        "id": item_id,
        "category": category,
        "box": box or BOX,
        "corner_type": corner_type,
        "flag": flag,
        "notes": "",
    }


def pred_furniture(category="coffee_table", box=None, corners=None, mask_status="acceptable"):
    return {
        "label": category,
        "canonical_label": category,
        "score": 0.8,
        "box": box or BOX,
        "mask_quality": {"status": mask_status, "reasons": [], "metrics": {}},
        "corners": corners or [],
    }


def valid_corner(angle=90.0, roundness=0.02):
    return {
        "x": 5,
        "y": 5,
        "angle_degrees": angle,
        "convexity": "convex",
        "roundness_estimate": roundness,
        "geometry_status": "retained",
        "status": "valid_candidate",
        "reasons": [],
    }


@pytest.fixture
def engine() -> RiskEngine:
    return RiskEngine()


def predict(engine: RiskEngine, furniture: list[dict]) -> dict:
    return {"furniture": furniture, "risks": engine.evaluate_furniture(furniture)}


def entry(furniture=None, hazards=None, labeled=True) -> dict:
    return {"labeled": labeled, "furniture": furniture or [], "hazards": hazards or []}


# --- etiket doğrulama ---------------------------------------------------------


def test_box_iou_basics() -> None:
    assert box_iou(BOX, BOX) == pytest.approx(1.0)
    assert box_iou(BOX, [200, 200, 300, 300]) == 0.0
    assert box_iou([0, 0, 10, 10], [5, 0, 15, 10]) == pytest.approx(1 / 3)


def test_valid_labels_pass_and_unlabeled_entries_are_ignored() -> None:
    data = {
        "version": 1,
        "images": {
            "a.jpg": entry([gt_furniture()]),
            "b.jpg": {
                "labeled": False,
                "furniture": [
                    {"id": "f1", "category": None, "box": [1, 1, 5, 5],
                     "corner_type": None, "flag": None}
                ],
            },
        },
    }

    assert validate_labels(data) == []
    assert list(labeled_entries(data)) == ["a.jpg"]


@pytest.mark.parametrize(
    ("mutation", "fragment"),
    [
        (lambda i: i.update(category="sofa"), "category"),
        (lambda i: i.update(box=[10, 10, 5, 5]), "box"),
        (lambda i: i.update(corner_type="pointy"), "corner_type"),
        (lambda i: i.update(flag=None), "flag"),
        (lambda i: i.update(id=""), "id"),
    ],
)
def test_labeled_entries_are_validated_strictly(mutation, fragment) -> None:
    item = gt_furniture()
    mutation(item)

    errors = validate_labels({"version": 1, "images": {"a.jpg": entry([item])}})

    assert any(fragment in error for error in errors)


def test_duplicate_ids_are_reported() -> None:
    data = {"version": 1, "images": {"a.jpg": entry([gt_furniture("f1"), gt_furniture("f1")])}}

    assert any("tekrar" in error for error in validate_labels(data))


def test_wrong_version_and_shape_are_reported() -> None:
    assert validate_labels([])
    assert validate_labels({"version": 2, "images": {}})


# --- eşleme -------------------------------------------------------------------


def test_match_boxes_is_one_to_one_and_prefers_best_iou() -> None:
    matches = match_boxes([[0, 0, 100, 100]], [[10, 10, 100, 100], [0, 0, 100, 100]], 0.5)

    assert matches == [(0, 1, pytest.approx(1.0))]


def test_match_boxes_respects_threshold() -> None:
    assert match_boxes([[0, 0, 10, 10]], [[8, 8, 18, 18]], 0.5) == []


# --- metrikler ----------------------------------------------------------------


def test_correct_flagged_furniture_is_a_true_positive(engine: RiskEngine) -> None:
    entries = {"a.jpg": entry([gt_furniture()])}
    predictions = {"a.jpg": predict(engine, [pred_furniture(corners=[valid_corner()])])}

    report = evaluate_predictions(entries, predictions, engine)

    assert report["furniture_flag"]["tp"] == 1
    assert report["furniture_flag"]["precision"] == 1.0
    assert report["furniture_detection"]["category_accuracy"] == 1.0
    assert report["corner_type"]["accuracy"] == 1.0
    assert report["corner_type"]["coverage"] == 1.0


def test_missing_detection_is_a_false_negative_with_reason(engine: RiskEngine) -> None:
    entries = {"a.jpg": entry([gt_furniture()])}
    predictions = {"a.jpg": {"furniture": [], "risks": []}}

    report = evaluate_predictions(entries, predictions, engine)

    assert report["furniture_flag"]["fn"] == 1
    assert report["furniture_flag"]["missed"][0]["reason"] == "mobilya bulunamadı"
    assert report["furniture_detection"]["recall"] == 0.0


def test_category_without_rule_is_missed_even_when_detected(engine: RiskEngine) -> None:
    entries = {"a.jpg": entry([gt_furniture(category="cabinet")])}
    predictions = {"a.jpg": predict(engine, [pred_furniture(category="cabinet")])}

    report = evaluate_predictions(entries, predictions, engine)

    assert report["furniture_flag"]["fn"] == 1
    assert "risk üretilmedi" in report["furniture_flag"]["missed"][0]["reason"]


def test_flag_false_with_predicted_risk_is_a_false_alarm(engine: RiskEngine) -> None:
    entries = {"a.jpg": entry([gt_furniture(flag=False, corner_type="rounded")])}
    predictions = {"a.jpg": predict(engine, [pred_furniture()])}

    report = evaluate_predictions(entries, predictions, engine)

    assert report["furniture_flag"]["fp"] == 1
    assert report["furniture_flag"]["precision"] == 0.0


def test_unmatched_predicted_risk_counts_as_false_alarm(engine: RiskEngine) -> None:
    entries = {"a.jpg": entry([])}
    predictions = {"a.jpg": predict(engine, [pred_furniture()])}

    report = evaluate_predictions(entries, predictions, engine)

    assert report["furniture_flag"]["fp"] == 1
    assert "etiketsiz" in report["furniture_flag"]["false_alarms"][0]["reason"]


def test_corner_type_ignores_untrusted_geometry_and_reports_coverage(
    engine: RiskEngine,
) -> None:
    entries = {"a.jpg": entry([gt_furniture()])}
    predictions = {
        "a.jpg": predict(
            engine, [pred_furniture(mask_status="review", corners=[valid_corner()])]
        )
    }

    report = evaluate_predictions(entries, predictions, engine)

    assert report["corner_type"]["evaluated"] == 1
    assert report["corner_type"]["covered"] == 0
    assert report["corner_type"]["accuracy"] is None


def test_rounded_ground_truth_vs_sharp_prediction_is_confused(engine: RiskEngine) -> None:
    entries = {"a.jpg": entry([gt_furniture(corner_type="protected", flag=False)])}
    predictions = {"a.jpg": predict(engine, [pred_furniture(corners=[valid_corner()])])}

    report = evaluate_predictions(entries, predictions, engine)

    assert report["corner_type"]["confusion"] == {"not_sharp": {"sharp": 1}}
    assert report["corner_type"]["accuracy"] == 0.0


def test_hazard_precision_and_recall(engine: RiskEngine) -> None:
    entries = {
        "a.jpg": entry(
            hazards=[
                {"id": "h1", "category": "knife", "box": BOX},
                {"id": "h2", "category": "scissors", "box": [200, 200, 300, 300]},
            ]
        )
    }
    predictions = {
        "a.jpg": {
            "furniture": [],
            "risks": [
                {"canonical_label": "knife", "box": BOX},
                {"canonical_label": "knife", "box": [400, 400, 500, 500]},
            ],
        }
    }

    report = evaluate_predictions(entries, predictions, engine)

    assert report["hazards"]["matched"] == 1
    assert report["hazards"]["precision"] == 0.5
    assert report["hazards"]["recall"] == 0.5


def test_images_without_predictions_are_reported(engine: RiskEngine) -> None:
    report = evaluate_predictions({"a.jpg": entry()}, {}, engine)

    assert report["missing_predictions"] == ["a.jpg"]
    assert report["images_evaluated"] == 0


def test_predicted_corner_type_requires_high_confidence() -> None:
    assert predicted_corner_type({"geometry_confidence": "low", "sharp_corner_count": 3}) is None
    assert (
        predicted_corner_type({"geometry_confidence": "high", "sharp_corner_count": 1}) == "sharp"
    )
    assert (
        predicted_corner_type({"geometry_confidence": "high", "sharp_corner_count": 0})
        == "not_sharp"
    )


# --- yeniden puanlama ve tarama -------------------------------------------------


def rectangle_mask() -> np.ndarray:
    mask = np.zeros((200, 300), dtype=bool)
    mask[50:150, 60:220] = True
    return mask


def test_rescore_recomputes_corners_from_masks(engine: RiskEngine) -> None:
    box = [60.0, 50.0, 220.0, 150.0]
    predictions = {"a.jpg": {"furniture": [pred_furniture(box=box)], "risks": []}}

    rescored = rescore_predictions(
        predictions, {"a.jpg": np.stack([rectangle_mask()])}, engine, CornerAnalysisConfig()
    )

    assert len(rescored["a.jpg"]["furniture"][0]["corners"]) == 4
    assert rescored["a.jpg"]["risks"][0]["corner_evidence"]["sharp_corner_count"] == 4


def test_sweep_returns_ranked_combinations_and_restores_engine_state() -> None:
    box = [60.0, 50.0, 220.0, 150.0]
    entries = {"a.jpg": entry([gt_furniture(box=box)])}
    predictions = {"a.jpg": {"furniture": [pred_furniture(box=box)], "risks": []}}
    masks = {"a.jpg": np.stack([rectangle_mask()])}
    grid = {"max_contour_complexity": [0.1, 1.5], "sharp_max_angle_degrees": [80, 110]}

    results = sweep_parameters(entries, predictions, masks, grid)

    assert len(results) == 4
    assert results[0]["corner_type_accuracy"] == 1.0
    assert results[0]["params"]["sharp_max_angle_degrees"] == 110
    assert RiskEngine().furniture_config["geometry"]["sharp_max_angle_degrees"] == 110


# --- CLI yardımcıları ----------------------------------------------------------


def test_prelabel_entry_is_unlabeled_and_keeps_boxes_as_ints() -> None:
    prediction = {
        "furniture": [
            {"canonical_label": "coffee_table", "box": [1.4, 2.6, 30.2, 40.9]},
            {"canonical_label": "unknown_furniture", "box": [5, 5, 9, 9]},
        ],
        "risks": [
            {"canonical_label": "knife", "box": [1.0, 1.0, 5.0, 5.0]},
            {"canonical_label": "coffee_table", "risk_type": "furniture_corner", "box": BOX},
        ],
    }

    built = evaluation_run.build_prelabel_entry(prediction)

    assert built["labeled"] is False
    assert built["furniture"][0]["box"] == [1, 3, 30, 41]
    assert built["furniture"][0]["category"] == "coffee_table"
    assert built["furniture"][1]["category"] is None
    assert [h["category"] for h in built["hazards"]] == ["knife"]
    assert built["furniture"][0]["flag"] is None


def test_prelabel_entry_alone_never_passes_strict_validation_until_labeled() -> None:
    prediction = {"furniture": [{"canonical_label": "desk", "box": BOX}], "risks": []}
    built = evaluation_run.build_prelabel_entry(prediction)

    assert validate_labels({"version": 1, "images": {"a.jpg": built}}) == []

    built["labeled"] = True

    assert validate_labels({"version": 1, "images": {"a.jpg": built}})


def test_list_images_finds_supported_files_only(tmp_path) -> None:
    (tmp_path / "a.jpg").write_bytes(b"x")
    (tmp_path / "b.PNG").write_bytes(b"x")
    (tmp_path / "notes.txt").write_text("x")
    (tmp_path / ".gitkeep").write_text("")

    assert [path.name for path in evaluation_run.list_images(tmp_path)] == ["a.jpg", "b.PNG"]


def test_validate_command_reports_missing_image_files(tmp_path, capsys) -> None:
    labels = tmp_path / "labels.json"
    labels.write_text(json.dumps({"version": 1, "images": {"a.jpg": entry([gt_furniture()])}}))

    code = evaluation_run.main(
        ["--labels", str(labels), "--images", str(tmp_path / "images"), "validate"]
    )

    assert code == 1
    assert "görsel dosyası" in capsys.readouterr().out
