from __future__ import annotations

import pytest

from app.config import FURNITURE_LABELS
from app.risk_engine.engine import RiskEngine
from app.risk_engine.labels import describe_furniture_label


@pytest.fixture
def engine() -> RiskEngine:
    return RiskEngine()


def corner(
    *,
    angle: float = 90.0,
    convexity: str = "convex",
    status: str = "valid_candidate",
    roundness: float | None = 0.02,
    x: int = 10,
    y: int = 10,
) -> dict:
    return {
        "x": x,
        "y": y,
        "angle_degrees": angle,
        "convexity": convexity,
        "roundness_estimate": roundness,
        "geometry_status": "retained",
        "status": status,
        "reasons": [],
    }


def furniture_item(
    category: str,
    *,
    corners: list[dict] | None = None,
    mask_status: str = "acceptable",
) -> dict:
    return {
        "label": category.replace("_", " "),
        "raw_label": category.replace("_", " "),
        "canonical_label": category,
        "display_label": category.replace("_", " ").title(),
        "score": 0.8,
        "box": [0.0, 0.0, 100.0, 100.0],
        "mask_quality": {"status": mask_status, "reasons": [], "metrics": {}},
        "corners": corners if corners is not None else [],
    }


def test_every_furniture_rule_category_is_a_real_category(engine: RiskEngine) -> None:
    known = {describe_furniture_label(label).canonical_label for label in FURNITURE_LABELS}

    for rule in engine.furniture_rules:
        assert set(rule["categories"]) <= known, rule["id"]
        assert rule["reason"] and rule["recommendation"]


def test_furniture_rule_ids_are_unique_and_do_not_clash_with_hazard_rules(
    engine: RiskEngine,
) -> None:
    furniture_ids = [rule["id"] for rule in engine.furniture_rules]
    hazard_ids = {rule["id"] for rule in engine.rules}

    assert len(furniture_ids) == len(set(furniture_ids))
    assert not set(furniture_ids) & hazard_ids


def test_sharp_valid_corner_raises_score_and_level(engine: RiskEngine) -> None:
    item = furniture_item("coffee_table", corners=[corner(), corner(x=50)])

    [risk] = engine.evaluate_furniture([item])

    assert risk["rule_id"] == "furniture_corner_coffee_table"
    assert risk["risk_type"] == "furniture_corner"
    assert risk["risk_score"] == 75
    assert risk["risk_level"] == "high"
    assert risk["corner_evidence"]["geometry_confidence"] == "high"
    assert risk["corner_evidence"]["sharp_corner_count"] == 2
    assert risk["target_group"] == engine.target_group


def test_without_trusted_geometry_only_category_prior_applies(engine: RiskEngine) -> None:
    item = furniture_item(
        "coffee_table",
        corners=[corner(status="needs_review")],
        mask_status="review",
    )

    [risk] = engine.evaluate_furniture([item])

    assert risk["risk_score"] == 60
    assert risk["risk_level"] == "medium"
    assert risk["corner_evidence"]["geometry_confidence"] == "low"
    assert risk["corner_evidence"]["sharp_corners"] == []


def test_rounded_trusted_corners_lower_the_score(engine: RiskEngine) -> None:
    item = furniture_item("coffee_table", corners=[corner(roundness=0.4)])

    [risk] = engine.evaluate_furniture([item])

    assert risk["risk_score"] == 40
    assert risk["risk_level"] == "low"
    assert risk["corner_evidence"]["rounded_corner_count"] == 1


def test_rounded_corners_can_drop_a_low_prior_below_emit_threshold(
    engine: RiskEngine,
) -> None:
    item = furniture_item("table", corners=[corner(roundness=0.4)])

    assert engine.evaluate_furniture([item]) == []


def test_concave_and_obtuse_corners_are_not_counted_as_sharp(engine: RiskEngine) -> None:
    item = furniture_item(
        "desk",
        corners=[corner(convexity="concave", angle=270.0), corner(angle=140.0)],
    )

    [risk] = engine.evaluate_furniture([item])

    assert risk["corner_evidence"]["sharp_corner_count"] == 0
    assert risk["risk_score"] == 48


@pytest.mark.parametrize("category", ["unknown_furniture", None])
def test_categories_without_a_rule_produce_no_risk(
    engine: RiskEngine,
    category: str | None,
) -> None:
    item = furniture_item("cabinet", corners=[corner()])
    item["canonical_label"] = category

    assert engine.evaluate_furniture([item]) == []


def test_furniture_risk_is_independent_from_hazard_rules(engine: RiskEngine) -> None:
    hazard = {"label": "knife", "score": 0.9, "box": [0.0, 0.0, 1.0, 1.0]}

    assert engine.evaluate_furniture([hazard]) == []
    assert all(risk.get("risk_type") != "furniture_corner" for risk in engine.evaluate([hazard]))


@pytest.mark.parametrize("category", ["cabinet", "shelf"])
def test_storage_furniture_only_reports_verified_sharp_corners(
    engine: RiskEngine,
    category: str,
) -> None:
    unverified = furniture_item(category, corners=[])
    verified_sharp = furniture_item(category, corners=[corner()])
    verified_rounded = furniture_item(
        category, corners=[corner(angle=140.0, roundness=0.4)]
    )

    assert engine.evaluate_furniture([unverified]) == []
    assert engine.evaluate_furniture([verified_rounded]) == []
    [risk] = engine.evaluate_furniture([verified_sharp])
    assert risk["rule_id"] == "furniture_corner_storage_furniture"
    assert risk["risk_level"] == "medium"
    assert risk["risk_score"] == 50


def test_furniture_rule_min_detection_score_filters_weak_desk(engine: RiskEngine) -> None:
    weak = furniture_item("desk", corners=[corner()])
    weak["score"] = 0.35
    strong = furniture_item("desk", corners=[corner()])
    strong["score"] = 0.6

    assert engine.evaluate_furniture([weak]) == []
    assert len(engine.evaluate_furniture([strong])) == 1


def test_hazard_rule_min_detection_score_filters_weak_knife(engine: RiskEngine) -> None:
    weak = {"label": "knife", "score": 0.35, "box": [0.0, 0.0, 10.0, 10.0]}
    strong = {"label": "knife", "score": 0.7, "box": [0.0, 0.0, 10.0, 10.0]}
    scissors = {"label": "scissors", "score": 0.31, "box": [0.0, 0.0, 10.0, 10.0]}

    assert engine.evaluate([weak]) == []
    assert [r["rule_id"] for r in engine.evaluate([strong])] == ["sharp_object_knife"]
    assert len(engine.evaluate([scissors])) == 1
