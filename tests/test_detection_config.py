from __future__ import annotations

from pathlib import Path

from app.config import DANGEROUS_OBJECT_LABELS, build_grounding_dino_prompt


def test_dangerous_object_labels_include_mvp_labels() -> None:
    labels = set(DANGEROUS_OBJECT_LABELS)

    assert "knife" in labels
    assert "scissors" in labels
    assert "electrical outlet" in labels
    assert "lighter" in labels


def test_grounding_dino_prompt_is_built_from_config_labels() -> None:
    prompt = build_grounding_dino_prompt()

    for label in DANGEROUS_OBJECT_LABELS:
        assert f"{label}." in prompt


def test_detection_service_uses_configured_grounding_dino_prompt() -> None:
    service_path = (
        Path(__file__).resolve().parents[1]
        / "app"
        / "services"
        / "image_analysis_service.py"
    )
    service_source = service_path.read_text(encoding="utf-8")

    assert "from app.config import FURNITURE_LABELS, build_grounding_dino_prompt" in service_source
    assert "DEFAULT_TEXT_PROMPT = build_grounding_dino_prompt()" in service_source
    assert (
        "DEFAULT_FURNITURE_PROMPT = build_grounding_dino_prompt(FURNITURE_LABELS)"
        in service_source
    )
    assert 'DEFAULT_TEXT_PROMPT = "knife."' not in service_source


def test_every_prompt_label_is_covered_by_a_risk_rule() -> None:
    from app.risk_engine.engine import RiskEngine

    engine = RiskEngine()

    for label in DANGEROUS_OBJECT_LABELS:
        detection = {"label": label, "score": 0.9, "box": [0.0, 0.0, 1.0, 1.0]}

        assert engine.evaluate([detection]), f"'{label}' için risk kuralı yok"


def test_every_risk_rule_is_reachable_from_prompt_labels() -> None:
    from app.risk_engine.engine import RiskEngine

    engine = RiskEngine()
    reachable_rule_ids = {
        risk["rule_id"]
        for label in DANGEROUS_OBJECT_LABELS
        for risk in engine.evaluate(
            [{"label": label, "score": 0.9, "box": [0.0, 0.0, 1.0, 1.0]}]
        )
    }

    assert {rule["id"] for rule in engine.rules} == reachable_rule_ids


def test_furniture_labels_are_distinct_from_hazard_labels() -> None:
    from app.config import FURNITURE_LABELS

    assert FURNITURE_LABELS
    assert not set(FURNITURE_LABELS) & set(DANGEROUS_OBJECT_LABELS)


def test_every_furniture_label_has_a_category() -> None:
    from app.config import FURNITURE_LABELS
    from app.risk_engine.labels import UNKNOWN_FURNITURE, describe_furniture_label

    for label in FURNITURE_LABELS:
        described = describe_furniture_label(label)

        assert described is not None
        assert described.canonical_label != UNKNOWN_FURNITURE, label
