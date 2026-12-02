from __future__ import annotations

import pytest

from app.risk_engine.labels import UNKNOWN_FURNITURE, describe_furniture_label


@pytest.mark.parametrize(
    ("raw_label", "canonical", "display"),
    [
        ("table", "table", "Table"),
        ("coffee table", "coffee_table", "Coffee table"),
        ("  Coffee   Table. ", "coffee_table", "Coffee table"),
        ("desk", "desk", "Desk"),
        ("cabinet", "cabinet", "Cabinet"),
        ("nightstand", "nightstand", "Nightstand"),
        ("dresser", "dresser", "Dresser"),
        ("shelf", "shelf", "Shelf"),
    ],
)
def test_single_phrase_labels_map_to_their_category(
    raw_label: str,
    canonical: str,
    display: str,
) -> None:
    described = describe_furniture_label(raw_label)

    assert described is not None
    assert described.canonical_label == canonical
    assert described.display_label == display
    assert described.raw_label == raw_label


@pytest.mark.parametrize(
    "raw_label",
    [
        "cabinet dresser shelf",
        "table desk cabinet dresser shelf",
        "desk cabinet",
        "sofa",
        "chair",
    ],
)
def test_ambiguous_or_unknown_labels_become_unknown_furniture(raw_label: str) -> None:
    described = describe_furniture_label(raw_label)

    assert described is not None
    assert described.canonical_label == UNKNOWN_FURNITURE


def test_combined_coffee_table_label_prefers_the_specific_category() -> None:
    described = describe_furniture_label("table coffee table")

    assert described is not None
    assert described.canonical_label == "coffee_table"


@pytest.mark.parametrize("raw_label", ["", "   ", "."])
def test_blank_labels_are_ignored(raw_label: str) -> None:
    assert describe_furniture_label(raw_label) is None
