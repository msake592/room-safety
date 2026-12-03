from __future__ import annotations

from collections.abc import Sequence


DANGEROUS_OBJECT_LABELS: tuple[str, ...] = (
    "knife",
    "scissors",
    "medicine bottle",
    "pill bottle",
    "cleaning product bottle",
    "detergent bottle",
    "electrical outlet",
    "power outlet",
    "electrical cable",
    "power cable",
    "lighter",
    "matchbox",
)


# Köşe analizi için aranan mobilyalar. Tehlikeli nesne prompt'undan ayrı bir
# Grounding DINO geçişinde kullanılır; böylece iki liste birbirini seyreltmez.
FURNITURE_LABELS: tuple[str, ...] = (
    "table",
    "coffee table",
    "desk",
    "cabinet",
    "nightstand",
    "dresser",
    "shelf",
)


def build_grounding_dino_prompt(labels: Sequence[str] = DANGEROUS_OBJECT_LABELS) -> str:
    return ". ".join(labels) + "."
