"""Değerlendirme etiketlerinin biçimi, yüklenmesi ve doğrulanması.

Etiket dosyası (`evaluation/labels.json`) elle düzenlenir; bu yüzden hataları
erken yakalamak için sıkı bir doğrulama yapılır. Yalnızca `"labeled": true`
olan görseller değerlendirmeye girer.

Biçim (version 1)::

    {
      "version": 1,
      "images": {
        "room001.jpg": {
          "labeled": true,
          "furniture": [
            {"id": "f1", "category": "coffee_table",
             "box": [x_min, y_min, x_max, y_max],
             "corner_type": "sharp",   # sharp | rounded | protected | unknown
             "flag": true,             # 2–6 yaş için köşeleri uyarıya değer mi?
             "notes": ""}
          ],
          "hazards": [
            {"id": "h1", "category": "knife", "box": [x_min, y_min, x_max, y_max]}
          ]
        }
      }
    }
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

LABELS_VERSION = 1

FURNITURE_CATEGORIES = (
    "table",
    "coffee_table",
    "desk",
    "cabinet",
    "nightstand",
    "dresser",
    "shelf",
)
HAZARD_CATEGORIES = (
    "knife",
    "scissors",
    "electrical_outlet",
    "electrical_cable",
    "medicine_bottle",
    "detergent_bottle",
    "lighter",
    "matchbox",
)
CORNER_TYPES = ("sharp", "rounded", "protected", "unknown")

Box = list[float]


def box_iou(first: Box, second: Box) -> float:
    x_min = max(first[0], second[0])
    y_min = max(first[1], second[1])
    x_max = min(first[2], second[2])
    y_max = min(first[3], second[3])
    intersection = max(0.0, x_max - x_min) * max(0.0, y_max - y_min)
    first_area = max(0.0, first[2] - first[0]) * max(0.0, first[3] - first[1])
    second_area = max(0.0, second[2] - second[0]) * max(0.0, second[3] - second[1])
    union = first_area + second_area - intersection

    return intersection / union if union > 0 else 0.0


def load_labels(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"version": LABELS_VERSION, "images": {}}

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def save_labels(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)
        file.write("\n")


def _valid_box(box: Any) -> bool:
    return (
        isinstance(box, list)
        and len(box) == 4
        and all(isinstance(value, (int, float)) and not isinstance(value, bool) for value in box)
        and box[2] > box[0]
        and box[3] > box[1]
    )


def validate_labels(data: Any) -> list[str]:
    """Etiket dosyasındaki hataları okunur mesajlar olarak döndürür (boşsa geçerli).

    Yalnızca `labeled: true` görseller sıkı kontrol edilir; yarım bırakılmış
    (prelabel) girdilerde boş alanlar hata sayılmaz.
    """
    errors: list[str] = []

    if not isinstance(data, dict):
        return ["Kök bir nesne olmalı."]

    if data.get("version") != LABELS_VERSION:
        errors.append(f"version {LABELS_VERSION} olmalı.")

    images = data.get("images")

    if not isinstance(images, dict):
        return errors + ["'images' bir nesne olmalı."]

    for name, entry in images.items():
        if not isinstance(entry, dict):
            errors.append(f"{name}: girdi bir nesne olmalı.")
            continue

        if entry.get("labeled") is not True:
            continue

        seen_ids: set[str] = set()

        for kind, categories in (("furniture", FURNITURE_CATEGORIES), ("hazards", HAZARD_CATEGORIES)):
            items = entry.get(kind, [])

            if not isinstance(items, list):
                errors.append(f"{name}: '{kind}' bir liste olmalı.")
                continue

            for index, item in enumerate(items):
                where = f"{name} {kind}[{index}]"

                if not isinstance(item, dict):
                    errors.append(f"{where}: nesne olmalı.")
                    continue

                item_id = item.get("id")

                if not isinstance(item_id, str) or not item_id:
                    errors.append(f"{where}: 'id' eksik.")
                elif item_id in seen_ids:
                    errors.append(f"{where}: '{item_id}' id'si tekrar ediyor.")
                else:
                    seen_ids.add(item_id)

                if item.get("category") not in categories:
                    errors.append(
                        f"{where}: 'category' {list(categories)} içinden biri olmalı "
                        f"(şu an: {item.get('category')!r})."
                    )

                if not _valid_box(item.get("box")):
                    errors.append(f"{where}: 'box' [x_min, y_min, x_max, y_max] olmalı.")

                if kind == "furniture":
                    if item.get("corner_type") not in CORNER_TYPES:
                        errors.append(
                            f"{where}: 'corner_type' {list(CORNER_TYPES)} içinden biri olmalı "
                            f"(şu an: {item.get('corner_type')!r})."
                        )

                    if not isinstance(item.get("flag"), bool):
                        errors.append(f"{where}: 'flag' true/false olmalı.")

    return errors


def labeled_entries(data: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {
        name: entry
        for name, entry in data.get("images", {}).items()
        if isinstance(entry, dict) and entry.get("labeled") is True
    }
