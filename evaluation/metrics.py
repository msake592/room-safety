"""Etiketli görsellerde tespit, köşe ve risk kalitesini ölçer.

Bu modül model yüklemez: girdisi, etiketler ile pipeline'ın (önbelleğe alınmış)
çıktılarıdır. Böylece metrikler ve eşik taramaları birim testlenebilir ve
modelsiz tekrar çalıştırılabilir.
"""

from __future__ import annotations

import itertools
from collections import defaultdict
from dataclasses import replace
from typing import Any

import numpy as np

from app.risk_engine.engine import RiskEngine
from app.services.corner_analysis_service import CornerAnalysisConfig, analyze_mask_corners
from evaluation.labels import Box, box_iou

FURNITURE_RISK_TYPE = "furniture_corner"


def match_boxes(
    gt_boxes: list[Box],
    pred_boxes: list[Box],
    iou_threshold: float = 0.5,
) -> list[tuple[int, int, float]]:
    """IoU'ya göre açgözlü bire-bir eşleme; (gt_indeksi, tahmin_indeksi, iou) döndürür."""
    candidates = sorted(
        (
            (box_iou(gt_box, pred_box), gt_index, pred_index)
            for gt_index, gt_box in enumerate(gt_boxes)
            for pred_index, pred_box in enumerate(pred_boxes)
        ),
        reverse=True,
    )
    used_gt: set[int] = set()
    used_pred: set[int] = set()
    matches: list[tuple[int, int, float]] = []

    for iou, gt_index, pred_index in candidates:
        if iou < iou_threshold:
            break

        if gt_index in used_gt or pred_index in used_pred:
            continue

        used_gt.add(gt_index)
        used_pred.add(pred_index)
        matches.append((gt_index, pred_index, iou))

    return matches


def _ratio(numerator: float, denominator: float) -> float | None:
    return numerator / denominator if denominator else None


def _f1(precision: float | None, recall: float | None) -> float | None:
    if precision is None or recall is None or precision + recall == 0:
        return None

    return 2 * precision * recall / (precision + recall)


def furniture_risk_for(item: dict, risks: list[dict]) -> dict | None:
    """Bir mobilya öğesine ait mobilya köşe riskini bulur (kutu eşitliğiyle)."""
    for risk in risks:
        if risk.get("risk_type") == FURNITURE_RISK_TYPE and risk.get("box") == item.get("box"):
            return risk

    return None


def predicted_corner_type(evidence: dict) -> str | None:
    """Kanıttan ikili tahmin: 'sharp' / 'not_sharp'; güvenilir değilse None."""
    if evidence.get("geometry_confidence") != "high":
        return None

    return "sharp" if evidence.get("sharp_corner_count", 0) > 0 else "not_sharp"


def _gt_corner_type(corner_type: str) -> str | None:
    if corner_type == "sharp":
        return "sharp"

    if corner_type in ("rounded", "protected"):
        return "not_sharp"

    return None


def evaluate_predictions(
    entries: dict[str, dict[str, Any]],
    predictions: dict[str, dict[str, Any]],
    engine: RiskEngine,
    iou_threshold: float = 0.5,
) -> dict[str, Any]:
    """Etiketler (`entries`) ile tahminleri (`predictions`) karşılaştırır.

    `predictions[görsel]` = {"furniture": [...], "risks": [...]} (API biçimi).
    Tahmini olmayan görseller atlanır ve `missing_predictions` içinde raporlanır.
    """
    furniture_gt = furniture_pred = furniture_matched = category_correct = 0
    per_category: dict[str, dict[str, int]] = defaultdict(
        lambda: {"gt": 0, "matched": 0, "category_correct": 0, "flag_gt": 0, "flag_tp": 0}
    )
    tp = fp = fn = tn = 0
    missed: list[dict[str, str]] = []
    false_alarms: list[dict[str, str]] = []
    type_evaluated = type_covered = type_correct = 0
    confusion: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    confidence_counts = {"high": 0, "low": 0}
    hazard_gt = hazard_pred = hazard_tp = 0
    missing: list[str] = []
    evaluated_images = 0

    for name, entry in entries.items():
        prediction = predictions.get(name)

        if prediction is None:
            missing.append(name)
            continue

        evaluated_images += 1
        gt_items = entry.get("furniture", [])
        pred_items = prediction.get("furniture", [])
        risks = prediction.get("risks", [])

        matches = match_boxes(
            [item["box"] for item in gt_items],
            [item["box"] for item in pred_items],
            iou_threshold,
        )
        matched_gt = {gt_index: pred_index for gt_index, pred_index, _ in matches}
        matched_pred = set(matched_gt.values())

        furniture_gt += len(gt_items)
        furniture_pred += len(pred_items)
        furniture_matched += len(matches)

        for gt_index, gt_item in enumerate(gt_items):
            stats = per_category[gt_item["category"]]
            stats["gt"] += 1
            stats["flag_gt"] += int(gt_item["flag"])
            pred_index = matched_gt.get(gt_index)
            pred_item = pred_items[pred_index] if pred_index is not None else None
            risk = furniture_risk_for(pred_item, risks) if pred_item else None

            if pred_item is not None:
                stats["matched"] += 1

                if pred_item.get("canonical_label") == gt_item["category"]:
                    stats["category_correct"] += 1
                    category_correct += 1

            predicted_flag = risk is not None

            if gt_item["flag"] and predicted_flag:
                tp += 1
                stats["flag_tp"] += 1
            elif gt_item["flag"]:
                fn += 1
                reason = (
                    "mobilya bulunamadı"
                    if pred_item is None
                    else f"risk üretilmedi ({pred_item.get('canonical_label')})"
                )
                missed.append({"image": name, "id": gt_item["id"], "reason": reason})
            elif predicted_flag:
                fp += 1
                false_alarms.append(
                    {"image": name, "id": gt_item["id"], "reason": "etikette flag=false"}
                )
            else:
                tn += 1

            if risk is not None:
                level = risk["corner_evidence"]["geometry_confidence"]
                confidence_counts[level] += 1

            gt_type = _gt_corner_type(gt_item["corner_type"])

            if gt_type is not None and pred_item is not None:
                type_evaluated += 1
                evidence = engine.assess_corner_evidence(
                    pred_item.get("corners", []), pred_item.get("mask_quality")
                )
                pred_type = predicted_corner_type(evidence)

                if pred_type is not None:
                    type_covered += 1
                    type_correct += int(pred_type == gt_type)
                    confusion[gt_type][pred_type] += 1

        for pred_index, pred_item in enumerate(pred_items):
            if pred_index in matched_pred:
                continue

            if furniture_risk_for(pred_item, risks) is not None:
                fp += 1
                false_alarms.append(
                    {
                        "image": name,
                        "id": f"pred:{pred_item.get('canonical_label')}",
                        "reason": "etiketsiz tahmin (eşleşen mobilya yok)",
                    }
                )

        gt_hazards = entry.get("hazards", [])
        pred_hazards = [r for r in risks if r.get("risk_type") != FURNITURE_RISK_TYPE]
        hazard_gt += len(gt_hazards)
        hazard_pred += len(pred_hazards)

        for category in {h["category"] for h in gt_hazards} | {
            r.get("canonical_label") for r in pred_hazards
        }:
            gt_boxes = [h["box"] for h in gt_hazards if h["category"] == category]
            pred_boxes = [r["box"] for r in pred_hazards if r.get("canonical_label") == category]
            hazard_tp += len(match_boxes(gt_boxes, pred_boxes, iou_threshold))

    flag_precision = _ratio(tp, tp + fp)
    flag_recall = _ratio(tp, tp + fn)
    detection_precision = _ratio(furniture_matched, furniture_pred)
    detection_recall = _ratio(furniture_matched, furniture_gt)

    return {
        "images_evaluated": evaluated_images,
        "missing_predictions": missing,
        "iou_threshold": iou_threshold,
        "furniture_detection": {
            "gt": furniture_gt,
            "predicted": furniture_pred,
            "matched": furniture_matched,
            "precision": detection_precision,
            "recall": detection_recall,
            "category_accuracy": _ratio(category_correct, furniture_matched),
            "per_category": {k: dict(v) for k, v in sorted(per_category.items())},
        },
        "furniture_flag": {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "precision": flag_precision,
            "recall": flag_recall,
            "f1": _f1(flag_precision, flag_recall),
            "missed": missed,
            "false_alarms": false_alarms,
            "geometry_confidence_of_risks": confidence_counts,
        },
        "corner_type": {
            "evaluated": type_evaluated,
            "covered": type_covered,
            "correct": type_correct,
            "coverage": _ratio(type_covered, type_evaluated),
            "accuracy": _ratio(type_correct, type_covered),
            "confusion": {k: dict(v) for k, v in confusion.items()},
        },
        "hazards": {
            "gt": hazard_gt,
            "predicted": hazard_pred,
            "matched": hazard_tp,
            "precision": _ratio(hazard_tp, hazard_pred),
            "recall": _ratio(hazard_tp, hazard_gt),
        },
    }


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100:.0f}%"


def format_report(report: dict[str, Any]) -> str:
    det = report["furniture_detection"]
    flag = report["furniture_flag"]
    corner = report["corner_type"]
    hazards = report["hazards"]
    lines = [
        f"Değerlendirilen görsel: {report['images_evaluated']}  (IoU ≥ {report['iou_threshold']})",
    ]

    if report["missing_predictions"]:
        lines.append(f"Tahmini olmayan görseller: {', '.join(report['missing_predictions'])}")

    lines += [
        "",
        "== Mobilya tespiti ==",
        f"  etiket {det['gt']} | tahmin {det['predicted']} | eşleşen {det['matched']}",
        f"  precision {_pct(det['precision'])}  recall {_pct(det['recall'])}  "
        f"kategori doğruluğu {_pct(det['category_accuracy'])}",
    ]

    for category, stats in det["per_category"].items():
        lines.append(
            f"    {category:<12} etiket {stats['gt']:>3}  eşleşen {stats['matched']:>3}  "
            f"doğru kategori {stats['category_correct']:>3}  flag'li {stats['flag_gt']:>3}"
        )

    lines += [
        "",
        "== Köşe riski (flag) ==",
        f"  TP {flag['tp']}  FP {flag['fp']}  FN {flag['fn']}  TN {flag['tn']}",
        f"  precision {_pct(flag['precision'])}  recall {_pct(flag['recall'])}  "
        f"F1 {_pct(flag['f1'])}",
        f"  risklerde geometri güveni: {flag['geometry_confidence_of_risks']}",
    ]

    for title, rows in (("kaçırılan", flag["missed"]), ("yanlış alarm", flag["false_alarms"])):
        if rows:
            lines.append(f"  {title}:")
            lines += [f"    {r['image']} {r['id']}: {r['reason']}" for r in rows[:15]]

            if len(rows) > 15:
                lines.append(f"    ... +{len(rows) - 15} satır daha")

    lines += [
        "",
        "== Köşe tipi (sharp / not_sharp) ==",
        f"  değerlendirilen {corner['evaluated']} | geometri güvenilir {corner['covered']} "
        f"(kapsam {_pct(corner['coverage'])})  doğruluk {_pct(corner['accuracy'])}",
        f"  karışıklık (etiket -> tahmin): {corner['confusion']}",
        "",
        "== Tehlikeli nesneler ==",
        f"  etiket {hazards['gt']} | tahmin {hazards['predicted']} | eşleşen {hazards['matched']}  "
        f"precision {_pct(hazards['precision'])}  recall {_pct(hazards['recall'])}",
    ]

    return "\n".join(lines)


def rescore_predictions(
    predictions: dict[str, dict[str, Any]],
    masks: dict[str, np.ndarray],
    engine: RiskEngine,
    corner_config: CornerAnalysisConfig,
) -> dict[str, dict[str, Any]]:
    """Önbellekteki maskelerden köşeleri ve mobilya risklerini yeni ayarlarla yeniden üretir.

    Tehlikeli nesne riskleri değişmeden korunur; yalnızca mobilya kısmı yenilenir.
    """
    rescored: dict[str, dict[str, Any]] = {}

    for name, prediction in predictions.items():
        furniture = [dict(item) for item in prediction.get("furniture", [])]
        image_masks = masks.get(name)

        if image_masks is not None and len(image_masks) == len(furniture):
            for item, mask in zip(furniture, image_masks):
                analysis = analyze_mask_corners(mask, bounding_box=item["box"], config=corner_config)
                item["mask_quality"] = analysis["mask_quality"]
                item["corners"] = analysis["corners"]

        hazard_risks = [
            r for r in prediction.get("risks", []) if r.get("risk_type") != FURNITURE_RISK_TYPE
        ]
        rescored[name] = {
            "furniture": furniture,
            "risks": hazard_risks + engine.evaluate_furniture(furniture),
        }

    return rescored


def sweep_parameters(
    entries: dict[str, dict[str, Any]],
    predictions: dict[str, dict[str, Any]],
    masks: dict[str, np.ndarray],
    grid: dict[str, list[float]],
    iou_threshold: float = 0.5,
) -> list[dict[str, Any]]:
    """Izgara taraması: her ayar kombinasyonu için flag F1'i ve geometri kapsamını döndürür.

    Desteklenen anahtarlar: max_contour_complexity (köşe servisi),
    rounded_min_roundness, sharp_max_angle_degrees (kural motoru geometrisi).
    Sonuçlar F1'e, eşitlikte doğru tahmin edilen köşe tipi sayısına göre azalan
    sıralanır. Flag F1'i yalnızca yuvarlak-ceza yolundan etkilenir; köşe tipi
    doğruluğu ve kapsamı geometri ayarlarının asıl göstergesidir.
    """
    engine = RiskEngine()
    original_geometry = dict(engine.furniture_config.get("geometry", {}))
    base_config = CornerAnalysisConfig()
    names = list(grid)
    results = []

    for combination in itertools.product(*(grid[name] for name in names)):
        params = dict(zip(names, combination))
        corner_config = replace(
            base_config,
            max_contour_complexity=params.get(
                "max_contour_complexity", base_config.max_contour_complexity
            ),
        )
        engine.furniture_config["geometry"] = {
            **original_geometry,
            "rounded_min_roundness": params.get(
                "rounded_min_roundness", original_geometry.get("rounded_min_roundness")
            ),
            "sharp_max_angle_degrees": params.get(
                "sharp_max_angle_degrees", original_geometry.get("sharp_max_angle_degrees")
            ),
        }
        rescored = rescore_predictions(predictions, masks, engine, corner_config)
        report = evaluate_predictions(entries, rescored, engine, iou_threshold)
        results.append(
            {
                "params": params,
                "f1": report["furniture_flag"]["f1"],
                "precision": report["furniture_flag"]["precision"],
                "recall": report["furniture_flag"]["recall"],
                "corner_type_accuracy": report["corner_type"]["accuracy"],
                "corner_type_correct": report["corner_type"]["correct"],
                "geometry_coverage": report["corner_type"]["coverage"],
            }
        )

    engine.furniture_config["geometry"] = original_geometry

    return sorted(
        results,
        key=lambda row: (row["f1"] or 0.0, row["corner_type_correct"]),
        reverse=True,
    )
