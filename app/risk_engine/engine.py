import json
from pathlib import Path

from app.risk_engine.labels import describe_hazard_label, normalize_hazard_label


class RiskEngine:
    def __init__(self, rules_path: str = "config/risk_rules.json"):
        self.rules_path = self._resolve_rules_path(rules_path)
        self.config = self._load_rules()
        self.target_group = self.config.get("target_group", "children_2_6")
        self.rules = self.config.get("rules", [])
        self.furniture_config = self.config.get("furniture_corner") or {}
        self.furniture_rules = self.furniture_config.get("rules", [])

    @staticmethod
    def _resolve_rules_path(rules_path: str) -> Path:
        path = Path(rules_path).expanduser()

        if path.is_absolute():
            return path

        repo_root = Path(__file__).resolve().parents[2]
        return repo_root / path

    def _load_rules(self) -> dict:
        if not self.rules_path.exists():
            raise FileNotFoundError(
                f"Risk kuralları bulunamadı: {self.rules_path}"
            )

        with self.rules_path.open("r", encoding="utf-8") as file:
            config = json.load(file)

        if not isinstance(config, dict):
            raise ValueError(
                "Risk kuralları JSON kökünde bir nesne olmalıdır."
            )

        rules = config.get("rules")

        if not isinstance(rules, list):
            raise ValueError(
                "Risk kuralları dosyasındaki 'rules' alanı "
                "bir liste olmalıdır."
            )

        furniture_config = config.get("furniture_corner")

        if furniture_config is not None:
            if not isinstance(furniture_config, dict) or not isinstance(
                furniture_config.get("rules", []), list
            ):
                raise ValueError(
                    "Risk kuralları dosyasındaki 'furniture_corner.rules' alanı "
                    "bir liste olmalıdır."
                )

        return config

    @staticmethod
    def _normalize_label(label: str) -> str:
        normalized_label = normalize_hazard_label(label)

        if normalized_label is None:
            return ""

        return normalized_label

    def _find_matching_rule(self, detection_label: str) -> dict | None:
        normalized_detection_label = self._normalize_label(
            detection_label
        )

        for rule in self.rules:
            for rule_label in rule.get("labels", []):
                normalized_rule_label = self._normalize_label(
                    rule_label
                )

                if (
                    normalized_detection_label
                    == normalized_rule_label
                    or normalized_rule_label
                    in normalized_detection_label
                ):
                    return rule

        return None

    @staticmethod
    def _meets_min_detection_score(rule: dict, score: object) -> bool:
        """Kuralın isteğe bağlı `min_detection_score` değerini uygular.

        Genel tespit eşiği düşük tutulur; yanlış alarm üreten nesneler için
        kural başına daha yüksek bir eşik tanımlanabilir.
        """
        minimum = rule.get("min_detection_score")

        if minimum is None:
            return True

        return isinstance(score, (int, float)) and float(score) >= float(minimum)

    def evaluate(self, detections: list[dict]) -> list[dict]:
        results = []

        for detection in detections:
            label = detection.get("label")

            if not isinstance(label, str) or not label.strip():
                continue

            normalized_label = describe_hazard_label(label)

            if normalized_label is None:
                continue

            rule = self._find_matching_rule(label)

            if rule is None:
                continue

            if not self._meets_min_detection_score(rule, detection.get("score")):
                continue

            results.append(
                {
                    **detection,
                    "raw_label": detection.get("raw_label", normalized_label.raw_label),
                    "canonical_label": normalized_label.canonical_label,
                    "display_label": normalized_label.display_label,
                    "rule_id": rule.get("id"),
                    "risk_level": rule["risk_level"],
                    "risk_score": rule.get("risk_score"),
                    "reason": rule["reason"],
                    "recommendation": rule["recommendation"],
                    "target_group": self.target_group,
                }
            )

        return results

    def _find_furniture_rule(self, canonical_label: str) -> dict | None:
        for rule in self.furniture_rules:
            if canonical_label in rule.get("categories", []):
                return rule

        return None

    def _risk_level_for_score(self, score: float) -> str:
        thresholds = self.furniture_config.get("level_thresholds", {})

        if score >= thresholds.get("high", 70):
            return "high"

        if score >= thresholds.get("medium", 45):
            return "medium"

        return "low"

    def assess_corner_evidence(self, corners: list[dict], mask_quality: dict | None) -> dict:
        """Köşe adaylarından risk düzenleyicisi için kanıt özeti çıkarır.

        Geometri yalnızca maske kabul edilebilir ve en az bir `valid_candidate`
        köşe varsa güvenilir sayılır. Aksi halde kanıt "low" güvenle döner ve
        puan değiştirilmez; nesne türü önceliği tek başına kalır.
        """
        geometry = self.furniture_config.get("geometry", {})
        max_angle = geometry.get("sharp_max_angle_degrees", 110)
        rounded_roundness = geometry.get("rounded_min_roundness", 0.15)

        mask_status = (mask_quality or {}).get("status")
        valid_convex = [
            corner
            for corner in corners
            if corner.get("status") == "valid_candidate"
            and corner.get("convexity") == "convex"
        ]
        confidence = "high" if mask_status == "acceptable" and valid_convex else "low"

        def is_rounded(corner: dict) -> bool:
            roundness = corner.get("roundness_estimate")
            return roundness is not None and roundness >= rounded_roundness

        sharp = [
            corner
            for corner in valid_convex
            if corner.get("angle_degrees") is not None
            and corner["angle_degrees"] <= max_angle
            and not is_rounded(corner)
        ]
        rounded = [corner for corner in valid_convex if is_rounded(corner)]

        return {
            "geometry_confidence": confidence,
            "mask_quality_status": mask_status,
            "convex_corner_count": sum(
                1 for corner in corners if corner.get("convexity") == "convex"
            ),
            "valid_corner_count": len(valid_convex),
            "sharp_corner_count": len(sharp),
            "rounded_corner_count": len(rounded),
            "sharp_corners": [{"x": c["x"], "y": c["y"]} for c in sharp],
        }

    def evaluate_furniture(self, furniture: list[dict]) -> list[dict]:
        """Mobilya köşe risklerini üretir: tür önceliği + geometri düzenleyicisi."""
        results = []
        geometry = self.furniture_config.get("geometry", {})
        min_emit_score = self.furniture_config.get("min_emit_score", 0)

        for item in furniture:
            canonical_label = item.get("canonical_label")
            rule = self._find_furniture_rule(canonical_label) if canonical_label else None

            if rule is None:
                continue

            if not self._meets_min_detection_score(rule, item.get("score")):
                continue

            evidence = self.assess_corner_evidence(
                item.get("corners", []),
                item.get("mask_quality"),
            )
            score = float(rule["base_score"])

            if evidence["geometry_confidence"] == "high":
                if evidence["sharp_corner_count"] > 0:
                    score += geometry.get("sharp_corner_bonus", 0)
                elif evidence["rounded_corner_count"] == evidence["valid_corner_count"]:
                    score += geometry.get("rounded_corner_penalty", 0)

            if score < min_emit_score:
                continue

            results.append(
                {
                    "label": item.get("label", canonical_label),
                    "raw_label": item.get("raw_label"),
                    "canonical_label": canonical_label,
                    "display_label": item.get("display_label"),
                    "score": item.get("score"),
                    "box": item.get("box"),
                    "rule_id": rule["id"],
                    "risk_type": "furniture_corner",
                    "risk_level": self._risk_level_for_score(score),
                    "risk_score": round(score),
                    "reason": rule["reason"],
                    "recommendation": rule["recommendation"],
                    "target_group": self.target_group,
                    "corner_evidence": evidence,
                }
            )

        return results
