"""Etiketleme ve değerlendirme komut satırı aracı.

Repo kökünden çalıştırın::

    python -m evaluation.run prelabel     # görselleri modelle ön-etiketle
    python -m evaluation.run validate     # etiket dosyasını denetle
    python -m evaluation.run evaluate     # metrik raporu
    python -m evaluation.run sweep        # eşik taraması (modelsiz, önbellekten)

Ayrıntılar için evaluation/README.md.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

from evaluation.labels import (
    FURNITURE_CATEGORIES,
    HAZARD_CATEGORIES,
    labeled_entries,
    load_labels,
    save_labels,
    validate_labels,
)

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parent
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
DEFAULT_GRID = {
    "max_contour_complexity": [0.75, 1.0, 1.5, 2.0, 3.0],
    "rounded_min_roundness": [0.08, 0.15, 0.30, 99.0],
    "sharp_max_angle_degrees": [100, 110, 120],
}


def list_images(images_dir: Path) -> list[Path]:
    return sorted(
        path
        for path in images_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )


def code_version() -> str:
    """Önbelleğin hangi kodla üretildiğini işaretler (git sha, kirliyse +dirty)."""
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=REPO_ROOT, capture_output=True, text=True, check=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "app", "config"],
            cwd=REPO_ROOT, capture_output=True, text=True, check=True,
        ).stdout.strip()
        return sha + ("+dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)

    if isinstance(value, (np.floating,)):
        return float(value)

    if isinstance(value, (np.bool_,)):
        return bool(value)

    raise TypeError(f"JSON'a çevrilemiyor: {type(value)}")


def cache_paths(cache_dir: Path, image_name: str) -> tuple[Path, Path]:
    return cache_dir / f"{image_name}.json", cache_dir / f"{image_name}.masks.npz"


def run_pipeline(image_path: Path, cache_dir: Path, image_name: str) -> dict[str, Any]:
    """Pipeline'ı çalıştırır, tahmini ve mobilya maskelerini önbelleğe yazar."""
    import tempfile

    from app.services.image_analysis_service import analyze_image

    masks: list[np.ndarray] = []

    with tempfile.TemporaryDirectory(prefix="room-safety-eval-") as scratch:
        result = analyze_image(
            image_path,
            output_directory=scratch,
            result_image_path=Path(scratch) / "result.jpg",
            print_debug=False,
            furniture_masks_out=masks,
        )

    prediction = {
        "code_version": code_version(),
        "furniture": result["furniture"],
        "risks": result["risks"],
    }
    json_path, masks_path = cache_paths(cache_dir, image_name)
    cache_dir.mkdir(parents=True, exist_ok=True)

    with json_path.open("w", encoding="utf-8") as file:
        json.dump(prediction, file, ensure_ascii=False, indent=2, default=_json_default)

    np.savez_compressed(masks_path, masks=np.stack(masks) if masks else np.zeros((0, 1, 1), bool))

    return prediction


def load_cached(cache_dir: Path, image_name: str) -> tuple[dict | None, np.ndarray | None]:
    json_path, masks_path = cache_paths(cache_dir, image_name)

    if not json_path.exists():
        return None, None

    with json_path.open("r", encoding="utf-8") as file:
        prediction = json.load(file)

    masks = None

    if masks_path.exists():
        with np.load(masks_path) as archive:
            masks = archive["masks"]

    return prediction, masks


def draw_preview(image_path: Path, entry: dict[str, Any], output_path: Path) -> None:
    from PIL import Image, ImageDraw

    image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(image)

    for kind, color in (("furniture", "orange"), ("hazards", "red")):
        for item in entry.get(kind, []):
            x_min, y_min, x_max, y_max = item["box"]
            draw.rectangle((x_min, y_min, x_max, y_max), outline=color, width=4)
            draw.text(
                (x_min + 4, y_min + 4),
                f"{item['id']} {item['category']}",
                fill=color,
            )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path, format="JPEG", quality=90)


def build_prelabel_entry(prediction: dict[str, Any]) -> dict[str, Any]:
    """Tahminlerden, elle düzeltilecek yarım bir etiket girdisi üretir."""
    furniture = []

    for index, item in enumerate(prediction["furniture"], start=1):
        category = item.get("canonical_label")
        furniture.append(
            {
                "id": f"f{index}",
                "category": category if category in FURNITURE_CATEGORIES else None,
                "box": [round(value) for value in item["box"]],
                "corner_type": None,
                "flag": None,
                "notes": "",
            }
        )

    hazards = []
    hazard_risks = [r for r in prediction["risks"] if r.get("risk_type") != "furniture_corner"]

    for index, risk in enumerate(hazard_risks, start=1):
        category = risk.get("canonical_label")
        hazards.append(
            {
                "id": f"h{index}",
                "category": category if category in HAZARD_CATEGORIES else None,
                "box": [round(value) for value in risk["box"]],
            }
        )

    return {"labeled": False, "furniture": furniture, "hazards": hazards}


def command_prelabel(args: argparse.Namespace) -> int:
    images = list_images(args.images)

    if not images:
        print(f"{args.images} içinde görsel yok. JPEG/PNG dosyalarını oraya koyun.")
        return 1

    labels = load_labels(args.labels)
    added = 0

    for image_path in images:
        name = image_path.relative_to(args.images).as_posix()

        if name in labels["images"]:
            print(f"atlandı (zaten var): {name}")
            continue

        print(f"analiz ediliyor: {name}")
        prediction = run_pipeline(image_path, args.cache, name)
        entry = build_prelabel_entry(prediction)
        labels["images"][name] = entry
        draw_preview(image_path, entry, args.previews / f"{Path(name).stem}.jpg")
        added += 1

    save_labels(args.labels, labels)
    print(
        f"\n{added} görsel eklendi -> {args.labels}\n"
        f"Önizlemeler: {args.previews} (kutu id'leri çizili)\n"
        "Sıradaki adım: JSON'u düzeltin (category, corner_type, flag), bittiğinde "
        '"labeled": true yapın, sonra `python -m evaluation.run validate`.'
    )
    return 0


def command_validate(args: argparse.Namespace) -> int:
    labels = load_labels(args.labels)
    errors = validate_labels(labels)
    entries = labels.get("images", {})
    labeled = labeled_entries(labels)
    print(f"{len(entries)} görsel, {len(labeled)} etiketli (labeled=true), "
          f"{len(entries) - len(labeled)} bekliyor.")

    for name in labeled:
        if not (args.images / name).exists():
            errors.append(f"{name}: görsel dosyası {args.images} içinde yok.")

    for error in errors:
        print(f"HATA: {error}")

    print("Etiketler geçerli." if not errors else f"{len(errors)} hata var.")
    return 1 if errors else 0


def _load_predictions(args: argparse.Namespace, entries: dict) -> tuple[dict, dict]:
    predictions: dict[str, Any] = {}
    masks: dict[str, np.ndarray] = {}
    version = code_version()
    stale: list[str] = []

    for name in entries:
        prediction, image_masks = (None, None) if args.refresh else load_cached(args.cache, name)

        if prediction is None:
            image_path = args.images / name

            if not image_path.exists():
                print(f"UYARI: {name} görseli yok, atlandı.")
                continue

            print(f"analiz ediliyor: {name}")
            prediction = run_pipeline(image_path, args.cache, name)
            _, image_masks = load_cached(args.cache, name)

        if prediction.get("code_version") != version:
            stale.append(name)

        predictions[name] = prediction

        if image_masks is not None:
            masks[name] = image_masks

    if stale:
        print(
            f"UYARI: {len(stale)} önbellek girdisi farklı kod sürümüyle üretilmiş "
            f"(şimdi: {version}). Güncel sonuç için --refresh kullanın."
        )

    return predictions, masks


def command_evaluate(args: argparse.Namespace) -> int:
    from app.risk_engine.engine import RiskEngine
    from evaluation.metrics import evaluate_predictions, format_report

    labels = load_labels(args.labels)
    errors = validate_labels(labels)

    if errors:
        print("Etiketler geçersiz; önce `validate` çalıştırın:")
        print("\n".join(f"  {error}" for error in errors[:10]))
        return 1

    entries = labeled_entries(labels)

    if not entries:
        print('Etiketli görsel yok ("labeled": true olan girdi gerekli).')
        return 1

    predictions, _ = _load_predictions(args, entries)
    report = evaluate_predictions(entries, predictions, RiskEngine(), args.iou)
    print(format_report(report))
    args.report.parent.mkdir(parents=True, exist_ok=True)

    with args.report.open("w", encoding="utf-8") as file:
        json.dump(report, file, ensure_ascii=False, indent=2)

    print(f"\nRapor: {args.report}")

    if len(entries) < 30:
        print(
            f"\nNOT: yalnızca {len(entries)} etiketli görsel var; bu sayıda yüzdeler "
            "gürültülüdür, ayar kararları için ≥50 görsel hedefleyin."
        )

    return 0


def command_sweep(args: argparse.Namespace) -> int:
    from evaluation.metrics import sweep_parameters

    labels = load_labels(args.labels)
    errors = validate_labels(labels)

    if errors:
        print("Etiketler geçersiz; önce `validate` çalıştırın.")
        return 1

    entries = labeled_entries(labels)
    predictions, masks = _load_predictions(args, entries)
    missing_masks = [name for name in predictions if name not in masks]

    if missing_masks:
        print(f"Maske önbelleği eksik: {missing_masks}. `evaluate --refresh` çalıştırın.")
        return 1

    results = sweep_parameters(entries, predictions, masks, DEFAULT_GRID, args.iou)
    print(f"{len(results)} kombinasyon, en iyi {args.top}:\n")
    header = f"{'complexity':>10} {'roundness':>9} {'angle':>6} | {'F1':>5} {'prec':>5} {'rec':>5} | {'tip doğ.':>8} {'kapsam':>6}"
    print(header)

    def pct(value: float | None) -> str:
        return "  n/a" if value is None else f"{value * 100:4.0f}%"

    for row in results[: args.top]:
        params = row["params"]
        print(
            f"{params['max_contour_complexity']:>10} {params['rounded_min_roundness']:>9} "
            f"{params['sharp_max_angle_degrees']:>6} | {pct(row['f1'])} {pct(row['precision'])} "
            f"{pct(row['recall'])} | {pct(row['corner_type_accuracy']):>8} "
            f"{pct(row['geometry_coverage']):>6}"
        )

    print(
        "\nUYARI: Küçük bir sette en iyi kombinasyon aşırı uyum (overfit) olabilir. "
        "Ayarı değiştirmeden önce sonucu etiketlenmemiş yeni görsellerde doğrulayın. "
        "Flag F1'i yalnızca 'yuvarlak ceza' yolundan etkilenir; geometri ayarları için "
        "köşe tipi doğruluğuna ve kapsama bakın."
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m evaluation.run",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--images", type=Path, default=ROOT / "images")
    parser.add_argument("--labels", type=Path, default=ROOT / "labels.json")
    parser.add_argument("--cache", type=Path, default=ROOT / "cache")
    parser.add_argument("--previews", type=Path, default=ROOT / "previews")
    parser.add_argument("--report", type=Path, default=ROOT / "report.json")
    parser.add_argument("--iou", type=float, default=0.5, help="eşleme IoU eşiği")
    subcommands = parser.add_subparsers(dest="command", required=True)

    subcommands.add_parser("prelabel", help="görselleri modelle ön-etiketle").set_defaults(
        handler=command_prelabel
    )
    subcommands.add_parser("validate", help="etiket dosyasını denetle").set_defaults(
        handler=command_validate
    )

    evaluate = subcommands.add_parser("evaluate", help="metrik raporu üret")
    evaluate.add_argument("--refresh", action="store_true", help="önbelleği yok say, yeniden çalıştır")
    evaluate.set_defaults(handler=command_evaluate)

    sweep = subcommands.add_parser("sweep", help="eşik taraması (önbellekten)")
    sweep.add_argument("--refresh", action="store_true")
    sweep.add_argument("--top", type=int, default=10)
    sweep.set_defaults(handler=command_sweep)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.handler(args)


if __name__ == "__main__":
    sys.exit(main())
