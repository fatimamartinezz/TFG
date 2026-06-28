"""
Prepara los CSV necesarios para entrenar image captioning.

Entrada:
- cleaned_data/train_clean.json
- cleaned_data/val_clean.json
- cleaned_data/test_clean.json

Salida:
- cleaned_data/train_captions.csv
- cleaned_data/val_captions.csv
- cleaned_data/test_images.csv
- cleaned_data/captioning_report.json
"""

import csv
import json
from pathlib import Path

ROOT_DIR = "/home/training/fatima/TFG"
OUTPUT_DIR = "/home/training/fatima/TFG/cleaned_data"
SPLITS = ["train", "val", "test"]

# Normalmente interesa quitar captions rechazadas o frases plantilla.
INCLUDE_REJECTED = False
INCLUDE_PRECANNED = False

def load_json(path):
    """Lee un archivo JSON limpio del dataset."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def save_json(path, data):
    """Guarda un diccionario como JSON con formato legible."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

def keep_caption(annotation):
    """Decide si una caption se conserva segun filtros de rechazo y precanned."""
    if not annotation.get("caption"):
        return False
    if annotation.get("is_rejected", False) and not INCLUDE_REJECTED:
        return False
    if annotation.get("is_precanned", False) and not INCLUDE_PRECANNED:
        return False
    return True

def write_csv(path, rows):
    """Escribe filas de captions o imagenes en un CSV con columnas fijas."""
    columns = [
        "split",
        "image_id",
        "annotation_id",
        "file_name",
        "relative_path",
        "caption",
        "text_detected",
        "width",
        "height",
        "aspect_ratio",
        "is_rejected",
        "is_precanned",
    ]

    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

def prepare_train_or_val(split, data):
    """Crea el CSV de captions para train o val usando solo captions validas."""
    images = data["images"]
    annotations = data.get("annotations", [])
    image_by_id = {img["id"]: img for img in images}

    rows = []
    captions_per_image = {}

    for ann in annotations:
        if not keep_caption(ann):
            continue

        image_id = ann["image_id"]
        img = image_by_id.get(image_id)
        if img is None:
            continue

        width = img.get("width")
        height = img.get("height")

        rows.append({
            "split": split,
            "image_id": image_id,
            "annotation_id": ann.get("id"),
            "file_name": img["file_name"],
            "relative_path": f"{split}/{img['file_name']}",
            "caption": ann["caption"],
            "text_detected": bool(img.get("text_detected", False)),
            "width": width,
            "height": height,
            "aspect_ratio": round(width / height, 6) if width and height else "",
            "is_rejected": bool(ann.get("is_rejected", False)),
            "is_precanned": bool(ann.get("is_precanned", False)),
        })
        captions_per_image[image_id] = captions_per_image.get(image_id, 0) + 1

    output_dir = Path(OUTPUT_DIR)
    csv_path = output_dir / f"{split}_captions.csv"
    write_csv(csv_path, rows)

    images_without_caption = 0
    for img in images:
        if captions_per_image.get(img["id"], 0) == 0:
            images_without_caption += 1

    return {
        "images": len(images),
        "caption_rows": len(rows),
        "images_with_caption": len(captions_per_image),
        "images_without_caption_after_filter": images_without_caption,
        "output_file": str(csv_path),
    }

def prepare_test(split, data):
    """Crea el CSV de test sin captions, manteniendo metadatos de imagen."""
    rows = []

    for img in data["images"]:
        width = img.get("width")
        height = img.get("height")

        rows.append({
            "split": split,
            "image_id": img["id"],
            "annotation_id": "",
            "file_name": img["file_name"],
            "relative_path": f"{split}/{img['file_name']}",
            "caption": "",
            "text_detected": bool(img.get("text_detected", False)),
            "width": width,
            "height": height,
            "aspect_ratio": round(width / height, 6) if width and height else "",
            "is_rejected": "",
            "is_precanned": "",
        })

    output_dir = Path(OUTPUT_DIR)
    csv_path = output_dir / "test_images.csv"
    write_csv(csv_path, rows)

    return {
        "images": len(rows),
        "caption_rows": 0,
        "output_file": str(csv_path),
    }

def main():
    """Genera los CSV de captioning y un reporte para todos los splits."""
    print("Preparando datos para captioning")

    report = {}

    for split in SPLITS:
        print(f"\nProcesando {split}...")
        output_dir = Path(OUTPUT_DIR)
        data = load_json(output_dir / f"{split}_clean.json")

        if split in ["train", "val"]:
            report[split] = prepare_train_or_val(split, data)
            print(f"  Captions guardadas: {report[split]['caption_rows']}")
            print(f"  Imagenes sin caption tras filtro: {report[split]['images_without_caption_after_filter']}")
        else:
            report[split] = prepare_test(split, data)
            print(f"  Imagenes test guardadas: {report[split]['images']}")

    report["include_rejected"] = INCLUDE_REJECTED
    report["include_precanned"] = INCLUDE_PRECANNED

    save_json(Path(OUTPUT_DIR) / "captioning_report.json", report)
    print(f"\nReporte guardado en: {Path(OUTPUT_DIR) / 'captioning_report.json'}")

if __name__ == "__main__":
    main()