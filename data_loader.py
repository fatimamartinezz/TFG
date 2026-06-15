"""
Limpieza basica del dataset VizWiz.

Este script valida las imagenes y guarda nuevas anotaciones limpias en
cleaned_data/. Esta pensado para ejecutarlo directamente desde el IDE.
"""

import json
from pathlib import Path

from PIL import Image


ROOT_DIR = "/home/training/fatima/TFG"
OUTPUT_DIR = "/home/training/fatima/TFG/cleaned_data"
SPLITS = ["train", "val", "test"]

# Dejar en None para validar todas las imagenes.
# Para hacer una prueba rapida se puede poner, por ejemplo, 100.
MAX_CHECK = None

def load_json(path):
    """Lee un archivo JSON y devuelve su contenido como diccionario."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def save_json(path, data):
    """Guarda un diccionario en JSON creando la carpeta destino si hace falta."""
    path = Path(path)
    path.parent.mkdir(exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

def validate_image(image_path):
    """Comprueba que una imagen exista, se pueda abrir y obtiene sus metadatos."""
    if not image_path.exists():
        return False, {"reason": "file_not_found"}

    try:
        with Image.open(image_path) as img:
            img.verify()

        with Image.open(image_path) as img:
            width, height = img.size
            return True, {
                "width": width,
                "height": height,
                "format": img.format,
            }
    except Exception as error:
        return False, {"reason": str(error)}

def clean_split(split):
    """Valida las imagenes de un split y conserva solo anotaciones con imagen valida."""
    print(f"\nProcesando {split}...")

    root_dir = Path(ROOT_DIR)
    output_dir = Path(OUTPUT_DIR)
    annotation_path = root_dir / "annotations" / f"{split}.json"
    image_dir = root_dir / split

    data = load_json(annotation_path)
    images = data.get("images", [])
    annotations = data.get("annotations", [])

    if MAX_CHECK is not None:
        images = images[:MAX_CHECK]

    valid_images = []
    invalid_images = []

    for i, image_info in enumerate(images):
        if (i + 1) % 1000 == 0:
            print(f"  {i + 1}/{len(images)} imagenes comprobadas")

        image_path = image_dir / image_info["file_name"]
        is_valid, result = validate_image(image_path)

        if is_valid:
            clean_image = dict(image_info)
            clean_image.update(result)
            valid_images.append(clean_image)
        else:
            invalid_images.append({
                "id": image_info["id"],
                "file_name": image_info["file_name"],
                "reason": result["reason"],
            })

    valid_ids = {img["id"] for img in valid_images}
    clean_annotations = [
        ann for ann in annotations
        if ann.get("image_id") in valid_ids
    ]

    clean_data = {
        "info": data.get("info", {}),
        "images": valid_images,
        "annotations": clean_annotations,
    }

    save_json(output_dir / f"{split}_clean.json", clean_data)

    if invalid_images:
        save_json(output_dir / f"{split}_invalid.json", invalid_images)

    stats = {
        "original_images": len(data.get("images", [])),
        "valid_images": len(valid_images),
        "invalid_images": len(invalid_images),
        "annotations": len(clean_annotations),
        "images_with_text": sum(bool(img.get("text_detected", False)) for img in valid_images),
        "images_without_text": sum(not bool(img.get("text_detected", False)) for img in valid_images),
    }

    print(f"  Imagenes validas: {stats['valid_images']}")
    print(f"  Imagenes invalidas: {stats['invalid_images']}")
    print(f"  Anotaciones conservadas: {stats['annotations']}")

    return stats

def main():
    """Ejecuta la limpieza completa para train, val y test."""
    print("Limpieza del dataset VizWiz")

    report = {}
    for split in SPLITS:
        report[split] = clean_split(split)

    save_json(Path(OUTPUT_DIR) / "cleaning_report.json", report)
    print(f"\nReporte guardado en: {Path(OUTPUT_DIR) / 'cleaning_report.json'}")
    print("Limpieza terminada")

if __name__ == "__main__":
    main()