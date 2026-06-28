"""
Exploracion sencilla del dataset VizWiz.

Sirve para obtener estadisticas y algunas figuras para la memoria
"""
import json
import random
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT_DIR = "/home/training/fatima/TFG"
CLEAN_DIR = "/home/training/fatima/TFG/cleaned_data"
OUTPUT_DIR = "/home/training/fatima/TFG/exploration_outputs"
SPLITS = ["train", "val", "test"]

Path(OUTPUT_DIR).mkdir(exist_ok=True)

def load_split(split):
    """Carga el JSON limpio correspondiente a un split."""
    path = Path(CLEAN_DIR) / f"{split}_clean.json"
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def analyze_split(split, data):
    """Calcula y muestra estadisticas basicas de imagenes y anotaciones."""
    images = data["images"]
    annotations = data.get("annotations", [])

    print(f"\nANALISIS {split.upper()}")
    print(f"Imagenes: {len(images)}")
    print(f"Anotaciones: {len(annotations)}")

    with_text = sum(bool(img.get("text_detected", False)) for img in images)
    without_text = len(images) - with_text
    print(f"Imagenes con texto: {with_text}")
    print(f"Imagenes sin texto: {without_text}")

    if images and "width" in images[0]:
        widths = [img["width"] for img in images]
        heights = [img["height"] for img in images]
        print(f"Anchura media: {np.mean(widths):.1f}")
        print(f"Altura media: {np.mean(heights):.1f}")
        print(f"Anchura min/max: {min(widths)} / {max(widths)}")
        print(f"Altura min/max: {min(heights)} / {max(heights)}")

    if annotations:
        caption_lengths = []
        rejected = 0
        precanned = 0
        captions_by_image = {}

        for ann in annotations:
            if ann.get("caption"):
                caption_lengths.append(len(ann["caption"].split()))
            if ann.get("is_rejected", False):
                rejected += 1
            if ann.get("is_precanned", False):
                precanned += 1

            image_id = ann.get("image_id")
            captions_by_image[image_id] = captions_by_image.get(image_id, 0) + 1

        print(f"Captions rechazadas: {rejected}")
        print(f"Captions precanned: {precanned}")
        print(f"Captions por imagen media: {np.mean(list(captions_by_image.values())):.2f}")

        if caption_lengths:
            print(f"Longitud media caption: {np.mean(caption_lengths):.2f} palabras")
            print(f"Longitud min/max caption: {min(caption_lengths)} / {max(caption_lengths)}")

    return {
        "split": split,
        "images": len(images),
        "annotations": len(annotations),
        "with_text": with_text,
        "without_text": without_text,
    }

def save_sample_images(split, data, n=6):
    """Guarda una figura con una muestra aleatoria de imagenes del split."""
    images = data["images"]
    sample_images = random.sample(images, min(n, len(images)))

    cols = 3
    rows = int(np.ceil(len(sample_images) / cols))

    fig, axes = plt.subplots(rows, cols, figsize=(15, 5 * rows))
    axes = np.array(axes).reshape(-1)

    for i, img_info in enumerate(sample_images):
        image_path = Path(ROOT_DIR) / split / img_info["file_name"]

        if image_path.exists():
            img = Image.open(image_path)
            axes[i].imshow(img)
            title = img_info["file_name"]
            if img_info.get("text_detected", False):
                title += "\nCon texto"
            else:
                title += "\nSin texto"
            axes[i].set_title(title, fontsize=9)
        else:
            axes[i].text(0.5, 0.5, "Imagen no encontrada", ha="center")

        axes[i].axis("off")

    for j in range(len(sample_images), len(axes)):
        axes[j].axis("off")

    plt.tight_layout()
    output_path = Path(OUTPUT_DIR) / f"{split}_samples.png"
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"Figura guardada: {output_path}")

def save_text_detection_plot(report):
    """Genera un grafico de barras con imagenes con y sin texto detectado."""
    splits = [item["split"] for item in report]
    with_text = [item["with_text"] for item in report]
    without_text = [item["without_text"] for item in report]

    x = np.arange(len(splits))

    plt.figure(figsize=(8, 5))
    plt.bar(x, with_text, label="Con texto")
    plt.bar(x, without_text, bottom=with_text, label="Sin texto")
    plt.xticks(x, [s.upper() for s in splits])
    plt.ylabel("Numero de imagenes")
    plt.title("Imagenes con y sin texto detectado")
    plt.legend()
    plt.tight_layout()

    output_path = Path(OUTPUT_DIR) / "text_detection_stats.png"
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"Figura guardada: {output_path}")

def main():
    """Ejecuta el analisis exploratorio y guarda figuras y reporte."""
    print("Exploracion del dataset VizWiz")

    report = []

    for split in SPLITS:
        data = load_split(split)
        split_report = analyze_split(split, data)
        report.append(split_report)
        save_sample_images(split, data)

    save_text_detection_plot(report)

    report_path = Path(OUTPUT_DIR) / "exploration_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(f"\nReporte guardado en: {report_path}")

if __name__ == "__main__":
    main()