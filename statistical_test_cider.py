"""
Contraste estadistico entre modelos usando CIDEr por imagen.

Se usa Friedman porque todos los modelos se evaluan sobre las mismas imagenes
de validacion. Si Friedman sale significativo, se hacen comparaciones por pares
con Wilcoxon y correccion de Bonferroni.
"""
import csv
import itertools 
import argparse
from collections import defaultdict
from pathlib import Path
from pycocoevalcap.cider.cider import Cider

import numpy as np

OUTPUT_DIR = "/home/training/fatima/TFG/evaluation_outputs"
VAL_CAPTIONS_PATH = "/home/training/fatima/TFG/cleaned_data/val_captions.csv"

MODEL_NAMES = [
    "resnet50",
    "efficientnet_b0",
    "densenet121",
    "vit_b_16",
    "swin_t",
    "maxvit_t",
]

ALPHA = 0.05

def load_references(max_images=None):
    """Carga captions humanas de validacion agrupadas por image_id."""
    refs = defaultdict(list)

    with open(VAL_CAPTIONS_PATH, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            image_id = int(row["image_id"])
            caption = row["caption"].strip()
            if caption:
                refs[image_id].append(caption)

    image_ids = sorted(refs)
    if max_images is not None:
        image_ids = image_ids[:max_images]

    return {image_id: refs[image_id] for image_id in image_ids}

def load_predictions(model_name):
    """Carga captions generadas para un modelo."""
    path = Path(OUTPUT_DIR) / f"{model_name}_val_predictions.csv"
    predictions = {}

    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            predictions[int(row["image_id"])] = row["generated_caption"].strip()

    return predictions

def common_image_ids(refs, predictions_by_model):
    """Busca imagenes presentes en referencias y en todos los modelos."""
    ids = set(refs)
    for predictions in predictions_by_model.values():
        ids &= set(predictions)
    return sorted(ids)

def calculate_cider_scores(refs, predictions_by_model, image_ids):
    """Calcula CIDEr individual por imagen para cada modelo."""
    scores_by_model = {}
    gts = {image_id: refs[image_id] for image_id in image_ids}

    for model_name, predictions in predictions_by_model.items():
        res = {image_id: [predictions[image_id]] for image_id in image_ids}
        mean_score, image_scores = Cider().compute_score(gts, res)
        scores_by_model[model_name] = np.asarray(image_scores, dtype=float)
        print(f"{model_name}: CIDEr medio = {mean_score:.4f}")

    return scores_by_model

def save_per_image_scores(image_ids, scores_by_model):
    """Guarda una tabla con CIDEr por imagen y modelo."""
    path = Path(OUTPUT_DIR) / "cider_per_image_scores.csv"
    fieldnames = ["image_id"] + list(scores_by_model)

    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for index, image_id in enumerate(image_ids):
            row = {"image_id": image_id}
            for model_name, scores in scores_by_model.items():
                row[model_name] = float(scores[index])
            writer.writerow(row)

    print(f"\nScores por imagen guardados en: {path}")

def run_friedman(scores_by_model):
    """Aplica la prueba de Friedman."""
    from scipy.stats import friedmanchisquare

    model_names = list(scores_by_model)
    arrays = [scores_by_model[name] for name in model_names]
    statistic, p_value = friedmanchisquare(*arrays)

    n_images = len(arrays[0])
    n_models = len(arrays)
    kendall_w = statistic / (n_images * (n_models - 1))

    result = {
        "test": "Friedman",
        "metric": "CIDEr",
        "num_images": n_images,
        "num_models": n_models,
        "statistic": float(statistic),
        "p_value": float(p_value),
        "alpha": ALPHA,
        "kendall_w": float(kendall_w),
        "reject_h0": bool(p_value < ALPHA),
    }
    return result

def save_friedman_result(result):
    """Guarda el resultado de Friedman."""
    path = Path(OUTPUT_DIR) / "friedman_cider_result.csv"

    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(result))
        writer.writeheader()
        writer.writerow(result)

    print(f"Resultado Friedman guardado en: {path}")

def format_p_value(value):
    """Formatea p-valores para que queden claros en tablas."""
    if value < 0.001:
        return "< 0.001"
    return f"{value:.4f}"

def save_table_png(headers, rows, path, title):
    """Guarda una tabla sencilla en formato PNG."""
    import matplotlib.pyplot as plt

    fig_width = max(8, len(headers) * 1.5)
    fig_height = max(2.5, len(rows) * 0.45 + 1.5)

    fig, ax = plt.subplots(figsize=(fig_width, fig_height))
    ax.axis("off")
    ax.set_title(title, fontsize=12, weight="bold", pad=12)

    table = ax.table(
        cellText=rows,
        colLabels=headers,
        loc="center",
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.35)

    for (row, _), cell in table.get_celld().items():
        if row == 0:
            cell.set_text_props(weight="bold")
            cell.set_facecolor("#e8eef7")
        else:
            cell.set_facecolor("#ffffff")

    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Tabla PNG guardada en: {path}")

def save_friedman_png(result):
    """Guarda una tabla PNG con el resultado principal de Friedman."""
    path = Path(OUTPUT_DIR) / "friedman_cider_result.png"
    headers = [
        "Metrica",
        "N imagenes",
        "Modelos",
        "Estadistico",
        "p-valor",
        "Kendall W",
        "Decision",
    ]
    decision = "Se rechaza H0" if result["reject_h0"] else "No se rechaza H0"
    rows = [[
        result["metric"],
        str(result["num_images"]),
        str(result["num_models"]),
        f"{result['statistic']:.4f}",
        format_p_value(result["p_value"]),
        f"{result['kendall_w']:.4f}",
        decision,
    ]]
    save_table_png(headers, rows, path, "Contraste de Friedman sobre CIDEr")

def run_wilcoxon_posthoc(scores_by_model):
    """Compara modelos por pares con Wilcoxon y Bonferroni."""
    from scipy.stats import wilcoxon

    rows = []
    pairs = list(itertools.combinations(scores_by_model.keys(), 2))
    num_comparisons = len(pairs)

    for model_a, model_b in pairs:
        scores_a = scores_by_model[model_a]
        scores_b = scores_by_model[model_b]

        try:
            statistic, p_value = wilcoxon(scores_a, scores_b, zero_method="wilcox")
        except ValueError:
            statistic, p_value = np.nan, 1.0

        p_adjusted = min(float(p_value) * num_comparisons, 1.0)
        mean_a = float(np.mean(scores_a))
        mean_b = float(np.mean(scores_b))

        rows.append({
            "model_a": model_a,
            "model_b": model_b,
            "mean_cider_a": mean_a,
            "mean_cider_b": mean_b,
            "difference_a_minus_b": mean_a - mean_b,
            "wilcoxon_statistic": float(statistic),
            "p_value": float(p_value),
            "p_value_bonferroni": p_adjusted,
            "significant": p_adjusted < ALPHA,
        })

    return rows

def save_posthoc(rows):
    """Guarda la tabla post-hoc de Wilcoxon."""
    path = Path(OUTPUT_DIR) / "wilcoxon_cider_posthoc.csv"

    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(f"Post-hoc Wilcoxon guardado en: {path}")

def save_significant_posthoc_table(rows):
    """Guarda una tabla PNG solo con comparaciones significativas."""
    significant_rows = [row for row in rows if row["significant"]]
    path = Path(OUTPUT_DIR) / "wilcoxon_cider_significant.png"

    headers = [
        "Modelo A",
        "Modelo B",
        "CIDEr A",
        "CIDEr B",
        "Dif. A-B",
        "p ajustado",
    ]

    if significant_rows:
        table_rows = [
            [
                row["model_a"],
                row["model_b"],
                f"{row['mean_cider_a']:.4f}",
                f"{row['mean_cider_b']:.4f}",
                f"{row['difference_a_minus_b']:.4f}",
                format_p_value(row["p_value_bonferroni"]),
            ]
            for row in significant_rows
        ]
    else:
        table_rows = [["-", "-", "-", "-", "-", "Sin diferencias significativas"]]

    save_table_png(
        headers,
        table_rows,
        path,
        "Comparaciones post-hoc significativas con Wilcoxon-Bonferroni",
    )

def print_result(friedman_result, posthoc_rows=None):
    """Imprime una interpretacion corta del contraste."""
    print("\nResultado del contraste de Friedman")
    print(f"Estadistico: {friedman_result['statistic']:.4f}")
    print(f"p-value: {friedman_result['p_value']:.6f}")
    print(f"Kendall W: {friedman_result['kendall_w']:.4f}")

    if friedman_result["reject_h0"]:
        print("Decision: se rechaza H0. Hay diferencias significativas.")
    else:
        print("Decision: no se rechaza H0. No hay evidencia suficiente.")

    if posthoc_rows:
        print("\nComparaciones significativas tras Bonferroni:")
        significant_rows = [row for row in posthoc_rows if row["significant"]]
        if not significant_rows:
            print("Ninguna comparacion por pares queda significativa.")
        for row in significant_rows:
            print(
                f"{row['model_a']} vs {row['model_b']} | "
                f"p_adj={row['p_value_bonferroni']:.6f} | "
                f"dif={row['difference_a_minus_b']:.4f}"
            )

def parse_args():
    """Argumentos de linea de comandos."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=MODEL_NAMES)
    parser.add_argument("--max-images", type=int, default=None)
    return parser.parse_args()

def main():
    """Ejecuta Friedman y Wilcoxon sobre CIDEr por imagen."""
    args = parse_args()

    refs = load_references(max_images=args.max_images)
    predictions_by_model = {
        model_name: load_predictions(model_name)
        for model_name in args.models
    }

    image_ids = common_image_ids(refs, predictions_by_model)
    print(f"Imagenes comunes evaluadas: {len(image_ids)}")

    scores_by_model = calculate_cider_scores(refs, predictions_by_model, image_ids)
    save_per_image_scores(image_ids, scores_by_model)

    friedman_result = run_friedman(scores_by_model)
    save_friedman_result(friedman_result)
    save_friedman_png(friedman_result)

    posthoc_rows = None
    if friedman_result["reject_h0"]:
        posthoc_rows = run_wilcoxon_posthoc(scores_by_model)
        save_posthoc(posthoc_rows)
        save_significant_posthoc_table(posthoc_rows)

    print_result(friedman_result, posthoc_rows=posthoc_rows)

if __name__ == "__main__":
    main()