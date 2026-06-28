"""
Evalua los modelos de captioning en validacion.

Metricas:
- BLEU-1, BLEU-2, BLEU-3, BLEU-4
- ROUGE-L
- CIDEr
- SPICE
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from models import LSTMDecoder
from vocab import load_vocabulary

from pycocoevalcap.bleu.bleu import Bleu
from pycocoevalcap.cider.cider import Cider
from pycocoevalcap.rouge.rouge import Rouge
from pycocoevalcap.spice.spice import Spice

ROOT_DIR = "/home/training/fatima/TFG"
FEATURES_DIR = "/home/training/fatima/TFG/features"
TRAINING_DIR = "/home/training/fatima/TFG/training_outputs_features"
OUTPUT_DIR = "/home/training/fatima/TFG/evaluation_outputs"
VOCAB_PATH = "/home/training/fatima/TFG/cleaned_data/vocab.json"
VAL_CAPTIONS_PATH = "/home/training/fatima/TFG/cleaned_data/val_captions.csv"

MODEL_NAMES = [
    "resnet50",
    "efficientnet_b0",
    "densenet121",
    "vit_b_16",
    "swin_t",
    "maxvit_t",
]

BATCH_SIZE = 128
MAX_LENGTH = 30
BEAM_SIZE = 3
LENGTH_PENALTY = 0.7
REPEAT_PENALTY = 1.5
MAX_METRIC_WORDS = 50  # Limite para evitar que captions OCR muy largas rompan SPICE.

class ValFeatureDataset(Dataset):
    """Dataset de features de validacion usado para generar predicciones."""

    def __init__(self, model_name, image_ids=None):
        """Carga features de validacion y opcionalmente filtra por image_id."""
        feature_path = Path(FEATURES_DIR) / f"{model_name}_val_features.pt"
        data = torch.load(feature_path, map_location="cpu")

        allowed_ids = set(int(i) for i in image_ids) if image_ids is not None else None

        rows = []
        for index, image_id in enumerate(data["image_ids"]):
            image_id = int(image_id)
            if allowed_ids is None or image_id in allowed_ids:
                rows.append({
                    "feature": data["features"][index],
                    "image_id": image_id,
                    "file_name": data["file_names"][index],
                    "relative_path": data["relative_paths"][index],
                })

        self.rows = rows

    def __len__(self):
        """Devuelve el numero de imagenes de validacion a evaluar."""
        return len(self.rows)

    def __getitem__(self, index):
        """Devuelve features y metadatos de una imagen de validacion."""
        return self.rows[index]

def collate_features(batch):
    """Agrupa features y metadatos de validacion en un batch."""
    return {
        "features": torch.stack([item["feature"] for item in batch]),
        "image_ids": [item["image_id"] for item in batch],
        "file_names": [item["file_name"] for item in batch],
        "relative_paths": [item["relative_path"] for item in batch],
    }

def get_device():
    """Selecciona cuda, mps o cpu para generar captions de validacion."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")

def generate_caption_beam(decoder, features, vocab, device):
    """Genera una caption con beam search para una sola imagen."""
    features = features.unsqueeze(0).to(device)
    h, c = decoder.init_hidden(features)
    beams = [([vocab.bos_token_id], 0.0, h, c)]
    finished_beams = []

    for _ in range(MAX_LENGTH):
        candidates = []

        for token_ids, score, h_b, c_b in beams:
            if token_ids[-1] == vocab.eos_token_id:
                finished_beams.append((token_ids, score, h_b, c_b))
                candidates.append((token_ids, score, h_b, c_b))
                continue

            token = torch.tensor([token_ids[-1]], dtype=torch.long, device=device)
            logits, h_new, c_new, _ = decoder.forward_step(token, features, h_b, c_b)
            log_probs = torch.log_softmax(logits[0], dim=0)

            log_probs[vocab.unk_token_id] = -1e6
            for tid in token_ids:
                if tid not in (vocab.bos_token_id, vocab.eos_token_id):
                    log_probs[tid] -= REPEAT_PENALTY

            top_scores, top_ids = torch.topk(log_probs, BEAM_SIZE)

            for i in range(BEAM_SIZE):
                candidates.append((
                    token_ids + [int(top_ids[i].item())],
                    score + float(top_scores[i].item()),
                    h_new,
                    c_new,
                ))

        candidates.sort(
            key=lambda x: x[1] / (len(x[0]) ** LENGTH_PENALTY),
            reverse=True,
        )
        beams = candidates[:BEAM_SIZE]

        if all(b[0][-1] == vocab.eos_token_id for b in beams):
            break

    finished_beams.extend(beams)
    best = max(
        finished_beams,
        key=lambda x: x[1] / (len(x[0]) ** LENGTH_PENALTY),
    )
    return vocab.decode(best[0])

def load_decoder(model_name, device, vocab):
    """Reconstruye el decoder de un modelo y carga su mejor checkpoint."""
    model_dir = Path(TRAINING_DIR) / model_name
    config_path = model_dir / "decoder_config.json"
    weights_path = model_dir / "best_decoder.pt"

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    decoder = LSTMDecoder(
        vocab_size=cfg["vocab_size"],
        feature_dim=cfg["feature_dim"],
        embed_dim=cfg["embed_dim"],
        hidden_dim=cfg["hidden_dim"],
        pad_id=vocab.pad_token_id,
        dropout=cfg["dropout"],
        attention_dim=cfg["attention_dim"],
    )
    decoder.load_state_dict(torch.load(weights_path, map_location=device))
    decoder = decoder.to(device)
    decoder.eval()
    return decoder

def load_references(max_images=None):
    """Carga las captions reales de validacion agrupadas por imagen."""
    refs = defaultdict(list)
    file_names = {}

    with open(VAL_CAPTIONS_PATH, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            image_id = int(row["image_id"])
            if row["caption"]:
                refs[image_id].append(row["caption"])
                file_names[image_id] = row["file_name"]

    image_ids = sorted(refs)
    if max_images is not None:
        image_ids = image_ids[:max_images]

    refs = {image_id: refs[image_id] for image_id in image_ids}
    file_names = {image_id: file_names[image_id] for image_id in image_ids}
    return refs, file_names

def prediction_path(model_name, max_images=None):
    """Construye la ruta del CSV cacheado de predicciones de validacion."""
    suffix = f"_first_{max_images}" if max_images is not None else ""
    return Path(OUTPUT_DIR) / f"{model_name}_val_predictions{suffix}.csv"

def generate_predictions(model_name, refs, vocab, device, max_images=None, force=False):
    """Genera o reutiliza captions de validacion para un modelo."""
    output_path = prediction_path(model_name, max_images=max_images)
    if output_path.exists() and not force:
        return output_path

    dataset = ValFeatureDataset(model_name, image_ids=refs.keys())
    dataloader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collate_features,
    )
    decoder = load_decoder(model_name, device, vocab)

    rows = []
    with torch.no_grad():
        for batch in tqdm(dataloader, desc=f"{model_name} val"):
            features = batch["features"]
            for i in range(features.size(0)):
                rows.append({
                    "image_id": batch["image_ids"][i],
                    "file_name": batch["file_names"][i],
                    "relative_path": batch["relative_paths"][i],
                    "generated_caption": generate_caption_beam(
                        decoder, features[i], vocab, device,
                    ),
                })

    Path(OUTPUT_DIR).mkdir(exist_ok=True)
    with open(output_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["image_id", "file_name", "relative_path", "generated_caption"],
        )
        writer.writeheader()
        writer.writerows(rows)

    return output_path

def load_predictions(path):
    """Lee un CSV de predicciones y devuelve caption generada por image_id."""
    predictions = {}
    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            predictions[int(row["image_id"])] = row["generated_caption"]
    return predictions


def truncate_words(text, max_words=MAX_METRIC_WORDS):
    """Recorta un texto a un numero maximo de palabras."""
    words = text.split()
    if len(words) <= max_words:
        return text
    return " ".join(words[:max_words])

def truncate_metric_inputs(gts, res, max_words=MAX_METRIC_WORDS):
    """Aplica truncado a referencias y predicciones para metricas sensibles."""
    truncated_gts = {
        image_id: [truncate_words(caption, max_words) for caption in captions]
        for image_id, captions in gts.items()
    }
    truncated_res = {
        image_id: [truncate_words(caption, max_words) for caption in captions]
        for image_id, captions in res.items()
    }
    return truncated_gts, truncated_res


def compute_coco_metrics(refs, predictions):
    """Calcula metricas COCO comparando referencias y predicciones."""
    image_ids = sorted(set(refs) & set(predictions))
    gts = {
        image_id: refs[image_id]
        for image_id in image_ids
    }
    res = {
        image_id: [predictions[image_id]]
        for image_id in image_ids
    }

    scorers = [
        (Bleu(4), ["BLEU-1", "BLEU-2", "BLEU-3", "BLEU-4"]),
        (Rouge(), "ROUGE-L"),
        (Cider(), "CIDEr"),
        (Spice(), "SPICE"),
    ]

    metrics = {"num_images": len(image_ids)}
    for scorer, method in scorers:
        scorer_gts, scorer_res = gts, res
        if method == "SPICE":
            scorer_gts, scorer_res = truncate_metric_inputs(gts, res)

        try:
            score, _ = scorer.compute_score(scorer_gts, scorer_res)
        except Exception as error:
            print(f"AVISO: no se pudo calcular {method}: {error}")
            continue

        if isinstance(method, list):
            for name, value in zip(method, score):
                metrics[name] = float(value)
        else:
            metrics[method] = float(score)

    return metrics

def format_metric(value):
    """Formatea una metrica numerica para tablas comparativas."""
    if value in (None, ""):
        return "-"
    return f"{float(value):.4f}"


def build_comparison_table(all_metrics, metric_names):
    """Construye una tabla comparativa como DataFrame de pandas."""
    import pandas as pd

    rows = []
    for model_name, metrics in all_metrics.items():
        row = {"Modelo": model_name}
        for name in metric_names:
            if name == "model":
                continue
            if name == "num_images":
                row[name] = metrics.get(name, "")
            else:
                row[name] = format_metric(metrics.get(name, ""))
        rows.append(row)

    return pd.DataFrame(rows)


def table(csv_path=Path(OUTPUT_DIR) / "caption_metrics.csv"):
    """Carga caption_metrics.csv y devuelve una tabla comparativa en pandas."""
    import pandas as pd

    df = pd.read_csv(csv_path)
    df = df.rename(columns={"model": "Modelo"})
    for column in df.columns:
        if column not in ("Modelo", "num_images"):
            df[column] = df[column].apply(format_metric)
    return df


def save_table_png(df, path):
    """Guarda una imagen PNG con la tabla de metricas."""
    import matplotlib.pyplot as plt

    rows, cols = df.shape
    fig_width = max(10, cols * 1.2)
    fig_height = max(2.5, rows * 0.45 + 1.2)

    fig, ax = plt.subplots(figsize=(fig_width, fig_height))
    ax.axis("off")

    table_plot = ax.table(
        cellText=df.values,
        colLabels=df.columns,
        loc="center",
        cellLoc="center",
    )
    table_plot.auto_set_font_size(False)
    table_plot.set_fontsize(9)
    table_plot.scale(1, 1.35)

    for (row, _), cell in table_plot.get_celld().items():
        if row == 0:
            cell.set_text_props(weight="bold")
            cell.set_facecolor("#e8eef7")
        else:
            cell.set_facecolor("#ffffff")

    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)

def save_metric_barplot(all_metrics, path):
    """Guarda una grafica comparando CIDEr y SPICE por modelo."""
    import numpy as np
    import matplotlib.pyplot as plt

    model_names = list(all_metrics.keys())
    cider_values = [all_metrics[name].get("CIDEr", 0.0) for name in model_names]
    spice_values = [all_metrics[name].get("SPICE", 0.0) for name in model_names]

    x = np.arange(len(model_names))
    width = 0.36

    fig, ax = plt.subplots(figsize=(10, 5))
    bars_cider = ax.bar(
        x - width / 2,
        cider_values,
        width,
        label="CIDEr",
        color="#4c78a8",
    )
    bars_spice = ax.bar(
        x + width / 2,
        spice_values,
        width,
        label="SPICE",
        color="#f58518",
    )

    ax.set_title("Comparacion de modelos segun CIDEr y SPICE")
    ax.set_ylabel("Puntuacion")
    ax.set_xticks(x)
    ax.set_xticklabels(model_names, rotation=25, ha="right")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    for bars in (bars_cider, bars_spice):
        for bar in bars:
            height = bar.get_height()
            ax.annotate(
                f"{height:.3f}",
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_summary(all_metrics, max_images=None):
    """Guarda las metricas finales en JSON, CSV y PNG, e imprime una tabla."""
    suffix = f"_first_{max_images}" if max_images is not None else ""
    output_dir = Path(OUTPUT_DIR)
    json_path = output_dir / f"caption_metrics{suffix}.json"
    csv_path = output_dir / f"caption_metrics{suffix}.csv"
    png_path = output_dir / f"caption_metrics{suffix}.png"
    plot_path = output_dir / f"caption_metrics_cider_spice{suffix}.png"

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(all_metrics, f, indent=2, ensure_ascii=False)

    metric_names = [
        "model",
        "num_images",
        "BLEU-1",
        "BLEU-2",
        "BLEU-3",
        "BLEU-4",
        "ROUGE-L",
        "CIDEr",
        "SPICE",
    ]
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=metric_names)
        writer.writeheader()
        for model_name, metrics in all_metrics.items():
            row = {"model": model_name}
            row.update(metrics)
            writer.writerow(row)

    comparison_table = build_comparison_table(all_metrics, metric_names)
    save_table_png(comparison_table, png_path)
    save_metric_barplot(all_metrics, plot_path)

    print(f"Metricas guardadas en: {csv_path}")
    print(f"Tabla PNG guardada en: {png_path}")
    print(f"Grafica CIDEr/SPICE guardada en: {plot_path}")
    print(f"Detalle guardado en: {json_path}")
    print("\nTabla comparativa:")
    print(comparison_table.to_string(index=False))


def parse_args():
    """Define argumentos de linea de comandos para limitar modelos o imagenes."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=MODEL_NAMES)
    parser.add_argument("--max-images", type=int, default=None)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main():
    """Ejecuta generacion/cache de predicciones y evaluacion de metricas."""
    args = parse_args()
    Path(OUTPUT_DIR).mkdir(exist_ok=True)

    device = get_device()
    print(f"Usando dispositivo: {device}")

    vocab = load_vocabulary(VOCAB_PATH)
    refs, _ = load_references(max_images=args.max_images)

    all_metrics = {}
    for model_name in args.models:
        print(f"\nEvaluando {model_name}")
        pred_path = generate_predictions(
            model_name,
            refs,
            vocab,
            device,
            max_images=args.max_images,
            force=args.force,
        )
        predictions = load_predictions(pred_path)
        metrics = compute_coco_metrics(refs, predictions)
        all_metrics[model_name] = metrics
        print(metrics)

    save_summary(all_metrics, max_images=args.max_images)

if __name__ == "__main__":
    main()