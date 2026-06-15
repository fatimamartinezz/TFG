"""
Genera captions para las imagenes de test.

Antes de ejecutar:
1. extract_image_features.py (version actualizada, features 3D)
2. train_captioning_features.py (version actualizada, decoder con atencion)
 
Cambios respecto a la version anterior:
- Beam search paso a paso con estados ocultos (h, c) por beam.
- Carga la config del decoder desde decoder_config.json para no tener
  que duplicar hiperparametros aqui.
 
Salida:
- test_predictions/{MODEL_NAME}_test_captions.csv
"""

import csv
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from models import LSTMDecoder
from vocab import load_vocabulary

ROOT_DIR = "/home/training/fatima/TFG"
FEATURES_DIR = "/home/training/fatima/TFG/features"
TRAINING_DIR = "/home/training/fatima/TFG/training_outputs_features"
OUTPUT_DIR = "/home/training/fatima/TFG/test_predictions"
VOCAB_PATH = "/home/training/fatima/TFG/cleaned_data/vocab.json"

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

EMBED_DIM = 256
HIDDEN_DIM = 512
DROPOUT = 0.3

# Dataset de test
class TestFeatureDataset(Dataset):
    """Dataset de features precomputadas para imagenes de test."""

    def __init__(self, model_name):
        """Carga las features precomputadas de test para un encoder concreto."""
        feature_path = Path(FEATURES_DIR) / f"{model_name}_test_features.pt"
        data = torch.load(feature_path, map_location="cpu")
 
        self.features       = data["features"]# (N, num_regions, feat_dim)
        self.feature_dim    = data["feature_dim"]
        self.num_regions    = data["num_regions"]
        self.image_ids      = data["image_ids"]
        self.file_names     = data["file_names"]
        self.relative_paths = data["relative_paths"]
 
    def __len__(self):
        """Devuelve el numero de imagenes de test."""
        return len(self.features)
 
    def __getitem__(self, index):
        """Devuelve features y metadatos de una imagen de test."""
        return {
            "feature":       self.features[index],# (num_regions, feat_dim)
            "image_id":      self.image_ids[index],
            "file_name":     self.file_names[index],
            "relative_path": self.relative_paths[index],
        }
 
def collate_test(batch):
    """Agrupa ejemplos de test en un batch manteniendo metadatos como listas."""
    features = torch.stack([item["feature"] for item in batch])
    return {
        "features":       features,
        "image_ids":      [item["image_id"] for item in batch],
        "file_names":     [item["file_name"] for item in batch],
        "relative_paths": [item["relative_path"] for item in batch],
    }

# Utilidades
def get_device():
    """Selecciona cuda, mps o cpu para generar captions."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
 
def generate_caption_beam(decoder, features, vocab, device):
    """
    Beam search paso a paso para el decoder con atencion.
    features: (num_regions, feat_dim)  — una sola imagen
    """
    features = features.unsqueeze(0).to(device)   # (1, R, D)
 
    # Estado inicial aprendido desde las features
    h, c = decoder.init_hidden(features)
 
    # Cada beam: (token_ids, score, h, c)
    beams          = [([vocab.bos_token_id], 0.0, h, c)]
    finished_beams = []
 
    for _ in range(MAX_LENGTH):
        candidates = []
 
        for token_ids, score, h_b, c_b in beams:
            if token_ids[-1] == vocab.eos_token_id:
                finished_beams.append((token_ids, score, h_b, c_b))
                candidates.append((token_ids, score, h_b, c_b))
                continue
 
            token = torch.tensor([token_ids[-1]], dtype=torch.long, device=device)
            logits, h_new, c_new, _ = decoder.forward_step(
                token, features, h_b, c_b,
            )
            log_probs = torch.log_softmax(logits[0], dim=0)
 
            # Penalizar UNK y tokens ya generados
            log_probs[vocab.unk_token_id] = -1e6
            for tid in token_ids:
                if tid not in (vocab.bos_token_id, vocab.eos_token_id):
                    log_probs[tid] -= REPEAT_PENALTY
 
            top_scores, top_ids = torch.topk(log_probs, BEAM_SIZE)
 
            for i in range(BEAM_SIZE):
                candidates.append((
                    token_ids + [int(top_ids[i].item())],
                    score + float(top_scores[i].item()),
                    h_new, c_new,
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
    """Carga el decoder usando la config guardada durante el entrenamiento."""
    model_dir   = Path(TRAINING_DIR) / model_name
    config_path = model_dir / "decoder_config.json"
 
    if config_path.exists():
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        decoder = LSTMDecoder(
            vocab_size    = cfg["vocab_size"],
            feature_dim   = cfg["feature_dim"],
            embed_dim     = cfg["embed_dim"],
            hidden_dim    = cfg["hidden_dim"],
            pad_id        = vocab.pad_token_id,
            dropout       = cfg["dropout"],
            attention_dim = cfg["attention_dim"],
        )
    else:
        # Fallback: intentamos cargar con valores por defecto
        print(f"  AVISO: no se encontro decoder_config.json para {model_name}")
        feature_data = torch.load(
            Path(FEATURES_DIR) / f"{model_name}_test_features.pt",
            map_location="cpu",
        )
        decoder = LSTMDecoder(
            vocab_size  = len(vocab),
            feature_dim = feature_data["feature_dim"],
            embed_dim   = 256,
            hidden_dim  = 512,
            pad_id      = vocab.pad_token_id,
            dropout     = 0.3,
        )
 
    weights_path = model_dir / "best_decoder.pt"
    decoder.load_state_dict(torch.load(weights_path, map_location=device))
    decoder = decoder.to(device)
    decoder.eval()
    return decoder

# Generacion
def generate_model_captions(model_name, device, vocab):
    """Genera captions para todo test usando el mejor decoder de un modelo."""
    print(f"\nGenerando captions de test con: {model_name}")
 
    dataset    = TestFeatureDataset(model_name)
    dataloader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collate_test,
    )
 
    decoder = load_decoder(model_name, device, vocab)
 
    rows = []
 
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Generando"):
            features = batch["features"]   # (B, R, D) — en CPU hasta el beam
 
            for i in range(features.size(0)):
                caption = generate_caption_beam(decoder, features[i], vocab, device)
                rows.append({
                    "image_id":         batch["image_ids"][i],
                    "file_name":        batch["file_names"][i],
                    "relative_path":    batch["relative_paths"][i],
                    "generated_caption": caption,
                })
 
    output_dir  = Path(OUTPUT_DIR)
    output_dir.mkdir(exist_ok=True)
    output_path = output_dir / f"{model_name}_test_captions.csv"
 
    with open(output_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["image_id", "file_name", "relative_path", "generated_caption"],
        )
        writer.writeheader()
        writer.writerows(rows)
 
    print(f"Captions generadas: {len(rows)}")
    print(f"Guardadas en: {output_path}")
 
def main():
    """Genera archivos CSV de predicciones de test para todos los modelos."""
    device = get_device()
    print(f"Usando dispositivo: {device}")
 
    vocab = load_vocabulary(VOCAB_PATH)
 
    for model_name in MODEL_NAMES:
        generate_model_captions(model_name, device, vocab)
 
if __name__ == "__main__":
    main()