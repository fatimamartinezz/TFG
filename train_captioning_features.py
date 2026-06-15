"""
Entrenamiento rapido usando features de imagen ya extraidas.

Antes de ejecutar:
1. data_loader.py
2. prepare_captioning_data.py
3. vocab.py
4. extract_image_features.py

 
Mejoras respecto a la version ultima:
- Decoder con atencion de Bahdanau (ve la imagen en cada paso).
- CosineAnnealingLR: el learning rate baja suavemente hasta eta_min.
- Gradient clipping: evita gradientes explosivos en el LSTM.
- Label smoothing: penaliza distribuciones demasiado "seguras".
- Evaluacion con BLEU-4 al final de cada epoca.
- Config del decoder guardada en JSON para que generate pueda recargarlo.
"""

import csv
import json
from pathlib import Path

import torch
import torch.nn as nn
from nltk.translate.bleu_score import SmoothingFunction, corpus_bleu
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from models import LSTMDecoder
from vocab import load_vocabulary


ROOT_DIR = "/home/training/fatima/TFG"
FEATURES_DIR = "/home/training/fatima/TFG/features"
OUTPUT_DIR = "/home/training/fatima/TFG/training_outputs_features"
VOCAB_PATH = "/home/training/fatima/TFG/cleaned_data/vocab.json"

MODEL_NAMES = [
    "resnet50",
    "efficientnet_b0",
    "densenet121",
    "vit_b_16",
    "swin_t",
    "maxvit_t",
]

EPOCHS = 35
BATCH_SIZE = 128 #probar 256
LEARNING_RATE = 1e-3
LR_ETA_MIN     = 1e-5    # LR minimo del scheduler coseno
NUM_WORKERS    = 0
MAX_GRAD_NORM  = 5.0      # clipping de gradientes
LABEL_SMOOTHING = 0.1     # label smoothing en CrossEntropyLoss
 
PATIENCE   = 5
MIN_DELTA  = 0.001
 
EMBED_DIM      = 256
HIDDEN_DIM     = 512
ATTENTION_DIM  = 256
DROPOUT        = 0.3
 
MAX_GENERATE_LENGTH = 30
BEAM_SIZE           = 3
LENGTH_PENALTY      = 0.7
REPEAT_PENALTY      = 1.5
 
# Numero de batches de validacion usados para calcular BLEU por epoca.
# Subir este valor da un BLEU mas preciso pero tarda mas.
BLEU_EVAL_BATCHES = 10
 
MAX_TRAIN_SAMPLES = None
MAX_VAL_SAMPLES   = None
 
# ──────────────────────────────────────────────────────────────────────────────
# Dataset
# ──────────────────────────────────────────────────────────────────────────────
class FeatureCaptionDataset(Dataset):
    """Dataset que empareja features visuales con captions tokenizadas."""

    def __init__(self, split, model_name, vocab, max_samples=None):
        """Carga features precomputadas y captions tokenizables de un split."""
        self.vocab = vocab
 
        feature_path = Path(FEATURES_DIR) / f"{model_name}_{split}_features.pt"
        feature_data = torch.load(feature_path, map_location="cpu")
 
        # features: (N, num_regions, feat_dim)
        self.features    = feature_data["features"]
        self.feature_dim = feature_data["feature_dim"]
        self.num_regions = feature_data["num_regions"]
 
        self.image_id_to_index = {
            int(img_id): i
            for i, img_id in enumerate(feature_data["image_ids"])
        }
 
        csv_path = Path(ROOT_DIR) / "cleaned_data" / f"{split}_captions.csv"
        self.rows = []
 
        with open(csv_path, "r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if int(row["image_id"]) in self.image_id_to_index:
                    self.rows.append(row)
 
        if max_samples is not None:
            self.rows = self.rows[:max_samples]
 
    def __len__(self):
        """Devuelve el numero de filas de captions disponibles."""
        return len(self.rows)
 
    def __getitem__(self, index):
        """Devuelve features de imagen, caption original y target tokenizado."""
        row       = self.rows[index]
        image_id  = int(row["image_id"])
        feat_idx  = self.image_id_to_index[image_id]
 
        return {
            "feature":   self.features[feat_idx],      # (num_regions, feat_dim)
            "caption":   row["caption"],
            "file_name": row["file_name"],
            "target":    self.vocab.encode(row["caption"]),
        }
 
def collate_features(batch):
    """Agrupa ejemplos, apila features y rellena secuencias de tokens."""
    features   = torch.stack([item["feature"] for item in batch])  # (B, R, D)
    captions   = [item["caption"] for item in batch]
    file_names = [item["file_name"] for item in batch]
 
    targets  = [torch.tensor(item["target"], dtype=torch.long) for item in batch]
    token_ids = nn.utils.rnn.pad_sequence(targets, batch_first=True, padding_value=0)
 
    return {
        "features":   features,
        "captions":   captions,
        "file_names": file_names,
        "input_ids":  token_ids[:, :-1],   # BOS ... ultimo_token
        "labels":     token_ids[:, 1:],    # primer_token ... EOS
    }

def get_device():
    """Selecciona cuda, mps o cpu para entrenar el decoder."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
 
def calculate_loss(logits, labels, loss_fn):
    """
    logits: (B, T, vocab_size)
    labels: (B, T)
    El decoder ya devuelve exactamente T logits para T tokens de entrada,
    por lo que no hace falta recortar.
    """
    return loss_fn(
        logits.reshape(-1, logits.shape[-1]),
        labels.reshape(-1),
    )
 
def generate_caption_beam(decoder, features, vocab, device):
    """
    Beam search paso a paso para el decoder con atencion.
    features: (num_regions, feat_dim)  — una sola imagen
    """
    features = features.unsqueeze(0).to(device)   # (1, R, D)
 
    # Estado inicial a partir de las features
    h, c = decoder.init_hidden(features)
 
    # Cada beam: (token_ids, score, h, c)
    beams          = [([vocab.bos_token_id], 0.0, h, c)]
    finished_beams = []
 
    for _ in range(MAX_GENERATE_LENGTH):
        candidates = []
 
        for token_ids, score, h_b, c_b in beams:
            if token_ids[-1] == vocab.eos_token_id:
                finished_beams.append((token_ids, score, h_b, c_b))
                candidates.append((token_ids, score, h_b, c_b))
                continue
 
            token   = torch.tensor([token_ids[-1]], dtype=torch.long, device=device)
            logits, h_new, c_new, _ = decoder.forward_step(token, features, h_b, c_b)
            log_probs = torch.log_softmax(logits[0], dim=0)
 
            # Penalizar UNK y repeticiones
            log_probs[vocab.unk_token_id] = -1e6
            for tid in token_ids:
                if tid not in (vocab.bos_token_id, vocab.eos_token_id):
                    log_probs[tid] -= REPEAT_PENALTY
 
            top_scores, top_ids = torch.topk(log_probs, BEAM_SIZE)
 
            for i in range(BEAM_SIZE):
                next_id    = int(top_ids[i].item())
                next_score = float(top_scores[i].item())
                candidates.append((
                    token_ids + [next_id],
                    score + next_score,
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
 
def evaluate_bleu(decoder, val_loader, vocab, device, n_batches=BLEU_EVAL_BATCHES):
    """Calcula BLEU-4 sobre los primeros n_batches del set de validacion."""
    decoder.eval()
    references  = []
    hypotheses  = []
    smoother    = SmoothingFunction().method1
 
    with torch.no_grad():
        for i, batch in enumerate(val_loader):
            if i >= n_batches:
                break
            features = batch["features"]
 
            for j in range(features.size(0)):
                generated   = generate_caption_beam(decoder, features[j], vocab, device)
                ref_caption = batch["captions"][j]
                references.append([ref_caption.lower().split()])
                hypotheses.append(generated.lower().split())
 
    bleu4 = corpus_bleu(references, hypotheses, smoothing_function=smoother)
    return bleu4
 
def save_examples(decoder, val_loader, vocab, device, output_file, n=5):
    """Guarda n ejemplos de captions reales vs generadas."""
    decoder.eval()
    examples = []
 
    with torch.no_grad():
        for batch in val_loader:
            features = batch["features"]
 
            for i in range(features.size(0)):
                generated = generate_caption_beam(decoder, features[i], vocab, device)
                examples.append({
                    "file_name":         batch["file_names"][i],
                    "real_caption":      batch["captions"][i],
                    "generated_caption": generated,
                })
                if len(examples) == n:
                    break
            if len(examples) == n:
                break
 
    with open(output_file, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["file_name", "real_caption", "generated_caption"],
        )
        writer.writeheader()
        writer.writerows(examples)
 
# Entrenamiento
def train_model(model_name, device, vocab):
    """Entrena, valida y guarda checkpoints del decoder para un encoder."""
    print(f"\n{'='*60}")
    print(f"Entrenamiento con features de: {model_name}")
    print(f"{'='*60}")
 
    train_dataset = FeatureCaptionDataset(
        "train", model_name, vocab, max_samples=MAX_TRAIN_SAMPLES,
    )
    val_dataset = FeatureCaptionDataset(
        "val", model_name, vocab, max_samples=MAX_VAL_SAMPLES,
    )
 
    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=NUM_WORKERS, collate_fn=collate_features,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=NUM_WORKERS, collate_fn=collate_features,
    )
 
    feature_dim = train_dataset.feature_dim
    num_regions = train_dataset.num_regions
 
    decoder = LSTMDecoder(
        vocab_size     = len(vocab),
        feature_dim    = feature_dim,
        embed_dim      = EMBED_DIM,
        hidden_dim     = HIDDEN_DIM,
        pad_id         = vocab.pad_token_id,
        dropout        = DROPOUT,
        attention_dim  = ATTENTION_DIM,
    ).to(device)
 
    # Label smoothing: evita que el modelo sea excesivamente seguro
    loss_fn   = nn.CrossEntropyLoss(
        ignore_index=vocab.pad_token_id,
        label_smoothing=LABEL_SMOOTHING,
    )
    optimizer = AdamW(decoder.parameters(), lr=LEARNING_RATE)
 
    # Scheduler coseno: LR baja suavemente hasta LR_ETA_MIN
    scheduler = CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=LR_ETA_MIN)
 
    output_dir = Path(OUTPUT_DIR) / model_name
    output_dir.mkdir(parents=True, exist_ok=True)
 
    # Guardamos la config del decoder para poder recargarlo en generate
    decoder_config = {
        "model_name":    model_name,
        "vocab_size":    len(vocab),
        "feature_dim":   feature_dim,
        "num_regions":   num_regions,
        "embed_dim":     EMBED_DIM,
        "hidden_dim":    HIDDEN_DIM,
        "attention_dim": ATTENTION_DIM,
        "dropout":       DROPOUT,
    }
    with open(output_dir / "decoder_config.json", "w", encoding="utf-8") as f:
        json.dump(decoder_config, f, indent=2)
 
    best_val_loss          = float("inf")
    best_epoch             = 0
    epochs_without_improve = 0
    history                = []
    start_epoch            = 1
 
    history_path      = output_dir / "history.json"
    last_decoder_path = output_dir / "last_decoder.pt"
    last_optimizer_path = output_dir / "last_optimizer.pt"
    last_scheduler_path = output_dir / "last_scheduler.pt"
 
    # ── Reanudar desde checkpoint si existe ──
    if history_path.exists() and last_decoder_path.exists():
        try:
            with open(history_path, "r", encoding="utf-8") as f:
                history = json.load(f)
 
            decoder.load_state_dict(torch.load(last_decoder_path, map_location=device))
 
            if last_optimizer_path.exists():
                optimizer.load_state_dict(torch.load(last_optimizer_path, map_location=device))
            if last_scheduler_path.exists():
                scheduler.load_state_dict(torch.load(last_scheduler_path, map_location=device))
 
            best_item              = min(history, key=lambda x: x["val_loss"])
            best_val_loss          = best_item["val_loss"]
            best_epoch             = best_item["epoch"]
            start_epoch            = history[-1]["epoch"] + 1
            epochs_without_improve = history[-1]["epoch"] - best_epoch
 
            print(f"Reanudando desde epoca {start_epoch}")
            print(f"Mejor epoca anterior: {best_epoch} (val_loss={best_val_loss:.4f})")
 
            if epochs_without_improve >= PATIENCE:
                print(f"{model_name} ya convergio por early stopping. Se salta.")
                return
 
        except RuntimeError:
            print("Checkpoint incompatible. Empezando desde cero.")
            history, best_val_loss, best_epoch, epochs_without_improve, start_epoch = [], float("inf"), 0, 0, 1
 
    print(f"Muestras train: {len(train_dataset)}  |  val: {len(val_dataset)}")
    print(f"Feature dim: {feature_dim}  |  num_regions: {num_regions}")
 
    for epoch in range(start_epoch, EPOCHS + 1):
        # ── Train ──
        decoder.train()
        train_loss_sum = 0.0
 
        for batch in tqdm(train_loader, desc=f"{model_name} ep{epoch} train"):
            features  = batch["features"].to(device)
            input_ids = batch["input_ids"].to(device)
            labels    = batch["labels"].to(device)
 
            optimizer.zero_grad()
            logits = decoder(features, input_ids)
            loss   = calculate_loss(logits, labels, loss_fn)
            loss.backward()
 
            # Gradient clipping: evita explosiones en el LSTM
            torch.nn.utils.clip_grad_norm_(decoder.parameters(), MAX_GRAD_NORM)
 
            optimizer.step()
            train_loss_sum += loss.item()
 
        train_loss = train_loss_sum / len(train_loader)
 
        # ── Validacion (loss) ──
        decoder.eval()
        val_loss_sum = 0.0
 
        with torch.no_grad():
            for batch in tqdm(val_loader, desc=f"{model_name} ep{epoch} val"):
                features  = batch["features"].to(device)
                input_ids = batch["input_ids"].to(device)
                labels    = batch["labels"].to(device)
                logits    = decoder(features, input_ids)
                loss      = calculate_loss(logits, labels, loss_fn)
                val_loss_sum += loss.item()
 
        val_loss = val_loss_sum / len(val_loader)
 
        # ── BLEU-4 en validacion ──
        bleu4 = evaluate_bleu(decoder, val_loader, vocab, device)
 
        # ── Scheduler ──
        scheduler.step()
        current_lr = scheduler.get_last_lr()[0]
 
        print(
            f"{model_name} | ep {epoch}/{EPOCHS} | "
            f"train_loss: {train_loss:.4f} | val_loss: {val_loss:.4f} | "
            f"BLEU-4: {bleu4:.4f} | LR: {current_lr:.6f}"
        )
 
        improved = val_loss < best_val_loss - MIN_DELTA
 
        history.append({
            "epoch":      epoch,
            "train_loss": train_loss,
            "val_loss":   val_loss,
            "bleu4":      bleu4,
            "lr":         current_lr,
            "is_best":    improved,
        })
 
        # ── Guardar checkpoints ──
        torch.save(decoder.state_dict(),   output_dir / "last_decoder.pt")
        torch.save(optimizer.state_dict(), output_dir / "last_optimizer.pt")
        torch.save(scheduler.state_dict(), output_dir / "last_scheduler.pt")
 
        if improved:
            best_val_loss          = val_loss
            best_epoch             = epoch
            epochs_without_improve = 0
            torch.save(decoder.state_dict(), output_dir / "best_decoder.pt")
            print(f"  → Nuevo mejor modelo (BLEU-4: {bleu4:.4f})")
        else:
            epochs_without_improve += 1
            print(f"  Sin mejora: {epochs_without_improve}/{PATIENCE}")
 
        with open(history_path, "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)
 
        summary = {
            "model_name":              model_name,
            "best_epoch":              best_epoch,
            "best_val_loss":           best_val_loss,
            "last_epoch":              epoch,
            "early_stopping_patience": PATIENCE,
            "training_finished":       False,
            "stop_reason":             "training",
        }
        with open(output_dir / "training_summary.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
 
        save_examples(decoder, val_loader, vocab, device,
                      output_dir / f"examples_epoch_{epoch}.csv")
 
        if epochs_without_improve >= PATIENCE:
            print("Early stopping activado.")
            summary["training_finished"] = True
            summary["stop_reason"]       = "early_stopping"
            with open(output_dir / "training_summary.json", "w", encoding="utf-8") as f:
                json.dump(summary, f, indent=2)
            break
 
    # ── Ejemplos del mejor modelo ──
    decoder.load_state_dict(torch.load(output_dir / "best_decoder.pt", map_location=device))
    save_examples(decoder, val_loader, vocab, device, output_dir / "best_examples.csv")
 
    print(f"\nEntrenamiento terminado para {model_name}")
    print(f"Mejor epoca: {best_epoch} | val_loss: {best_val_loss:.4f}")
    print(f"Resultados en: {output_dir}")
 
def main():
    """Entrena un decoder para cada conjunto de features definido."""
    device = get_device()
    print(f"Usando dispositivo: {device}")
 
    vocab = load_vocabulary(VOCAB_PATH)
 
    for model_name in MODEL_NAMES:
        train_model(model_name, device, vocab)
 
if __name__ == "__main__":
    main()
