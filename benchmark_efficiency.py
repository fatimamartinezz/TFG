"""
Benchmark de eficiencia computacional durante el entrenamiento.

Mide, para cada arquitectura visual, el numero de parametros, el tiempo de una
epoca de entrenamiento del decoder y el pico de memoria GPU consumido usando
features ya extraidas.

Este script NO mide inferencia. Mide el coste de entrenar el decoder a partir
de las features precomputadas, que es el enfoque principal del proyecto.

No toca checkpoints existentes porque crea instancias nuevas del decoder solo
para esta medicion.
"""

import json
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import DataLoader

from models import LSTMDecoder, ImageEncoderSpatial
from vocab import load_vocabulary
from train_captioning_features import (
    FeatureCaptionDataset,
    collate_features,
    calculate_loss,
    get_device,
    MODEL_NAMES,
    BATCH_SIZE,
    EMBED_DIM,
    HIDDEN_DIM,
    ATTENTION_DIM,
    DROPOUT,
    LEARNING_RATE,
    MAX_GRAD_NORM,
    LABEL_SMOOTHING,
    VOCAB_PATH,
)


SEED = 37
OUTPUT_PATH = "/home/training/fatima/TFG/evaluation_outputs/efficiency_benchmark.json"
WARMUP_BATCHES = 5


def count_parameters(model):
    """Cuenta el numero total de parametros de un modulo."""
    return sum(parameter.numel() for parameter in model.parameters())


def benchmark_model(model_name, vocab, device):
    """Mide tamano, tiempo por epoca y memoria pico para una arquitectura."""
    encoder = ImageEncoderSpatial(model_name, pretrained=False)
    encoder_params = count_parameters(encoder)
    del encoder

    train_dataset = FeatureCaptionDataset("train", model_name, vocab)
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        collate_fn=collate_features,
    )

    decoder = LSTMDecoder(
        vocab_size=len(vocab),
        feature_dim=train_dataset.feature_dim,
        embed_dim=EMBED_DIM,
        hidden_dim=HIDDEN_DIM,
        pad_id=vocab.pad_token_id,
        dropout=DROPOUT,
        attention_dim=ATTENTION_DIM,
    ).to(device)
    decoder_params = count_parameters(decoder)

    loss_fn = nn.CrossEntropyLoss(
        ignore_index=vocab.pad_token_id,
        label_smoothing=LABEL_SMOOTHING,
    )
    optimizer = AdamW(decoder.parameters(), lr=LEARNING_RATE)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    decoder.train()
    epoch_seconds = 0.0

    for batch_index, batch in enumerate(train_loader):
        features = batch["features"].to(device)
        input_ids = batch["input_ids"].to(device)
        labels = batch["labels"].to(device)

        if batch_index == WARMUP_BATCHES and device.type == "cuda":
            torch.cuda.synchronize(device)

        is_timed = batch_index >= WARMUP_BATCHES
        if is_timed:
            batch_start = time.time()

        optimizer.zero_grad()
        logits = decoder(features, input_ids)
        loss = calculate_loss(logits, labels, loss_fn)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(decoder.parameters(), MAX_GRAD_NORM)
        optimizer.step()

        if is_timed:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            epoch_seconds += time.time() - batch_start

    measured_batches = len(train_loader) - WARMUP_BATCHES
    seconds_per_batch = epoch_seconds / measured_batches
    estimated_full_epoch_seconds = seconds_per_batch * len(train_loader)

    peak_memory_gb = (
        torch.cuda.max_memory_allocated(device) / (1024 ** 3)
        if device.type == "cuda" else None
    )

    return {
        "model_name": model_name,
        "benchmark_type": "decoder_training_from_precomputed_features",
        "encoder_params_millions": round(encoder_params / 1e6, 2),
        "decoder_params_millions": round(decoder_params / 1e6, 2),
        "feature_dim": train_dataset.feature_dim,
        "num_regions": train_dataset.num_regions,
        "total_batches": len(train_loader),
        "seconds_per_batch": round(seconds_per_batch, 4),
        "estimated_epoch_seconds": round(estimated_full_epoch_seconds, 2),
        "peak_memory_gb": round(peak_memory_gb, 3) if peak_memory_gb is not None else None,
    }


def main():
    """Ejecuta el benchmark de entrenamiento para todas las arquitecturas."""
    torch.manual_seed(SEED)

    device = get_device()
    print(f"usando dispositivo: {device}")

    vocab = load_vocabulary(VOCAB_PATH)
    results = []

    for model_name in MODEL_NAMES:
        print(f"midiendo {model_name}")
        result = benchmark_model(model_name, vocab, device)
        results.append(result)
        print(result)

    output_path = Path(OUTPUT_PATH)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"resultados guardados en: {output_path}")

if __name__ == "__main__":
    main()