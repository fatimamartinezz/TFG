"""
Vocabulario sencillo para las captions de VizWiz.

La idea es parecida al Tokenizer de Keras:
1. leer textos
2. crear word2idx
3. convertir frases a listas de indices
"""
import csv
import json
import re
from collections import Counter
from pathlib import Path

ROOT_DIR = "/home/training/fatima/TFG"
TRAIN_CSV = "/home/training/fatima/TFG/cleaned_data/train_captions.csv"
VOCAB_PATH = "/home/training/fatima/TFG/cleaned_data/vocab.json"

MIN_FREQ = 2
MAX_LENGTH = 40

PAD_TOKEN = "<PAD>"
BOS_TOKEN = "<BOS>"
EOS_TOKEN = "<EOS>"
UNK_TOKEN = "<UNK>"

class CaptionVocabulary:
    """Gestiona tokenizacion, codificacion y decodificacion de captions."""

    def __init__(self, word2idx=None, max_length=MAX_LENGTH):
        """Inicializa el vocabulario con tokens especiales o uno ya existente."""
        if word2idx is None:
            self.word2idx = {
                PAD_TOKEN: 0,
                BOS_TOKEN: 1,
                EOS_TOKEN: 2,
                UNK_TOKEN: 3,
            }
        else:
            self.word2idx = word2idx

        self.idx2word = {idx: word for word, idx in self.word2idx.items()}
        self.max_length = max_length
        self.pad_token_id = self.word2idx[PAD_TOKEN]
        self.bos_token_id = self.word2idx[BOS_TOKEN]
        self.eos_token_id = self.word2idx[EOS_TOKEN]
        self.unk_token_id = self.word2idx[UNK_TOKEN]
        self.token_to_id = self.word2idx
        self.id_to_token = self.idx2word

    def __len__(self):
        """Devuelve el numero total de tokens del vocabulario."""
        return len(self.word2idx)

    def tokenize(self, text):
        """Convierte una caption en tokens simples de palabras y signos."""
        text = text.lower()
        return re.findall(r"[a-z0-9]+|[^\w\s]", text)

    def build(self, captions):
        """Construye el vocabulario a partir de las captions de entrenamiento."""
        counter = Counter()

        for caption in captions:
            tokens = self.tokenize(caption)
            counter.update(tokens)

        for word, freq in counter.most_common():
            if freq >= MIN_FREQ and word not in self.word2idx:
                self.word2idx[word] = len(self.word2idx)

        self.idx2word = {idx: word for word, idx in self.word2idx.items()}
        self.id_to_token = self.idx2word

    def encode(self, caption):
        """Convierte una caption en ids incluyendo BOS, EOS y truncado maximo."""
        tokens = self.tokenize(caption)
        ids = [self.bos_token_id]

        for token in tokens:
            ids.append(self.word2idx.get(token, self.unk_token_id))

        ids.append(self.eos_token_id)

        if len(ids) > self.max_length:
            ids = ids[:self.max_length]
            ids[-1] = self.eos_token_id

        return ids

    def decode(self, ids):
        """Convierte ids generados por el modelo en texto legible."""
        words = []

        for idx in ids:
            word = self.idx2word.get(int(idx), UNK_TOKEN)

            if word == EOS_TOKEN:
                break

            if word in [PAD_TOKEN, BOS_TOKEN]:
                continue

            words.append(word)

        text = " ".join(words)
        text = clean_decoded_text(text)
        return text

    def save(self, path):
        """Guarda el vocabulario en un archivo JSON."""
        data = {
            "word2idx": self.word2idx,
            "max_length": self.max_length,
        }

        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

def read_captions(csv_path):
    """Lee todas las captions no vacias de un CSV."""
    captions = []

    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get("caption"):
                captions.append(row["caption"])

    return captions

def load_vocabulary(path):
    """Carga un vocabulario guardado manteniendo compatibilidad de formatos."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Compatibilidad con vocabularios anteriores.
    if "word2idx" in data:
        word2idx = data["word2idx"]
    else:
        word2idx = data["token_to_id"]

    vocab = CaptionVocabulary(
        word2idx={word: int(idx) for word, idx in word2idx.items()},
        max_length=data.get("max_length", MAX_LENGTH),
    )

    return vocab

def clean_decoded_text(text):
    """Limpia espacios y puntuacion despues de decodificar tokens."""
    text = re.sub(r"\s+([.,!?;:])", r"\1", text)
    text = re.sub(r"([.,!?;:])\1+", r"\1", text)
    text = re.sub(r"\s+", " ", text).strip()

    text = text.replace(" ' ", "'")
    text = text.replace(" s ", "'s ")
    text = text.replace(" n't", "n't")

    return text

def main():
    """Construye y guarda el vocabulario desde las captions de train."""
    print("Creando vocabulario")

    captions = read_captions(TRAIN_CSV)
    vocab = CaptionVocabulary()
    vocab.build(captions)
    vocab.save(VOCAB_PATH)

    print(f"Captions leidas: {len(captions)}")
    print(f"Tamano del vocabulario: {len(vocab)}")
    print(f"Vocabulario guardado en: {VOCAB_PATH}")

if __name__ == "__main__":
    main()