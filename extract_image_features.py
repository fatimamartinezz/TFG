"""
Extrae features de imagenes con un encoder preentrenado.

Esto acelera mucho el entrenamiento porque el encoder visual se ejecuta una
sola vez. Luego el decoder se entrena usando estos vectores ya guardados.

Cambio respecto a la version anterior:
- Ahora se guarda un tensor 3D (num_images, num_regions, feat_dim) en vez
  de un vector 1D por imagen. Esto permite al decoder usar atencion.
"""

import json
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from models import ImageEncoderSpatial, get_encoder_transform

ROOT_DIR = "/home/training/fatima/TFG"
OUTPUT_DIR = "/home/training/fatima/TFG/features"

MODEL_NAMES = [
    "resnet50",
    "efficientnet_b0",
    "densenet121",
    "vit_b_16",
    "swin_t",
    "maxvit_t",
]

PRETRAINED   = True
BATCH_SIZE   = 32   # reducido porque los tensores 3D ocupan mas memoria subir sino a 64
NUM_WORKERS  = 0
SPLITS       = ["train", "val", "test"]
 
class ImageOnlyDataset(Dataset):
    """Dataset que devuelve imagenes y metadatos sin captions."""

    def __init__(self, split, transform):
        """Carga la lista de imagenes de un split y guarda su transformacion."""
        self.root_dir  = Path(ROOT_DIR)
        self.split     = split
        self.transform = transform
 
        json_path = self.root_dir / "cleaned_data" / f"{split}_clean.json"
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
 
        self.images = data["images"]
 
    def __len__(self):
        """Devuelve el numero de imagenes del split."""
        return len(self.images)
 
    def __getitem__(self, index):
        """Abre una imagen, aplica transformaciones y devuelve sus metadatos."""
        image_info = self.images[index]
        image_path = self.root_dir / self.split / image_info["file_name"]
 
        image = Image.open(image_path).convert("RGB")
        image = self.transform(image)
 
        return {
            "image":         image,
            "image_id":      image_info["id"],
            "file_name":     image_info["file_name"],
            "relative_path": f"{self.split}/{image_info['file_name']}",
        }
 
def get_device():
    """Selecciona el mejor dispositivo disponible para extraer features."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
 
def extract_split(split, model_name, encoder, transform, device):
    """Extrae y guarda features espaciales de todas las imagenes de un split."""
    output_dir  = Path(OUTPUT_DIR)
    output_dir.mkdir(exist_ok=True)
    output_path = output_dir / f"{model_name}_{split}_features.pt"
 
    if output_path.exists():
        print(f"  Ya existe, se salta: {output_path}")
        return
 
    dataset    = ImageOnlyDataset(split, transform)
    dataloader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
    )
 
    all_features      = []
    all_image_ids     = []
    all_file_names    = []
    all_relative_paths = []
 
    encoder.eval()
 
    with torch.no_grad():
        for batch in tqdm(dataloader, desc=f"  Extrayendo {split}"):
            images   = batch["image"].to(device)
            features = encoder(images)   # (B, num_regions, feat_dim)
 
            all_features.append(features.cpu())
            all_image_ids.extend(batch["image_id"].tolist())
            all_file_names.extend(batch["file_name"])
            all_relative_paths.extend(batch["relative_path"])
 
    # Concatenar en (num_images, num_regions, feat_dim)
    features_tensor = torch.cat(all_features, dim=0)
 
    output = {
        "model_name":     model_name,
        "features":       features_tensor,        # (N, num_regions, feat_dim)
        "feature_dim":    encoder.feature_dim,
        "num_regions":    encoder.num_regions,
        "image_ids":      all_image_ids,
        "file_names":     all_file_names,
        "relative_paths": all_relative_paths,
    }
 
    torch.save(output, output_path)
    print(f"  Features guardadas: {features_tensor.shape} → {output_path}")
 
def main():
    """Recorre modelos y splits para generar archivos de features precomputadas."""
    device = get_device()
    print(f"Usando dispositivo: {device}")
 
    for model_name in MODEL_NAMES:
        print(f"\nEncoder: {model_name}")
 
        transform = get_encoder_transform(model_name, pretrained=PRETRAINED)
        encoder   = ImageEncoderSpatial(model_name, pretrained=PRETRAINED)
        encoder   = encoder.to(device)
 
        for split in SPLITS:
            extract_split(split, model_name, encoder, transform, device)
 
        del encoder
 
if __name__ == "__main__":
    main()