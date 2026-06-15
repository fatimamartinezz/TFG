"""
Modelos para image captioning.

La idea es usar distintos encoders de imagen y el mismo decoder LSTM.
Asi la comparacion entre arquitecturas es mas justa.

ultimos cambios:
- ImageEncoderSpatial: devuelve un grid de vectores (B, num_regions, feat_dim)
  en vez de un unico vector global. Necesario para que la atencion funcione.
- BahdanauAttention: calcula pesos de atencion sobre las regiones en cada paso.
- LSTMDecoder: ahora usa atencion en cada paso de generacion. La imagen ya no
  se inyecta solo al principio, sino que el decoder la consulta continuamente.
"""
import torch
import torch.nn as nn
from torchvision import models
import re
from pathlib import Path

try:
    import timm
except ImportError:
    timm = None

WEIGHTS_DIR = "/home/training/fatima/TFG/weights"

LOCAL_WEIGHTS = {
    "resnet50": "resnet50-11ad3fa6.pth",
    "efficientnet_b0": "efficientnet_b0_rwightman-7f5810bc.pth",
    "densenet121": "densenet121-a639ec97.pth",
    "vit_b_16": "vit_b_16-c867db91.pth",
    "swin_t": "swin_t-704ceda3.pth",
    "maxvit_t": "maxvit_t-bc5ab103.pth",
}

# Dimensiones de feature y numero de regiones por modelo
ENCODER_INFO = {
    "resnet50":        {"feature_dim": 2048, "num_regions": 49}, # 7x7
    "efficientnet_b0": {"feature_dim": 1280, "num_regions": 49}, # 7x7
    "densenet121":     {"feature_dim": 1024, "num_regions": 49}, # 7x7
    "vit_b_16":        {"feature_dim": 768,  "num_regions": 196}, # 14x14
    "swin_t":          {"feature_dim": 768,  "num_regions": 49}, # 7x7
    "maxvit_t":        {"feature_dim": 512,  "num_regions": 49}, # 7x7
}

def load_local_weights(model, model_name):
    """Carga pesos .pth desde la carpeta local weights/."""
    weights_path = Path(WEIGHTS_DIR) / LOCAL_WEIGHTS[model_name]
    state_dict = torch.load(weights_path, map_location="cpu")

    if model_name == "densenet121":
        state_dict = fix_densenet_weights(state_dict)

    model.load_state_dict(state_dict)
    print(f"Pesos cargados desde: {weights_path}")
    return model

def fix_densenet_weights(state_dict):
    """Renombra claves antiguas de DenseNet para que encajen con torchvision."""
    fixed_state_dict = {}
    for key, value in state_dict.items():
        new_key = re.sub(
            r"(denselayer\d+\.(?:norm|relu|conv))\.([12])\.",
            r"\1\2.",
            key,
        )
        fixed_state_dict[new_key] = value
    return fixed_state_dict

def get_encoder_transform(model_name, pretrained=True):
    """
    Transformacion de imagen recomendada para cada modelo.
    """
    if not pretrained: #si no es pretrained, resized basico
        from torchvision import transforms

        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
        ])

    if model_name == "resnet50":
        return models.ResNet50_Weights.DEFAULT.transforms()
    if model_name == "efficientnet_b0":
        return models.EfficientNet_B0_Weights.DEFAULT.transforms()
    if model_name == "densenet121":
        return models.DenseNet121_Weights.DEFAULT.transforms()
    if model_name == "vit_b_16":
        return models.ViT_B_16_Weights.DEFAULT.transforms()
    if model_name == "swin_t":
        return models.Swin_T_Weights.DEFAULT.transforms()
    if model_name == "maxvit_t":
        return models.MaxVit_T_Weights.DEFAULT.transforms()
    
    config = timm.data.resolve_model_data_config(model_name)
    return timm.data.create_transform(**config, is_training=False)

# encoder espacial
class ImageEncoderSpatial(nn.Module):
    """
    Encoder que devuelve un grid de vectores espaciales.
 
    En vez de un unico vector (B, feat_dim) tras el global average pool,
    devuelve (B, num_regions, feat_dim) preservando informacion espacial.
    Esto permite al decoder usar atencion sobre distintas zonas de la imagen.
    """
    def __init__(self, model_name="resnet50", pretrained=True):
        """Inicializa el encoder visual y registra dimensiones de sus features."""
        super().__init__()
        self.model_name = model_name
        info = ENCODER_INFO[model_name]
        self.feature_dim = info["feature_dim"]
        self.num_regions = info["num_regions"]
        self.backbone = self._build_backbone(model_name, pretrained)

    def _build_backbone(self, model_name, pretrained):
        """Construye la parte convolucional/transformer sin la cabeza clasificadora."""
        if model_name == "resnet50":
            base = models.resnet50(weights=None)
            if pretrained:
                base = load_local_weights(base, model_name)
            # Quitamos avgpool y fc; salida (B, 2048, 7, 7)
            return nn.Sequential(*list(base.children())[:-2])

        if model_name == "efficientnet_b0":
            base = models.efficientnet_b0(weights=None)
            if pretrained:
                base = load_local_weights(base, model_name)
            # Solo las features convolucionales; salida (B, 1280, 7, 7)
            return base.features

        if model_name == "densenet121":
            base = models.densenet121(weights=None)
            if pretrained:
                base = load_local_weights(base, model_name)
            # features + relu; salida (B, 1024, 7, 7)
            return nn.Sequential(base.features, nn.ReLU(inplace=True))

        if model_name == "vit_b_16":
            base = models.vit_b_16(weights=None)
            if pretrained:
                base = load_local_weights(base, model_name)
            # Guardamos el modelo completo; el forward es especial
            return base

        if model_name == "swin_t":
            base = models.swin_t(weights=None)
            if pretrained:
                base = load_local_weights(base, model_name)
            # features + norm devuelven (B, 7, 7, 768)
            return nn.Sequential(base.features, base.norm)

        if model_name == "maxvit_t":
            base = models.maxvit_t(weights=None)
            if pretrained:
                base = load_local_weights(base, model_name)
            # stem + blocks dan (B, 512, 7, 7)
            return nn.Sequential(base.stem, *base.blocks)
        
        raise ValueError(f"Modelo no soportado: {model_name}")

    def forward(self, images):
        """Devuelve features espaciales con forma (batch, regiones, dimension)."""
        if self.model_name == "vit_b_16":
            return self._forward_vit(images)
 
        feat = self.backbone(images)
 
        if self.model_name == "swin_t":
            # Salida ya en formato (B, H, W, C)
            B, H, W, C = feat.shape
            return feat.reshape(B, H * W, C)
 
        # CNNs: (B, C, H, W) → (B, H*W, C)
        B, C, H, W = feat.shape
        feat = feat.permute(0, 2, 3, 1)   # (B, H, W, C)
        return feat.reshape(B, H * W, C)  # (B, num_regions, C)
 
    def _forward_vit(self, images):
        """Extrae los patch tokens del encoder ViT (descarta el CLS token)."""
        vit = self.backbone
 
        # Patch embedding: (B, 768, 14, 14)
        x = vit.conv_proj(images)
        B, C, H, W = x.shape
        x = x.reshape(B, C, H * W).permute(0, 2, 1)  # (B, 196, 768)
 
        # CLS token + positional encoding
        cls = vit.class_token.expand(B, -1, -1)
        x = torch.cat([cls, x], dim=1) # (B, 197, 768)
        x = x + vit.encoder.pos_embedding
        x = vit.encoder.dropout(x)
        x = vit.encoder.layers(x)
        x = vit.encoder.ln(x)
 
        # Devolvemos solo los patch tokens (no el CLS)
        return x[:, 1:, :] # (B, 196, 768)

#Atencion de Bahdanau
class BahdanauAttention(nn.Module):
    """
    Atencion aditiva: calcula pesos sobre las regiones de la imagen
    condicionados al estado oculto actual del LSTM.
 
    En cada paso de generacion el decoder "mira" las regiones de la imagen
    y decide a cuales prestar mas atencion para predecir el siguiente token.
    """
    def __init__(self, feature_dim, hidden_dim, attention_dim=256):
        """Define las proyecciones necesarias para la atencion aditiva."""
        super().__init__()
        self.W_features = nn.Linear(feature_dim, attention_dim)
        self.W_hidden   = nn.Linear(hidden_dim, attention_dim)
        self.v           = nn.Linear(attention_dim, 1, bias=False)
 
    def forward(self, features, hidden):
        """
        features: (B, num_regions, feature_dim)
        hidden:   (B, hidden_dim)
        retorna:
          context: (B, feature_dim)  vector de contexto ponderado
          weights: (B, num_regions)  pesos de atencion (suman 1)
        """
        att_f   = self.W_features(features)            # (B, R, att_dim)
        att_h   = self.W_hidden(hidden).unsqueeze(1)   # (B, 1, att_dim)
        energy  = self.v(torch.tanh(att_f + att_h)).squeeze(2)  # (B, R)
        weights = torch.softmax(energy, dim=1)                   # (B, R)
        context = (features * weights.unsqueeze(2)).sum(dim=1)  # (B, feat_dim)
        return context, weights

#decoder LSTM CON ATENCION
class LSTMDecoder(nn.Module):
    """
    Decoder LSTM con atencion de Bahdanau.
    - Usa LSTMCell para generacion paso a paso (necesario para beam search).
    - En cada paso calcula un vector de contexto que pondera las regiones.
    - El estado inicial (h, c) se aprende a partir de la media de las features.
    - El LSTMCell recibe embedding + contexto de atencion concatenados.
    """
    def __init__(
        self,
        vocab_size,
        feature_dim,
        embed_dim=256,
        hidden_dim=512,
        pad_id=0,
        num_layers=2,
        dropout=0.3,
        attention_dim=256,
    ):
        """Inicializa embeddings, atencion, LSTMCell y capa de salida."""
        super().__init__()
        self.hidden_dim = hidden_dim
 
        self.embedding  = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_id)
        self.attention  = BahdanauAttention(feature_dim, hidden_dim, attention_dim)
        self.init_h     = nn.Linear(feature_dim, hidden_dim)
        self.init_c     = nn.Linear(feature_dim, hidden_dim)
        self.lstm_cell  = nn.LSTMCell(embed_dim + feature_dim, hidden_dim)
        self.dropout    = nn.Dropout(dropout)
        self.fc         = nn.Linear(hidden_dim, vocab_size)

    def init_hidden(self, features):
        """
        Inicializa h y c a partir de la media de las features espaciales.
        features: (B, num_regions, feat_dim)
        """
        mean_feat = features.mean(dim=1)             # (B, feat_dim)
        h = torch.tanh(self.init_h(mean_feat))       # (B, hidden_dim)
        c = torch.tanh(self.init_c(mean_feat))       # (B, hidden_dim)
        return h, c
    
    def forward_step(self, token_ids, features, h, c):
        """
        Un paso del decoder.
        token_ids: (B,)  token actual
        features:  (B, num_regions, feat_dim)
        h, c:      (B, hidden_dim)
        retorna:   logits (B, vocab_size), h_new, c_new, weights
        """
        embed            = self.dropout(self.embedding(token_ids))   # (B, embed_dim)
        context, weights = self.attention(features, h)                # (B, feat_dim)
        lstm_in          = torch.cat([embed, context], dim=1)
        h_new, c_new     = self.lstm_cell(lstm_in, (h, c))
        logits           = self.fc(self.dropout(h_new))              # (B, vocab_size)
        return logits, h_new, c_new, weights
 
    def forward(self, features, input_ids):
        """
        Paso de entrenamiento con teacher forcing.
        features:  (B, num_regions, feat_dim)
        input_ids: (B, T)  tokens de entrada (BOS + caption sin EOS)
        retorna:   logits (B, T, vocab_size)
        """
        B, T    = input_ids.shape
        h, c    = self.init_hidden(features)
        outputs = []
 
        for t in range(T):
            logit, h, c, _ = self.forward_step(input_ids[:, t], features, h, c)
            outputs.append(logit.unsqueeze(1))
 
        return torch.cat(outputs, dim=1)   # (B, T, vocab_size)

#UTILIDADES
def count_parameters(model, trainable_only=False):
    """Cuenta parametros totales o solo entrenables de un modelo."""
    total = 0
    for param in model.parameters():
        if trainable_only and not param.requires_grad:
            continue
        total += param.numel()

    return total

if __name__ == "__main__":
    model_names = [
        "resnet50",
        "efficientnet_b0",
        "densenet121",
        "vit_b_16",
        "swin_t",
        "maxvit_t",
    ]

    dummy_images = torch.randn(2, 3, 224, 224)

    for name in model_names:
        encoder = ImageEncoderSpatial(name, pretrained=False)
        features = encoder(dummy_images)
        print(name, features.shape)