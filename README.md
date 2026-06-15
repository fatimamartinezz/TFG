# Proyecto TFG: Generación automática de captions con VizWiz

Este proyecto compara distintas arquitecturas visuales para la generación
automática de descripciones de imágenes. El flujo principal se basa en
transfer learning mediante extracción de características: primero se limpian
y preparan los datos, después se extraen features visuales con encoders
preentrenados y finalmente se entrena un decoder LSTM con atención para
generar captions.

Los modelos evaluados son:

- **CNN**: resnet50, efficientnet_b0, densenet121
- **Vision Transformers**: vit_b_16, swin_t
- **Arquitectura híbrida**: maxvit_t

La evaluación principal se realiza sobre el conjunto de validación, porque es
el split que dispone de captions humanas de referencia. El conjunto de test
se usa para generar captions finales, pero no para calcular métricas
automáticas.

## Dataset utilizado

https://vizwiz.org/tasks-and-datasets/image-captioning/

## Archivos no incluidos en el repositorio

Por su tamaño, los siguientes archivos y carpetas **no están incluidos** en
este repositorio y deben obtenerse o generarse de forma independiente:

| Carpeta / archivo | Motivo | Cómo obtenerlo |
|---|---|---|
| `train/`, `val/`, `test/` | Imágenes originales del dataset (~30 GB) | Descargar desde vizwiz.org |
| `annotations/` | Anotaciones JSON originales | Descargar desde vizwiz.org |
| `weights/` | Pesos preentrenados de los encoders | Descargados automáticamente por PyTorch/timm en la primera ejecución |
| `features/` | Features visuales extraídas (archivos `.pt`) | Generado por `extract_image_features.py` |
| `training_outputs_features/` | Checkpoints y pesos del decoder entrenado | Generado por `train_captioning_features.py` |
| `evaluation_outputs/` | Predicciones y métricas de validación | Generado por `evaluate_caption_metrics.py` y `statistical_test_cider.py` |
| `test_predictions/` | Captions generadas sobre test | Generado por `generate_test_captions.py` |
| `cleaned_data/` | algunos archivos |

Las carpetas `cleaned_data/` y `exploration_outputs/` también se generan
automáticamente al ejecutar los scripts correspondientes.

## Archivos incluidos en el repositorio
| `exploration_outputs/` | figuras y resultados de exploración del dataset |

| `test_predictions/` | Captions generadas sobre test | Generado por `generate_test_captions.py` |

|`cleaned_data/`| . train_captions.csv, val_captions.csv |

## Estructura general

Las carpetas principales del proyecto son:

- `annotations/`: anotaciones originales del dataset VizWiz en formato JSON *(no incluido)*.
- `train/`, `val/`, `test/`: imágenes originales de cada partición *(no incluido)*.
- `cleaned_data/`: datos limpios y CSV preparados para entrenamiento y evaluación *(generado)*.
- `weights/`: pesos preentrenados locales de los encoders visuales *(no incluido)*.
- `features/`: features visuales extraídas para cada modelo y split *(generado)*.
- `training_outputs_features/`: checkpoints, configuraciones y ejemplos generados durante el entrenamiento *(generado)*.
- `evaluation_outputs/`: predicciones de validación, métricas, tablas y resultados estadísticos *(generado)*.
- `test_predictions/`: captions generadas para el conjunto test *(generado)*.
- `exploration_outputs/`: figuras y resultados de exploración del dataset *(generado)*.

## Orden recomendado de ejecución

El orden completo recomendado es:

```bash
python data_loader.py
python data_exploration.py
python prepare_captioning_data.py
python vocab.py
python extract_image_features.py
python train_captioning_features.py
python evaluate_caption_metrics.py
python generate_test_captions.py
python statistical_test_cider.py
```

### 1. `data_loader.py`

Realiza la primera limpieza básica del dataset VizWiz. Comprueba que las
imágenes indicadas en las anotaciones existen y pueden abrirse correctamente.

**Entrada:**
- `annotations/train.json`, `val.json`, `test.json`
- carpetas `train/`, `val/`, `test/`

**Salida generada:**
- `cleaned_data/train_clean.json`
- `cleaned_data/val_clean.json`
- `cleaned_data/test_clean.json`
- `cleaned_data/cleaning_report.json`

### 2. `data_exploration.py`

Explora el dataset una vez limpiado. Calcula estadísticas básicas sobre
imágenes y captions, y guarda figuras con muestras de imágenes.

**Entrada:**
- `cleaned_data/train_clean.json`, `val_clean.json`, `test_clean.json`

**Salida generada:**
- figuras y resultados en `exploration_outputs/`

### 3. `prepare_captioning_data.py`

Transforma los JSON limpios en archivos CSV para entrenamiento y evaluación.
Elimina captions rechazadas o de tipo precanned.

**Entrada:**
- `cleaned_data/train_clean.json`, `val_clean.json`, `test_clean.json`

**Salida generada:**
- `cleaned_data/train_captions.csv`
- `cleaned_data/val_captions.csv`
- `cleaned_data/test_images.csv`
- `cleaned_data/captioning_report.json`

### 4. `vocab.py`

Construye el vocabulario de palabras utilizado por el decoder. Lee las
captions de entrenamiento, tokeniza el texto, filtra palabras poco frecuentes
y asigna un índice numérico a cada token.

Tokens especiales incluidos: `<PAD>`, `<BOS>`, `<EOS>`, `<UNK>`.

**Entrada:**
- `cleaned_data/train_captions.csv`

**Salida generada:**
- `cleaned_data/vocab.json`

### 5. `models.py`

Módulo importado por el resto de scripts. No se ejecuta de forma
independiente. Contiene:

- `ImageEncoderSpatial`: encoder visual que devuelve features espaciales.
- `BahdanauAttention`: mecanismo de atención sobre regiones visuales.
- `LSTMDecoder`: decoder recurrente que genera la caption palabra a palabra.
- Funciones auxiliares para cargar pesos preentrenados y transformaciones de imagen.

### 6. `extract_image_features.py`

Extrae features visuales de todas las imágenes usando los encoders
preentrenados y las guarda en disco. Esto permite entrenar el decoder
directamente sobre las features ya calculadas, sin procesar las imágenes
en cada época.

**Entrada:**
- imágenes de `train/`, `val/`, `test/`
- archivos limpios de `cleaned_data/`
- pesos de `weights/`

**Salida generada:**
- `features/{modelo}_train_features.pt`
- `features/{modelo}_val_features.pt`
- `features/{modelo}_test_features.pt`

### 7. `train_captioning_features.py`

Entrena el decoder LSTM con atención usando las features preextraídas.
Para cada arquitectura visual carga las features correspondientes y entrena
un decoder específico.

Técnicas empleadas: AdamW, CosineAnnealingLR, gradient clipping, label
smoothing, early stopping y beam search para ejemplos de validación.

**Entrada:**
- `features/{modelo}_train_features.pt`, `{modelo}_val_features.pt`
- `cleaned_data/train_captions.csv`, `val_captions.csv`, `vocab.json`

**Salida generada:**
- `training_outputs_features/{modelo}/best_decoder.pt`
- `training_outputs_features/{modelo}/decoder_config.json`
- `training_outputs_features/{modelo}/history.csv`
- ejemplos generados por época en `training_outputs_features/{modelo}/`

### 8. `evaluate_caption_metrics.py`

Evalúa los modelos sobre el conjunto de validación generando captions y
comparándolas con las referencias humanas.

Métricas calculadas: BLEU-1/2/3/4, ROUGE-L, CIDEr, SPICE.
*(METEOR se excluyó por inestabilidad en su cálculo.)*

**Entrada:**
- `features/{modelo}_val_features.pt`
- `training_outputs_features/{modelo}/best_decoder.pt`
- `cleaned_data/val_captions.csv`, `vocab.json`

**Salida generada:**
- `evaluation_outputs/{modelo}_val_predictions.csv`
- `evaluation_outputs/caption_metrics.csv`
- `evaluation_outputs/caption_metrics.json`
- `evaluation_outputs/caption_metrics.png`

### 9. `generate_test_captions.py`

Genera captions para el conjunto test usando los decoders entrenados. No
calcula métricas, ya que el conjunto test no dispone de referencias humanas.

**Entrada:**
- `features/{modelo}_test_features.pt`
- `training_outputs_features/{modelo}/best_decoder.pt`, `decoder_config.json`
- `cleaned_data/vocab.json`

**Salida generada:**
- `test_predictions/resnet50_test_captions.csv`
- `test_predictions/efficientnet_b0_test_captions.csv`
- `test_predictions/densenet121_test_captions.csv`
- `test_predictions/vit_b_16_test_captions.csv`
- `test_predictions/swin_t_test_captions.csv`
- `test_predictions/maxvit_t_test_captions.csv`
- 
### 10. `statistical_test_cider.py`

Realiza el contraste estadístico entre modelos usando las puntuaciones CIDEr
por imagen. Aplica el test de Friedman sobre observaciones pareadas y, si
este rechaza la hipótesis nula, realiza comparaciones post-hoc por pares
mediante Wilcoxon con corrección de Bonferroni.

**Entrada:**
- `evaluation_outputs/{modelo}_val_predictions.csv`
- `cleaned_data/val_captions.csv`

**Salida generada:**
- `evaluation_outputs/cider_per_image_scores.csv`
- `evaluation_outputs/friedman_cider_result.csv`
- `evaluation_outputs/friedman_cider_result.png`
- `evaluation_outputs/wilcoxon_cider_posthoc.csv`
- `evaluation_outputs/wilcoxon_cider_significant.png`
