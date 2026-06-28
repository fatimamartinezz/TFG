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
| `cleaned_data/` | único archivo no incluido train_clean.json |

Las carpetas `cleaned_data/` y `exploration_outputs/` también se generan
automáticamente al ejecutar los scripts correspondientes.

## Archivos incluidos en el repositorio
| `exploration_outputs/` | figuras y resultados de exploración del dataset |

| `test_predictions/` | Captions generadas sobre test | Generado por `generate_test_captions.py` |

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

## 1. `data_loader.py`

Este script realiza la primera limpieza básica del dataset VizWiz. Su función principal es comprobar que las imágenes indicadas en las anotaciones existen y pueden abrirse correctamente.

Para cada split (`train`, `val` y `test`), el script lee el JSON original desde `annotations/`, revisa las imágenes correspondientes y genera una nueva versión limpia de las anotaciones.

Entrada principal:

- `annotations/train.json`
- `annotations/val.json`
- `annotations/test.json`
- carpetas de imágenes `train/`, `val/` y `test/`

Salida principal:

- `cleaned_data/train_clean.json`
- `cleaned_data/val_clean.json`
- `cleaned_data/test_clean.json`
- `cleaned_data/cleaning_report.json`

Este script debe ejecutarse al principio, porque el resto del proyecto trabaja con los archivos limpios generados en `cleaned_data/`.

## 2. `data_exploration.py`

Este script sirve para explorar el dataset una vez limpiado. Calcula estadísticas básicas sobre las imágenes y captions, como número de imágenes por split, número de anotaciones, presencia de texto detectado, tamaños de imagen y longitud de las captions.

También guarda figuras con muestras de imágenes, lo que resulta útil para la memoria del TFG porque permite justificar la complejidad del dataset VizWiz.

Entrada principal:

- `cleaned_data/train_clean.json`
- `cleaned_data/val_clean.json`
- `cleaned_data/test_clean.json`

Salida principal:

- figuras y resultados en `exploration_outputs/`

Este script no modifica el entrenamiento, pero ayuda a entender el tipo de datos con el que se está trabajando.

## 3. `prepare_captioning_data.py`

Este script transforma los JSON limpios en archivos CSV más cómodos para entrenar y evaluar modelos de image captioning.

En `train` y `val`, conserva las captions válidas y elimina captions rechazadas o de tipo precanned si así está configurado. En `test`, como no se usan captions de referencia para evaluar, genera un CSV con información de las imágenes.

Entrada principal:

- `cleaned_data/train_clean.json`
- `cleaned_data/val_clean.json`
- `cleaned_data/test_clean.json`

Salida principal:

- `cleaned_data/train_captions.csv`
- `cleaned_data/val_captions.csv`
- `cleaned_data/test_images.csv`
- `cleaned_data/captioning_report.json`

Este paso es necesario antes de crear el vocabulario y entrenar el modelo, porque define qué captions se van a usar.

## 4. `vocab.py`

Este script construye el vocabulario de palabras utilizado por el decoder. Lee las captions de entrenamiento, tokeniza el texto, filtra palabras poco frecuentes y asigna un índice numérico a cada token.

El vocabulario incluye tokens especiales:

- `<PAD>`: relleno de secuencias.
- `<BOS>`: inicio de caption.
- `<EOS>`: fin de caption.
- `<UNK>`: palabra desconocida.

Entrada principal:

- `cleaned_data/train_captions.csv`

Salida principal:

- `cleaned_data/vocab.json`

Este archivo es imprescindible para entrenar el decoder y para convertir las predicciones generadas de índices a texto.

## 5. `models.py`

Este archivo contiene las clases y funciones principales de los modelos. No es un script que se ejecute como paso independiente, sino un módulo importado por otros scripts.

Incluye:

- `ImageEncoderSpatial`: encoder visual que devuelve features espaciales de la imagen.
- `BahdanauAttention`: mecanismo de atención sobre regiones visuales.
- `LSTMDecoder`: decoder recurrente que genera la caption palabra a palabra.
- funciones auxiliares para cargar pesos preentrenados y transformaciones de imagen.

La idea del diseño es usar distintos encoders visuales, pero mantener la misma
arquitectura de decoder para que la comparación sea más controlada. El decoder
adapta su entrada a la profundidad de las features de cada encoder, por lo que
su número de parámetros no es exactamente igual en los seis casos.

Este archivo es usado principalmente por:

- `extract_image_features.py`
- `train_captioning_features.py`
- `generate_test_captions.py`
- `evaluate_caption_metrics.py`

## 6. `extract_image_features.py`

Este script extrae features visuales de todas las imágenes usando los encoders preentrenados. Es uno de los pasos más importantes del proyecto, porque permite acelerar mucho el entrenamiento posterior.

En lugar de entrenar el encoder completo junto con el decoder, el script pasa cada imagen por el encoder una sola vez y guarda sus features en disco. Después, el decoder se entrena directamente sobre esas features ya calculadas.

Para cada modelo y split, genera un archivo `.pt` con:

- tensor de features visuales,
- identificadores de imagen,
- nombres de archivo,
- dimensión de las features,
- número de regiones visuales.

Entrada principal:

- imágenes de `train/`, `val/` y `test/`
- archivos limpios de `cleaned_data/`
- pesos preentrenados de `weights/`

Salida principal:

- `features/resnet50_train_features.pt`
- `features/resnet50_val_features.pt`
- `features/resnet50_test_features.pt`
- archivos equivalentes para el resto de modelos

Este paso puede tardar bastante, sobre todo en CPU. Si se ejecuta en GPU, el tiempo se reduce notablemente.

## 7. `train_captioning_features.py`

Este script entrena el decoder LSTM con atención utilizando las features preextraídas. Para cada arquitectura visual, carga las features correspondientes y entrena un decoder específico.

Durante el entrenamiento se usan varias técnicas para mejorar la estabilidad:

- `AdamW` como optimizador.
- `CosineAnnealingLR` para ajustar el learning rate.
- gradient clipping para evitar gradientes explosivos.
- label smoothing para evitar predicciones demasiado seguras.
- early stopping según la pérdida de validación.
- beam search para generar ejemplos durante validación.

Entrada principal:

- `features/{modelo}_train_features.pt`
- `features/{modelo}_val_features.pt`
- `cleaned_data/train_captions.csv`
- `cleaned_data/val_captions.csv`
- `cleaned_data/vocab.json`

Salida principal:

- `training_outputs_features/{modelo}/best_decoder.pt`
- `training_outputs_features/{modelo}/decoder_config.json`
- `training_outputs_features/{modelo}/history.json`
- `training_outputs_features/{modelo}/training_summary.json`
- ejemplos generados por época en `training_outputs_features/{modelo}/`

Este es el entrenamiento principal usado en el trabajo.

## 8. `evaluate_caption_metrics.py`

Este script evalúa los modelos sobre el conjunto de validación. Primero genera captions para las imágenes de validación usando el decoder entrenado y después compara esas captions con las referencias humanas.

Las métricas calculadas son:

- BLEU-1
- BLEU-2
- BLEU-3
- BLEU-4
- ROUGE-L
- CIDEr
- SPICE

La métrica METEOR no se incluye en la salida final porque durante las pruebas presentó problemas técnicos y no devolvía resultados estables.

Entrada principal:

- features de validación en `features/`
- checkpoints en `training_outputs_features/`
- captions humanas en `cleaned_data/val_captions.csv`
- vocabulario en `cleaned_data/vocab.json`

Salida principal:

- `evaluation_outputs/{modelo}_val_predictions.csv`
- `evaluation_outputs/caption_metrics.csv`
- `evaluation_outputs/caption_metrics.json`
- `evaluation_outputs/caption_metrics.png`
- `evaluation_outputs/caption_metrics_cider_spice.png`

El CSV `caption_metrics.csv` y la imagen `caption_metrics.png` son los resultados principales para la comparativa cuantitativa de la memoria.

Por defecto, el script reutiliza los archivos de predicciones de validación que
ya existan en `evaluation_outputs/`. Esto evita volver a generar todas las
captions cada vez que solo se quieren calcular las métricas. Si se ha vuelto a
entrenar algún modelo, deben regenerarse las predicciones con:

```bash
python evaluate_caption_metrics.py --force
```

## 9. `generate_test_captions.py`

Este script genera captions para el conjunto test. Utiliza las features de test y los decoders entrenados para producir una descripción automática por imagen.

A diferencia de `evaluate_caption_metrics.py`, aquí no se calculan métricas, porque el conjunto test no tiene captions humanas de referencia disponibles en el proyecto.

Entrada principal:

- `features/{modelo}_test_features.pt`
- `training_outputs_features/{modelo}/best_decoder.pt`
- `training_outputs_features/{modelo}/decoder_config.json`
- `cleaned_data/vocab.json`

Salida principal:

- `test_predictions/resnet50_test_captions.csv`
- `test_predictions/efficientnet_b0_test_captions.csv`
- `test_predictions/densenet121_test_captions.csv`
- `test_predictions/vit_b_16_test_captions.csv`
- `test_predictions/swin_t_test_captions.csv`
- `test_predictions/maxvit_t_test_captions.csv`

Estos archivos sirven para mostrar ejemplos de generación sobre imágenes no usadas en entrenamiento ni validación.

## 10. `statistical_test_cider.py`

Este script realiza el contraste estadístico entre modelos usando las puntuaciones CIDEr por imagen.

Primero calcula el CIDEr individual de cada modelo para cada imagen del conjunto de validación. Después aplica la prueba de Friedman, ya que todos los modelos se evalúan sobre las mismas imágenes y las observaciones son pareadas.

Si Friedman rechaza la hipótesis nula, el script realiza comparaciones post-hoc por pares mediante Wilcoxon con corrección de Bonferroni.

Entrada principal:

- `evaluation_outputs/{modelo}_val_predictions.csv`
- `cleaned_data/val_captions.csv`

Salida principal:

- `evaluation_outputs/cider_per_image_scores.csv`
- `evaluation_outputs/friedman_cider_result.csv`
- `evaluation_outputs/friedman_cider_result.png`
- `evaluation_outputs/wilcoxon_cider_posthoc.csv`
- `evaluation_outputs/wilcoxon_cider_significant.png`

Este script se usa para reforzar el análisis de resultados de la memoria, comprobando si las diferencias entre modelos son estadísticamente significativas.
