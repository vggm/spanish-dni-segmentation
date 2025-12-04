# 🇪🇸 Detección y Segmentación de DNIs Españoles con YOLO11

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12+-blue?style=for-the-badge&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/YOLO-v11-green?style=for-the-badge&logo=yolo&logoColor=white" alt="YOLO">
  <img src="https://img.shields.io/badge/PyTorch-2.5+-red?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/CUDA-12.4-76B900?style=for-the-badge&logo=nvidia&logoColor=white" alt="CUDA">
</p>

---

## 📋 Descripción

Este proyecto implementa un sistema de **detección y segmentación de documentos de identidad españoles (DNI)** utilizando el modelo **YOLO11-seg** (versión nano). El objetivo es entrenar un modelo capaz de localizar y segmentar con precisión los DNIs en imágenes capturadas en condiciones reales.

El proyecto utiliza los datasets **MIDV-500** y **MIDV-2019**, que contienen imágenes de documentos de identidad de múltiples países capturados en diferentes condiciones de iluminación, ángulos y fondos.

## 📊 Datasets

Este proyecto está basado en los datasets de documentos de identidad desarrollados por el equipo de investigación de visión por computador:

<table>
  <tr>
    <td align="center">
      <a href="https://github.com/fcakyon/midv500">
        <img src="https://github-readme-stats.vercel.app/api/pin/?username=fcakyon&repo=midv500&theme=dark" alt="MIDV-500 Repository"/>
      </a>
    </td>
  </tr>
</table>

### MIDV-500
- **50 tipos de documentos** de diferentes países
- **500 imágenes por tipo** de documento
- Capturadas en **diferentes condiciones**: iluminación, ángulos, fondos
- Anotaciones de las 4 esquinas del documento (quad)

### MIDV-2019
- Extensión del dataset MIDV-500
- **4 condiciones de captura** diferentes por documento
- Mayor variabilidad en las condiciones de adquisición

### Documentos Españoles Utilizados

Para este proyecto, nos enfocamos en los documentos españoles disponibles:

| Código | Documento | Descripción |
|--------|-----------|-------------|
| `19_esp_drvlic` | Carnet de Conducir | Licencia de conducir española |
| `20_esp_id_new` | DNI Nuevo | Documento Nacional de Identidad (versión actual) |
| `21_esp_id_old` | DNI Antiguo | Documento Nacional de Identidad (versión anterior) |

## 🏗️ Estructura del Proyecto

```
midv500-dataset/
├── 📁 data/
│   ├── 📁 data_for_training/      # Datos procesados para entrenamiento
│   │   ├── midv2019/              # Imágenes MIDV-2019
│   │   └── midv500/               # Imágenes MIDV-500
│   ├── 📁 midv500_data/           # Dataset MIDV-500 original
│   ├── 📁 midv2019_data/          # Dataset MIDV-2019 original
│   └── 📁 yolo_dataset/           # Dataset preparado para YOLO
│       ├── data.yaml              # Configuración del dataset
│       ├── images/                # Todas las imágenes
│       ├── json_labels/           # Etiquetas originales (JSON)
│       ├── labels/                # Etiquetas normalizadas (.txt)
│       ├── train/                 # Conjunto de entrenamiento
│       │   ├── images/
│       │   └── labels/
│       └── val/                   # Conjunto de validación
│           ├── images/
│           └── labels/
│
├── 📁 notebooks/
│   └── yolo_model_training.ipynb  # Notebook de entrenamiento
│
├── 📁 runs/                       # Resultados de entrenamiento
│   └── segment/
│       └── dni_segmentation_yolo11n/
│           ├── weights/           # Modelos entrenados
│           │   ├── best.pt        # Mejor modelo
│           │   └── last.pt        # Último checkpoint
│           └── results.png        # Curvas de entrenamiento
│
├── 📁 src/
│   └── core/
│       ├── config.py              # Configuración de rutas
│       ├── dataset_creation_utils/
│       │   ├── convert_tiff_to_jpg.py      # Conversión de imágenes
│       │   ├── normalize_labels.py         # Normalización de etiquetas
│       │   └── define_train_val_folders.py # Separación train/val
│       └── download_dataset/
│           ├── download_midv_500.py        # Descarga MIDV-500
│           └── download_midv_2019.py       # Descarga MIDV-2019
│
├── pyproject.toml                 # Dependencias del proyecto
├── check_torch.py                 # Verificación de CUDA/GPU
└── README.md
```

## 🚀 Instalación

### Requisitos Previos

- Python 3.12 o superior
- GPU NVIDIA con CUDA 12.4 (recomendado)
- [uv](https://github.com/astral-sh/uv) como gestor de paquetes

### Pasos de Instalación

```bash
# 1. Clonar el repositorio
git clone https://github.com/tu-usuario/midv500-dataset.git
cd midv500-dataset

# 2. Crear entorno virtual e instalar dependencias
uv sync

# 3. Verificar instalación de CUDA
uv run python check_torch.py
```

### Verificar GPU

```bash
uv run python check_torch.py
```

Salida esperada:
```
Versión de Torch: 2.5.1+cu124
CUDA disponible: True
Dispositivo actual: NVIDIA GeForce RTX XXXX
Versión de CUDA usada: 12.4
```

## 📥 Preparación del Dataset

### 1. Descargar Datasets

```bash
# Descargar MIDV-500
uv run python src/core/download_dataset/download_midv_500.py

# Descargar MIDV-2019
uv run python src/core/download_dataset/download_midv_2019.py
```

### 2. Convertir Imágenes (TIFF → JPG)

```bash
uv run python src/core/dataset_creation_utils/convert_tiff_to_jpg.py
```

### 3. Normalizar Etiquetas para YOLO

```bash
uv run python src/core/dataset_creation_utils/normalize_labels.py
```

Este script convierte las anotaciones de las 4 esquinas (quad) del formato JSON al formato YOLO-seg:
```
# Formato de entrada (JSON):
{"quad": [[x1, y1], [x2, y2], [x3, y3], [x4, y4]]}

# Formato de salida (YOLO-seg .txt):
0 x1_norm y1_norm x2_norm y2_norm x3_norm y3_norm x4_norm y4_norm
```

### 4. Separar Train/Val (80/20)

```bash
uv run python src/core/dataset_creation_utils/define_train_val_folders.py
```

La separación se realiza de forma **estratificada** por tipo de captura para asegurar que el conjunto de validación contenga muestras de todas las condiciones de adquisición.

## 🎯 Entrenamiento

### Usando el Notebook

Abre el notebook `notebooks/yolo_model_training.ipynb` en VS Code o Jupyter Lab y ejecuta las celdas en orden.

### Usando la CLI

```bash
yolo segment train \
    data=data/yolo_dataset/data.yaml \
    model=yolo11n-seg.pt \
    epochs=100 \
    imgsz=640 \
    batch=16 \
    device=0
```

### Parámetros de Entrenamiento

| Parámetro | Valor | Descripción |
|-----------|-------|-------------|
| `epochs` | 100 | Número de épocas |
| `batch` | 16 | Tamaño del batch |
| `imgsz` | 640 | Tamaño de imagen |
| `patience` | 10 | Early stopping |
| `optimizer` | auto | Optimizador (SGD/Adam) |
| `lr0` | 0.01 | Learning rate inicial |

## 📈 Métricas

El modelo se evalúa con las siguientes métricas:

- **mAP50 (Mask)**: Mean Average Precision al 50% IoU para segmentación
- **mAP50-95 (Mask)**: Mean Average Precision del 50% al 95% IoU
- **mAP50 (Box)**: Mean Average Precision para detección de bounding box
- **Precision/Recall**: Curvas de precisión y recall

## 🔧 Uso del Modelo

### Cargar Modelo Entrenado

```python
from ultralytics import YOLO

# Cargar el mejor modelo
model = YOLO('runs/segment/dni_segmentation_yolo11n/weights/best.pt')

# Realizar predicción
results = model.predict(source='imagen.jpg', conf=0.5)

# Visualizar resultados
results[0].show()
```

### Exportar a ONNX

```python
# Exportar para despliegue
model.export(format='onnx', imgsz=640, simplify=True)
```

## 🙏 Agradecimientos

- [**MIDV-500 & MIDV-2019**](https://github.com/fcakyon/midv500) - Datasets de documentos de identidad
- [**Ultralytics**](https://github.com/ultralytics/ultralytics) - Framework YOLO11
- [**PyTorch**](https://pytorch.org/) - Framework de deep learning

## 📚 Referencias

```bibtex
@article{arlazarov2019midv500,
  title={MIDV-500: A Dataset for Identity Documents Analysis and Recognition on Mobile Devices in Video Stream},
  author={Arlazarov, Vladimir V. and others},
  journal={Computer Optics},
  year={2019}
}

@misc{yolo11_ultralytics,
  author = {Ultralytics},
  title = {YOLO11},
  year = {2024},
  url = {https://github.com/ultralytics/ultralytics}
}
```

## 📄 Licencia

Este proyecto está bajo la Licencia MIT. Consulta el archivo `LICENSE` para más detalles.

---
