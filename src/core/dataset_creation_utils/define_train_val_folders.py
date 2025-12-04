"""
Script para separar el dataset en carpetas train y val con distribución 80-20.

La separación se realiza de forma estratificada por tipo de captura (prefijo de 2 caracteres)
para asegurar que el set de validación contenga muestras de todos los tipos de forma.

Tipos de captura identificados por los primeros 2 caracteres:
- CA, CS: Condiciones de captura tipo C
- DG, DX: Condiciones de captura tipo D  
- HA, HS: Condiciones de captura tipo H
- KA, KS: Condiciones de captura tipo K
- LG, LX: Condiciones de captura tipo L
- TA, TS: Condiciones de captura tipo T

El número después (19, 20, 21) representa el tipo de documento:
- 19: esp_drvlic (carnet de conducir español)
- 20: esp_id_new (DNI español nuevo)
- 21: esp_id_old (DNI español antiguo)
"""

import os
import shutil
import random
from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Tuple

from core.config import YOLO_DATASET


# Configuración
VAL_RATIO = 0.20  # 20% para validación (entre 20-25% como se solicitó)
RANDOM_SEED = 42  # Semilla para reproducibilidad


def get_image_prefix(filename: str) -> str:
    """
    Extrae el prefijo de 2 caracteres que indica el tipo de captura.
    
    Args:
        filename: Nombre del archivo (ej: 'CA19_01.jpg')
        
    Returns:
        Prefijo de 2 caracteres (ej: 'CA')
    """
    return filename[:2]


def get_full_category(filename: str) -> str:
    """
    Extrae la categoría completa (prefijo + tipo documento).
    
    Args:
        filename: Nombre del archivo (ej: 'CA19_01.jpg')
        
    Returns:
        Categoría completa (ej: 'CA19')
    """
    # El formato es XX##_## donde XX es el prefijo y ## es el tipo de documento
    return filename[:4]


def group_images_by_prefix(images_dir: Path) -> Dict[str, List[str]]:
    """
    Agrupa las imágenes por su prefijo de 2 caracteres.
    
    Args:
        images_dir: Directorio con las imágenes.
        
    Returns:
        Diccionario {prefijo: [lista de archivos]}
    """
    groups = defaultdict(list)
    
    for file in images_dir.iterdir():
        if file.is_file() and file.suffix.lower() in ['.jpg', '.jpeg', '.png']:
            prefix = get_image_prefix(file.name)
            groups[prefix].append(file.name)
    
    # Ordenar cada grupo para reproducibilidad
    for prefix in groups:
        groups[prefix].sort()
    
    return dict(groups)


def stratified_split(
    groups: Dict[str, List[str]], 
    val_ratio: float,
    seed: int = 42
) -> Tuple[List[str], List[str]]:
    """
    Realiza una separación estratificada por grupos.
    
    Args:
        groups: Diccionario {prefijo: [lista de archivos]}
        val_ratio: Proporción para validación (0-1)
        seed: Semilla para el generador aleatorio
        
    Returns:
        Tupla (train_files, val_files)
    """
    random.seed(seed)
    
    train_files = []
    val_files = []
    
    for prefix, files in sorted(groups.items()):
        # Mezclar los archivos de este grupo
        shuffled = files.copy()
        random.shuffle(shuffled)
        
        # Calcular cuántos van a validación (mínimo 1 si hay archivos)
        n_val = max(1, int(len(shuffled) * val_ratio))
        
        # Separar
        val_files.extend(shuffled[:n_val])
        train_files.extend(shuffled[n_val:])
    
    return train_files, val_files


def create_directory_structure(base_dir: Path) -> Tuple[Path, Path, Path, Path]:
    """
    Crea la estructura de directorios para train y val.
    
    Args:
        base_dir: Directorio base del dataset YOLO.
        
    Returns:
        Tupla (train_images, train_labels, val_images, val_labels)
    """
    train_images = base_dir / 'train' / 'images'
    train_labels = base_dir / 'train' / 'labels'
    val_images = base_dir / 'val' / 'images'
    val_labels = base_dir / 'val' / 'labels'
    
    for dir_path in [train_images, train_labels, val_images, val_labels]:
        dir_path.mkdir(parents=True, exist_ok=True)
        
    return train_images, train_labels, val_images, val_labels


def copy_files(
    files: List[str],
    src_images_dir: Path,
    src_labels_dir: Path,
    dst_images_dir: Path,
    dst_labels_dir: Path
) -> Tuple[int, int]:
    """
    Copia los archivos de imagen y sus etiquetas correspondientes.
    
    Args:
        files: Lista de nombres de archivos de imagen.
        src_images_dir: Directorio origen de imágenes.
        src_labels_dir: Directorio origen de etiquetas.
        dst_images_dir: Directorio destino de imágenes.
        dst_labels_dir: Directorio destino de etiquetas.
        
    Returns:
        Tupla (imágenes copiadas, etiquetas copiadas)
    """
    images_copied = 0
    labels_copied = 0
    
    for img_file in files:
        # Copiar imagen
        src_img = src_images_dir / img_file
        dst_img = dst_images_dir / img_file
        
        if src_img.exists():
            shutil.copy2(src_img, dst_img)
            images_copied += 1
        
        # Copiar etiqueta (.txt)
        label_name = Path(img_file).stem + '.txt'
        src_label = src_labels_dir / label_name
        dst_label = dst_labels_dir / label_name
        
        if src_label.exists():
            shutil.copy2(src_label, dst_label)
            labels_copied += 1
    
    return images_copied, labels_copied


def update_data_yaml(yaml_path: Path) -> None:
    """
    Actualiza el archivo data.yaml con las rutas de train y val.
    
    Args:
        yaml_path: Ruta al archivo data.yaml
    """
    yaml_content = f"""# Dataset YOLO11-seg para detección de DNIs españoles
# Generado automáticamente por define_train_val_folders.py
# Distribución: 80% train, 20% val (estratificado por tipo de captura)

path: {yaml_path.parent.absolute()}
train: train/images
val: val/images

# Clases
names:
  0: dni_espanol
"""
    
    with open(yaml_path, 'w', encoding='utf-8') as f:
        f.write(yaml_content)


def print_distribution_summary(
    groups: Dict[str, List[str]],
    train_files: List[str],
    val_files: List[str]
) -> None:
    """
    Imprime un resumen de la distribución por tipo de captura.
    """
    print("\n" + "="*70)
    print("📊 DISTRIBUCIÓN POR TIPO DE CAPTURA")
    print("="*70)
    print(f"{'Prefijo':<10} {'Total':<10} {'Train':<10} {'Val':<10} {'% Val':<10}")
    print("-"*70)
    
    train_set = set(train_files)
    val_set = set(val_files)
    
    total_train = 0
    total_val = 0
    
    for prefix in sorted(groups.keys()):
        files = groups[prefix]
        n_train = len([f for f in files if f in train_set])
        n_val = len([f for f in files if f in val_set])
        pct_val = (n_val / len(files)) * 100 if files else 0
        
        total_train += n_train
        total_val += n_val
        
        print(f"{prefix:<10} {len(files):<10} {n_train:<10} {n_val:<10} {pct_val:.1f}%")
    
    print("-"*70)
    total = total_train + total_val
    pct_val_total = (total_val / total) * 100 if total else 0
    print(f"{'TOTAL':<10} {total:<10} {total_train:<10} {total_val:<10} {pct_val_total:.1f}%")
    print("="*70)


def main():
    # Definir rutas
    base_dir = YOLO_DATASET
    
    images_dir = base_dir / 'images'
    labels_dir = base_dir / 'labels'  # Etiquetas normalizadas en formato .txt
    yaml_path = base_dir / 'data.yaml'
    
    print("🚀 Iniciando separación Train/Val estratificada")
    print(f"📂 Directorio base: {base_dir}")
    print(f"📂 Imágenes: {images_dir}")
    print(f"📂 Etiquetas: {labels_dir}")
    print(f"📊 Ratio de validación: {VAL_RATIO*100:.0f}%")
    print()
    
    # Verificar que existen los directorios
    if not images_dir.exists():
        print(f"❌ Error: No existe el directorio de imágenes: {images_dir}")
        return
    
    # Agrupar imágenes por prefijo
    print("📋 Agrupando imágenes por tipo de captura...")
    groups = group_images_by_prefix(images_dir)
    
    print(f"   Encontrados {len(groups)} tipos de captura diferentes:")
    for prefix, files in sorted(groups.items()):
        print(f"   - {prefix}: {len(files)} imágenes")
    
    # Realizar separación estratificada
    print("\n🔀 Realizando separación estratificada...")
    train_files, val_files = stratified_split(groups, VAL_RATIO, RANDOM_SEED)
    
    print(f"   Train: {len(train_files)} imágenes ({len(train_files)/(len(train_files)+len(val_files))*100:.1f}%)")
    print(f"   Val: {len(val_files)} imágenes ({len(val_files)/(len(train_files)+len(val_files))*100:.1f}%)")
    
    # Mostrar distribución detallada
    print_distribution_summary(groups, train_files, val_files)
    
    # Crear estructura de directorios
    print("\n📁 Creando estructura de directorios...")
    train_images_dir, train_labels_dir, val_images_dir, val_labels_dir = create_directory_structure(base_dir)
    
    # Copiar archivos de train
    print("\n📦 Copiando archivos de entrenamiento...")
    train_img_copied, train_lbl_copied = copy_files(
        train_files, images_dir, labels_dir, train_images_dir, train_labels_dir
    )
    print(f"   ✅ Imágenes: {train_img_copied}")
    print(f"   ✅ Etiquetas: {train_lbl_copied}")
    
    # Copiar archivos de validación
    print("\n📦 Copiando archivos de validación...")
    val_img_copied, val_lbl_copied = copy_files(
        val_files, images_dir, labels_dir, val_images_dir, val_labels_dir
    )
    print(f"   ✅ Imágenes: {val_img_copied}")
    print(f"   ✅ Etiquetas: {val_lbl_copied}")
    
    # Actualizar data.yaml
    print("\n📝 Actualizando data.yaml...")
    update_data_yaml(yaml_path)
    print(f"   ✅ {yaml_path}")
    
    # Resumen final
    print("\n" + "="*70)
    print("✅ PROCESO COMPLETADO")
    print("="*70)
    print(f"📁 Train: {train_images_dir}")
    print(f"📁 Val: {val_images_dir}")
    print(f"📄 Config: {yaml_path}")
    print()
    print("💡 Para entrenar YOLO11-seg, usa:")
    print(f"   yolo segment train data={yaml_path} model=yolo11n-seg.pt epochs=100")
    print("="*70)


if __name__ == '__main__':
    main()
