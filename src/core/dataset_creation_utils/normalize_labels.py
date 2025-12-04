"""
Script para normalizar las etiquetas de los archivos JSON a formato YOLO11-seg.

El formato de salida para YOLO segmentación es:
class_id x1 y1 x2 y2 x3 y3 x4 y4 ...

Donde:
- class_id: índice de la clase (0 para DNI español)
- x1, y1, x2, y2, ...: coordenadas normalizadas (0-1) de los vértices del polígono
"""

import json
import os
from pathlib import Path
from PIL import Image
from typing import List, Tuple
from core.config import YOLO_DATASET


def load_quad_from_json(json_path: str) -> List[List[int]]:
    """
    Carga las coordenadas del cuadrilátero desde un archivo JSON.
    
    Args:
        json_path: Ruta al archivo JSON con las coordenadas.
        
    Returns:
        Lista de 4 puntos [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]
    """
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return data['quad']


def get_image_dimensions(image_path: str) -> Tuple[int, int]:
    """
    Obtiene las dimensiones de una imagen.
    
    Args:
        image_path: Ruta a la imagen.
        
    Returns:
        Tupla (ancho, alto) de la imagen.
    """
    with Image.open(image_path) as img:
        return img.size  # (width, height)


def normalize_polygon(quad: List[List[int]], img_width: int, img_height: int) -> List[float]:
    """
    Normaliza las coordenadas del polígono dividiendo por las dimensiones de la imagen.
    
    Args:
        quad: Lista de 4 puntos con coordenadas absolutas.
        img_width: Ancho de la imagen en píxeles.
        img_height: Alto de la imagen en píxeles.
        
    Returns:
        Lista de coordenadas normalizadas [x1, y1, x2, y2, x3, y3, x4, y4]
    """
    normalized = []
    for point in quad:
        x_norm = point[0] / img_width
        y_norm = point[1] / img_height
        # Asegurar que los valores estén en el rango [0, 1]
        x_norm = max(0.0, min(1.0, x_norm))
        y_norm = max(0.0, min(1.0, y_norm))
        normalized.extend([x_norm, y_norm])
    return normalized


def create_yolo_seg_label(class_id: int, normalized_coords: List[float]) -> str:
    """
    Crea la línea de etiqueta en formato YOLO segmentación.
    
    Args:
        class_id: ID de la clase.
        normalized_coords: Lista de coordenadas normalizadas.
        
    Returns:
        String con el formato: "class_id x1 y1 x2 y2 x3 y3 x4 y4"
    """
    coords_str = ' '.join([f'{coord:.6f}' for coord in normalized_coords])
    return f'{class_id} {coords_str}'


def process_dataset(
    labels_dir: str,
    images_dir: str,
    output_dir: str,
    class_id: int = 0
) -> None:
    """
    Procesa todos los archivos JSON y genera los archivos .txt para YOLO11-seg.
    
    Args:
        labels_dir: Directorio con los archivos JSON.
        images_dir: Directorio con las imágenes correspondientes.
        output_dir: Directorio donde se guardarán los archivos .txt normalizados.
        class_id: ID de la clase (por defecto 0 para DNI).
    """
    labels_path = Path(labels_dir)
    images_path = Path(images_dir)
    output_path = Path(output_dir)
    
    # Crear directorio de salida si no existe
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Obtener todos los archivos JSON que tienen imagen correspondiente
    json_files = list(labels_path.glob('*.json'))
    
    processed = 0
    skipped = 0
    errors = 0
    
    for json_file in json_files:
        base_name = json_file.stem
        
        # Buscar la imagen correspondiente (puede ser .jpg, .jpeg, .png)
        image_file = None
        for ext in ['.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG']:
            potential_image = images_path / f'{base_name}{ext}'
            if potential_image.exists():
                image_file = potential_image
                break
        
        if image_file is None:
            print(f'⚠️  Imagen no encontrada para: {json_file.name}')
            skipped += 1
            continue
        
        try:
            # Cargar coordenadas del JSON
            quad = load_quad_from_json(str(json_file))
            
            # Obtener dimensiones de la imagen
            img_width, img_height = get_image_dimensions(str(image_file))
            
            # Normalizar coordenadas
            normalized_coords = normalize_polygon(quad, img_width, img_height)
            
            # Crear etiqueta YOLO
            yolo_label = create_yolo_seg_label(class_id, normalized_coords)
            
            # Guardar archivo .txt
            output_file = output_path / f'{base_name}.txt'
            with open(output_file, 'w', encoding='utf-8') as f:
                f.write(yolo_label + '\n')
            
            processed += 1
            
        except Exception as e:
            print(f'❌ Error procesando {json_file.name}: {e}')
            errors += 1
    
    print(f'\n{"="*50}')
    print(f'📊 Resumen del procesamiento:')
    print(f'   ✅ Procesados correctamente: {processed}')
    print(f'   ⚠️  Saltados (sin imagen): {skipped}')
    print(f'   ❌ Errores: {errors}')
    print(f'   📁 Total archivos JSON: {len(json_files)}')
    print(f'{"="*50}')


def update_data_yaml(
    yaml_path: str,
    train_images_path: str,
    val_images_path: str = None,
    class_names: List[str] = None
) -> None:
    """
    Actualiza o crea el archivo data.yaml para YOLO.
    
    Args:
        yaml_path: Ruta al archivo data.yaml.
        train_images_path: Ruta a las imágenes de entrenamiento.
        val_images_path: Ruta a las imágenes de validación (opcional).
        class_names: Lista de nombres de clases.
    """
    if class_names is None:
        class_names = ['dni_espanol']
    
    yaml_content = f"""# Dataset YOLO11-seg para detección de DNIs españoles
# Generado automáticamente por normalize_labels.py

path: {Path(yaml_path).parent.absolute()}
train: images
val: {val_images_path if val_images_path else 'images'}

# Clases
names:
"""
    for i, name in enumerate(class_names):
        yaml_content += f'  {i}: {name}\n'
    
    with open(yaml_path, 'w', encoding='utf-8') as f:
        f.write(yaml_content)
    
    print(f'✅ Archivo data.yaml actualizado: {yaml_path}')


def main():
    # Definir rutas
    base_dir = YOLO_DATASET
    
    labels_dir = base_dir / 'json_labels'
    images_dir = base_dir / 'images'
    output_dir = base_dir / 'labels'
    yaml_path = base_dir / 'data.yaml'
    
    print(f'🚀 Iniciando normalización de etiquetas para YOLO11-seg')
    print(f'📂 Directorio de etiquetas JSON: {labels_dir}')
    print(f'📂 Directorio de imágenes: {images_dir}')
    print(f'📂 Directorio de salida: {output_dir}')
    print()
    
    # Procesar dataset
    process_dataset(
        labels_dir=str(labels_dir),
        images_dir=str(images_dir),
        output_dir=str(output_dir),
        class_id=0  # 0 = dni_espanol
    )
    
    # Actualizar data.yaml
    update_data_yaml(
        yaml_path=str(yaml_path),
        train_images_path='images',
        class_names=['dni']
    )
    
    print(f'\n✅ Proceso completado.')
    print(f'📝 Los archivos .txt normalizados están en: {output_dir}')


if __name__ == '__main__':
    main()
