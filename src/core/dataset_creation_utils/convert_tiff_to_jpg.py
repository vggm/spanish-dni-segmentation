import os
import cv2
import sys
from tqdm import tqdm 
from pathlib import Path
from core.config import DATA_FOR_TRAINING


def convert_tiff_to_jpg(source_dir, dest_dir, quality=95):
    
  for root, dirs, files in os.walk(source_dir):
    print(f"Procesando en {root}")
    for file in tqdm(files):
      if file.lower().endswith(('.tif', '.tiff')):
        
        # Rutas completas
        file_path = os.path.join(root, file)
        
        # Leer imagen
        img = cv2.imread(file_path)
        
        if img is None:
          print(f"Error leyendo: {file_path}")
          continue

        # Crear estructura de carpetas espejo en destino
        relative_path = os.path.relpath(root, source_dir)
        save_dir = os.path.join(dest_dir, relative_path)
        os.makedirs(save_dir, exist_ok=True)

        # Definir nombre de salida
        file_name_jpg = os.path.splitext(file)[0] + ".jpg"
        save_path = os.path.join(save_dir, file_name_jpg)

        # Guardar como JPG con calidad específica (0-100)
        # 95 es un excelente balance peso/calidad para YOLO
        cv2.imwrite(save_path, img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])


if __name__ == "__main__":
  source = DATA_FOR_TRAINING
  destination = DATA_FOR_TRAINING
  
  script_path = os.path.abspath(__file__)
  # source = str(Path(os.path.dirname(script_path)) / "images")
  # destination = str(Path(os.path.dirname(script_path)) / "images")
  
  print(f"Convert files:\n -> from {source=}\n -> to {destination=}\n")
  
  opt = ""
  while opt not in ["Y", "y", "N", "n"]:
    opt = input("Procced? (y/n): ")
  
  if opt in ["N", "n"]:
    sys.exit(0)
  
  convert_tiff_to_jpg(source, destination)
  