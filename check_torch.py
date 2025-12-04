import torch
import ultralytics

print(f"Versión de Torch: {torch.__version__}")
print(f"CUDA disponible: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"Dispositivo actual: {torch.cuda.get_device_name(0)}")
    print(f"Versión de CUDA usada: {torch.version.cuda}")
else:
    print("ESTÁS USANDO CPU. Algo salió mal.")
    