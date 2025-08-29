from ultralytics import YOLO

# ponto de partida: modelo de segmentação leve (substituir pelo nosso depois)
model = YOLO("yolo11n-seg.pt")   # ou yolo11s-seg.pt se puder

# quando o dataset estiver pronto, rodamos:
#   .venv\Scripts\python.exe .\scripts\train_parts.py
model.train(
    data="datasets/carparts.yaml",
    imgsz=640,
    epochs=50,
    batch=8,
    device="cpu",      # use "0" para GPU
    workers=0,
    name="carparts_seg",
)
# pesos ficarão em runs/segment/carparts_seg/weights/best.pt
