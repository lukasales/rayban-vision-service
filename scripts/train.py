# Script mínimo de treino com Ultralytics
if __name__ == "__main__":
    from ultralytics import YOLO

    # carrega pesos pré-treinados e treina rápido no dataset tiny COCO8
    model = YOLO("yolo11n.pt")
    results = model.train(
        data="coco8.yaml",   # baixa automático
        epochs=5,
        imgsz=640,
        device="cpu",
        workers=0            # Windows: evita problema de multiprocess
    )

    # validação
    metrics = model.val()
    print(metrics)