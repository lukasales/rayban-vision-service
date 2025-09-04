from fastapi import FastAPI, UploadFile, File, Query
from fastapi.responses import JSONResponse, StreamingResponse
from ultralytics import YOLO
from PIL import Image
import io, os, numpy as np, cv2

# ----------------- Config -----------------
APP_TITLE = "RayBan – Car Parts Segmentation API"
APP_VERSION = "2.0"

# Peso de segmentação treinado no dataset de peças (ex.: 'best.pt')
# Dica: defina via env var YOLO_PARTS_WEIGHTS=/caminho/para/best.pt
WEIGHTS_PARTS = os.getenv("YOLO_PARTS_WEIGHTS", "best.pt")

# Limiar de confiança (pode sobrepor por query param)
DEFAULT_CONF = float(os.getenv("MIN_CONFIDENCE", "0.5"))

app = FastAPI(title=APP_TITLE, version=APP_VERSION)

# ----------------- Modelo -----------------
# Modelo de SEGMENTAÇÃO (YOLOv8/YOLO11-seg). Ele já retorna masks + boxes.
yolo_parts = YOLO(WEIGHTS_PARTS)  # results[0].masks, results[0].boxes etc. (Ultralytics docs)  # noqa

# ----------------- Utils ------------------
def read_upload_to_pil(upload: UploadFile) -> Image.Image:
    contents = upload.file.read() if hasattr(upload, "file") else upload
    return Image.open(io.BytesIO(contents)).convert("RGB")

def to_xyxy_list(xyxy) -> list[int]:
    x1, y1, x2, y2 = [int(round(float(v))) for v in xyxy]
    return [x1, y1, x2, y2]

def masks_to_boxes(masks_tensor):
    """Fallback: calcula bbox de cada máscara binária [N,H,W]."""
    boxes = []
    if masks_tensor is None:
        return boxes
    mt = masks_tensor.cpu().numpy().astype(np.uint8)
    for m in mt:
        ys, xs = np.where(m > 0)
        if ys.size == 0:
            boxes.append(None)
        else:
            x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
            boxes.append([x1, y1, x2, y2])
    return boxes

# ----------------- Health -----------------
@app.get("/health")
def health():
    return {"ok": True, "parts_weights": WEIGHTS_PARTS, "default_conf": DEFAULT_CONF}

# ----------------- JSON -------------------
@app.post("/detect")
async def detect(
    image: UploadFile = File(...),
    min_conf: float = Query(DEFAULT_CONF, ge=0.0, le=1.0, description="confidence mínimo")
):
    """
    Recebe uma imagem e retorna as peças segmentadas com bbox e confiança.
    """
    pil = read_upload_to_pil(image)

    # Inference (Ultralytics segmentation task)
    results = yolo_parts.predict(pil, conf=min_conf, verbose=False)  # results[0].masks/boxes  # noqa
    r = results[0]

    names = r.names  # id->label
    out = []

    if r.boxes is not None and len(r.boxes) > 0:
        xyxys = r.boxes.xyxy.cpu().numpy()
        confs = r.boxes.conf.cpu().numpy()
        clss  = r.boxes.cls.cpu().numpy().astype(int)

        # Se existir máscara, dá pra calcular área em pixels
        has_masks = hasattr(r, "masks") and (r.masks is not None)
        areas = [None] * len(xyxys)
        if has_masks:
            # r.masks.data shape: [N, H, W]
            m = r.masks.data.cpu().numpy().astype(np.uint8)
            areas = [int(mi.sum()) for mi in m]

        for xyxy, c, k, area in zip(xyxys, confs, clss, areas):
            label = names.get(int(k), f"class_{int(k)}")
            out.append({
                "class": label,
                "confidence": float(round(float(c), 4)),
                "bounding_box": {
                    "x1": int(round(float(xyxy[0]))),
                    "y1": int(round(float(xyxy[1]))),
                    "x2": int(round(float(xyxy[2]))),
                    "y2": int(round(float(xyxy[3]))),
                },
                "area": area
            })

    # Fallback raro: sem boxes mas com masks
    elif hasattr(r, "masks") and r.masks is not None and len(r.masks) > 0:
        boxes = masks_to_boxes(r.masks.data)
        clss  = r.boxes.cls.cpu().numpy().astype(int) if r.boxes is not None else [0]*len(boxes)
        confs = r.boxes.conf.cpu().numpy() if r.boxes is not None else [1.0]*len(boxes)
        for b, k, c in zip(boxes, clss, confs):
            if b is None:
                continue
            label = names.get(int(k), f"class_{int(k)}")
            out.append({
                "class": label,
                "confidence": float(round(float(c), 4)),
                "bounding_box": {
                    "x1": int(b[0]), "y1": int(b[1]), "x2": int(b[2]), "y2": int(b[3])
                },
                "area": None
            })

    return JSONResponse({"parts_detected": out})

# ----------------- Imagem anotada ---------
@app.post("/detect/image")
async def detect_image(
    image: UploadFile = File(...),
    min_conf: float = Query(DEFAULT_CONF, ge=0.0, le=1.0),
    draw_boxes: bool = Query(True, description="desenhar também as bboxes")
):
    """
    Devolve a imagem com a segmentação (masks) e, opcionalmente, as bboxes.
    Usa o plot() do Ultralytics para render (muito estável e rápido).
    """
    pil = read_upload_to_pil(image)
    results = yolo_parts.predict(pil, conf=min_conf, verbose=False)
    r = results[0]

    # `plot()` gera uma imagem RGB com máscaras/labels desenhados (Ultralytics).
    # Depois convertimos para JPEG e retornamos no corpo da resposta.
    annotated = r.plot()  # numpy RGB com masks+labels  (docs de tarefas de Segment)  # noqa

    if draw_boxes and r.boxes is not None and len(r.boxes) > 0:
        # desenha bboxes por cima (opcional), para atender ao pedido “usando o bbox”
        bgr = cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR)
        names = r.names
        for xyxy, cls, conf in zip(r.boxes.xyxy, r.boxes.cls, r.boxes.conf):
            x1, y1, x2, y2 = to_xyxy_list(xyxy)
            label = f"{names.get(int(cls), str(int(cls)))}: {float(conf):.2f}"
            cv2.rectangle(bgr, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(bgr, label, (x1, max(0, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2, cv2.LINE_AA)
        annotated = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    ok, buffer = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    if not ok:
        return JSONResponse({"error": "Falha ao codificar imagem"}, status_code=500)
    return StreamingResponse(io.BytesIO(buffer.tobytes()), media_type="image/jpeg")
