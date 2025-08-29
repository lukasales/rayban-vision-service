from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel
from ultralytics import YOLO
from PIL import Image, ImageOps
import io, json, os
import torch
import torchvision.models as models
import torchvision.transforms as T
import numpy as np
import cv2

app = FastAPI(title="YOLO + MobileNetV2 API", version="1.2")

# ---------------- Config (pode sobrescrever via env) ----------------
WEIGHTS_DET   = os.getenv("YOLO_DET_WEIGHTS",  "yolo11n.pt")        # detector COCO (placeholder)
WEIGHTS_PARTS = os.getenv("YOLO_PARTS_WEIGHTS","yolo11n-seg.pt")    # segm. COCO (placeholder de "partes")
MAKE_MODEL_INDEX = os.getenv("MAKE_MODEL_INDEX","make_model_index.json")  # opcional (placeholders de marca/modelo)

# COCO ids: person=0, car=2, bus=5, truck=7
VEHICLE_CLASSES = [2, 5, 7]   # tratamos como "veículo principal" (car/bus/truck)
PARTS_FILTER    = [0, 2, 5, 7]  # o que desenhamos no placeholder de "partes"

DET_CONF   = float(os.getenv("DET_CONF", "0.35"))     # confiança mínima (veículo)
PARTS_CONF = float(os.getenv("PARTS_CONF", "0.35"))   # confiança mínima (partes placeholder)
IMG_SIZE   = int(os.getenv("IMG_SIZE", "960"))        # maior que 640 melhora precisão (CPU fica +lento)

# ---------------- Modelos ----------------
yolo_det = YOLO(WEIGHTS_DET)
yolo_parts = YOLO(WEIGHTS_PARTS)

device = "cpu"
mobilenet = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1).to(device)
mobilenet.classifier = torch.nn.Identity()
mobilenet.eval()

tx = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# ---------------- Utils numéricos ----------------
def l2norm(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x) + 1e-9
    return x / n

def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))

def to_xyxy(b):
    x1, y1, x2, y2 = [int(round(v)) for v in b]
    return {"x1": x1, "y1": y1, "x2": x2, "y2": y2}

def masks_to_boxes(masks_tensor):
    boxes = []
    if masks_tensor is None:
        return boxes
    mt = masks_tensor.cpu().numpy().astype(np.uint8)
    N = mt.shape[0]
    for i in range(N):
        ys, xs = np.where(mt[i] > 0)
        if ys.size == 0:
            boxes.append(None)
        else:
            x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
            boxes.append([x1, y1, x2, y2])
    return boxes

# ---------------- Index de make/model (opcional) ----------------
def load_index():
    if os.path.exists(MAKE_MODEL_INDEX):
        with open(MAKE_MODEL_INDEX, "r", encoding="utf-8") as f:
            idx = json.load(f)
        for k in idx:
            idx[k] = l2norm(np.array(idx[k], dtype=np.float32))
        return idx
    return None

MM_INDEX = load_index()

def extract_feature(pil_img: Image.Image) -> np.ndarray:
    with torch.no_grad():
        t = tx(pil_img).unsqueeze(0).to(device)
        feat = mobilenet(t)  # [1, 1280]
        v = feat.squeeze(0).cpu().numpy().astype(np.float32)
        return l2norm(v)

def predict_make_model(pil_crop: Image.Image):
    if MM_INDEX is None or len(MM_INDEX) == 0:
        return {"make": "unknown", "model": "unknown", "confidence": 0.0}
    q = extract_feature(pil_crop)
    best_k, best_s = None, -1.0
    for k, vec in MM_INDEX.items():
        s = cosine_sim(q, vec)
        if s > best_s:
            best_k, best_s = k, s
    make, model = best_k.split("|", 1)
    conf = max(0.0, min(1.0, (best_s + 1.0) / 2.0))  # [-1,1] -> [0,1]
    return {"make": make, "model": model, "confidence": round(conf, 3)}

# ---------------- Utils I/O & desenho ----------------
def read_upload_to_pil(upload: UploadFile) -> Image.Image:
    contents = upload.file.read() if hasattr(upload, "file") else upload
    pil = Image.open(io.BytesIO(contents)).convert("RGB")
    pil = ImageOps.exif_transpose(pil)  # normaliza rotação EXIF
    return pil

def pil_to_cv2_bgr(pil_img: Image.Image) -> np.ndarray:
    arr = np.array(pil_img)  # RGB
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)

def draw_box(bgr: np.ndarray, xyxy, label: str, color=(0, 255, 0), thickness=2):
    x1, y1, x2, y2 = [int(round(v)) for v in xyxy]
    cv2.rectangle(bgr, (x1, y1), (x2, y2), color, thickness)
    if label:
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(bgr, (x1, max(0, y1 - th - 6)), (x1 + tw + 6, y1), color, -1)
        cv2.putText(bgr, label, (x1 + 3, y1 - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 1, cv2.LINE_AA)

# ---------------- API ----------------
@app.get("/")
def root():
    return {"ok": True, "message": "RayBan Experience API – car make/model + parts segmentation"}

@app.get("/health")
def health():
    return {
        "ok": True,
        "detector": WEIGHTS_DET,
        "parts": WEIGHTS_PARTS,
        "make_model_index": os.path.abspath(MAKE_MODEL_INDEX) if os.path.exists(MAKE_MODEL_INDEX) else None,
        "vehicle_classes": VEHICLE_CLASSES,
        "parts_filter": PARTS_FILTER,
        "conf": {"det": DET_CONF, "parts": PARTS_CONF},
        "imgsz": IMG_SIZE,
    }

@app.post("/detect")
async def detect(image: UploadFile = File(...)):
    """
    Retorna:
    {
      "car_model": { make, model, confidence, bounding_box },
      "parts_detected": [ { class, bounding_box }, ... ]
    }
    """
    pil = read_upload_to_pil(image)
    w, h = pil.size

    # 1) veículo(s) principal(is): car/bus/truck
    det_res = yolo_det.predict(
        pil, classes=VEHICLE_CLASSES, conf=DET_CONF, imgsz=IMG_SIZE, verbose=False
    )
    det = det_res[0]
    vehicles = []
    if det.boxes is not None and len(det.boxes) > 0:
        for b in det.boxes:
            xyxy = b.xyxy[0].cpu().tolist()
            conf = float(b.conf[0].cpu())
            vehicles.append((xyxy, conf))

    # 2) escolhe o maior como "principal"
    veh_bbox = None
    if vehicles:
        veh_bbox = max(vehicles, key=lambda x: (x[0][2]-x[0][0])*(x[0][3]-x[0][1]))[0]

    # 3) crop para make/model (placeholder index)
    if veh_bbox is not None:
        x1, y1, x2, y2 = [int(round(v)) for v in veh_bbox]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w-1, x2), min(h-1, y2)
        vehicle_crop = pil.crop((x1, y1, x2, y2))
        vehicle_box_json = {"x1": x1, "y1": y1, "x2": x2, "y2": y2}
    else:
        vehicle_crop = pil
        vehicle_box_json = {"x1": 0, "y1": 0, "x2": w-1, "y2": h-1}

    car_model = predict_make_model(vehicle_crop)

    # 4) "partes" (placeholder COCO) – futuramente trocar pelos ids/classes do seu dataset
    parts_res = yolo_parts.predict(
        pil, classes=PARTS_FILTER, conf=PARTS_CONF, imgsz=IMG_SIZE, verbose=False
    )
    pr = parts_res[0]
    parts_out = []

    if hasattr(pr, "masks") and pr.masks is not None:
        boxes = masks_to_boxes(pr.masks.data)
        classes = pr.boxes.cls.cpu().tolist() if pr.boxes is not None else [None]*len(boxes)
        for i, b in enumerate(boxes):
            if b is None or classes[i] is None:
                continue
            cls_id = int(classes[i])
            name = pr.names.get(cls_id, f"class_{cls_id}")
            parts_out.append({"class": name, "bounding_box": to_xyxy(b)})
    else:
        if pr.boxes is not None:
            for b in pr.boxes:
                cls_id = int(b.cls[0].cpu())
                name = pr.names.get(cls_id, f"class_{cls_id}")
                parts_out.append({"class": name, "bounding_box": to_xyxy(b.xyxy[0].cpu().tolist())})

    resp = {
        "car_model": {
            "make": car_model["make"],
            "model": car_model["model"],
            "confidence": car_model["confidence"],
            "bounding_box": vehicle_box_json
        },
        "parts_detected": parts_out
    }
    return JSONResponse(resp)

@app.post("/detect/image")
async def detect_image(image: UploadFile = File(...)):
    """
    Devolve a imagem com as bboxes do veículo principal e dos objetos/partes.
    """
    pil = read_upload_to_pil(image)
    w, h = pil.size
    canvas = pil_to_cv2_bgr(pil)  # BGR

    # Veículos (car/bus/truck)
    det_res = yolo_det.predict(
        pil, classes=VEHICLE_CLASSES, conf=DET_CONF, imgsz=IMG_SIZE, verbose=False
    )
    det = det_res[0]

    veh_bbox = None
    if det.boxes is not None and len(det.boxes) > 0:
        areas = []
        for b in det.boxes:
            xy = b.xyxy[0].cpu().tolist()
            cls_id = int(b.cls[0].cpu())
            name = det.names.get(cls_id, f"class_{cls_id}")
            areas.append(((xy[2]-xy[0])*(xy[3]-xy[1]), xy))
            draw_box(canvas, xy, name, color=(0, 255, 255), thickness=1)
        areas.sort(reverse=True, key=lambda t: t[0])
        veh_bbox = areas[0][1]

    # Label do veículo principal (placeholder make/model)
    if veh_bbox is not None:
        x1, y1, x2, y2 = [int(round(v)) for v in veh_bbox]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w-1, x2), min(h-1, y2)
        crop = pil.crop((x1, y1, x2, y2))
        mm = predict_make_model(crop)
        label_mm = f"{mm['make']} {mm['model']} ({mm['confidence']:.2f})"
        draw_box(canvas, [x1, y1, x2, y2], label_mm, color=(0, 255, 0), thickness=2)

    # "Partes" (placeholder COCO)
    parts_res = yolo_parts.predict(
        pil, classes=PARTS_FILTER, conf=PARTS_CONF, imgsz=IMG_SIZE, verbose=False
    )
    pr = parts_res[0]
    if hasattr(pr, "masks") and pr.masks is not None:
        boxes = masks_to_boxes(pr.masks.data)
        classes = pr.boxes.cls.cpu().tolist() if pr.boxes is not None else [None]*len(boxes)
        for i, b in enumerate(boxes):
            if b is None or classes[i] is None:
                continue
            cls_id = int(classes[i])
            name = pr.names.get(cls_id, f"class_{cls_id}")
            draw_box(canvas, b, name, color=(255, 0, 0), thickness=2)
    else:
        if pr.boxes is not None:
            for b in pr.boxes:
                cls_id = int(b.cls[0].cpu())
                name = pr.names.get(cls_id, f"class_{cls_id}")
                draw_box(canvas, b.xyxy[0].cpu().tolist(), name, color=(255, 0, 0), thickness=2)

    ok, buffer = cv2.imencode(".jpg", canvas)
    if not ok:
        return JSONResponse({"error": "Falha ao codificar imagem"}, status_code=500)
    return StreamingResponse(io.BytesIO(buffer.tobytes()), media_type="image/jpeg")

# ---------------- Embeddings (opcional) ----------------
class FeaturesOut(BaseModel):
    ok: bool
    dim: int
    vector: list[float]

@app.post("/features")
async def features(image: UploadFile = File(...)):
    pil = read_upload_to_pil(image)
    vec = extract_feature(pil).tolist()
    return FeaturesOut(ok=True, dim=len(vec), vector=vec)
