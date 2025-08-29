from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse
from io import BytesIO
from PIL import Image
import numpy as np
import torch
import torch.nn as nn
from ultralytics import YOLO
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights
from pathlib import Path

app = FastAPI(title="YOLO + MobileNetV2 API", version="1.0")

# Raiz do projeto (../ a partir de api/)
ROOT = Path(__file__).resolve().parents[1]

# Use o modelo treinado; se quiser voltar pro yolo11n.pt, troque a linha abaixo
YOLO_MODEL = YOLO(str(ROOT / "runs" / "detect" / "train" / "weights" / "best.pt"))

_MB_WEIGHTS = MobileNet_V2_Weights.DEFAULT
_MOBILENET = mobilenet_v2(weights=_MB_WEIGHTS)
_MOBILENET.classifier = nn.Identity()
_MOBILENET.eval()
_TFMS = _MB_WEIGHTS.transforms()

def _crop_pil(img: Image.Image, xyxy):
    x1, y1, x2, y2 = map(int, xyxy)
    return img.crop((x1, y1, x2, y2))

@app.get("/")
def root():
    return {"status": "ok", "endpoints": ["/detect", "/features"]}

@app.post("/detect")
def detect(file: UploadFile = File(...)):
    pil_img = Image.open(BytesIO(file.file.read())).convert("RGB")
    results = YOLO_MODEL.predict(source=np.array(pil_img), verbose=False)
    r = results[0]
    boxes = r.boxes.xyxy.cpu().numpy().tolist()
    confs = r.boxes.conf.cpu().numpy().tolist()
    clss  = [int(c) for c in r.boxes.cls.cpu().numpy().tolist()]
    names = r.names

    dets = []
    for i, xyxy in enumerate(boxes):
        dets.append({
            "bbox_xyxy": [float(v) for v in xyxy],
            "conf": float(confs[i]),
            "class_id": clss[i],
            "class_name": names[clss[i]]
        })
    return JSONResponse({"num_detections": len(dets), "detections": dets})

@app.post("/features")
@torch.no_grad()
def features(file: UploadFile = File(...)):
    pil_img = Image.open(BytesIO(file.file.read())).convert("RGB")
    results = YOLO_MODEL.predict(source=np.array(pil_img), verbose=False)
    r = results[0]

    boxes = r.boxes.xyxy.cpu().numpy()
    confs = r.boxes.conf.cpu().numpy()
    clss  = r.boxes.cls.cpu().numpy()
    names = r.names

    items = []
    for i, xyxy in enumerate(boxes):
        crop = _crop_pil(pil_img, xyxy)
        x = _TFMS(crop.convert("RGB")).unsqueeze(0)                 # (1,3,224,224)
        vec = _MOBILENET(x).squeeze(0).cpu().numpy().astype("float32")  # (1280,)
        # opcional: normalizar L2 -> vec = vec / (np.linalg.norm(vec) + 1e-12)
        items.append({
            "bbox_xyxy": [float(v) for v in xyxy.tolist()],
            "conf": float(confs[i]),
            "class_id": int(clss[i]),
            "class_name": names[int(clss[i])],
            "feature_1280": vec.tolist()
        })
    return JSONResponse({"num_detections": len(items), "items": items})
