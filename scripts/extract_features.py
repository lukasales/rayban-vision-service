"""
Pipeline:
1) Rodar YOLO em 1 imagem -> obter detecções (bboxes).
2) Recortar cada bbox -> PIL Image.
3) Passar cada crop no backbone MobileNetV2 (classifier=Identity) -> vetor 1280-D.
4) Salvar JSON com metadados (classe/conf/bbox) + vetor (lista de floats).

Como rodar:
python C:\yolo\scripts\extract_features.py --image C:\yolo\sample.jpg --out C:\yolo\features.json
"""

import json
from io import BytesIO
from pathlib import Path
from typing import List, Dict

import torch
import torch.nn as nn
import numpy as np
from PIL import Image

from torchvision.models import mobilenet_v2, MobileNet_V2_Weights
from ultralytics import YOLO

# ---------- 1) Carregar modelos ----------
# YOLO (detecção)
yolo = YOLO("yolo11n.pt")  # baixa se necessário

# MobileNetV2 backbone
weights = MobileNet_V2_Weights.DEFAULT
mobilenet = mobilenet_v2(weights=weights)
mobilenet.classifier = nn.Identity()  # remove a FC para pegar vetor 1280-D
mobilenet.eval()
preprocess = weights.transforms()     # resize/crop/normalize padrão para 224x224

@torch.no_grad()
def mobilenet_feats_from_pil(pil_img: Image.Image) -> np.ndarray:
    """Retorna vetor (1280,) em float32 a partir de um PIL Image."""
    x = preprocess(pil_img.convert("RGB")).unsqueeze(0)  # (1,3,224,224)
    feats = mobilenet(x).squeeze(0).cpu().numpy().astype(np.float32)  # (1280,)
    return feats

def crop_pil(img: Image.Image, xyxy) -> Image.Image:
    """Recorta bbox [x1,y1,x2,y2] em coordenadas da imagem."""
    x1, y1, x2, y2 = map(int, xyxy)
    return img.crop((x1, y1, x2, y2))

def run(image_path: str, out_json: str):
    # ---------- 2) Rodar detecção ----------
    pil_img = Image.open(image_path).convert("RGB")
    results = yolo.predict(source=np.array(pil_img), verbose=False)  # 1 imagem
    result = results[0]

    boxes_xyxy = result.boxes.xyxy.cpu().numpy()  # Nx4
    confs      = result.boxes.conf.cpu().numpy()  # N
    clses      = result.boxes.cls.cpu().numpy()   # N (ids)
    names_map  = result.names                     # dict: id->nome

    # ---------- 3) Extrair features por detecção ----------
    payload: List[Dict] = []
    for i, xyxy in enumerate(boxes_xyxy):
        crop = crop_pil(pil_img, xyxy)
        vec1280 = mobilenet_feats_from_pil(crop)        # (1280,)
        payload.append({
            "bbox_xyxy": [float(v) for v in xyxy],
            "conf": float(confs[i]),
            "class_id": int(clses[i]),
            "class_name": names_map[int(clses[i])],
            "feature_1280": vec1280.tolist()
        })

    # ---------- 4) Salvar resultado ----------
    out = {
        "image": str(Path(image_path).name),
        "num_detections": len(payload),
        "items": payload
    }
    Path(out_json).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[OK] Features salvas em: {out_json}")

if __name__ == "__main__":
    import argparse
    import numpy as np

    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True, help="caminho da imagem de entrada")
    parser.add_argument("--out",   required=True, help="arquivo .json de saída")
    args = parser.parse_args()

    run(args.image, args.out)
