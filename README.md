# RayBan Vision Service (POC)

Serviço FastAPI com:
- **YOLO service**: `/detect` (JSON), `/detect/image` (imagem anotada), `/health`
- **Feature service**: `/features` (embedding 1280-D MobileNetV2)

## Rodar
```bash
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000 --reload
