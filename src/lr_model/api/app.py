"""FastAPI demo app — POST /predict with an image returns the detected language.

fastapi/torch are imported lazily. Run on the GPU box:
    uv run uvicorn lr_model.api.app:app --port 8000
or programmatically: ``create_app("experiments/baseline")``.
"""

from __future__ import annotations

from pathlib import Path

app = None  # built lazily by create_app(); module-level `app` for uvicorn when MODEL_DIR set


def create_app(model_dir: str | Path = "experiments/baseline"):
    try:
        import torch
        from fastapi import FastAPI, File, UploadFile
    except ImportError as e:
        raise ImportError("install the 'ml' + 'serve' extras on the serving box") from e

    import cv2
    import numpy as np

    from lr_model.models.build import build_model

    model_dir = Path(model_dir)
    payload = torch.load(
        model_dir / "checkpoints" / "best.pt", map_location="cpu", weights_only=False
    )
    cfg = payload["config"]
    langs = payload["langs"]
    inv = {v: k for k, v in langs.items()}
    size = cfg["data"].get("image_size", 384)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model(cfg["model"]).to(device)
    model.load_state_dict(payload["model"])
    model.eval()

    api = FastAPI(title="lr-model — language recognition from text images")

    @api.get("/health")
    def health():
        return {"status": "ok", "model": cfg["model"]["name"], "device": device}

    @api.get("/languages")
    def languages():
        return {"languages": sorted(langs)}

    @api.post("/predict")
    async def predict(file: UploadFile = File(...)):  # noqa: B008
        blob = await file.read()
        arr = np.frombuffer(blob, np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            return {"error": "unreadable image"}
        img = cv2.cvtColor(cv2.resize(img, (size, size)), cv2.COLOR_BGR2RGB)
        x = (
            torch.from_numpy(img.astype(np.float32).transpose(2, 0, 1) / 255.0)
            .unsqueeze(0)
            .to(device)
        )
        with torch.no_grad():
            logits = model(x)[0]
        probs = torch.softmax(logits, 0)
        top = probs.topk(3)
        return {
            "language": inv[int(top.indices[0])],
            "confidence": round(float(top.values[0]), 4),
            "top3": [
                {"language": inv[int(i)], "confidence": round(float(v), 4)}
                for v, i in zip(top.values.tolist(), top.indices.tolist())
            ],
        }

    return api


if __name__ == "__main__":
    import os

    app = create_app(os.environ.get("MODEL_DIR", "experiments/baseline"))
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
