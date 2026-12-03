"""FastAPI demo app — POST /predict with an image returns the detected language.

fastapi/torch are imported lazily. Run:
    MODEL_DIR=experiments/baseline_cnn make serve
    # = uv run uvicorn --factory lr_model.api.app:create_app_from_env --port 8000
or programmatically: ``create_app("experiments/baseline_cnn")``.
Without MODEL_DIR the newest run with checkpoints/best.pt is served.
"""

import os
from pathlib import Path


def create_app(model_dir: str | Path | None = None):
    try:
        import torch
        from fastapi import FastAPI, File, HTTPException, UploadFile
    except ImportError as e:
        raise ImportError("install the 'ml' + 'serve' extras on the serving box") from e

    import cv2
    import numpy as np

    from lr_model.data.preprocess import preprocess_bgr
    from lr_model.eval.evaluate import find_run_dir
    from lr_model.models.build import build_model

    model_dir = find_run_dir(str(model_dir) if model_dir else None)
    payload = torch.load(
        model_dir / "checkpoints" / "best.pt", map_location="cpu", weights_only=False
    )
    cfg = payload["config"]
    langs = payload["langs"]
    inv = {v: k for k, v in langs.items()}
    size = cfg["data"].get("image_size", 384)
    page_mode = cfg["data"].get("page_mode", "full")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model({**cfg["model"], "pretrained": False}).to(device)
    model.load_state_dict(payload["model"])
    model.eval()

    api = FastAPI(title="lr-model — language recognition from text images")

    @api.get("/health")
    def health():
        return {
            "status": "ok",
            "model": cfg["model"]["name"],
            "run": model_dir.name,
            "device": device,
        }

    @api.get("/languages")
    def languages():
        return {"languages": sorted(langs)}

    @api.post("/predict")
    async def predict(file: UploadFile = File(...)):  # noqa: B008
        blob = await file.read()
        img = cv2.imdecode(np.frombuffer(blob, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise HTTPException(status_code=400, detail="unreadable image")
        x = torch.from_numpy(preprocess_bgr(img, size, page_mode).transpose(2, 0, 1).copy())
        with torch.no_grad():
            logits = model(x.unsqueeze(0).to(device))[0].float()
        probs = torch.softmax(logits, 0)
        top = probs.topk(min(3, probs.numel()))
        return {
            "language": inv[int(top.indices[0])],
            "confidence": round(float(top.values[0]), 4),
            "top3": [
                {"language": inv[int(i)], "confidence": round(float(v), 4)}
                for v, i in zip(top.values.tolist(), top.indices.tolist())
            ],
        }

    return api


def create_app_from_env():
    """uvicorn ``--factory`` entry point: serves ``$MODEL_DIR`` (or the newest run)."""
    return create_app(os.environ.get("MODEL_DIR") or None)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(create_app_from_env(), host="0.0.0.0", port=8000)
